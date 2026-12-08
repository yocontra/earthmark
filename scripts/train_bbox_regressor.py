#!/usr/bin/env python
"""Train a site-centered bbox regressor on OSM archaeological polygons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from torch import nn  # ruff: ignore[module-import-not-at-top-of-file]
from torch.utils.data import DataLoader, Dataset  # ruff: ignore[module-import-not-at-top-of-file]
from torchvision.models import ResNet18_Weights, resnet18  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.evaluate_instance import box_iou  # ruff: ignore[module-import-not-at-top-of-file]
from train_presence_classifier import (  # ruff: ignore[module-import-not-at-top-of-file]
    INPUT,
    _split,  # ruff: ignore[import-private-name]
)

PRESENCE = ROOT / "runs/osm_sites/presence"
PRESENCE_CKPT = ROOT / "runs/osm_sites/presence_classifier.pt"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
CLUSTER_FETCH = ROOT / "runs/discovery/cluster_fetch_100.json"
HALF_M = 64.0


class BoxDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, paths: list[Path], *, train: bool, seed: int = 0) -> None:
        self.paths = paths
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.paths[index]) as data:
            views = data["views"].astype(np.float32)
            bbox = data["bbox"].astype(np.float32)
        if self.train:
            views = views[:, :INPUT, :INPUT]
            if self.rng.random() < 0.5:
                views = views[:, :, ::-1]
                x0, y0, x1, y1 = bbox
                bbox = np.array([1.0 - x1, y0, 1.0 - x0, y1], dtype=np.float32)
            if self.rng.random() < 0.5:
                views = views[:, ::-1, :]
                x0, y0, x1, y1 = bbox
                bbox = np.array([x0, 1.0 - y1, x1, 1.0 - y0], dtype=np.float32)
            views += self.rng.normal(0, 0.01, size=views.shape).astype(np.float32)
        return (
            torch.from_numpy(np.ascontiguousarray(views)),
            torch.from_numpy(bbox),
            torch.ones(1, dtype=torch.float32),
        )


def _model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    old = model.conv1
    new = nn.Conv2d(10, old.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True).repeat(1, 7, 1, 1)
    model.conv1 = new
    model.fc = nn.Linear(model.fc.in_features, 4)
    return model


def _iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x0 = torch.maximum(pred[:, 0], target[:, 0])
    y0 = torch.maximum(pred[:, 1], target[:, 1])
    x1 = torch.minimum(pred[:, 2], target[:, 2])
    y1 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    return inter / (area_p + area_t - inter + 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    pos_train, pos_val, _, _ = _split()
    train_loader = DataLoader(
        BoxDataset(pos_train, train=True, seed=0),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        BoxDataset(pos_val, train=False), batch_size=args.batch, shuffle=False, num_workers=0
    )
    model = _model().to(device)
    if PRESENCE_CKPT.is_file():
        checkpoint = torch.load(PRESENCE_CKPT, map_location=device, weights_only=False)
        state = {
            key: value for key, value in checkpoint["model"].items() if not key.startswith("fc.")
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("presence init missing", len(missing), "unexpected", len(unexpected))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    best_iou = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, target_boxes, _ in train_loader:
            prediction = torch.sigmoid(model(images.to(device)))
            boxes = target_boxes.to(device)
            loss = (
                1.0
                - _iou(prediction, boxes).mean()
                + 0.5 * nn.functional.smooth_l1_loss(prediction, boxes)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
        model.eval()
        ious = []
        with torch.no_grad():
            for images, target_boxes, _ in val_loader:
                prediction = torch.sigmoid(model(images.to(device))).cpu()
                for pred, target in zip(prediction, target_boxes, strict=True):
                    x0, y0, x1, y1 = [round(float(v) * INPUT) for v in pred]
                    x1, y1 = max(x0 + 1, x1), max(y0 + 1, y1)
                    a0, b0, a1, b1 = [round(float(v) * INPUT) for v in target]
                    ious.append(box_iou((x0, y0, x1, y1), (a0, b0, a1, b1)))
        mean_iou = float(np.mean(ious)) if ious else 0.0
        print(f"epoch {epoch} loss={total / max(len(train_loader), 1):.4f} val_iou={mean_iou:.4f}")
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(
                {"model": model.state_dict(), "val_iou": mean_iou, "input": INPUT},
                ROOT / "runs/osm_sites/bbox_regressor.pt",
            )
    print("best_iou", best_iou)


if __name__ == "__main__":
    main()
