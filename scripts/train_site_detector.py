#!/usr/bin/env python
"""Joint site-presence + bbox detector on full 300 m terrain tiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from torch import nn  # ruff: ignore[module-import-not-at-top-of-file]
from torch.utils.data import DataLoader, Dataset  # ruff: ignore[module-import-not-at-top-of-file]
from torchvision.models import ResNet18_Weights, resnet18  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.evaluate_instance import box_iou  # ruff: ignore[module-import-not-at-top-of-file]

DATA = ROOT / "runs/osm_sites/detector_dataset"
LABELS = ROOT / "runs/osm_sites/labels_arch.geojson"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
OUT = ROOT / "runs/osm_sites/site_detector.pt"
INPUT = 384


class SiteDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self, paths: list[Path], *, train: bool, seed: int = 0, drop_naip: bool = False
    ) -> None:
        self.paths = paths
        self.train = train
        self.drop_naip = drop_naip
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.paths[index]) as data:
            views = data["views"].astype(np.float32)
            label = int(data["label"][0])
            bbox = data["bbox"].astype(np.float32)
        if self.train:
            if self.rng.random() < 0.5:
                views = views[:, :, ::-1]
                x0, y0, x1, y1 = bbox
                bbox = np.array([1 - x1, y0, 1 - x0, y1], dtype=np.float32)
            if self.rng.random() < 0.5:
                views = views[:, ::-1, :]
                x0, y0, x1, y1 = bbox
                bbox = np.array([x0, 1 - y1, x1, 1 - y0], dtype=np.float32)
            views += self.rng.normal(0, 0.01, size=views.shape).astype(np.float32)
        if self.drop_naip:
            views[6:] = 0.0
        return (
            torch.from_numpy(np.ascontiguousarray(views)),
            torch.tensor(label, dtype=torch.long),
            torch.from_numpy(bbox),
        )


def _model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    old = model.conv1
    new = nn.Conv2d(10, old.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True).repeat(1, 7, 1, 1)
    model.conv1 = new
    model.fc = nn.Linear(model.fc.in_features, 6)
    return model


def _split() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    pos = sorted((DATA / "positive").glob("*.npz"))
    neg = sorted((DATA / "negative").glob("*.npz"))
    labels = {
        f["properties"]["crop"]: f["properties"]
        for f in json.loads(LABELS.read_text(encoding="utf-8"))["features"]
    }
    key = {
        p.stem: (round(float(labels[p.stem]["lat"]) * 20), round(float(labels[p.stem]["lon"]) * 20))
        for p in pos
        if p.stem in labels
    }
    unique = sorted(set(key.values()))
    hold = set(unique[::5])
    pos_train = [p for p in pos if key.get(p.stem) not in hold]
    pos_val = [p for p in pos if key.get(p.stem) in hold]
    hard = [p for p in neg if p.stem.startswith(("scan_neg", "native_neg", "candidate_fp"))]
    regular = [p for p in neg if p not in hard]
    neg_train = regular[::5] + hard * 8
    neg_val = [p for p in regular if p not in neg_train] + hard
    return pos_train, pos_val, neg_train, neg_val


def _iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x0 = torch.maximum(pred[:, 0], target[:, 0])
    y0 = torch.maximum(pred[:, 1], target[:, 1])
    x1 = torch.minimum(pred[:, 2], target[:, 2])
    y1 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    ap = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    at = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    return inter / (ap + at - inter + 1e-6)


def _eval(model: nn.Module, loader: DataLoader[Any], device: torch.device) -> tuple[float, float]:
    model.eval()
    probs = []
    labels = []
    ious = []
    with torch.no_grad():
        for views, target, bbox in loader:
            logits = model(views.to(device))
            prob = torch.softmax(logits[:, :2], dim=1)[:, 1]
            probs.extend(prob.cpu().numpy())
            labels.extend(target.numpy())
            mask = target == 1
            if mask.any():
                pred = torch.sigmoid(logits[mask, 2:]).cpu()
                for p, t in zip(pred, bbox[mask], strict=True):
                    x0, y0, x1, y1 = [round(float(v) * INPUT) for v in p]
                    a0, b0, a1, b1 = [round(float(v) * INPUT) for v in t]
                    ious.append(
                        box_iou(
                            (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)),
                            (a0, b0, max(a0 + 1, a1), max(b0 + 1, b1)),
                        )
                    )
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    return float(auc), float(np.mean(ious)) if ious else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dem-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    pos_train, pos_val, neg_train, neg_val = _split()
    train_paths = pos_train + neg_train * 4
    val_paths = pos_val + neg_val
    train_loader = DataLoader(
        SiteDataset(train_paths, train=True, drop_naip=args.dem_only),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SiteDataset(val_paths, train=False, drop_naip=args.dem_only),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
    )
    print(f"train {len(train_paths)} pos={len(pos_train)} val {len(val_paths)} pos={len(pos_val)}")
    model = _model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for views, target, bbox in train_loader:
            logits = model(views.to(device))
            targets = target.to(device)
            ce = nn.functional.cross_entropy(
                logits[:, :2], targets, weight=torch.tensor([1.0, 4.0], device=device)
            )
            positive = targets == 1
            if positive.any():
                pred = torch.sigmoid(logits[positive, 2:])
                boxes = bbox[positive.cpu()].to(device)
                box_loss = 1.0 - _iou(pred, boxes).mean()
                box_loss += 0.5 * nn.functional.smooth_l1_loss(pred, boxes)
                loss = ce + 1.5 * box_loss
            else:
                loss = ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
        auc, iou = _eval(model, val_loader, device)
        score = auc + iou
        print(
            f"epoch {epoch} loss={total / max(len(train_loader), 1):.4f} "
            f"auc={auc:.4f} iou={iou:.4f} score={score:.4f}"
        )
        if score > best:
            best = score
            torch.save(
                {"model": model.state_dict(), "auc": auc, "iou": iou, "input": INPUT},
                args.out,
            )
    print("best", best)


if __name__ == "__main__":
    main()
