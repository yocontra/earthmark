#!/usr/bin/env python
"""Train a site-presence classifier on OSM archaeological sites and scan AOIs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from sklearn.metrics import roc_auc_score  # ruff: ignore[module-import-not-at-top-of-file]
from torch import nn  # ruff: ignore[module-import-not-at-top-of-file]
from torch.utils.data import DataLoader, Dataset  # ruff: ignore[module-import-not-at-top-of-file]
from torchvision.models import ResNet18_Weights, resnet18  # ruff: ignore[module-import-not-at-top-of-file]

from build_osm_presence_dataset import (  # ruff: ignore[module-import-not-at-top-of-file]
    _crop_views,  # ruff: ignore[import-private-name]
)
from earthmark.frontier.crops import crop_meta  # ruff: ignore[module-import-not-at-top-of-file]

PRESENCE = Path(os.environ.get("PRESENCE_DIR", ROOT / "runs/osm_sites/presence"))
LABELS = ROOT / "runs/osm_sites/labels_arch.geojson"
CLUSTER_FETCH = ROOT / "runs/discovery/cluster_fetch_100.json"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
INPUT = 256


class PresenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        paths: list[Path],
        *,
        train: bool,
        seed: int = 0,
    ) -> None:
        self.paths = paths
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.labels = []
        for path in paths:
            with np.load(path) as data:
                self.labels.append(int(data["label"][0]))

    def __len__(self) -> int:
        return len(self.paths)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.paths[index]) as data:
            views = data["views"].astype(np.float32)
            label = int(data["label"][0])
        height, width = views.shape[1:]
        if self.train:
            x = int(self.rng.integers(0, height - INPUT + 1))
            y = int(self.rng.integers(0, width - INPUT + 1))
        else:
            x = (width - INPUT) // 2
            y = (height - INPUT) // 2
        patch = views[:, y : y + INPUT, x : x + INPUT]
        if self.train:
            if self.rng.random() < 0.5:
                patch = patch[:, :, ::-1]
            if self.rng.random() < 0.5:
                patch = patch[:, ::-1, :]
            k = int(self.rng.integers(4))
            if k:
                patch = np.rot90(patch, k=k, axes=(1, 2))
            patch += self.rng.normal(0, 0.01, size=patch.shape).astype(np.float32)
        return (
            torch.from_numpy(np.ascontiguousarray(patch)),
            torch.tensor(label, dtype=torch.long),
        )


def _split() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    positive = sorted((PRESENCE / "positive").glob("*.npz"))
    negative = sorted((PRESENCE / "negative").glob("*.npz"))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["features"]
    meta = {str(f["properties"]["crop"]): f["properties"] for f in labels}
    keys = {}
    for path in positive:
        props = meta.get(path.stem, {})
        lat, lon = float(props.get("lat", 0)), float(props.get("lon", 0))
        keys[path.stem] = (round(lat * 20), round(lon * 20))
    unique = sorted(set(keys.values()))
    hold_keys = set(unique[::5])
    pos_train = [p for p in positive if keys[p.stem] not in hold_keys]
    pos_val = [p for p in positive if keys[p.stem] in hold_keys]
    neg_train = negative[::5]
    neg_val = [p for p in negative if p not in neg_train]
    return pos_train, pos_val, neg_train, neg_val


def _classifier() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    old = model.conv1
    new = nn.Conv2d(10, old.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True).repeat(1, 7, 1, 1)
    model.conv1 = new
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def _predict(
    model: nn.Module, paths: list[Path], device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    dataset = PresenceDataset(paths, train=False)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    probabilities = []
    labels = []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.extend(targets.numpy())
    return np.asarray(probabilities), np.asarray(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    pos_train, pos_val, neg_train, neg_val = _split()
    train_paths = pos_train + neg_train * 4
    val_paths = pos_val + neg_val
    print(
        f"train {len(train_paths)} ({len(pos_train)} pos) val {len(val_paths)} ({len(pos_val)} pos)"
    )
    train_ds = PresenceDataset(train_paths, train=True, seed=0)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    model = _classifier().to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 4.0], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in train_loader:
            logits = model(images.to(device))
            loss = criterion(logits, targets.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
        probabilities, labels = _predict(model, val_paths, device)
        auc = roc_auc_score(labels, probabilities)
        accuracy = float(((probabilities >= 0.5) == labels).mean())
        print(
            f"epoch {epoch} loss={total / max(len(train_loader), 1):.4f} "
            f"auc={auc:.4f} acc={accuracy:.3f}"
        )
        if auc > best_auc:
            best_auc = auc
            torch.save(
                {"model": model.state_dict(), "auc": auc},
                ROOT / "runs/osm_sites/presence_classifier.pt",
            )
    if not args.scan:
        return
    checkpoint = torch.load(
        ROOT / "runs/osm_sites/presence_classifier.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    aois = [row for row in json.loads(CLUSTER_FETCH.read_text(encoding="utf-8")) if row.get("dem")]
    records = []
    for row in aois:
        crop = row["name"]
        try:
            views = _crop_views(crop, stats)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        center = (views.shape[1] - INPUT) // 2
        patch = views[:, center : center + INPUT, center : center + INPUT]
        tensor = torch.from_numpy(patch[None].astype(np.float32)).to(device)
        with torch.no_grad():
            probability = float(torch.softmax(model(tensor), dim=1)[0, 1].cpu())
        meta = crop_meta(ROOT, crop)
        records.append(
            {
                "crop": crop,
                "probability": round(probability, 6),
                "center_lat": meta["center_lat"],
                "center_lon": meta["center_lon"],
            }
        )
        print(f"scan {crop}: {probability:.3f}")
    records.sort(key=lambda item: -float(item.get("probability", 0.0)))
    (ROOT / "runs/osm_sites/presence_scan.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
