"""Frozen DINOv3 enclosure branch for large Arizona enclosures.

The ConvNeXt localizer is optimized for small wall/room instances. This branch
uses a frozen DINOv3 ViT-B/16 encoder on the registered NAIP RGB crop and
trains only a lightweight DPT-style decoder. It never trains on the frozen
samples and is evaluated with the same box protocol.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final, override

import numpy as np
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase] - torch idiom
from torch import nn
from torch.utils.data import DataLoader, Dataset

from earthmark.frontier.instance_data import SAMPLE_CROPS
from earthmark.frontier.instance_model import instance_loss

DINO_MODEL: Final[str] = "vit_base_patch16_dinov3.lvd1689m"
DINO_SIZE: Final[int] = 512


class DinoEnclosure(nn.Module):
    """Frozen DINOv3 features + trainable segmentation decoder."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            msg = "timm is required for the DINOv3 enclosure branch"
            raise RuntimeError(msg) from exc

        try:
            self.encoder: Any = timm.create_model(
                DINO_MODEL,
                pretrained=pretrained,
                features_only=True,
                out_indices=(3, 6, 9, 11),
            )
        except Exception as exc:
            if not pretrained:
                raise
            msg = (
                f"cannot load pretrained weights for {DINO_MODEL!r}; the timm "
                "weights are probably not cached and the host is offline. "
                "Pre-cache them or call with pretrained=False."
            )
            raise RuntimeError(msg) from exc
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        channels = sum(self.encoder.feature_info.channels())
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, 256, 1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.fg = nn.Conv2d(64, 1, 1)
        self.dist = nn.Conv2d(64, 1, 1)
        self.center = nn.Conv2d(64, 1, 1)
        self.boundary = nn.Conv2d(64, 1, 1)
        assert self.fg.bias is not None
        assert self.boundary.bias is not None
        assert self.center.bias is not None
        nn.init.constant_(self.fg.bias, -2.94)
        nn.init.constant_(self.boundary.bias, -2.94)
        nn.init.constant_(self.center.bias, -2.19)

    @override
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        target = features[0].shape[-2:]
        resized = [
            F.interpolate(feature, size=target, mode="bilinear", align_corners=False)
            for feature in features
        ]
        out = self.reduce(torch.cat(resized, dim=1))
        out = F.interpolate(out, scale_factor=4, mode="bilinear", align_corners=False)
        out = self.decoder(out)
        out = F.interpolate(out, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False)
        return {
            "fg": self.fg(out),
            "dist": self.dist(out),
            "center": self.center(out),
            "boundary": self.boundary(out),
        }


class DinoTileDataset(Dataset[dict[str, torch.Tensor]]):
    """NAIP RGB patches with the same instance targets as the localizer."""

    def __init__(self, paths: list[Path], *, length: int = 512, seed: int = 42) -> None:
        self.paths = [path for path in sorted(paths) if path.is_file()]
        if not self.paths:
            msg = "no DINO enclosure tiles"
            raise ValueError(msg)
        self.length = length
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.length

    @override
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        path = self.paths[int(self.rng.integers(len(self.paths)))]
        with np.load(path) as data:
            views = np.asarray(data["views"], dtype=np.float32)
            rgb = views[6:9].copy()
            if rgb.max() <= 0.0:
                rgb = views[4:7].copy()
            fg = np.asarray(data["fg"], dtype=np.float32)
            dist = np.asarray(data["dist"], dtype=np.float32)
            center = np.asarray(data["center"], dtype=np.float32)
            boundary = np.asarray(data["boundary"], dtype=np.float32)

        def resize(array: np.ndarray) -> np.ndarray:
            tensor = torch.from_numpy(np.asarray(array))
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.unsqueeze(0)
            return F.interpolate(
                tensor,
                size=(DINO_SIZE, DINO_SIZE),
                mode="bilinear",
                align_corners=False,
            )[0].numpy()

        return {
            "image": torch.from_numpy(resize(rgb)),
            "fg": torch.from_numpy(resize(fg)),
            "dist": torch.from_numpy(resize(dist)),
            "center": torch.from_numpy(resize(center)),
            "boundary": torch.from_numpy(resize(boundary)),
        }


def train_dino_enclosure(
    *,
    tile_dir: Path,
    out_dir: Path,
    steps: int = 300,
    batch: int = 2,
    lr: float = 1e-4,
    device: str | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Train only the DINO decoder on reviewed/human tiles (never samples)."""
    paths = sorted(tile_dir.glob("*.npz"))
    paths = [
        path
        for path in paths
        if path.stem not in SAMPLE_CROPS and "instance_samples" not in path.parts
    ]
    if not paths:
        raise FileNotFoundError(tile_dir)
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    dataset = DinoTileDataset(paths, length=max(steps * batch, 64))
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    model = DinoEnclosure(pretrained=pretrained).to(dev)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=1e-3,
    )
    iterator = iter(loader)
    model.train()
    history: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        try:
            batch_data = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_data = next(iterator)
        output = model(batch_data["image"].to(dev))
        loss, _parts = instance_loss(
            output,
            batch_data["fg"].to(dev),
            batch_data["dist"].to(dev),
            batch_data["center"].to(dev),
            batch_data["boundary"].to(dev),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 5 == 0 or step == 1:
            value = float(loss.detach().cpu())
            history.append({"step": float(step), "loss": value})
            print(f"dino_step={step} loss={value:.4f}", flush=True)  # ruff: ignore[print]
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best.pt"
    partial_path = out_dir / "best.pt.part"
    try:
        torch.save(
            {
                "model": model.state_dict(),
                "config": {
                    "in_channels": 3,
                    "encoder": DINO_MODEL,
                    "pretrained": pretrained,
                    "branch": "dino_enclosure",
                },
                "step": steps,
                "history": history,
            },
            partial_path,
        )
        partial_path.replace(checkpoint_path)
    finally:
        partial_path.unlink(missing_ok=True)
    metrics = {
        "run": "dino_enclosure",
        "tiles": [str(path) for path in paths],
        "steps": steps,
        "history": history,
        "checkpoint": str(out_dir / "best.pt"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def load_dino_enclosure(path: Path, *, device: str | None = None) -> DinoEnclosure:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = DinoEnclosure(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    return model


def predict_dino_instances(
    model: DinoEnclosure,
    rgb: np.ndarray,
    *,
    device: str | None = None,
    fg_threshold: float = 0.2,
    peak_threshold: float = 0.15,
    min_distance: int = 2,
) -> list[np.ndarray]:
    """Decode instances from one RGB band stack at its native pixel grid."""
    from earthmark.frontier.instance_eval import decode_instances

    array = np.asarray(rgb, dtype=np.float32)
    if array.ndim != 3:
        msg = f"rgb must be (3,H,W), got {array.shape}"
        raise ValueError(msg)
    if array.shape[0] != 3:
        if array.shape[-1] != 3:
            msg = f"rgb must have three channels, got {array.shape}"
            raise ValueError(msg)
        array = np.moveaxis(array, -1, 0)
    height, width = array.shape[-2:]
    tensor = torch.from_numpy(array[None])
    tensor = F.interpolate(
        tensor, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False
    )
    runtime = torch.device(device or next(model.parameters()).device)
    with torch.no_grad():
        output = model(tensor.to(runtime))
    maps = {}
    for key, value in output.items():
        logits = F.interpolate(value, size=(height, width), mode="bilinear", align_corners=False)
        maps[key] = torch.sigmoid(logits[0, 0]).cpu().numpy()
    return decode_instances(
        maps["fg"],
        maps["dist"],
        maps["center"],
        maps["boundary"],
        fg_threshold=fg_threshold,
        peak_threshold=peak_threshold,
        min_distance=min_distance,
    )


def evaluate_dino_samples(
    *,
    root: Path,
    checkpoint: Path,
    out_path: Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate the branch on the four frozen samples with the box protocol."""
    import geopandas as gpd
    import pandas as pd

    from earthmark.frontier.crops import geometry_mask_bounds
    from earthmark.frontier.evaluate_instance import best_box_instance
    from earthmark.frontier.instance_eval import center_distance_m

    manifest_path = root / "data/frontier/raw/arizona/instance_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample_meta = {row["crop"]: row for row in manifest.get("samples", [])}
    sample = gpd.read_file(
        root / "data_hires/labels/sample_frozen.gpkg", layer="features", engine="pyogrio"
    )
    model = load_dino_enclosure(checkpoint, device=device)
    records: list[dict[str, Any]] = []
    for _, row in sample.iterrows():
        site = row.get("site_id")
        crop = "" if site is None or pd.isna(site) else str(site)
        if not crop:
            crop = str(row.get("feature_id", ""))
        meta = sample_meta.get(crop)
        if meta is None or "path" not in meta or "bounds" not in meta:
            continue
        tile_path = Path(meta["path"])
        if not tile_path.is_absolute():
            tile_path = root / tile_path
        if not tile_path.is_file():
            continue
        with np.load(tile_path) as data:
            views = np.asarray(data["views"], dtype=np.float32)
        rgb = views[6:9]
        if rgb.max() <= 0.0:
            rgb = views[4:7]
        instances = predict_dino_instances(model, rgb, device=device)
        west, south, east, north = (float(value) for value in meta["bounds"])
        bounds = (west, south, east, north)
        size = int(views.shape[-1])
        reference = geometry_mask_bounds(row.geometry, bounds, size=size) > 0
        iou, best = best_box_instance(reference, instances)
        mpp = float(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) / size)
        centre = center_distance_m(reference, best, mpp=mpp)
        records.append(
            {
                "crop": crop,
                "feature_id": str(row.get("feature_id", "")),
                "sample_iou": iou,
                "centre_m": centre,
                "instances": len(instances),
                "passed": iou >= 0.50 and centre <= 10.0,
            }
        )
    report = {
        "suite": "arizona_dino_samples",
        "sample_match": "box",
        "sample_count": len(records),
        "sample_passed": int(sum(row["passed"] for row in records)),
        "sample_iou_mean": float(np.mean([row["sample_iou"] for row in records]))
        if records
        else float("nan"),
        "sample_records": records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
