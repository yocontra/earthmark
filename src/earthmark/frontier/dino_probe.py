"""Frozen DINOv2-S/Reg4 feature cache and tiny instance probe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from .instance_data import INSTANCE_PATCH
from .instance_eval import decode_instances

DINO_NAME: Final[str] = "vit_small_patch14_reg4_dinov2"
DINO_DIM: Final[int] = 768
DINO_PATCH: Final[int] = 128
PHYS_CHANNELS: Final[int] = 11
TARGET_SIZE: Final[int] = INSTANCE_PATCH
WINDOW: Final[int] = 256
STRIDE: Final[int] = 128
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def _imagenet(image: torch.Tensor) -> torch.Tensor:
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def _dino_model() -> nn.Module:
    model = timm.create_model(DINO_NAME, pretrained=True, dynamic_img_size=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@torch.no_grad()
def build_feature_cache(
    *,
    tile_paths: list[Path],
    out_dir: Path,
    device: str = "mps",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _dino_model().to(device)
    records: list[dict[str, Any]] = []
    for path in tile_paths:
        with np.load(path) as data:
            views = np.asarray(data["views"], dtype=np.float32)
        height, width = views.shape[1:]
        out_h, out_w = (height + 1) // 2, (width + 1) // 2
        canvas = torch.zeros((DINO_DIM, out_h, out_w), dtype=torch.float32)
        counts = torch.zeros((1, out_h, out_w), dtype=torch.float32)
        for y in range(0, height, STRIDE):
            for x in range(0, width, STRIDE):
                patch = views[:, y : y + WINDOW, x : x + WINDOW]
                if patch.shape[1] < WINDOW or patch.shape[2] < WINDOW:
                    pad = ((0, 0), (0, WINDOW - patch.shape[1]), (0, WINDOW - patch.shape[2]))
                    patch = np.pad(patch, pad, mode="reflect")
                naip = torch.from_numpy(patch[6:9])
                terrain = torch.from_numpy(patch[[0, 3, 5]])
                images = torch.stack(
                    [
                        F.interpolate(_imagenet(naip[None]), size=(224, 224), mode="bilinear", align_corners=False)[0],
                        F.interpolate(_imagenet(terrain[None]), size=(224, 224), mode="bilinear", align_corners=False)[0],
                    ]
                ).to(device)
                tokens = model.forward_features(images)[:, 5:, :]
                features = tokens.reshape(2, 16, 16, 384).permute(0, 3, 1, 2)
                features = F.interpolate(features, size=(128, 128), mode="bilinear", align_corners=False)
                features = torch.cat([features[0], features[1]], dim=0).cpu()
                y0, x0 = y // 2, x // 2
                h = min(128, out_h - y0)
                w = min(128, out_w - x0)
                canvas[:, y0 : y0 + h, x0 : x0 + w] += features[:, :h, :w]
                counts[:, y0 : y0 + h, x0 : x0 + w] += 1.0
        canvas /= counts.clamp(min=1.0)
        output = out_dir / f"{path.stem}.npz"
        np.savez_compressed(output, features=canvas.numpy().astype(np.float16))
        records.append({"tile": path.stem, "path": str(output), "shape": [out_h, out_w]})
        print("DINO", path.stem, output, flush=True)
    return {"tiles": len(records), "records": records}


def physical_views(views: np.ndarray) -> np.ndarray:
    nir = views[9]
    red = views[6]
    ndvi = (nir - red) / np.maximum(nir + red, 1e-4)
    return np.concatenate([views[:10], ndvi[None]], axis=0).astype(np.float32)


class DinoProbe(nn.Module):
    def __init__(self, dino_ch: int = DINO_DIM, phys_ch: int = PHYS_CHANNELS) -> None:
        super().__init__()
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_ch, 32, 1), nn.GroupNorm(8, 32), nn.GELU(), nn.Dropout2d(0.30)
        )
        self.phys_stem = nn.Sequential(
            nn.Conv2d(phys_ch, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU()
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Dropout2d(0.15), nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.fg = nn.Conv2d(32, 1, 1)
        self.dist = nn.Conv2d(32, 1, 1)
        self.center = nn.Conv2d(32, 1, 1)
        self.boundary = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.fg.bias, -2.94)
        nn.init.constant_(self.boundary.bias, -2.94)
        nn.init.constant_(self.center.bias, -2.19)

    def forward(self, dino: torch.Tensor, phys: torch.Tensor) -> dict[str, torch.Tensor]:
        d = F.interpolate(self.dino_proj(dino), size=phys.shape[-2:], mode="bilinear", align_corners=False)
        p = self.phys_stem(phys)
        h = self.fuse(torch.cat([d, p], dim=1))
        return {"fg": self.fg(h), "dist": self.dist(h), "center": self.center(h), "boundary": self.boundary(h)}


class DinoPatchDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, tile_paths: list[Path], cache_dir: Path, *, length: int = 4096, seed: int = 42) -> None:
        self.tiles: list[dict[str, Any]] = []
        for path in sorted(tile_paths):
            cache = cache_dir / f"{path.stem}.npz"
            if not cache.is_file():
                continue
            with np.load(path) as data, np.load(cache) as feat:
                views = np.asarray(data["views"], dtype=np.float32)
                self.tiles.append(
                    {
                        "dino": np.asarray(feat["features"], dtype=np.float32),
                        "phys": physical_views(views),
                        "fg": np.asarray(data["fg"], dtype=np.float32),
                        "dist": np.asarray(data["dist"], dtype=np.float32),
                        "center": np.asarray(data["center"], dtype=np.float32),
                        "boundary": np.asarray(data["boundary"], dtype=np.float32),
                        "ids": np.asarray(data["instance_ids"], dtype=np.int32),
                    }
                )
        if not self.tiles:
            msg = "no DINO probe tiles"
            raise ValueError(msg)
        self.length = length
        self.seed = seed
        self.instances: list[tuple[int, int]] = []
        for index, tile in enumerate(self.tiles):
            self.instances.extend(
                (index, int(label)) for label in np.unique(tile["ids"]) if int(label) > 0
            )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index)
        if self.instances and rng.random() < 0.65:
            tile_index, label = self.instances[int(rng.integers(len(self.instances)))]
            ys, xs = np.where(self.tiles[tile_index]["ids"] == label)
            cy, cx = int(round(float(ys.mean()))), int(round(float(xs.mean())))
            cy += int(rng.integers(-32, 33)); cx += int(rng.integers(-32, 33))
        else:
            tile_index = int(rng.integers(len(self.tiles)))
            cy = int(rng.integers(self.tiles[tile_index]["phys"].shape[1]))
            cx = int(rng.integers(self.tiles[tile_index]["phys"].shape[2]))
        tile = self.tiles[tile_index]
        half = TARGET_SIZE // 2
        top, left = cy - half, cx - half
        pad_y = (max(0, -top), max(0, top + TARGET_SIZE - tile["phys"].shape[1]))
        pad_x = (max(0, -left), max(0, left + TARGET_SIZE - tile["phys"].shape[2]))
        start_y, start_x = top + pad_y[0], left + pad_x[0]
        phys = np.pad(tile["phys"], ((0, 0), pad_y, pad_x), mode="reflect")[:, start_y : start_y + TARGET_SIZE, start_x : start_x + TARGET_SIZE]
        fg = np.pad(tile["fg"], (pad_y, pad_x), mode="constant")[start_y : start_y + TARGET_SIZE, start_x : start_x + TARGET_SIZE]
        dist = np.pad(tile["dist"], (pad_y, pad_x), mode="constant")[start_y : start_y + TARGET_SIZE, start_x : start_x + TARGET_SIZE]
        center = np.pad(tile["center"], (pad_y, pad_x), mode="constant")[start_y : start_y + TARGET_SIZE, start_x : start_x + TARGET_SIZE]
        boundary = np.pad(tile["boundary"], (pad_y, pad_x), mode="constant")[start_y : start_y + TARGET_SIZE, start_x : start_x + TARGET_SIZE]
        dino = np.pad(tile["dino"], ((0, 0), (pad_y[0] // 2, pad_y[1] // 2), (pad_x[0] // 2, pad_x[1] // 2)), mode="reflect")[:, start_y // 2 : start_y // 2 + DINO_PATCH, start_x // 2 : start_x // 2 + DINO_PATCH]
        rotate = int(rng.integers(4))
        if rotate:
            phys = np.rot90(phys, rotate, axes=(1, 2)); dino = np.rot90(dino, rotate, axes=(1, 2))
            fg = np.rot90(fg, rotate); dist = np.rot90(dist, rotate); center = np.rot90(center, rotate); boundary = np.rot90(boundary, rotate)
        if rng.random() < 0.5:
            phys = phys[:, :, ::-1]; dino = dino[:, :, ::-1]; fg = fg[:, ::-1]; dist = dist[:, ::-1]; center = center[:, ::-1]; boundary = boundary[:, ::-1]
        if rng.random() < 0.20:
            phys[6:11] = 0.0; dino[384:] = 0.0
        if rng.random() < 0.15:
            phys[0:6] = 0.0; dino[:384] = 0.0
        return {
            "dino": torch.from_numpy(np.ascontiguousarray(dino)),
            "phys": torch.from_numpy(np.ascontiguousarray(phys)),
            "fg": torch.from_numpy(np.ascontiguousarray(fg[None])),
            "dist": torch.from_numpy(np.ascontiguousarray(dist[None])),
            "center": torch.from_numpy(np.ascontiguousarray(center[None])),
            "boundary": torch.from_numpy(np.ascontiguousarray(boundary[None])),
        }


def _dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    intersection = (p * target).sum(dim=(2, 3))
    return 1.0 - ((2.0 * intersection + 1e-6) / (p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1e-6)).mean()


def _center_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    positive = (target >= 0.85).float()
    negative = 1.0 - positive
    pos = -((1.0 - p) ** 2) * torch.log(p) * positive
    neg = -((1.0 - target) ** 4) * (p**2) * torch.log(1.0 - p) * negative
    return ((pos.sum() + neg.sum()) / positive.sum().clamp(min=1.0)).clamp(max=1.0)


def probe_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], dev: str) -> torch.Tensor:
    fg = batch["fg"].to(dev); dist = batch["dist"].to(dev); center = batch["center"].to(dev); boundary = batch["boundary"].to(dev)
    fg_loss = 0.5 * F.binary_cross_entropy_with_logits(out["fg"], fg, pos_weight=torch.tensor(4.0, device=dev)) + 0.5 * _dice(out["fg"], fg)
    dist_loss = (F.smooth_l1_loss(torch.sigmoid(out["dist"]), dist, reduction="none") * (1.0 + 4.0 * fg)).mean()
    boundary_loss = F.binary_cross_entropy_with_logits(out["boundary"], boundary)
    return fg_loss + dist_loss + _center_loss(out["center"], center) + 0.5 * boundary_loss


@torch.no_grad()
def probe_maps(model: DinoProbe, dino: torch.Tensor, phys: torch.Tensor, dev: str) -> tuple[np.ndarray, ...]:
    model.eval().to(dev)
    out = model(dino[None].to(dev), phys[None].to(dev))
    return tuple(torch.sigmoid(out[key][0, 0]).cpu().numpy() for key in ("fg", "dist", "center", "boundary"))


def train_probe(*, tile_paths: list[Path], cache_dir: Path, out_path: Path, steps: int = 400, batch: int = 8, seed: int = 42, device: str = "mps") -> dict[str, Any]:
    dataset = DinoPatchDataset(tile_paths, cache_dir, length=max(steps * batch, 1024), seed=seed)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    model = DinoProbe().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    iterator = iter(loader)
    model.train()
    last = 1.0
    for step in range(1, steps + 1):
        try:
            b = next(iterator)
        except StopIteration:
            iterator = iter(loader); b = next(iterator)
        out = model(b["dino"].to(device), b["phys"].to(device))
        loss = probe_loss(out, b, device)
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); scheduler.step()
        last = float(loss.detach().cpu())
        if step % 50 == 0:
            print("probe", step, last, flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": {"dino_ch": DINO_DIM, "phys_ch": PHYS_CHANNELS}}, out_path)
    return {"steps": steps, "last_loss": last}


def evaluate_probe_tile(model: DinoProbe, npz_path: Path, cache_dir: Path, device: str = "mps") -> list[np.ndarray]:
    with np.load(npz_path) as data, np.load(cache_dir / f"{npz_path.stem}.npz") as feat:
        phys = physical_views(np.asarray(data["views"], dtype=np.float32))
        fg, dist, center, boundary = probe_maps(model, torch.from_numpy(np.asarray(feat["features"], dtype=np.float32)), torch.from_numpy(phys), device)
    return decode_instances(fg, dist, center, boundary, fg_threshold=0.45, peak_threshold=0.25, min_distance=3)
