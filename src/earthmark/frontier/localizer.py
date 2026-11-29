"""Recall-first ConvNeXt-T U-Net proposal stage."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from shapely.geometry import Polygon
from torch import nn
from torch.utils.data import DataLoader

from ..model import resolve_device
from .config import LOCALIZER_BANDS
from .dataset import ChactunDataset, MixedLocalizerDataset, SyntheticDataset
from .corpus import read_manifest

IN_CHANNELS: Final[int] = len(LOCALIZER_BANDS)
MIN_AREA_M2: Final[float] = 3.0
MAX_AREA_M2: Final[float] = 50_000.0
PIXEL_AREA_M2: Final[float] = 0.25
DEFAULT_THRESHOLD: Final[float] = 0.45
DEFAULT_STEPS_PER_EPOCH: Final[int] = 512


class ConvNextUNet(nn.Module):
    """Small U-Net around a timm ConvNeXt-T encoder."""

    def __init__(self, *, in_channels: int = IN_CHANNELS, pretrained: bool = False) -> None:
        super().__init__()
        import timm  # noqa: PLC0415

        self.encoder = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        if in_channels != 3:
            conv = self.encoder.stem_0
            new = nn.Conv2d(
                in_channels,
                conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                bias=conv.bias is not None,
            )
            with torch.no_grad():
                new.weight.copy_(conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
                if new.bias is not None and conv.bias is not None:
                    new.bias.copy_(conv.bias)
            self.encoder.stem_0 = new
        channels = list(self.encoder.feature_info.channels())
        self.reduce = nn.Conv2d(channels[-1], 128, 1)
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(128 + channels[-2], 128, 3, padding=1),
                    nn.GroupNorm(8, 128),
                    nn.GELU(),
                    nn.Conv2d(128, 128, 3, padding=1),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.Conv2d(128 + channels[-3], 64, 3, padding=1),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.Conv2d(64 + channels[-4], 32, 3, padding=1),
                    nn.GroupNorm(8, 32),
                    nn.GELU(),
                    nn.Conv2d(32, 32, 3, padding=1),
                    nn.GELU(),
                ),
            ]
        )
        self.head = nn.Conv2d(32, 1, 1)
        self.aux = nn.Conv2d(32, 4, 1)
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        out = self.reduce(features[-1])
        for decoder, skip in zip(self.decoders, features[-2::-1], strict=True):
            out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = decoder(torch.cat([out, skip], dim=1))
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(out)


def build_localizer(*, in_channels: int = IN_CHANNELS, pretrained: bool = False) -> ConvNextUNet:
    return ConvNextUNet(in_channels=in_channels, pretrained=pretrained)


def soft_dice(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return 0.55 * bce + 0.35 * soft_dice(logits, target) + 0.10 * boundary_loss(logits, target)


def boundary_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kernel = torch.ones((1, 1, 3, 3), device=logits.device)
    edge_target = (F.conv2d(target, kernel, padding=1) > 0.5).float() * (1.0 - target)
    edge_logits = F.conv2d(torch.sigmoid(logits), kernel, padding=1)
    return F.binary_cross_entropy_with_logits(edge_logits, edge_target)


def _device(prefer: str | None = None) -> torch.device:
    return resolve_device(prefer)


def _loaders(
    manifest: Path | None,
    *,
    batch: int,
    synthetic_fraction: float = 0.7,
    length: int = 4096,
    seed: int = 42,
) -> DataLoader[dict[str, Any]]:
    real = None
    if manifest is not None and manifest.is_file():
        rows = read_manifest(manifest)
        chactun = [row for row in rows if row.get("split") == "train"]
        if chactun:
            real = ChactunDataset(chactun)
    dataset = MixedLocalizerDataset(
        synthetic=SyntheticDataset(seed=seed, length=length),
        real=real,
        synthetic_fraction=synthetic_fraction if real is not None else 1.0,
        length=length,
    )
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)


def train_localizer(
    *,
    manifest: Path | None,
    out_dir: Path,
    run_id: str,
    epochs: int = 20,
    batch: int = 2,
    lr: float = 1e-4,
    seed: int = 42,
    smoke: bool = False,
    max_steps: int | None = None,
    device: str | None = None,
    pretrained: bool = False,
) -> dict[str, Any]:
    """Train the proposal localizer and write a checkpoint + metrics JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device(device)
    model = build_localizer(pretrained=pretrained).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loader = _loaders(manifest, batch=batch, seed=seed, length=256 if smoke else 4096)
    iterator = iter(loader)
    step = 0
    limit = max_steps if max_steps is not None else (20 if smoke else epochs * DEFAULT_STEPS_PER_EPOCH)
    history: list[dict[str, float]] = []
    started = time.time()
    best = float("inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.train()
    while step < limit:
        try:
            batch_data = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_data = next(iterator)
        image = batch_data["image"].to(dev, dtype=torch.float32)
        mask = batch_data["mask"].to(dev, dtype=torch.float32)
        logits = model(image)
        loss = segmentation_loss(logits, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 5 == 0 or step == 1:
            history.append({"step": float(step), "loss": float(loss.detach().cpu())})
            print(f"step={step} loss={float(loss.detach().cpu()):.4f}", flush=True)
        if step % 50 == 0:
            scheduler.step()
        current_loss = float(loss.detach().cpu())
        if current_loss < best:
            best = current_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if not history or history[-1]["step"] != float(step):
        history.append({"step": float(step), "loss": float(loss.detach().cpu())})
    model.load_state_dict(best_state)
    model.eval()
    positive_image = None
    positive_mask = None
    for candidate in loader:
        sums = candidate["mask"].flatten(start_dim=1).sum(dim=1)
        for index in range(len(sums)):
            if float(sums[index]) > 0:
                positive_image = candidate["image"][index : index + 1]
                positive_mask = candidate["mask"][index]
                break
        if positive_image is not None:
            break
    if positive_image is None or positive_mask is None:
        msg = "localizer smoke found no positive tile"
        raise RuntimeError(msg)
    with torch.no_grad():
        probability = torch.sigmoid(model(positive_image.to(dev)))[0, 0].cpu().numpy()
    positive = float(positive_mask.sum())
    predicted = int((probability >= DEFAULT_THRESHOLD).sum())
    checkpoint = out_dir / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {"in_channels": IN_CHANNELS, "pretrained": pretrained, "run_id": run_id},
            "step": step,
            "history": history,
        },
        checkpoint,
    )
    first = history[0]["loss"] if history else float("nan")
    last = history[-1]["loss"] if history else float("nan")
    metrics = {
        "run_id": run_id,
        "device": str(dev),
        "steps": step,
        "epochs_requested": epochs,
        "first_loss": first,
        "last_loss": last,
        "loss_reduction": first - last,
        "smoke_positive_pixels": positive,
        "smoke_predicted_pixels": predicted,
        "smoke_nonempty": predicted > 0,
        "checkpoint": str(checkpoint),
        "elapsed_s": time.time() - started,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


@torch.no_grad()
def predict_probability(
    model: nn.Module,
    views: np.ndarray,
    *,
    device: str | None = None,
    tta: bool = True,
) -> np.ndarray:
    """Return mean sigmoid probabilities for ``(6,H,W)`` or ``(8,H,W)`` views."""
    dev = _device(device)
    model.eval().to(dev)
    bands = views[:IN_CHANNELS]
    tensor = torch.from_numpy(bands.astype(np.float32)).unsqueeze(0)
    rotations = [0]
    if tta:
        rotations = [0, 1, 2, 3]
    probabilities = []
    for turns in rotations:
        input_tensor = torch.rot90(tensor, turns, dims=(2, 3)).to(dev)
        logits = model(input_tensor)
        probability = torch.sigmoid(logits)
        if turns:
            probability = torch.rot90(probability, -turns, dims=(2, 3))
        probabilities.append(probability.cpu())
    return torch.stack(probabilities).mean(dim=0)[0, 0].numpy()


@torch.no_grad()
def predict_views(
    model: nn.Module,
    views: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    device: str | None = None,
    tta: bool = True,
) -> np.ndarray:
    """Return a binary proposal mask for ``(6,H,W)`` or ``(8,H,W)`` views."""
    probability = predict_probability(model, views, device=device, tta=tta)
    return (probability >= threshold).astype(np.uint8)


def load_localizer(path: Path, *, device: str | None = None) -> ConvNextUNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = build_localizer(in_channels=int(config.get("in_channels", IN_CHANNELS)))
    model.load_state_dict(checkpoint["model"])
    model.eval().to(_device(device))
    return model


def polygons_from_mask(
    mask: np.ndarray,
    *,
    resolution_m: float = 0.5,
    min_area_m2: float = MIN_AREA_M2,
    max_area_m2: float = MAX_AREA_M2,
) -> list[Polygon]:
    """Polygonize a binary mask and filter by metric area."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[Polygon] = []
    pixel_area = resolution_m * resolution_m
    for contour in contours:
        if len(contour) < 3:
            continue
        area = float(cv2.contourArea(contour)) * pixel_area
        if area < min_area_m2 or area > max_area_m2:
            continue
        simplified = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2).astype(float)
        if len(simplified) < 3:
            continue
        polygon = Polygon([(float(x), float(y)) for x, y in simplified])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if isinstance(polygon, Polygon) and not polygon.is_empty:
            polygons.append(polygon)
    return polygons
