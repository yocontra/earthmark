"""Recall-first ConvNeXt-T U-Net proposal stage."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Final, cast, override

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase] - torch idiom
from shapely.geometry import Polygon
from torch import nn
from torch.utils.data import DataLoader

from earthmark.frontier.augment import augment
from earthmark.frontier.config import LOCALIZER_BANDS
from earthmark.frontier.corpus import read_manifest
from earthmark.frontier.dataset import (
    ChactunDataset,
    ChactunLocalizerDataset,
    MixedLocalizerDataset,
    MixedWeakDataset,
    NpzLocalizerDataset,
    SyntheticDataset,
)
from earthmark.model import resolve_device

if TYPE_CHECKING:
    from pathlib import Path

IN_CHANNELS: Final[int] = len(LOCALIZER_BANDS)
MIN_AREA_M2: Final[float] = 3.0
MAX_AREA_M2: Final[float] = 50_000.0
DEFAULT_THRESHOLD: Final[float] = 0.45
DEFAULT_STEPS_PER_EPOCH: Final[int] = 128
GRAD_ACCUM: Final[int] = 4
NPZ_DOMAINS: Final[frozenset[str]] = frozenset({"weak", "arizona", "uk", "ireland"})
LOCALIZER_DOMAINS: Final[frozenset[str]] = frozenset(
    {"terrain", "chactun", "weak", "arizona", "uk", "ireland"}
)


class ConvNextUNet(nn.Module):
    """Small U-Net around a timm ConvNeXt-T encoder."""

    def __init__(self, *, in_channels: int = IN_CHANNELS, pretrained: bool = False) -> None:
        super().__init__()
        import timm

        self.encoder: Any = timm.create_model(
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

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        out = self.reduce(features[-1])
        for decoder, skip in zip(self.decoders, features[-2::-1], strict=True):
            out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = decoder(torch.cat([out, skip], dim=1))
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cast("torch.Tensor", self.head(out))


def build_localizer(*, in_channels: int = IN_CHANNELS, pretrained: bool = False) -> ConvNextUNet:
    return ConvNextUNet(in_channels=in_channels, pretrained=pretrained)


def soft_dice(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    pos_weight: float = 5.0,
) -> torch.Tensor:
    weight = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    return 0.65 * bce + 0.35 * soft_dice(logits, target)


def _device(prefer: str | None = None) -> torch.device:
    return resolve_device(prefer)


def _tile_dir(manifest: Path | None, domain: str) -> Path | None:
    if manifest is None:
        return None
    subdir = {"weak": "uk", "uk": "uk", "arizona": "arizona", "ireland": "ireland"}[domain]
    return manifest.parent / "raw" / subdir / "tiles"


def _split_holdout(manifest: Path | None, domain: str) -> set[str]:
    if manifest is None or domain not in {"weak", "uk", "ireland"}:
        return set()
    subdir = "uk" if domain in {"weak", "uk"} else "ireland"
    path = manifest.parent / "raw" / subdir / "split.json"
    if not path.is_file():
        msg = f"{domain} split contract missing: {path}"
        raise FileNotFoundError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(name) for name in payload.get("holdout", [])}


def _loaders(
    manifest: Path | None,
    *,
    domain: str,
    batch: int,
    synthetic_fraction: float = 0.5,
    length: int = 4096,
    seed: int = 42,
    exclude: set[str] | None = None,
    patch_size: int | None = None,
    positive_center: float = 0.0,
) -> DataLoader[dict[str, Any]]:
    if domain not in LOCALIZER_DOMAINS:
        msg = f"unknown domain {domain!r}"
        raise ValueError(msg)
    if domain in NPZ_DOMAINS:
        tile_dir = _tile_dir(manifest, domain)
        if tile_dir is None:
            msg = f"{domain} domain requires a manifest-adjacent tile directory"
            raise ValueError(msg)
        blocked = set(exclude or ())
        blocked |= _split_holdout(manifest, domain)
        npz_size = 256 if domain in {"uk", "ireland"} else 512
        real = NpzLocalizerDataset(
            list(tile_dir.glob("*.npz")) if tile_dir.is_dir() else [],
            size=npz_size,
            exclude=blocked,
            patch_size=patch_size,
            positive_center=positive_center,
        )
        domain_fraction = 0.0 if domain in {"uk", "ireland"} else synthetic_fraction
        dataset = MixedWeakDataset(
            synthetic=SyntheticDataset(seed=seed, length=length),
            real=real,
            synthetic_fraction=domain_fraction,
            length=length,
        )
        return DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    real = None
    if manifest is not None and manifest.is_file():
        rows = read_manifest(manifest)
        chactun = [
            row for row in rows if row.get("source") == "chactun" and row.get("split") == "train"
        ]
        if chactun:
            real = (
                ChactunLocalizerDataset(chactun)
                if domain == "chactun"
                else ChactunDataset(chactun, view_mode="terrain")
            )
    if domain == "chactun" and real is not None:
        dataset: Any = real
    else:
        dataset = MixedLocalizerDataset(
            synthetic=SyntheticDataset(seed=seed, length=length),
            real=real,
            synthetic_fraction=synthetic_fraction if real is not None else 1.0,
            length=length,
        )
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)


def _augmented_batch(
    image: torch.Tensor,
    mask: torch.Tensor,
    *,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for index in range(image.shape[0]):
        aug_image, aug_mask = augment(
            image[index].numpy(),
            mask[index].numpy(),
            seed=step * 10_000 + index,
        )
        images.append(aug_image)
        masks.append(aug_mask)
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(masks))


def _validation_rows(manifest: Path | None) -> list[dict[str, Any]]:
    if manifest is None or not manifest.is_file():
        return []
    rows = read_manifest(manifest)
    return [row for row in rows if row.get("source") == "chactun" and row.get("split") == "val"]


def select_threshold(
    model: nn.Module,
    rows: list[dict[str, Any]],
    *,
    domain: str,
    device: str | None = None,
    limit: int = 96,
    tile_dir: Path | None = None,
    exclude: set[str] | None = None,
) -> float:
    """Choose the threshold maximizing pixel F1 on validation-split tiles."""
    if domain in NPZ_DOMAINS:
        if tile_dir is None or not tile_dir.is_dir():
            return DEFAULT_THRESHOLD
        try:
            dataset = NpzLocalizerDataset(
                list(tile_dir.glob("*.npz")),
                limit=limit,
                size=256 if domain in {"uk", "ireland"} else 512,
                exclude=exclude,
            )
        except ValueError:
            return DEFAULT_THRESHOLD
    elif not rows:
        return DEFAULT_THRESHOLD
    elif domain == "chactun":
        dataset = ChactunLocalizerDataset(rows[:limit])
    else:
        dataset = ChactunDataset(rows[:limit], view_mode="terrain")
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        probabilities.append(
            predict_probability(model, sample["image"].numpy(), device=device, tta=False)
        )
        targets.append(sample["mask"][0].numpy() > 0.5)
    best_threshold = DEFAULT_THRESHOLD
    best_f1 = -1.0
    for threshold in np.arange(0.20, 0.801, 0.05):
        tp = fp = fn = 0.0
        for probability, target in zip(probabilities, targets, strict=True):
            predicted = probability >= float(threshold)
            tp += float(np.logical_and(predicted, target).sum())
            fp += float(np.logical_and(predicted, ~target).sum())
            fn += float(np.logical_and(~predicted, target).sum())
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-6)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(threshold)
    return round(best_threshold, 2)


def train_localizer(
    *,
    manifest: Path | None,
    out_dir: Path,
    run_id: str,
    domain: str = "terrain",
    epochs: int = 20,
    batch: int = 2,
    lr: float = 1e-4,
    seed: int = 42,
    smoke: bool = False,
    max_steps: int | None = None,
    device: str | None = None,
    pretrained: bool = False,
    resume_path: Path | None = None,
    exclude: set[str] | None = None,
    patch_size: int | None = None,
    positive_center: float = 0.0,
) -> dict[str, Any]:
    """Train one localizer domain, optionally continuing a checkpoint."""
    if domain not in LOCALIZER_DOMAINS:
        msg = f"unknown domain {domain!r}"
        raise ValueError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)  # ruff: ignore[numpy-legacy-random] - global reproducibility for dataset jitter
    dev = _device(device)
    model = build_localizer(pretrained=pretrained).to(dev)
    resume_step = 0
    if resume_path is not None and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        resume_step = int(checkpoint.get("step", 0))
        model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = _loaders(
        manifest,
        domain=domain,
        batch=batch,
        seed=seed,
        length=256 if smoke else 4096,
        exclude=exclude,
        patch_size=patch_size,
        positive_center=positive_center,
    )
    iterator = iter(loader)
    step = 0
    micro_step = 0
    limit = (
        max_steps if max_steps is not None else (20 if smoke else epochs * DEFAULT_STEPS_PER_EPOCH)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(limit, 1))
    history: list[dict[str, float]] = []
    started = time.time()
    best = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    if domain not in NPZ_DOMAINS:
        best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    last_loss = 1.0
    while step < limit:
        try:
            batch_data = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_data = next(iterator)
        image_cpu, mask_cpu = _augmented_batch(
            batch_data["image"].detach().cpu(),
            batch_data["mask"].detach().cpu(),
            step=micro_step,
        )
        image = image_cpu.to(dev, dtype=torch.float32)
        mask = mask_cpu.to(dev, dtype=torch.float32)
        logits = model(image)
        pos_weight = 20.0 if domain in {"weak", "uk", "ireland"} else 5.0
        loss = segmentation_loss(logits, mask, pos_weight=pos_weight)
        (loss / GRAD_ACCUM).backward()
        micro_step += 1
        last_loss = float(loss.detach().cpu())
        if micro_step % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            total_step = resume_step + step
            if step % 5 == 0 or step == 1:
                history.append({"step": float(total_step), "loss": last_loss})
            if step % 100 == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": {
                            "in_channels": IN_CHANNELS,
                            "pretrained": pretrained,
                            "run_id": run_id,
                            "domain": domain,
                            "threshold": DEFAULT_THRESHOLD,
                        },
                        "step": total_step,
                        "history": history,
                        "partial": True,
                    },
                    out_dir / "best.pt",
                )
            if last_loss < best:
                best = last_loss
                if best_state is not None:
                    best_state = {
                        key: value.detach().clone() for key, value in model.state_dict().items()
                    }
    total_steps = resume_step + step
    if not history or history[-1]["step"] != float(total_steps):  # ruff: ignore[float-equality-comparison] - integral step counter
        history.append({"step": float(total_steps), "loss": last_loss})
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    val_rows = _validation_rows(manifest)
    threshold_exclude = set(exclude or ()) | _split_holdout(manifest, domain)
    threshold = select_threshold(
        model,
        val_rows,
        domain=domain,
        device=device,
        tile_dir=_tile_dir(manifest, domain) if domain in NPZ_DOMAINS else None,
        exclude=threshold_exclude,
    )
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
        msg = f"localizer smoke found no positive tile for domain {domain}"
        raise RuntimeError(msg)
    with torch.no_grad():
        probability = torch.sigmoid(model(positive_image.to(dev)))[0, 0].cpu().numpy()
    positive = float(positive_mask.sum())
    predicted = int((probability >= threshold).sum())
    checkpoint = out_dir / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "in_channels": IN_CHANNELS,
                "pretrained": pretrained,
                "run_id": run_id,
                "domain": domain,
                "threshold": threshold,
            },
            "step": total_steps,
            "history": history,
        },
        checkpoint,
    )
    (out_dir / "localizer_threshold.json").write_text(
        json.dumps({"domain": domain, "threshold": threshold, "val_rows": len(val_rows)}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    first = history[0]["loss"] if history else float("nan")
    last = history[-1]["loss"] if history else float("nan")
    metrics = {
        "run_id": run_id,
        "domain": domain,
        "device": str(dev),
        "steps": total_steps,
        "epochs_requested": epochs,
        "first_loss": first,
        "last_loss": last,
        "loss_reduction": first - last,
        "threshold": threshold,
        "selection": "last" if domain in NPZ_DOMAINS else "best_train_loss",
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
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: list[Polygon] = []
    pixel_area = resolution_m * resolution_m
    for contour in contours:
        if len(contour) < 3:
            continue
        area = float(cv2.contourArea(contour)) * pixel_area
        if area < min_area_m2 or area > max_area_m2:
            continue
        simplified = cv2.approxPolyDP(contour, 0.8, closed=True).reshape(-1, 2).astype(float)
        if len(simplified) < 3:
            continue
        polygon = Polygon([(float(x), float(y)) for x, y in simplified])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if isinstance(polygon, Polygon) and not polygon.is_empty:
            polygons.append(polygon)
    return polygons
