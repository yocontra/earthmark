"""DINO-style self-supervised pretraining on unlabelled six-band terrain tiles.

This is a compact reimplementation of the DINO objective (student/teacher
self-distillation with centering and sharpening), not a copy of the reference
code. It intentionally excludes sample/held-out AOIs: no label ever enters
pretraining. The checkpoint is a backbone state dict that a downstream encoder
may initialise from; the Arizona hi-res run records whether SSL was used.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, cast, override

import numpy as np
import rasterio
import timm
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]
from torch import nn

from earthmark.hires import HIRES_RESOLUTION_M, SAMPLE_FEATURES
from earthmark.model import resolve_device

if TYPE_CHECKING:
    from pathlib import Path

    from earthmark.config import RegionConfig, SslConfig

LOGGER = logging.getLogger(__name__)

TILE_PX: Final[int] = 256
CROP_SCALE: Final[tuple[float, float]] = (0.5, 1.0)
STUDENT_TEMP: Final[float] = 0.1
TEACHER_TEMP: Final[float] = 0.04
CENTER_MOMENTUM: Final[float] = 0.9
EMA_MOMENTUM: Final[float] = 0.996
HEAD_HIDDEN: Final[int] = 2048
HEAD_OUT: Final[int] = 256
HEAD_LAYERS: Final[int] = 3
LR: Final[float] = 1e-4
WEIGHT_DECAY: Final[float] = 0.04
CLIP_GRAD: Final[float] = 3.0
HFLIP_PROB: Final[float] = 0.5
VFLIP_PROB: Final[float] = 0.3
NODATA_TOLERANCE: Final[float] = 1e-6


class SslError(RuntimeError):
    """Raised when pretraining data or the objective cannot be built."""


@dataclass(frozen=True, slots=True)
class SslReport:
    backbone: Path
    tiles: int
    epochs: int
    final_loss: float
    device: str

    def to_dict(self) -> dict[str, object]:
        return {
            "backbone": str(self.backbone),
            "tiles": self.tiles,
            "epochs": self.epochs,
            "final_loss": self.final_loss,
            "device": self.device,
        }


def _training_stacks(cfg: RegionConfig, data_root: Path) -> list[Path]:
    paths: list[Path] = []
    for name, aoi in cfg.aois.items():
        if aoi.role in {"sample", "heldout", "city_test", "negative_control"}:
            continue
        for candidate in (
            data_root / "derived" / name / "stack_az315.tif",
            data_root / "derived" / name / "stack.tif",
        ):
            if candidate.exists():
                paths.append(candidate)
                break
    return paths


def _read_stack(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        data = ds.read().astype(np.float32)
        nodata = ds.nodata
    if nodata is not None:
        data = np.where(np.abs(data - float(nodata)) < NODATA_TOLERANCE, np.nan, data)
    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(data, 0.0, 1.0)


def _crop_tile(stack: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = stack.shape[1], stack.shape[2]
    if height < TILE_PX or width < TILE_PX:
        pad_h = max(0, TILE_PX - height)
        pad_w = max(0, TILE_PX - width)
        stack = np.pad(stack, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        height, width = stack.shape[1], stack.shape[2]
    row = int(rng.integers(0, height - TILE_PX + 1))
    col = int(rng.integers(0, width - TILE_PX + 1))
    return stack[:, row : row + TILE_PX, col : col + TILE_PX]


def _augment(tile: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random resized crop, flip, and brightness on a (C,H,W) float tensor."""
    _channels, height, width = tile.shape
    scale = float(torch.empty(1).uniform_(*CROP_SCALE, generator=rng))
    side = max(8, round(math.sqrt(scale * height * width)))
    top = int(torch.randint(0, max(1, height - side + 1), (1,), generator=rng))
    left = int(torch.randint(0, max(1, width - side + 1), (1,), generator=rng))
    crop = tile[:, top : top + side, left : left + side].unsqueeze(0)
    crop = F.interpolate(crop, size=(TILE_PX, TILE_PX), mode="bilinear", align_corners=False)
    crop = crop.squeeze(0)
    if torch.rand(1, generator=rng).item() < HFLIP_PROB:
        crop = torch.flip(crop, dims=[2])
    if torch.rand(1, generator=rng).item() < VFLIP_PROB:
        crop = torch.flip(crop, dims=[1])
    brightness = float(torch.empty(1).uniform_(0.8, 1.2, generator=rng))
    return torch.clamp(crop * brightness, 0.0, 1.0)


class _DinoHead(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(HEAD_LAYERS - 1):
            layers.extend([nn.Linear(last, HEAD_HIDDEN), nn.GELU()])
            last = HEAD_HIDDEN
        layers.append(nn.Linear(last, HEAD_OUT, bias=False))
        self.mlp = nn.Sequential(*layers)
        self.last_norm = nn.utils.parametrizations.weight_norm(nn.Linear(HEAD_OUT, HEAD_OUT))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.last_norm(self.mlp(x)))


class _DinoNet(nn.Module):
    def __init__(self, encoder: str, in_channels: int) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            encoder, pretrained=False, num_classes=0, in_chans=in_channels
        )
        features = self.backbone.num_features
        if not isinstance(features, int):
            features = 768
        self.head = _DinoHead(features)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.head(self.backbone(x)))


def _ema_update(student: nn.Module, teacher: nn.Module, momentum: float) -> None:
    with torch.no_grad():
        for student_param, teacher_param in zip(
            student.parameters(), teacher.parameters(), strict=True
        ):
            teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1.0 - momentum)


def _dino_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    student_log = F.log_softmax(student / STUDENT_TEMP, dim=-1)
    teacher_prob = F.softmax((teacher - center) / TEACHER_TEMP, dim=-1)
    return -(teacher_prob * student_log).sum(dim=-1).mean()


def pretrain_sync(
    cfg: RegionConfig,
    ssl_cfg: SslConfig,
    *,
    data_root: Path,
    out_dir: Path,
    epochs: int,
    tiles: int,
    device: str | None = None,
    seed: int = 42,
) -> SslReport:
    """Train a DINO-style backbone on unlabelled training-AOI tiles."""
    stacks = _training_stacks(cfg, data_root)
    if not stacks:
        msg = "no training stacks for SSL; build terrain first"
        raise SslError(msg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    device_obj = resolve_device(device)
    encoder = "resnet18"
    in_channels = 6
    student = _DinoNet(encoder, in_channels).to(device_obj)
    teacher = copy.deepcopy(student).to(device_obj)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    center = torch.zeros(HEAD_OUT, device=device_obj)
    images = [_read_stack(path) for path in stacks]
    loss_value = math.nan
    # ``tiles`` is the total number of sampled crops for the run.
    batches = max(1, tiles // max(1, epochs))
    for epoch in range(epochs):
        student.train()
        running = 0.0
        seen = 0
        for _ in range(batches):
            stack = images[int(rng.integers(0, len(images)))]
            tile = torch.from_numpy(_crop_tile(stack, rng))
            view_one = _augment(tile, generator).unsqueeze(0).to(device_obj)
            view_two = _augment(tile, generator).unsqueeze(0).to(device_obj)
            student_one = student(view_one)
            student_two = student(view_two)
            with torch.no_grad():
                teacher_one = teacher(view_one)
                teacher_two = teacher(view_two)
            loss = 0.5 * (
                _dino_loss(student_one, teacher_two, center)
                + _dino_loss(student_two, teacher_one, center)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP_GRAD)
            optimizer.step()
            with torch.no_grad():
                batch_center = torch.cat([teacher_one, teacher_two]).mean(dim=0)
                center.mul_(CENTER_MOMENTUM).add_(batch_center, alpha=1.0 - CENTER_MOMENTUM)
            _ema_update(student, teacher, EMA_MOMENTUM)
            running += float(loss.detach())
            seen += 1
        loss_value = running / max(seen, 1)
        LOGGER.info("ssl epoch %d/%d loss=%.4f", epoch + 1, epochs, loss_value)
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone = out_dir / "ssl_backbone.pt"
    torch.save(
        {
            "model": student.backbone.state_dict(),
            "encoder": encoder,
            "in_channels": in_channels,
            "created_at": datetime.now(UTC).isoformat(),
        },
        backbone,
    )
    report = SslReport(
        backbone=backbone,
        tiles=tiles,
        epochs=epochs,
        final_loss=loss_value if math.isfinite(loss_value) else 0.0,
        device=str(device_obj),
    )
    (out_dir / "ssl_manifest.json").write_text(
        json.dumps(
            {
                **report.to_dict(),
                "encoder": encoder,
                "in_channels": in_channels,
                "sample_features_excluded": list(SAMPLE_FEATURES),
                "resolution_m": HIRES_RESOLUTION_M,
                "enabled": ssl_cfg.enabled,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


async def pretrain(
    cfg: RegionConfig,
    ssl_cfg: SslConfig,
    *,
    data_root: Path,
    out_dir: Path,
    epochs: int,
    tiles: int,
    device: str | None = None,
) -> SslReport:
    import asyncio

    return await asyncio.to_thread(
        pretrain_sync,
        cfg,
        ssl_cfg,
        data_root=data_root,
        out_dir=out_dir,
        epochs=epochs,
        tiles=tiles,
        device=device,
    )
