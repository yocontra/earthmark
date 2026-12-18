"""Training for the patch classifier and the context U-Net.

The loaders understand the ``.npz`` shard layout produced by
:mod:`earthmark.chips` (stacked or single-sample arrays, fold ids either in a
``split`` member, in ``meta``, or encoded in the directory name). Both stages
share the labelled folds: folds 2-4 train, fold 1 validates, fold 0 is untouched
for the frozen test evaluation. When a dataset has no fold metadata (small
pilot sets), a deterministic 80/20 split by ``seed`` is used instead.

Training is synchronous inside :func:`train_all`'s worker thread; the public
entry point is async. Device selection prefers MPS but falls back to CPU, and a
non-finite loss raises instead of writing a poisoned checkpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast, override

import albumentations
import numpy as np
import segmentation_models_pytorch as smp
import torch
import yaml
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from earthmark.jsonio import write_json
from earthmark.model import (
    UNET_SIZE_MULTIPLE,
    ContextUNet,
    PatchClassifier,
    _load_state,
    build_patch,
    build_unet,
    resolve_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sized
    from pathlib import Path

    from numpy.lib.npyio import NpzFile

    from earthmark.config import TrainConfig

LOGGER = logging.getLogger(__name__)


def _guarded_mean(total: float, count: int) -> float:
    """Divide by the sample count, treating an empty loader as one sample."""
    return total / count if count > 0 else total


TRAIN_FOLDS: Final = frozenset({2, 3, 4})
VAL_FOLDS: Final = frozenset({1})
MAX_GRAD_NORM: Final = 5.0
PATCH_WEIGHT_DECAY: Final = 1e-4
AP_PIXEL_STRIDE: Final = 4
MAX_CACHED_SHARDS: Final = 2
CHIP_CACHED_SHARDS: Final = 1
VAL_FRACTION: Final = 0.2
DEFAULT_SPLIT: Final = -1
MAX_CHANNELS: Final = 32
STACK_DIMS: Final = 3
MIN_CLASS_SAMPLES: Final = 2
STACKED_DIMS: Final = 4
HEATMAP_DIMS: Final = 2
AP_THRESHOLD: Final = 0.5
DICE_THRESHOLD: Final = 0.5
LOSS_WEIGHT: Final = 0.5
LOVASZ_BCE_WEIGHT: Final = 0.4
LOVASZ_DICE_WEIGHT: Final = 0.4
LOVASZ_LOSS_WEIGHT: Final = 0.2
DICE_NUMERATOR: Final = 2.0
CHANNEL_DROPOUT: Final = 0.1
SUPPORTED_UNET_LOSSES: Final = ("bce_dice", "focal", "dice", "bce_dice_lovasz")


class TrainingDataError(RuntimeError):
    """Raised when a dataset has no usable samples."""


class TrainingDivergenceError(RuntimeError):
    """Raised when a training loss becomes non-finite."""


@dataclass(frozen=True, slots=True)
class TrainReport:
    patch_ckpt: Path
    unet_ckpt: Path
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class _SampleRef:
    path: Path
    index: int
    split: int


class _ShardStore:
    """Small LRU of decompressed shard arrays.

    ``.npz`` members are compressed as a whole, so random single-sample reads
    are impossible; keeping the most recent shard(s) in memory is the cheapest
    correct access pattern for pilot-size datasets.
    """

    def __init__(self, *, max_cached: int = MAX_CACHED_SHARDS) -> None:
        self._max_cached = max(1, max_cached)
        self._cache: dict[Path, dict[str, np.ndarray]] = {}

    def get(self, path: Path) -> dict[str, np.ndarray]:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        if len(self._cache) >= self._max_cached:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        with np.load(path, allow_pickle=True) as data:
            arrays = {name: np.asarray(data[name]) for name in data.files}
        self._cache[path] = arrays
        return arrays


def _default_split(path: Path) -> int:
    for part in reversed(path.parts[:-1]):
        lowered = part.lower()
        digits = "".join(char for char in lowered if char.isdigit())
        if lowered.startswith("fold") and digits:
            return int(digits)
        if lowered in {"train", "training"}:
            return 2
        if lowered in {"val", "valid", "validation"}:
            return 1
        if lowered in {"test", "holdout"}:
            return 0
        if lowered in {"patches", "chips", "data"}:
            break
    return DEFAULT_SPLIT


def _json_value(raw: object) -> object:
    if isinstance(raw, np.ndarray):
        return raw.item() if raw.ndim == 0 else raw.tolist()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return None
    return raw


def _item_split(item: object, default: int) -> int:
    if isinstance(item, dict):
        split = cast("dict[str, object]", item).get("split")
        return int(split) if isinstance(split, (int, np.integer)) else default
    if isinstance(item, (int, np.integer)):
        return int(item)
    if isinstance(item, str):
        nested = _split_from_json(item, 1, default)
        return nested[0] if nested is not None and len(nested) > 0 else default
    return default


def _split_from_json(raw: object, count: int, default: int) -> list[int] | None:
    """Parse a ``meta`` member that encodes fold ids as JSON."""
    value = _json_value(raw)
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        split = mapping.get("split")
        if isinstance(split, (int, np.integer)):
            return [int(split)] * count
        items = mapping.get("items")
        if items is not None:
            return _split_from_json(items, count, default)
        return None
    if isinstance(value, (list, tuple)):
        items = list(value)
        values = [_item_split(item, default) for item in items]
        return values or None
    return None


def _split_values(data: NpzFile, count: int, path: Path) -> list[int]:
    default = _default_split(path)
    files = set(data.files)
    if "split" in files:
        raw = np.asarray(data["split"])
        if raw.ndim == 0:
            return [int(raw)] * count
        flat = [int(value) for value in raw.reshape(-1)]
        if len(flat) == count:
            return flat
        if len(flat) == 1:
            return flat * count
    if "meta" in files:
        parsed = _split_from_json(data["meta"], count, default)
        if parsed is not None and len(parsed) == count:
            return parsed
    return [default] * count


def _scan_shards(root: Path) -> list[_SampleRef]:
    if not root.exists():
        msg = f"dataset directory does not exist: {root}"
        raise TrainingDataError(msg)
    paths = [root] if root.is_file() else sorted(root.rglob("*.npz"))
    refs: list[_SampleRef] = []
    for path in paths:
        if path.is_dir():
            continue
        with np.load(path, allow_pickle=True) as data:
            if "x" not in data.files:
                continue
            x = np.asarray(data["x"])
            count = int(x.shape[0]) if x.ndim == STACKED_DIMS else 1
            if count == 0:
                continue
            splits = _split_values(data, count, path)
        refs.extend(
            _SampleRef(path=path, index=index, split=splits[index]) for index in range(count)
        )
    return refs


def _patch_transform(*, size: int, augment: bool, seed: int) -> albumentations.Compose:
    if not augment:
        return albumentations.Compose(
            [albumentations.Resize(height=size, width=size, p=1.0)], seed=seed
        )
    return albumentations.Compose(
        [
            albumentations.HorizontalFlip(p=0.5),
            albumentations.VerticalFlip(p=0.5),
            albumentations.RandomRotate90(p=0.5),
            albumentations.RandomResizedCrop(
                size=(size, size), scale=(0.7, 1.0), ratio=(0.85, 1.18), p=0.5
            ),
            albumentations.Resize(height=size, width=size, p=1.0),
            albumentations.RandomBrightnessContrast(
                brightness_limit=0.12, contrast_limit=0.18, p=0.4
            ),
            albumentations.RandomGamma(gamma_limit=(80, 120), p=0.25),
            albumentations.GaussNoise(std_range=(0.01, 0.05), p=0.25),
            albumentations.GaussianBlur(blur_limit=(3, 5), p=0.15),
        ],
        seed=seed,
        strict=False,
    )


def _chip_transform(*, size: int, augment: bool, seed: int) -> albumentations.Compose:
    crop: albumentations.BasicTransform
    if augment:
        crop = albumentations.RandomResizedCrop(
            size=(size, size), scale=(0.7, 1.0), ratio=(0.9, 1.1), p=1.0
        )
    else:
        crop = albumentations.Resize(height=size, width=size, p=1.0)
    transforms: list[albumentations.BasicTransform | albumentations.BaseCompose] = [crop]
    if augment:
        transforms.extend(
            [
                albumentations.HorizontalFlip(p=0.5),
                albumentations.VerticalFlip(p=0.5),
                albumentations.RandomRotate90(p=0.5),
                albumentations.RandomBrightnessContrast(
                    brightness_limit=0.12, contrast_limit=0.18, p=0.4
                ),
                albumentations.RandomGamma(gamma_limit=(80, 120), p=0.25),
                albumentations.GaussNoise(std_range=(0.01, 0.04), p=0.2),
                albumentations.GaussianBlur(blur_limit=(3, 5), p=0.15),
            ]
        )
    return albumentations.Compose(transforms, seed=seed, strict=False)


class TerrainDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Patch crops or context chips read from ``.npz`` shards."""

    def __init__(
        self,
        root: Path,
        *,
        folds: frozenset[int] | None,
        size: int,
        augment: bool,
        seed: int,
        chip: bool,
    ) -> None:
        self._chip = chip
        self._rng = np.random.default_rng(seed)
        self._store = _ShardStore(max_cached=CHIP_CACHED_SHARDS if chip else MAX_CACHED_SHARDS)
        refs = _scan_shards(root)
        if folds is not None:
            refs = [ref for ref in refs if ref.split in folds]
        if not refs:
            LOGGER.debug("no samples for folds %s under %s", sorted(folds or ()), root)
        if folds is None and any(ref.split == 0 for ref in refs):
            LOGGER.warning(
                "dataset %s includes fold 0 (test) samples; use only for smoke checks", root
            )
        self._refs = refs
        self._transform = (
            _chip_transform(size=size, augment=augment, seed=seed)
            if chip
            else _patch_transform(size=size, augment=augment, seed=seed)
        )

    def __len__(self) -> int:
        return len(self._refs)

    def _load_sample(self, ref: _SampleRef) -> np.ndarray:
        arrays = self._store.get(ref.path)
        x = arrays["x"]
        sample = x if x.ndim == STACK_DIMS else x[ref.index]
        image = np.asarray(sample, dtype=np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        np.clip(image, 0.0, 1.0, out=image)
        if image.ndim != STACK_DIMS or not 1 <= image.shape[0] <= MAX_CHANNELS:
            msg = f"unexpected sample shape in {ref.path}: {image.shape}"
            raise TrainingDataError(msg)
        return image

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        ref = self._refs[index]
        image = self._load_sample(ref)
        if self._chip:
            return self._get_chip(ref, image)
        return self._get_patch(ref, image)

    def _get_patch(self, ref: _SampleRef, image: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        arrays = self._store.get(ref.path)
        y = arrays["y"]
        target = y if y.ndim == 0 else np.asarray(y).reshape(-1)[ref.index]
        label = float(np.asarray(target).reshape(-1)[0])
        output = self._transform(image=np.moveaxis(image, 0, -1))
        augmented = np.asarray(output["image"], dtype=np.float32)
        augmented = np.clip(np.nan_to_num(augmented, nan=0.0), 0.0, 1.0)
        tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(augmented, -1, 0)))
        return tensor, torch.tensor(label, dtype=torch.float32)

    def _get_chip(self, ref: _SampleRef, image: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        arrays = self._store.get(ref.path)
        y = arrays["y"]
        target = y if y.ndim == HEATMAP_DIMS else y[ref.index]
        mask = np.asarray(target, dtype=np.float32)
        mask = np.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
        if mask.ndim == STACK_DIMS:
            mask = mask[0]
        np.clip(mask, 0.0, 1.0, out=mask)
        output = self._transform(image=np.moveaxis(image, 0, -1), mask=mask)
        augmented = np.asarray(output["image"], dtype=np.float32)
        augmented_mask = np.asarray(output["mask"], dtype=np.float32)
        augmented = np.clip(np.nan_to_num(augmented, nan=0.0), 0.0, 1.0)
        if self._chip and self._rng.random() < CHANNEL_DROPOUT:
            channel = int(self._rng.integers(0, augmented.shape[-1]))
            augmented[..., channel] = 0.0
        image_tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(augmented, -1, 0)))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(augmented_mask))[None, :, :]
        return image_tensor, mask_tensor


def _split_indices(count: int, seed: int) -> tuple[list[int], list[int]]:
    if count <= 1:
        return list(range(count)), list(range(count))
    permutation = np.arange(count)
    np.random.default_rng(seed).shuffle(permutation)
    n_val = max(1, round(count * VAL_FRACTION))
    val = sorted(int(value) for value in permutation[:n_val])
    train = sorted(int(value) for value in permutation[n_val:])
    return train, val


def _datasets(
    root: Path,
    *,
    cfg: TrainConfig,
    size: int,
    chip: bool,
    strict_folds: bool = False,
) -> tuple[Dataset[tuple[torch.Tensor, torch.Tensor]], Dataset[tuple[torch.Tensor, torch.Tensor]]]:
    train_ds = TerrainDataset(
        root, folds=TRAIN_FOLDS, size=size, augment=True, seed=cfg.seed, chip=chip
    )
    val_ds = TerrainDataset(
        root, folds=VAL_FOLDS, size=size, augment=False, seed=cfg.seed, chip=chip
    )
    if len(train_ds) > 0 and len(val_ds) > 0:
        return train_ds, val_ds
    if strict_folds:
        msg = (
            f"strict fold policy requires fold 2-4 train and fold 1 validation shards under {root}"
        )
        raise TrainingDataError(msg)

    pool = TerrainDataset(
        root,
        folds=frozenset({1, 2, 3, 4}),
        size=size,
        augment=True,
        seed=cfg.seed,
        chip=chip,
    )
    if len(pool) == 0:
        pool = TerrainDataset(root, folds=None, size=size, augment=True, seed=cfg.seed, chip=chip)
    if len(pool) == 0:
        msg = f"no samples under {root}"
        raise TrainingDataError(msg)
    eval_pool = TerrainDataset(root, folds=None, size=size, augment=False, seed=cfg.seed, chip=chip)
    if len(eval_pool) != len(pool):
        eval_pool = TerrainDataset(
            root,
            folds=frozenset({1, 2, 3, 4}),
            size=size,
            augment=False,
            seed=cfg.seed,
            chip=chip,
        )
        if len(eval_pool) != len(pool):
            eval_pool = TerrainDataset(
                root, folds=None, size=size, augment=False, seed=cfg.seed, chip=chip
            )
    train_idx, val_idx = _split_indices(len(pool), cfg.seed)
    LOGGER.info(
        "fold metadata incomplete under %s; using deterministic split %d/%d",
        root,
        len(train_idx),
        len(val_idx),
    )
    return Subset(pool, train_idx), Subset(eval_pool, val_idx)


def _average_precision(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, bool]:
    binary = (np.asarray(labels, dtype=np.float32) >= AP_THRESHOLD).astype(np.int8)
    if binary.size < MIN_CLASS_SAMPLES or np.unique(binary).size < MIN_CLASS_SAMPLES:
        return 0.0, False
    return float(average_precision_score(binary, probabilities)), True


def _finite(value: float, fallback: float = 0.0) -> float:
    return float(value) if math.isfinite(value) else fallback


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    arch: str,
    config: dict[str, object],
    metrics: dict[str, float],
    epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "arch": arch,
            "config": config,
            "metrics": metrics,
            "epoch": epoch,
        },
        path,
    )


def _length(dataset: object) -> int:
    return len(cast("Sized", dataset))


def _write_config(path: Path, cfg: TrainConfig) -> None:
    payload: dict[str, object] = {
        "seed": cfg.seed,
        "patch": cfg.patch.model_dump(),
        "unet": cfg.unet.model_dump(),
        "gates": cfg.gates.model_dump(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # cast: safe_dump returns str when no stream is supplied.
    path.write_text(cast("str", yaml.safe_dump(payload, sort_keys=False)), encoding="utf-8")


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().to("cpu").clone() for name, tensor in model.state_dict().items()}


def _evaluate_patch(
    model: PatchClassifier,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            features = batch_x.to(device)
            labels_tensor = batch_y.to(device)
            logits = model(features)
            loss = criterion(logits, labels_tensor)
            total_loss += float(loss) * features.shape[0]
            total_samples += features.shape[0]
            probabilities.append(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1))
            labels.append(labels_tensor.detach().cpu().numpy().reshape(-1))
    mean_loss = _guarded_mean(total_loss, total_samples)
    return mean_loss, np.concatenate(probabilities), np.concatenate(labels)


def _train_patch_model(
    cfg: TrainConfig,
    train_ds: Dataset[tuple[torch.Tensor, torch.Tensor]],
    val_ds: Dataset[tuple[torch.Tensor, torch.Tensor]],
    out_dir: Path,
    *,
    device: torch.device,
    pretrained: bool,
    init_patch: Path | None = None,
) -> dict[str, float]:
    batch_size = max(1, min(cfg.patch.batch_size, _length(train_ds)))
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    model = build_patch(
        pretrained=pretrained,
        encoder=cfg.patch.encoder,
        in_channels=cfg.patch.in_channels,
    ).to(device)
    if init_patch is not None:
        if not init_patch.exists():
            msg = f"init_patch checkpoint not found: {init_patch}"
            raise FileNotFoundError(msg)
        model.load_state_dict(_load_state(init_patch))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.patch.lr, weight_decay=PATCH_WEIGHT_DECAY
    )
    criterion = nn.BCEWithLogitsLoss()
    best_state = _clone_state(model)
    best_monitor = -math.inf
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    last_val_loss = 0.0
    last_ap = 0.0
    ap_defined = False
    last_accuracy = 0.0
    train_loss = 0.0

    for epoch in range(cfg.patch.epochs):
        model.train()
        running = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            features = batch_x.to(device)
            labels_tensor = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels_tensor)
            if not torch.isfinite(loss):
                msg = f"non-finite patch loss at epoch {epoch}"
                raise TrainingDivergenceError(msg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            running += float(loss.detach()) * features.shape[0]
            seen += features.shape[0]
        train_loss = _guarded_mean(running, seen)
        last_val_loss, probabilities, labels = _evaluate_patch(model, val_loader, criterion, device)
        last_ap, ap_defined = _average_precision(labels, probabilities)
        predictions = (probabilities >= AP_THRESHOLD).astype(np.float32)
        last_accuracy = float((predictions == (labels >= AP_THRESHOLD)).mean())
        monitor = last_ap if ap_defined else -last_val_loss
        if monitor > best_monitor:
            best_monitor = monitor
            best_epoch = epoch
            best_state = _clone_state(model)
            best_metrics = {
                "train_loss": float(train_loss),
                "val_loss": float(last_val_loss),
                "val_ap": float(last_ap),
                "val_accuracy": float(last_accuracy),
                "ap_defined": 1.0 if ap_defined else 0.0,
            }
        LOGGER.info(
            "patch epoch %d/%d train_loss=%.4f val_loss=%.4f val_ap=%.4f",
            epoch + 1,
            cfg.patch.epochs,
            train_loss,
            last_val_loss,
            last_ap,
        )

    model.load_state_dict(best_state)
    if not best_metrics:
        best_metrics = {
            "train_loss": float(train_loss),
            "val_loss": float(last_val_loss),
            "val_ap": float(last_ap),
            "val_accuracy": float(last_accuracy),
            "ap_defined": 1.0 if ap_defined else 0.0,
        }
    metrics = {
        "train_loss": _finite(best_metrics["train_loss"]),
        "val_loss": _finite(best_metrics["val_loss"]),
        "val_ap": _finite(best_metrics["val_ap"]),
        "val_accuracy": _finite(best_metrics["val_accuracy"]),
        "ap_defined": best_metrics["ap_defined"],
        "best_epoch": float(best_epoch),
        "epochs": float(cfg.patch.epochs),
        "train_samples": float(_length(train_ds)),
        "val_samples": float(_length(val_ds)),
    }
    _save_checkpoint(
        out_dir / "best.pt",
        model,
        arch="patch_resnet18",
        config=cfg.model_dump(),
        metrics=metrics,
        epoch=best_epoch,
    )
    write_json(out_dir / "metrics.json", metrics)
    return metrics


def _dice_score(probabilities: np.ndarray, targets: np.ndarray) -> float:
    predicted = probabilities >= DICE_THRESHOLD
    truth = targets >= DICE_THRESHOLD
    intersection = float(np.logical_and(predicted, truth).sum())
    denominator = float(predicted.sum() + truth.sum())
    if denominator <= 0.0:
        return 1.0
    return DICE_NUMERATOR * intersection / denominator


def _unet_criterion(
    cfg: TrainConfig, bce: nn.Module, dice_loss: nn.Module
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if cfg.unet.loss == "focal":
        focal = smp.losses.FocalLoss(mode="binary", gamma=2.0, alpha=0.75)

        def focal_criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return cast("torch.Tensor", focal(logits, targets))

        return focal_criterion

    if cfg.unet.loss == "dice":

        def dice_criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return cast("torch.Tensor", dice_loss(logits, targets))

        return dice_criterion

    if cfg.unet.loss == "bce_dice_lovasz":
        lovasz = smp.losses.LovaszLoss(mode="binary", from_logits=True)

        def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return cast(
                "torch.Tensor",
                LOVASZ_BCE_WEIGHT * bce(logits, targets)
                + LOVASZ_DICE_WEIGHT * dice_loss(logits, targets)
                + LOVASZ_LOSS_WEIGHT * lovasz(logits, targets),
            )

        return criterion

    if cfg.unet.loss != "bce_dice":
        supported = ", ".join(SUPPORTED_UNET_LOSSES)
        msg = f"unsupported unet.loss {cfg.unet.loss!r}; supported values: {supported}"
        raise ValueError(msg)

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return cast(
            "torch.Tensor",
            LOSS_WEIGHT * bce(logits, targets) + LOSS_WEIGHT * dice_loss(logits, targets),
        )

    return criterion


def _evaluate_unet(
    model: ContextUNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    dice_total = 0.0
    feature_iou_total = 0.0
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            features = batch_x.to(device)
            labels_tensor = batch_y.to(device)
            logits = model(features)
            loss = criterion(logits, labels_tensor)
            total_loss += float(loss) * features.shape[0]
            total_samples += features.shape[0]
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            truth = labels_tensor.detach().cpu().numpy()
            dice_total += _dice_score(probs, truth) * features.shape[0]
            for sample_prob, sample_truth in zip(probs[:, 0], truth[:, 0], strict=True):
                predicted = sample_prob >= DICE_THRESHOLD
                expected = sample_truth >= DICE_THRESHOLD
                union = float(np.logical_or(predicted, expected).sum())
                if union > 0.0:
                    feature_iou_total += float(np.logical_and(predicted, expected).sum()) / union
                else:
                    feature_iou_total += 1.0
            probabilities.append(probs[:, 0, ::AP_PIXEL_STRIDE, ::AP_PIXEL_STRIDE].reshape(-1))
            targets.append(truth[:, 0, ::AP_PIXEL_STRIDE, ::AP_PIXEL_STRIDE].reshape(-1))
    mean_loss = _guarded_mean(total_loss, total_samples)
    mean_dice = _guarded_mean(dice_total, total_samples)
    feature_iou = _guarded_mean(feature_iou_total, total_samples)
    return (
        mean_loss,
        np.concatenate(probabilities),
        np.concatenate(targets),
        mean_dice,
        feature_iou,
    )


def _train_unet_model(
    cfg: TrainConfig,
    train_ds: Dataset[tuple[torch.Tensor, torch.Tensor]],
    val_ds: Dataset[tuple[torch.Tensor, torch.Tensor]],
    out_dir: Path,
    *,
    device: torch.device,
    pretrained: bool,
    init_unet: Path | None = None,
) -> dict[str, float]:
    if cfg.unet.size % UNET_SIZE_MULTIPLE != 0:
        msg = f"unet.size must be a multiple of {UNET_SIZE_MULTIPLE}, got {cfg.unet.size}"
        raise ValueError(msg)
    batch_size = max(1, min(cfg.unet.batch_size, _length(train_ds)))
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    model = build_unet(
        pretrained=pretrained,
        encoder=cfg.unet.encoder,
        in_channels=cfg.unet.in_channels,
    ).to(device)
    if init_unet is not None:
        if not init_unet.exists():
            msg = f"init_unet checkpoint not found: {init_unet}"
            raise FileNotFoundError(msg)
        model.load_state_dict(_load_state(init_unet))
    pos_weight = torch.tensor([cfg.unet.pos_weight], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    criterion = _unet_criterion(cfg, bce, dice_loss)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.unet.lr, weight_decay=cfg.unet.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.unet.epochs, 1))
    best_state = _clone_state(model)
    best_monitor = -math.inf
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    stale = 0
    last_val_loss = 0.0
    last_ap = 0.0
    ap_defined = False
    last_dice = 0.0
    last_feature_iou = 0.0
    train_loss = 0.0
    epochs_run = 0

    for epoch in range(cfg.unet.epochs):
        epochs_run = epoch + 1
        model.train()
        running = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            features = batch_x.to(device)
            labels_tensor = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels_tensor)
            if not torch.isfinite(loss):
                msg = f"non-finite U-Net loss at epoch {epoch}"
                raise TrainingDivergenceError(msg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            running += float(loss.detach()) * features.shape[0]
            seen += features.shape[0]
        train_loss = _guarded_mean(running, seen)
        scheduler.step()
        last_val_loss, probabilities, targets, last_dice, last_feature_iou = _evaluate_unet(
            model, val_loader, criterion, device
        )
        last_ap, ap_defined = _average_precision(targets, probabilities)
        monitor = last_feature_iou
        if monitor > best_monitor:
            best_monitor = monitor
            best_epoch = epoch
            stale = 0
            best_state = _clone_state(model)
            best_metrics = {
                "train_loss": float(train_loss),
                "val_loss": float(last_val_loss),
                "val_ap": float(last_ap),
                "val_dice": float(last_dice),
                "val_feature_iou": float(last_feature_iou),
                "ap_defined": 1.0 if ap_defined else 0.0,
            }
        else:
            stale += 1
        LOGGER.info(
            "unet epoch %d/%d train_loss=%.4f val_loss=%.4f val_ap=%.4f dice=%.4f",
            epoch + 1,
            cfg.unet.epochs,
            train_loss,
            last_val_loss,
            last_ap,
            last_dice,
        )
        if stale >= cfg.unet.patience:
            LOGGER.info("early stopping U-Net after %d epochs", epochs_run)
            break

    model.load_state_dict(best_state)
    if not best_metrics:
        best_metrics = {
            "train_loss": float(train_loss),
            "val_loss": float(last_val_loss),
            "val_ap": float(last_ap),
            "val_dice": float(last_dice),
            "val_feature_iou": float(last_feature_iou),
            "ap_defined": 1.0 if ap_defined else 0.0,
        }
    metrics = {
        "train_loss": _finite(best_metrics["train_loss"]),
        "val_loss": _finite(best_metrics["val_loss"]),
        "val_ap": _finite(best_metrics["val_ap"]),
        "val_dice": _finite(best_metrics["val_dice"]),
        "val_feature_iou": _finite(best_metrics["val_feature_iou"]),
        "ap_defined": best_metrics["ap_defined"],
        "best_epoch": float(best_epoch),
        "epochs_run": float(epochs_run),
        "train_samples": float(_length(train_ds)),
        "val_samples": float(_length(val_ds)),
    }
    _save_checkpoint(
        out_dir / "best.pt",
        model,
        arch="context_unet",
        config=cfg.model_dump(),
        metrics=metrics,
        epoch=best_epoch,
    )
    write_json(out_dir / "metrics.json", metrics)
    return metrics


def _seed_all(seed: int) -> None:
    np.random.seed(seed)  # ruff: ignore[numpy-legacy-random] - shared global RNG with albumentations
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_all_sync(
    cfg: TrainConfig,
    *,
    patches_dir: Path,
    chips_dir: Path,
    out_dir: Path,
    device: torch.device | str | None,
    pretrained: bool,
    strict_folds: bool,
    init_patch: Path | None,
    init_unet: Path | None,
    run_id: str,
) -> TrainReport:
    _seed_all(cfg.seed)
    device_obj = resolve_device(device)
    LOGGER.info("training on %s", device_obj)
    patch_run = out_dir / ("az_patch_fold0" if run_id == "az" else f"{run_id}_patch")
    unet_run = out_dir / ("az_unet_fold0" if run_id == "az" else f"{run_id}_unet")
    patch_train, patch_val = _datasets(
        patches_dir,
        cfg=cfg,
        size=cfg.patch.size,
        chip=False,
        strict_folds=strict_folds,
    )
    unet_train, unet_val = _datasets(
        chips_dir,
        cfg=cfg,
        size=cfg.unet.size,
        chip=True,
        strict_folds=strict_folds,
    )
    if _length(patch_train) == 0:
        msg = f"no patch crops found under {patches_dir}"
        raise TrainingDataError(msg)
    if _length(unet_train) == 0:
        msg = f"no context chips found under {chips_dir}"
        raise TrainingDataError(msg)

    _write_config(patch_run / "config.yaml", cfg)
    _write_config(unet_run / "config.yaml", cfg)
    patch_metrics = _train_patch_model(
        cfg,
        patch_train,
        patch_val,
        patch_run,
        device=device_obj,
        pretrained=pretrained,
        init_patch=init_patch,
    )
    unet_metrics = _train_unet_model(
        cfg,
        unet_train,
        unet_val,
        unet_run,
        device=device_obj,
        pretrained=pretrained,
        init_unet=init_unet,
    )
    metrics: dict[str, float] = {f"patch_{key}": value for key, value in patch_metrics.items()}
    metrics.update({f"unet_{key}": value for key, value in unet_metrics.items()})
    metrics["seed"] = float(cfg.seed)
    write_json(out_dir / "metrics.json", metrics)
    return TrainReport(
        patch_ckpt=patch_run / "best.pt",
        unet_ckpt=unet_run / "best.pt",
        metrics=metrics,
    )


async def train_all(
    cfg: TrainConfig,
    *,
    patches_dir: Path,
    chips_dir: Path,
    out_dir: Path,
    device: torch.device | str | None = None,
    pretrained: bool = True,
    strict_folds: bool = False,
    init_patch: Path | None = None,
    init_unet: Path | None = None,
    run_id: str = "az",
) -> TrainReport:
    """Train both stages and write ``runs/az_patch_fold0`` / ``az_unet_fold0``.

    ``pretrained=False`` is the offline path (used by tests); the default
    downloads ImageNet backbones as the plan specifies. ``device`` defaults to
    MPS when available, then CUDA, then CPU.
    """
    return await asyncio.to_thread(
        _train_all_sync,
        cfg,
        patches_dir=patches_dir,
        chips_dir=chips_dir,
        out_dir=out_dir,
        device=device,
        pretrained=pretrained,
        strict_folds=strict_folds,
        init_patch=init_patch,
        init_unet=init_unet,
        run_id=run_id,
    )
