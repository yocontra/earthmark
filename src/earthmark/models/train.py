"""Site-disjoint training utilities, topography matching, and hard-negative bank."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from scipy import ndimage
from torch import Tensor

from earthmark.models.device import resolve_device
from earthmark.models.proposer import DualStreamProposer, proposer_loss

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

BIN_KEY = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SiteTileSample:
    """One terrain tile with masks, topography summary, and optional aerial bands."""

    sample_id: str
    site_id: str
    terrain: np.ndarray | Tensor
    fg_mask: np.ndarray | Tensor
    class_mask: np.ndarray | Tensor
    mean_slope_deg: float
    mean_elevation_m: float
    curvature_std: float
    is_positive: bool
    aerial: np.ndarray | Tensor | None = None


def _as_float_array(value: np.ndarray | Tensor) -> np.ndarray:
    if isinstance(value, Tensor):
        return np.array(value.detach().cpu().numpy(), dtype=np.float32, copy=True)
    return np.array(value, dtype=np.float32, copy=True)


def _as_long_array(value: np.ndarray | Tensor) -> np.ndarray:
    if isinstance(value, Tensor):
        return np.array(value.detach().cpu().numpy(), dtype=np.int64, copy=True)
    return np.array(value, dtype=np.int64, copy=True)


def _restore_array(array: np.ndarray, original: np.ndarray | Tensor) -> np.ndarray | Tensor:
    if isinstance(original, Tensor):
        return torch.from_numpy(array)
    return array


def _d4_transform(array: np.ndarray, *, rotations: int, flip: bool) -> np.ndarray:
    result = array if rotations == 0 else np.rot90(array, k=rotations, axes=(-2, -1))
    if flip:
        result = np.flip(result, axis=-1)
    return np.ascontiguousarray(result)


def _shift_reflect(array: np.ndarray, dy: int, dx: int) -> np.ndarray:
    height = int(array.shape[-2])
    width = int(array.shape[-1])
    pad_y = abs(dy)
    pad_x = abs(dx)
    if pad_y == 0 and pad_x == 0:
        return np.ascontiguousarray(array)
    pad_width = [(0, 0)] * (array.ndim - 2) + [(pad_y, pad_y), (pad_x, pad_x)]
    if height <= 1 or width <= 1 or pad_y >= height or pad_x >= width:
        padded = np.pad(array, pad_width, mode="edge")
    else:
        padded = np.pad(array, pad_width, mode="reflect")
    start_y = pad_y - dy
    start_x = pad_x - dx
    return np.ascontiguousarray(padded[..., start_y : start_y + height, start_x : start_x + width])


def _shift_zero(array: np.ndarray, dy: int, dx: int) -> np.ndarray:
    height = int(array.shape[-2])
    width = int(array.shape[-1])
    pad_y = abs(dy)
    pad_x = abs(dx)
    if pad_y == 0 and pad_x == 0:
        return np.ascontiguousarray(array)
    pad_width = [(0, 0)] * (array.ndim - 2) + [(pad_y, pad_y), (pad_x, pad_x)]
    padded = np.pad(array, pad_width, mode="constant", constant_values=0)
    start_y = pad_y - dy
    start_x = pad_x - dx
    return np.ascontiguousarray(padded[..., start_y : start_y + height, start_x : start_x + width])


def _inclusive_integers(rng: np.random.Generator, low: int, high: int) -> int:
    low = min(low, high)
    return int(rng.integers(low, high + 1))


def _fit_spatial(
    array: np.ndarray,
    height: int,
    width: int,
    *,
    pad_mode: str,
) -> np.ndarray:
    """Center-crop or pad the trailing two axes back to ``(height, width)``."""
    current_height = int(array.shape[-2])
    current_width = int(array.shape[-1])
    if current_height > height:
        start = (current_height - height) // 2
        array = array[..., start : start + height, :]
        current_height = height
    if current_width > width:
        start = (current_width - width) // 2
        array = array[..., :, start : start + width]
        current_width = width
    pad_bottom = max(0, height - current_height)
    pad_right = max(0, width - current_width)
    if pad_bottom > 0 or pad_right > 0:
        pad_top = pad_bottom // 2
        pad_left = pad_right // 2
        pad_width = [(0, 0)] * (array.ndim - 2) + [
            (pad_top, pad_bottom - pad_top),
            (pad_left, pad_right - pad_left),
        ]
        if pad_mode == "reflect":
            array = np.pad(array, pad_width, mode="reflect")
        else:
            array = np.pad(array, pad_width, mode="constant", constant_values=0)
    return np.ascontiguousarray(array)


def _scale_spatial(
    array: np.ndarray,
    *,
    scale: float,
    order: int,
    pad_mode: str,
) -> np.ndarray:
    """Resize the trailing two axes by ``scale`` and restore the original shape."""
    height = int(array.shape[-2])
    width = int(array.shape[-1])
    target_height = max(1, round(height * scale))
    target_width = max(1, round(width * scale))
    zoom_factors = (1.0,) * (array.ndim - 2) + (
        target_height / height,
        target_width / width,
    )
    resized = cast(
        "np.ndarray",
        ndimage.zoom(
            array,
            zoom_factors,
            order=order,
            mode="nearest",
            prefilter=False,
        ),
    )
    return _fit_spatial(resized, height, width, pad_mode=pad_mode)


def _perturb_aerial(aerial: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply NAIP brightness/contrast scale and Gaussian noise to the RGB channels."""
    channels = min(3, int(aerial.shape[0]))
    if channels <= 0:
        return aerial
    scale = float(rng.uniform(0.80, 1.20))
    noise = rng.normal(
        0.0,
        0.03,
        size=(channels, int(aerial.shape[-2]), int(aerial.shape[-1])),
    ).astype(np.float32)
    aerial[:channels] = np.clip(aerial[:channels] * scale + noise, 0.0, 1.0).astype(np.float32)
    return aerial


def _perturb_terrain(terrain: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply band-wise jitter, support-band randomization, and optional smoothing."""
    band_count = min(int(terrain.shape[0]), 7)
    height = int(terrain.shape[-2])
    width = int(terrain.shape[-1])
    if band_count > 0:
        scale = float(rng.uniform(0.95, 1.05))
        for band in range(band_count):
            band_std = float(np.std(terrain[band]))
            sigma = min(0.002, max(0.02 * band_std, 1e-4))
            noise = rng.normal(0.0, sigma, size=(height, width)).astype(np.float32)
            terrain[band] = (terrain[band] * scale + noise).astype(np.float32)
    if terrain.shape[0] >= 8 and rng.random() < 0.5:
        terrain[7] = np.float32(rng.uniform(0.25, 0.90))
    if rng.random() < 0.25:
        for band in range(min(int(terrain.shape[0]), 7)):
            terrain[band] = ndimage.gaussian_filter(terrain[band], sigma=0.8).astype(np.float32)
    if band_count > 0:
        signed_bands = min(6, band_count)
        if signed_bands > 0:
            terrain[:signed_bands] = np.clip(terrain[:signed_bands], -1.0, 1.0)
        if band_count > 6:
            terrain[6] = np.clip(terrain[6], 0.0, 1.0)
    return terrain


def augment_training_sample(sample: SiteTileSample, rng: np.random.Generator) -> SiteTileSample:
    """Apply random D4, reflect-padded translation, and terrain perturbation to one sample."""
    terrain = _as_float_array(sample.terrain)
    fg_mask = _as_float_array(sample.fg_mask)
    class_mask = _as_long_array(sample.class_mask)
    aerial: np.ndarray | None = None if sample.aerial is None else _as_float_array(sample.aerial)
    height = int(terrain.shape[-2])
    width = int(terrain.shape[-1])
    rotations = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2) == 1)
    terrain = _d4_transform(terrain, rotations=rotations, flip=flip)
    fg_mask = _d4_transform(fg_mask, rotations=rotations, flip=flip)
    class_mask = _d4_transform(class_mask, rotations=rotations, flip=flip)
    if aerial is not None:
        aerial = _d4_transform(aerial, rotations=rotations, flip=flip)
    if rng.random() < 0.5:
        scale = float(rng.uniform(0.75, 1.35))
        terrain = _scale_spatial(terrain, scale=scale, order=1, pad_mode="reflect")
        fg_mask = _scale_spatial(fg_mask, scale=scale, order=0, pad_mode="zero")
        class_mask = _scale_spatial(class_mask, scale=scale, order=0, pad_mode="zero")
        if aerial is not None:
            aerial = _scale_spatial(aerial, scale=scale, order=1, pad_mode="reflect")
    fg_map = fg_mask[0] if fg_mask.ndim == 3 else fg_mask
    rows, columns = np.nonzero(fg_map > 0.5)
    if rows.size > 0:
        y0 = int(rows.min())
        y1 = int(rows.max()) + 1
        x0 = int(columns.min())
        x1 = int(columns.max()) + 1
    else:
        y0, y1, x0, x1 = 0, 0, 0, 0
    if y1 > y0 and x1 > x0:
        if (y1 - y0) < int(0.75 * height) and (x1 - x0) < int(0.75 * width):
            margin_y = min(8, y0, height - y1)
            margin_x = min(8, x0, width - x1)
            low_y = -y0 + margin_y
            high_y = height - margin_y - y1
            low_x = -x0 + margin_x
            high_x = width - margin_x - x1
        else:
            low_y, high_y = -(height // 8), height // 8
            low_x, high_x = -(width // 8), width // 8
    else:
        low_y, high_y = -(height // 3), height // 3
        low_x, high_x = -(width // 3), width // 3
    dy = _inclusive_integers(rng, low_y, high_y)
    dx = _inclusive_integers(rng, low_x, high_x)
    terrain = _shift_reflect(terrain, dy, dx)
    if aerial is not None:
        aerial = _shift_reflect(aerial, dy, dx)
    fg_mask = _shift_zero(fg_mask, dy, dx)
    class_mask = _shift_zero(class_mask, dy, dx)
    terrain = _perturb_terrain(terrain, rng)
    terrain = np.ascontiguousarray(terrain, dtype=np.float32)
    fg_mask = np.ascontiguousarray(fg_mask, dtype=np.float32)
    class_mask = np.ascontiguousarray(class_mask, dtype=np.int64)
    restored_aerial: np.ndarray | Tensor | None = None
    if aerial is not None and sample.aerial is not None:
        if rng.random() < 0.5:
            aerial = _perturb_aerial(aerial, rng)
        aerial = np.ascontiguousarray(aerial, dtype=np.float32)
        restored_aerial = _restore_array(aerial, sample.aerial)
    return SiteTileSample(
        sample_id=sample.sample_id,
        site_id=sample.site_id,
        terrain=_restore_array(terrain, sample.terrain),
        fg_mask=_restore_array(fg_mask, sample.fg_mask),
        class_mask=_restore_array(class_mask, sample.class_mask),
        mean_slope_deg=sample.mean_slope_deg,
        mean_elevation_m=sample.mean_elevation_m,
        curvature_std=sample.curvature_std,
        is_positive=sample.is_positive,
        aerial=restored_aerial,
    )


def assert_site_disjoint(
    train: Iterable[SiteTileSample],
    val: Iterable[SiteTileSample],
    test: Iterable[SiteTileSample] | None = None,
) -> None:
    """Fail closed when any site_id appears in more than one split."""
    splits: list[tuple[str, set[str]]] = [
        ("train", {sample.site_id for sample in train}),
        ("val", {sample.site_id for sample in val}),
    ]
    if test is not None:
        splits.append(("test", {sample.site_id for sample in test}))
    for first_index in range(len(splits)):
        for second_index in range(first_index + 1, len(splits)):
            first_name, first_sites = splits[first_index]
            second_name, second_sites = splits[second_index]
            overlap = sorted(first_sites & second_sites)
            if overlap:
                msg = (
                    f"site_id leakage between {first_name} and {second_name}: {', '.join(overlap)}"
                )
                raise ValueError(msg)


def _bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, quantiles)
    return np.unique(edges[1:-1])


def _bin_index(value: float, edges: np.ndarray) -> int:
    if edges.size == 0:
        return 0
    return int(np.searchsorted(edges, value, side="right"))


class TopographyMatchedSampler:
    """Bin negatives by (slope, elevation, curvature) and match them to positive landforms."""

    def __init__(
        self,
        samples: Iterable[SiteTileSample] | None = None,
        negatives: Iterable[SiteTileSample] | None = None,
        *,
        n_bins: int = 4,
        seed: int = 0,
    ) -> None:
        if n_bins < 1:
            msg = f"n_bins must be at least 1, got {n_bins}"
            raise ValueError(msg)
        if samples is None and negatives is None:
            msg = "at least one of samples or negatives must be provided"
            raise ValueError(msg)
        self.n_bins = n_bins
        self._rng = np.random.default_rng(seed)
        positives: list[SiteTileSample]
        negative_list: list[SiteTileSample]
        if negatives is None:
            assert samples is not None
            all_samples = list(samples)
            positives = [sample for sample in all_samples if sample.is_positive]
            negative_list = [sample for sample in all_samples if not sample.is_positive]
        elif samples is None:
            positives = []
            negative_list = list(negatives)
        else:
            positives = list(samples)
            negative_list = list(negatives)
        for negative in negative_list:
            if negative.is_positive:
                msg = f"positive sample {negative.sample_id!r} passed as a negative"
                raise ValueError(msg)
        combined = [*positives, *negative_list]
        if not combined:
            msg = "cannot build topography bins from an empty sample set"
            raise ValueError(msg)
        feature_matrix = np.array(
            [
                [sample.mean_slope_deg, sample.mean_elevation_m, sample.curvature_std]
                for sample in combined
            ],
            dtype=np.float64,
        )
        self._edges: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            _bin_edges(feature_matrix[:, 0], n_bins),
            _bin_edges(feature_matrix[:, 1], n_bins),
            _bin_edges(feature_matrix[:, 2], n_bins),
        )
        self.positives: tuple[SiteTileSample, ...] = tuple(positives)
        self.negatives: tuple[SiteTileSample, ...] = tuple(negative_list)
        self._negative_bins: dict[BIN_KEY, list[SiteTileSample]] = {}
        for negative in negative_list:
            key = self.bin_of(negative)
            self._negative_bins.setdefault(key, []).append(negative)

    def bin_of(self, sample: SiteTileSample) -> BIN_KEY:
        """Return the (slope, elevation, curvature) bin for a sample."""
        return (
            _bin_index(sample.mean_slope_deg, self._edges[0]),
            _bin_index(sample.mean_elevation_m, self._edges[1]),
            _bin_index(sample.curvature_std, self._edges[2]),
        )

    @property
    def bin_counts(self) -> dict[BIN_KEY, int]:
        """Counts of negatives in each occupied topography bin."""
        return {key: len(values) for key, values in self._negative_bins.items()}

    def nearest_bin(self, target: BIN_KEY) -> BIN_KEY | None:
        """Return the occupied negative bin with minimum Manhattan distance."""
        if not self._negative_bins:
            return None
        return min(
            self._negative_bins,
            key=lambda key: (
                sum(abs(a - b) for a, b in zip(key, target, strict=True)),
                key,
            ),
        )

    def draw_matched(
        self,
        positive: SiteTileSample,
        *,
        rng: np.random.Generator | None = None,
    ) -> SiteTileSample | None:
        """Draw one negative from the matching bin, falling back to nearest Manhattan bin."""
        if not self._negative_bins:
            return None
        generator = self._rng if rng is None else rng
        target = self.bin_of(positive)
        candidates = self._negative_bins.get(target)
        if candidates is None or len(candidates) == 0:
            nearest = self.nearest_bin(target)
            if nearest is None:
                return None
            candidates = self._negative_bins[nearest]
        index = int(generator.integers(0, len(candidates)))
        return candidates[index]

    def draw_negatives(
        self,
        count: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> list[SiteTileSample]:
        """Draw negatives matched to positive landform bins (cycling over positives)."""
        if count <= 0:
            return []
        if not self._negative_bins:
            return []
        generator = self._rng if rng is None else rng
        if not self.positives:
            indices = generator.integers(0, len(self.negatives), size=count)
            return [self.negatives[int(index)] for index in indices]
        drawn: list[SiteTileSample] = []
        for offset in range(count):
            positive = self.positives[offset % len(self.positives)]
            candidate = self.draw_matched(positive, rng=generator)
            if candidate is not None:
                drawn.append(candidate)
        return drawn


def _fg_area_px(sample: SiteTileSample) -> int:
    mask = sample.fg_mask
    if isinstance(mask, Tensor):
        return int((mask > 0.5).sum().item())
    array = np.asarray(mask)
    return int((array > 0.5).sum())


class HardNegativeBank:
    """Store mined negative tiles, rejecting positives and drawing wide-area false positives."""

    def __init__(
        self,
        samples: Iterable[SiteTileSample] | None = None,
        *,
        seed: int = 0,
        min_wide_area_px: int = 64,
    ) -> None:
        if min_wide_area_px < 0:
            msg = f"min_wide_area_px must be non-negative, got {min_wide_area_px}"
            raise ValueError(msg)
        self.min_wide_area_px = min_wide_area_px
        self._samples: list[SiteTileSample] = []
        self._rng = np.random.default_rng(seed)
        if samples is not None:
            self.extend(samples)

    def __len__(self) -> int:
        """Number of stored negatives."""
        return len(self._samples)

    def add(self, sample: SiteTileSample) -> None:
        """Add one negative sample, rejecting positive samples."""
        if sample.is_positive:
            msg = f"hard negative bank rejects positive sample {sample.sample_id!r}"
            raise ValueError(msg)
        self._samples.append(sample)

    def extend(self, samples: Iterable[SiteTileSample]) -> None:
        """Add negatives atomically, rejecting any positive sample."""
        items = list(samples)
        for sample in items:
            if sample.is_positive:
                msg = f"hard negative bank rejects positive sample {sample.sample_id!r}"
                raise ValueError(msg)
        self._samples.extend(items)

    def _wide_pool(self, min_area_px: int) -> list[SiteTileSample]:
        return [sample for sample in self._samples if _fg_area_px(sample) >= min_area_px]

    def draw(
        self,
        count: int,
        *,
        rng: np.random.Generator | None = None,
        wide_area: bool = False,
        min_area_px: int | None = None,
    ) -> list[SiteTileSample]:
        """Draw negatives with replacement, optionally restricted to wide false-positive masks."""
        if count <= 0:
            return []
        if wide_area:
            threshold = self.min_wide_area_px if min_area_px is None else min_area_px
            pool = self._wide_pool(threshold)
        else:
            pool = self._samples
        if not pool:
            return []
        generator = self._rng if rng is None else rng
        indices = generator.integers(0, len(pool), size=count)
        return [pool[int(index)] for index in indices]

    def draw_wide_area(
        self,
        count: int,
        *,
        min_area_px: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[SiteTileSample]:
        """Draw wide-area false-positive negatives from the bank."""
        return self.draw(count, rng=rng, wide_area=True, min_area_px=min_area_px)


def _to_tensor(value: object, *, dtype: torch.dtype) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().to(dtype=dtype)
    array = np.asarray(cast("np.ndarray | list[object]", value))
    return torch.as_tensor(array, dtype=dtype)


def _as_mask_channel(mask: Tensor) -> Tensor:
    if mask.ndim == 2:
        return mask.unsqueeze(0)
    if mask.ndim == 3 and mask.shape[0] == 1:
        return mask
    msg = f"fg_mask must be (H, W) or (1, H, W), got shape {tuple(mask.shape)}"
    raise ValueError(msg)


def _as_class_mask(mask: Tensor) -> Tensor:
    if mask.ndim == 2:
        return mask
    if mask.ndim == 3 and mask.shape[0] == 1:
        return mask[0]
    msg = f"class_mask must be (H, W) or (1, H, W), got shape {tuple(mask.shape)}"
    raise ValueError(msg)


def _collate_samples(
    samples: Sequence[SiteTileSample],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    terrain = torch.stack(
        [_to_tensor(sample.terrain, dtype=torch.float32) for sample in samples]
    ).to(device=device)
    fg_mask = torch.stack(
        [_as_mask_channel(_to_tensor(sample.fg_mask, dtype=torch.float32)) for sample in samples]
    ).to(device=device)
    class_mask = torch.stack(
        [_as_class_mask(_to_tensor(sample.class_mask, dtype=torch.long)) for sample in samples]
    ).to(device=device)
    aerial_present = [sample.aerial for sample in samples if sample.aerial is not None]
    aerial: Tensor | None = None
    if aerial_present:
        first_aerial = _to_tensor(aerial_present[0], dtype=torch.float32)
        aerial_channels = int(first_aerial.shape[0])
        aerial_items: list[Tensor] = []
        for sample in samples:
            height = int(terrain.shape[-2])
            width = int(terrain.shape[-1])
            if sample.aerial is None:
                aerial_items.append(torch.zeros(aerial_channels, height, width))
            else:
                aerial_items.append(_to_tensor(sample.aerial, dtype=torch.float32))
        aerial = torch.stack(aerial_items).to(device=device)
    return terrain, fg_mask, class_mask, aerial


def _evaluate_loss(
    model: DualStreamProposer,
    samples: Sequence[SiteTileSample],
    device: torch.device,
    *,
    batch_size: int,
    pos_weight: float = 3.5,
    neg_peak_weight: float = 0.45,
    tversky_alpha: float = 0.45,
    tversky_beta: float = 0.55,
) -> float:
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            terrain, fg_mask, class_mask, aerial = _collate_samples(batch, device)
            output = model(terrain, aerial)
            loss = proposer_loss(
                output.fg_logits,
                output.class_logits,
                fg_mask,
                class_mask,
                pos_weight=pos_weight,
                neg_peak_weight=neg_peak_weight,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta,
            )
            total += float(loss.item()) * len(batch)
            seen += len(batch)
    return total / seen if seen else math.inf


def _validate_loss_hyperparameters(
    *,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
) -> None:
    if not math.isfinite(pos_weight) or pos_weight <= 0.0:
        msg = f"pos_weight must be positive and finite, got {pos_weight}"
        raise ValueError(msg)
    if not math.isfinite(neg_peak_weight) or neg_peak_weight < 0.0:
        msg = f"neg_peak_weight must be non-negative and finite, got {neg_peak_weight}"
        raise ValueError(msg)
    if not math.isfinite(tversky_alpha) or tversky_alpha <= 0.0:
        msg = f"tversky_alpha must be positive and finite, got {tversky_alpha}"
        raise ValueError(msg)
    if not math.isfinite(tversky_beta) or tversky_beta <= 0.0:
        msg = f"tversky_beta must be positive and finite, got {tversky_beta}"
        raise ValueError(msg)


def _validate_train_args(
    train_samples: Sequence[SiteTileSample],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    grad_accum_steps: int,
    max_steps: int | None,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
) -> None:
    if not train_samples:
        msg = "train_samples must not be empty"
        raise ValueError(msg)
    if epochs <= 0:
        msg = f"epochs must be positive, got {epochs}"
        raise ValueError(msg)
    if batch_size <= 0:
        msg = f"batch_size must be positive, got {batch_size}"
        raise ValueError(msg)
    if grad_accum_steps <= 0:
        msg = f"grad_accum_steps must be positive, got {grad_accum_steps}"
        raise ValueError(msg)
    if lr <= 0.0:
        msg = f"lr must be positive, got {lr}"
        raise ValueError(msg)
    _validate_loss_hyperparameters(
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
    )
    if max_steps is not None and max_steps <= 0:
        msg = f"max_steps must be positive, got {max_steps}"
        raise ValueError(msg)


def _train_one_epoch(
    model: DualStreamProposer,
    optimizer: torch.optim.Optimizer,
    train_samples: Sequence[SiteTileSample],
    *,
    batch_size: int,
    grad_accum_steps: int,
    device: torch.device,
    rng: np.random.Generator,
    max_steps: int | None,
    global_steps: int,
    pos_weight: float = 3.5,
    neg_peak_weight: float = 0.45,
    tversky_alpha: float = 0.45,
    tversky_beta: float = 0.55,
    augment: bool = True,
) -> tuple[float, int, bool]:
    model.train()
    order = rng.permutation(len(train_samples))
    optimizer.zero_grad(set_to_none=True)
    pending = 0
    epoch_loss_sum = 0.0
    epoch_batches = 0
    stop_early = False
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = [
            augment_training_sample(train_samples[int(index)], rng)
            if augment
            else train_samples[int(index)]
            for index in indices
        ]
        terrain, fg_mask, class_mask, aerial = _collate_samples(batch, device)
        output = model(terrain, aerial)
        loss = proposer_loss(
            output.fg_logits,
            output.class_logits,
            fg_mask,
            class_mask,
            pos_weight=pos_weight,
            neg_peak_weight=neg_peak_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
        )
        (loss / grad_accum_steps).backward()
        pending += 1
        epoch_loss_sum += float(loss.detach().item())
        epoch_batches += 1
        if pending == grad_accum_steps:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            global_steps += 1
            if max_steps is not None and global_steps >= max_steps:
                stop_early = True
                break
    if pending > 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_steps += 1
    return epoch_loss_sum / max(1, epoch_batches), global_steps, stop_early


def train_proposer(
    model: DualStreamProposer,
    train_samples: Sequence[SiteTileSample],
    val_samples: Sequence[SiteTileSample],
    *,
    epochs: int = 1,
    batch_size: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_accum_steps: int = 1,
    device: str | torch.device | None = None,
    seed: int = 0,
    max_steps: int | None = None,
    pos_weight: float = 3.5,
    neg_peak_weight: float = 0.45,
    tversky_alpha: float = 0.45,
    tversky_beta: float = 0.55,
    save_path: str | Path | None = None,
    augment: bool = True,
) -> dict[str, float]:
    """Run the site-disjoint local proposer training loop and restore the best-val state."""
    _validate_train_args(
        train_samples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
    )
    assert_site_disjoint(train_samples, val_samples)
    resolved_device = device if isinstance(device, torch.device) else resolve_device(device)
    model.to(resolved_device)
    rng = np.random.default_rng(seed)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=lr * 0.05,
    )
    best_val_loss = math.inf
    best_state: dict[str, Tensor] | None = None
    final_train_loss = math.inf
    global_steps = 0
    for _ in range(epochs):
        final_train_loss, global_steps, stop_early = _train_one_epoch(
            model,
            optimizer,
            train_samples,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            device=resolved_device,
            rng=rng,
            max_steps=max_steps,
            global_steps=global_steps,
            pos_weight=pos_weight,
            neg_peak_weight=neg_peak_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            augment=augment,
        )
        val_loss = (
            _evaluate_loss(
                model,
                val_samples,
                resolved_device,
                batch_size=batch_size,
                pos_weight=pos_weight,
                neg_peak_weight=neg_peak_weight,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta,
            )
            if val_samples
            else final_train_loss
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
        scheduler.step()
        if stop_early or (max_steps is not None and global_steps >= max_steps):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state if best_state is not None else model.state_dict(), target)
    final_val_loss = best_val_loss if val_samples else final_train_loss
    return {
        "train_loss": float(final_train_loss),
        "val_loss": float(final_val_loss),
        "best_val_loss": float(best_val_loss),
        "steps": float(global_steps),
        "epochs": float(epochs),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
    }
