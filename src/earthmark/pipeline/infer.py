"""Inference helpers: SSL weight loading, hard negatives, planted/eval adapters, VLM SFT."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import torch
from pyproj import Transformer
from shapely.geometry import Point
from torch import Tensor, nn

from earthmark.arrays import fill_nonfinite_nearest
from earthmark.critic import (
    HYPOTHESIS_NAMES,
    CriticVerdict,
    LocalVLMCritic,
    export_mlx_vlm_sft_dataset,
    render_six_panel_plate,
)
from earthmark.eval import DetectionItem, ReferenceItem, evaluate_site_detections
from earthmark.evidence import EvidenceLedger, EvidenceRecord, export_public_catalog
from earthmark.hashing import sha256_bytes, sha256_file
from earthmark.jsonio import read_json, write_json
from earthmark.models import (
    CLASS_NAMES,
    DualStreamProposer,
    HardNegativeBank,
    ProposerBox,
    SiteTileSample,
    TopographyMatchedSampler,
    assert_site_disjoint,
    decode_enclosures,
    resolve_device,
    train_proposer,
)
from earthmark.sources import VetoLayers, load_veto_layers_from_dir
from earthmark.terrain import (
    FeatureKind,
    FixedMetricConfig,
    derive_fixed_metric_stack,
    generate_synthetic_hill_dem,
    inject_planted_features,
    measure_candidate_sections,
    render_chiba_red_relief,
    render_multi_hillshade,
    topographic_openness_and_svf,
)
from earthmark.vetoes import VetoDecision, VetoStack

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from earthmark.critic.hypotheses import HypothesisName
    from earthmark.critic.vlm import CriticBackend
    from earthmark.terrain import CrossSectionReport, PlantedFeature

logger = logging.getLogger(__name__)

type BoxPx = tuple[float, float, float, float]
type DetectorFn = Callable[[np.ndarray, Sequence[np.ndarray], float], list[BoxPx]]
type Bounds32612 = tuple[float, float, float, float]
type HypothesisScores = dict[str, float]

STACK_BAND_COUNT: Final = 8
PREVIEW_PLATE_LRM_BAND: Final = 1
ENCLOSURE_CLASS_NAMES: frozenset[str] = frozenset({"stone_ring", "rectangular_compound"})
DEFAULT_TTA: Final = True
DEFAULT_TERRAIN_FLOOR_WEIGHT: Final = 0.75
DEFAULT_CRITIC_PROB_THRESHOLD: Final = 0.55

_PREFIXES: Final = ("model.", "module.", "student.", "terrain_encoder.")
CRITIC_BACKENDS: Final = frozenset({"none", "auto", "mlx", "ollama"})
_PLANTED_CLASS_BY_KIND: Final = {
    FeatureKind.STONE_RING: "enclosure",
    FeatureKind.RECTANGULAR_COMPOUND: "compound",
    FeatureKind.MOUND: "mound",
    FeatureKind.LINEAR_CANAL: "linear_earthwork",
}
_NEGATIVE_MODERN_TOKENS: Final = (
    "mine",
    "mining",
    "quarry",
    "ranch",
    "urban",
    "modern",
    "ag_",
    "earthwork",
)
_NEGATIVE_WATER_TOKENS: Final = (
    "canyon",
    "drainage",
    "water",
    "wash",
    "gully",
    "river",
    "hydrolog",
)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def _load_checkpoint_tensors(checkpoint_path: Path) -> dict[str, Tensor]:
    path = Path(checkpoint_path)
    if not path.is_file():
        msg = f"checkpoint not found: {path}"
        raise FileNotFoundError(msg)
    loaded: object = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        msg = f"checkpoint {path} does not contain a state dict"
        raise TypeError(msg)
    mapping = cast("dict[object, object]", loaded)
    nested = mapping.get("state_dict", mapping.get("model"))
    if isinstance(nested, dict):
        mapping = cast("dict[object, object]", nested)
    tensors: dict[str, Tensor] = {
        key: value
        for key, value in mapping.items()
        if isinstance(key, str) and isinstance(value, Tensor)
    }
    if not tensors:
        msg = f"checkpoint {path} contains no tensor entries"
        raise ValueError(msg)
    return tensors


def _strip_key_variants(key: str) -> list[str]:
    variants = [key]
    current = key
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if current.startswith(prefix):
                current = current.removeprefix(prefix)
                variants.append(current)
                changed = True
                break
    return variants


def _load_matching_tensors(
    model: nn.Module,
    source: Mapping[str, Tensor],
    *,
    label: str,
    checkpoint_path: Path,
) -> int:
    target = model.state_dict()
    lookup: dict[str, Tensor] = {}
    for key in sorted(source):
        tensor = source[key]
        for variant in _strip_key_variants(key):
            lookup.setdefault(variant, tensor)
    updated: dict[str, Tensor] = {}
    for key, current in target.items():
        candidate = lookup.get(key)
        if candidate is not None and tuple(candidate.shape) == tuple(current.shape):
            updated[key] = candidate
    if not updated:
        msg = f"no {label} weights matched in {checkpoint_path}"
        raise ValueError(msg)
    model.load_state_dict(updated, strict=False)
    return len(updated)


def _has_aerial_keys(tensors: Mapping[str, Tensor]) -> bool:
    return any(
        variant.startswith("aerial_encoder.")
        for key in tensors
        for variant in _strip_key_variants(key)
    )


def _load_proposer_model(
    checkpoint_path: Path,
    *,
    backbone: str,
    aerial_backbone: str | None,
    hidden_dim: int,
    device: str | torch.device | None,
) -> tuple[DualStreamProposer, torch.device, str | None]:
    path = Path(checkpoint_path)
    tensors = _load_checkpoint_tensors(path)
    effective_aerial = (
        aerial_backbone if aerial_backbone is not None and _has_aerial_keys(tensors) else None
    )
    resolved_device = (
        device
        if isinstance(device, torch.device)
        else resolve_device(None if device is None else str(device))
    )
    model = DualStreamProposer(
        terrain_backbone=backbone,
        aerial_backbone=effective_aerial,
        pretrained=False,
        hidden_dim=hidden_dim,
    )
    _load_matching_tensors(
        model,
        tensors,
        label="proposer",
        checkpoint_path=path,
    )
    model.to(resolved_device)
    model.eval()
    return model, resolved_device, effective_aerial


def load_ssl_encoder_weights(proposer: DualStreamProposer, checkpoint_path: Path) -> int:
    """Load DINO-CV student encoder weights into ``proposer.terrain_encoder``.

    Returns the number of matched tensors and raises when nothing matches.
    """
    source = _load_checkpoint_tensors(checkpoint_path)
    return _load_matching_tensors(
        proposer.terrain_encoder,
        source,
        label="SSL terrain encoder",
        checkpoint_path=Path(checkpoint_path),
    )


# ---------------------------------------------------------------------------
# Proposer inference helpers
# ---------------------------------------------------------------------------


def _array_to_tensor(value: object, *, dtype: torch.dtype = torch.float32) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().to(dtype=dtype)
    array = np.ascontiguousarray(np.asarray(cast("Any", value), dtype=np.float32))
    return torch.as_tensor(array, dtype=dtype)


def _stack_to_tensor(stack: Sequence[np.ndarray] | np.ndarray) -> Tensor:
    array = np.asarray(stack, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] != STACK_BAND_COUNT:
        msg = f"terrain stack must have {STACK_BAND_COUNT} bands, got shape {array.shape}"
        raise ValueError(msg)
    return torch.from_numpy(np.ascontiguousarray(array))


def _average_d4_predictions(
    model: DualStreamProposer,
    terrain_batch: Tensor,
    aerial_batch: Tensor | None,
    *,
    tta: bool,
) -> tuple[Tensor, Tensor]:
    """Run one or four D4-rotated passes and average probabilities in tile orientation."""
    rotations = 4 if tta else 1
    fg_sum: Tensor | None = None
    class_sum: Tensor | None = None
    with torch.no_grad():
        for k in range(rotations):
            if k == 0:
                terrain_in = terrain_batch
                aerial_in = aerial_batch
            else:
                terrain_in = torch.rot90(terrain_batch, k, dims=(-2, -1)).contiguous()
                aerial_in = (
                    None
                    if aerial_batch is None
                    else torch.rot90(aerial_batch, k, dims=(-2, -1)).contiguous()
                )
            output = model(terrain_in, aerial_in)
            fg_probability: Tensor = torch.sigmoid(output.fg_logits)[:, 0].detach().cpu()
            class_logits: Tensor = cast(
                "Tensor",
                output.class_logits.detach().cpu(),
            )
            del output
            if k != 0:
                fg_probability = torch.rot90(fg_probability, -k, dims=(-2, -1))
                class_logits = torch.rot90(class_logits, -k, dims=(-2, -1))
            fg_sum = fg_probability if fg_sum is None else fg_sum + fg_probability
            class_sum = class_logits if class_sum is None else class_sum + class_logits
            del terrain_in, aerial_in, fg_probability, class_logits
    assert fg_sum is not None
    assert class_sum is not None
    return fg_sum / rotations, class_sum / rotations


def _predict_tile_boxes(
    model: DualStreamProposer,
    terrain: Tensor,
    aerial: Tensor | None,
    *,
    resolution_m: float,
    score_threshold: float,
    device: torch.device,
    tta: bool = DEFAULT_TTA,
    terrain_floor_weight: float = DEFAULT_TERRAIN_FLOOR_WEIGHT,
) -> list[ProposerBox]:
    if not 0.0 <= terrain_floor_weight <= 1.0:
        msg = f"terrain_floor_weight must lie in [0, 1], got {terrain_floor_weight}"
        raise ValueError(msg)
    model.to(device)
    model.eval()
    terrain_batch = terrain.to(device=device, dtype=torch.float32)
    if terrain_batch.ndim == 3:
        terrain_batch = terrain_batch.unsqueeze(0)
    aerial_batch: Tensor | None = None
    if aerial is not None:
        aerial_batch = aerial.to(device=device, dtype=torch.float32)
        if aerial_batch.ndim == 3:
            aerial_batch = aerial_batch.unsqueeze(0)
    fg_batch, class_batch = _average_d4_predictions(
        model,
        terrain_batch,
        aerial_batch,
        tta=tta,
    )
    if aerial_batch is not None and terrain_floor_weight > 0.0:
        terrain_fg_batch, _ = _average_d4_predictions(
            model,
            terrain_batch,
            None,
            tta=tta,
        )
        fg_batch = torch.maximum(fg_batch, terrain_floor_weight * terrain_fg_batch)
    return decode_enclosures(
        fg_batch[0],
        class_batch[0],
        resolution_m=resolution_m,
        threshold=score_threshold,
    )


def build_proposer_detector(
    checkpoint_path: Path,
    *,
    backbone: str = "convnext_small",
    aerial_backbone: str | None = "resnet18",
    hidden_dim: int = 128,
    device: str | torch.device | None = "auto",
    score_threshold: float = 0.35,
) -> DetectorFn:
    """Build a ``detector_fn(dem, stack, resolution_m) -> list[BoxPx]`` for planted tiles."""
    if not 0.0 <= score_threshold <= 1.0:
        msg = f"score_threshold must lie in [0, 1], got {score_threshold}"
        raise ValueError(msg)
    model, resolved_device, _effective_aerial = _load_proposer_model(
        Path(checkpoint_path),
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        device=device,
    )

    def detector(_dem: np.ndarray, stack: Sequence[np.ndarray], resolution_m: float) -> list[BoxPx]:
        terrain = _stack_to_tensor(stack)
        boxes = _predict_tile_boxes(
            model,
            terrain,
            None,
            resolution_m=resolution_m,
            score_threshold=score_threshold,
            device=resolved_device,
        )
        return [(box.bbox_yx[1], box.bbox_yx[0], box.bbox_yx[3], box.bbox_yx[2]) for box in boxes]

    return detector


# ---------------------------------------------------------------------------
# Hard-negative mining and fine-tuning
# ---------------------------------------------------------------------------


def _sample_aerial_tensor(sample: SiteTileSample) -> Tensor | None:
    if sample.aerial is None:
        return None
    return _array_to_tensor(sample.aerial)


def _mine_false_positives(
    model: DualStreamProposer,
    negatives: Sequence[SiteTileSample],
    *,
    device: torch.device,
    score_threshold: float,
    max_keep: int,
    round_index: int,
) -> list[SiteTileSample]:
    if max_keep <= 0:
        return []
    model.to(device)
    model.eval()
    mined: list[tuple[float, str, SiteTileSample]] = []
    with torch.no_grad():
        for sample in negatives:
            terrain = _array_to_tensor(sample.terrain).unsqueeze(0).to(device=device)
            aerial = _sample_aerial_tensor(sample)
            aerial_batch = None if aerial is None else aerial.unsqueeze(0).to(device=device)
            output = model(terrain, aerial_batch)
            probability = (
                torch.sigmoid(output.fg_logits)[0, 0].detach().cpu().numpy().astype(np.float64)
            )
            mask = (probability >= score_threshold).astype(np.float32)
            area_px = float(mask.sum())
            if area_px <= 0.0:
                continue
            class_logits = output.class_logits[0].detach().cpu().numpy()
            class_indices = np.argmax(class_logits, axis=0).astype(np.int64)
            class_mask = np.where(mask > 0.5, class_indices, 0).astype(np.int64)
            mined_sample = replace(
                sample,
                sample_id=f"{sample.sample_id}__hard_r{round_index}_{len(mined):02d}",
                fg_mask=mask,
                class_mask=class_mask,
                is_positive=False,
            )
            score = area_px * float(np.max(probability))
            mined.append((score, mined_sample.sample_id, mined_sample))
    mined.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in mined[:max_keep]]


def _zero_mask_copy(sample: SiteTileSample, *, suffix: str) -> SiteTileSample:
    fg_mask = sample.fg_mask
    if isinstance(fg_mask, Tensor):
        zero_fg: NDArray[np.float32] | Tensor = torch.zeros_like(fg_mask)
    else:
        zero_fg = np.zeros(np.asarray(fg_mask).shape, dtype=np.float32)
    class_mask = sample.class_mask
    if isinstance(class_mask, Tensor):
        zero_class: NDArray[np.int64] | Tensor = torch.zeros_like(class_mask)
    else:
        zero_class = np.zeros(np.asarray(class_mask).shape, dtype=np.int64)
    return replace(
        sample,
        sample_id=f"{sample.sample_id}__{suffix}",
        fg_mask=zero_fg,
        class_mask=zero_class,
        is_positive=False,
    )


def _dedupe_samples(samples: Sequence[SiteTileSample]) -> list[SiteTileSample]:
    seen: set[str] = set()
    unique: list[SiteTileSample] = []
    for sample in samples:
        if sample.sample_id in seen:
            continue
        seen.add(sample.sample_id)
        unique.append(sample)
    return unique


def mine_hard_negatives_and_finetune(
    model: DualStreamProposer,
    train_samples: Sequence[SiteTileSample],
    val_samples: Sequence[SiteTileSample],
    *,
    rounds: int = 1,
    epochs: int = 1,
    batch_size: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_accum_steps: int = 1,
    device: str | torch.device | None = None,
    seed: int = 0,
    score_threshold: float = 0.35,
    max_hard_negatives: int = 8,
    max_steps: int | None = None,
    save_path: str | Path | None = None,
) -> dict[str, float]:
    """Mine false positives into a bank and fine-tune with matched plus hard negatives."""
    if rounds < 0:
        msg = f"rounds must be non-negative, got {rounds}"
        raise ValueError(msg)
    if not 0.0 <= score_threshold <= 1.0:
        msg = f"score_threshold must lie in [0, 1], got {score_threshold}"
        raise ValueError(msg)
    resolved_device = device if isinstance(device, torch.device) else resolve_device(device)
    if rounds == 0:
        metrics = train_proposer(
            model,
            train_samples,
            val_samples,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_accum_steps=grad_accum_steps,
            device=resolved_device,
            seed=seed,
            max_steps=max_steps,
            save_path=save_path,
        )
        metrics["hard_negatives"] = 0.0
        metrics["rounds"] = 0.0
        return metrics
    bank = HardNegativeBank(seed=seed)
    metrics: dict[str, float] = {}
    for round_index in range(rounds):
        positives = [sample for sample in train_samples if sample.is_positive]
        negatives = [sample for sample in train_samples if not sample.is_positive]
        mined = _mine_false_positives(
            model,
            negatives,
            device=resolved_device,
            score_threshold=score_threshold,
            max_keep=max_hard_negatives,
            round_index=round_index,
        )
        bank.extend(mined)
        rng = np.random.default_rng(seed + round_index)
        hard_drawn = bank.draw_wide_area(min(len(bank), max_hard_negatives), rng=rng)
        if not hard_drawn and len(bank) > 0:
            hard_drawn = bank.draw(min(len(bank), max_hard_negatives), rng=rng)
        hard_training = [
            _zero_mask_copy(sample, suffix=f"hn{round_index}_{index:02d}")
            for index, sample in enumerate(hard_drawn)
        ]
        drawn: list[SiteTileSample] = []
        if positives and negatives:
            sampler = TopographyMatchedSampler(
                positives,
                negatives,
                n_bins=4,
                seed=seed + round_index,
            )
            drawn = sampler.draw_negatives(max(len(positives), len(negatives)))
        elif negatives:
            drawn = list(negatives)
        mixed = _dedupe_samples([*positives, *drawn, *hard_training])
        if not mixed:
            msg = "no training samples available after hard-negative mixing"
            raise ValueError(msg)
        metrics = train_proposer(
            model,
            mixed,
            val_samples,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_accum_steps=grad_accum_steps,
            device=resolved_device,
            seed=seed + round_index,
            max_steps=max_steps,
            save_path=save_path,
        )
    metrics["hard_negatives"] = float(len(bank))
    metrics["rounds"] = float(rounds)
    return metrics


# ---------------------------------------------------------------------------
# Shared plate rendering / manifest helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CrossSectionView:
    """Float64 view over a cross-section report for the six-panel plate."""

    distances_m: NDArray[np.float64]
    spokes_detrended_m: NDArray[np.float64]
    max_delta_z_m: float
    closure_ratio: float


def _fill_nonfinite_array(values: object) -> NDArray[np.float64]:
    return fill_nonfinite_nearest(cast("Any", values), context="array")


def _planted_feature_class_index(kind: FeatureKind) -> int:
    class_name = _PLANTED_CLASS_BY_KIND.get(kind)
    if class_name is None:
        msg = f"unsupported planted positive feature kind: {kind!r}"
        raise ValueError(msg)
    return CLASS_NAMES.index(class_name)


def _planted_feature_mask(
    feature: PlantedFeature,
    *,
    rows: NDArray[np.float64],
    cols: NDArray[np.float64],
    resolution_m: float,
) -> NDArray[np.bool_]:
    center_row, center_col = feature.center_yx
    x_m = (cols - center_col) * resolution_m
    y_m = (rows - center_row) * resolution_m
    azimuth_rad = math.radians(feature.azimuth_deg)
    cos_a = math.cos(azimuth_rad)
    sin_a = math.sin(azimuth_rad)
    x_rot = cos_a * x_m + sin_a * y_m
    y_rot = -sin_a * x_m + cos_a * y_m
    extent_m = float(feature.half_extent_m)
    kind = feature.kind
    if kind is FeatureKind.STONE_RING:
        radius = np.hypot(x_rot, y_rot)
        return np.asarray((radius <= 0.95 * extent_m) & (radius >= 0.5 * extent_m))
    if kind is FeatureKind.RECTANGULAR_COMPOUND:
        return np.asarray((np.abs(x_rot) <= 0.75 * extent_m) & (np.abs(y_rot) <= 0.6 * extent_m))
    if kind is FeatureKind.MOUND:
        return np.asarray(np.hypot(x_rot, y_rot) <= 0.9 * extent_m)
    if kind is FeatureKind.LINEAR_CANAL:
        half_width_m = max(1.5 * resolution_m, 0.15 * extent_m)
        return np.asarray((np.abs(x_rot) <= 0.95 * extent_m) & (np.abs(y_rot) <= half_width_m))
    msg = f"unsupported planted positive feature kind: {kind!r}"
    raise ValueError(msg)


def _rasterize_planted_masks(
    features: Sequence[PlantedFeature],
    *,
    shape: tuple[int, int],
    resolution_m: float,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    height, width = shape
    fg_mask = np.zeros((height, width), dtype=np.float32)
    class_mask = np.zeros((height, width), dtype=np.int64)
    for feature in features:
        if not feature.is_positive:
            continue
        class_index = _planted_feature_class_index(feature.kind)
        center_row, center_col = feature.center_yx
        half_px = math.ceil(feature.half_extent_m / resolution_m) + 1
        row_start = max(0, math.floor(center_row) - half_px)
        row_stop = min(height, math.ceil(center_row) + half_px + 1)
        col_start = max(0, math.floor(center_col) - half_px)
        col_stop = min(width, math.ceil(center_col) + half_px + 1)
        if row_start >= row_stop or col_start >= col_stop:
            continue
        rows = np.arange(row_start, row_stop, dtype=np.float64)[:, None]
        cols = np.arange(col_start, col_stop, dtype=np.float64)[None, :]
        mask = _planted_feature_mask(
            feature,
            rows=rows,
            cols=cols,
            resolution_m=resolution_m,
        )
        fg_mask[row_start:row_stop, col_start:col_stop][mask] = 1.0
        class_mask[row_start:row_stop, col_start:col_stop][mask] = class_index
    return fg_mask, class_mask


def _planted_aug_sample(
    *,
    sample_id: str,
    observed_dem: NDArray[np.float32] | NDArray[np.float64],
    support: NDArray[np.float32] | None,
    features: Sequence[PlantedFeature],
    resolution_m: float,
    is_positive: bool,
) -> SiteTileSample:
    stack = derive_fixed_metric_stack(
        observed_dem,
        resolution_m,
        support_pts_m2=support,
    )
    shape = (int(stack.shape[1]), int(stack.shape[2]))
    fg_mask, class_mask = _rasterize_planted_masks(
        features,
        shape=shape,
        resolution_m=resolution_m,
    )
    finite_dem = _fill_nonfinite_array(observed_dem)
    cfg = FixedMetricConfig()
    mean_slope_deg = float(np.mean(np.asarray(stack[6], dtype=np.float64) * cfg.slope_max_deg))
    curvature = np.gradient(np.gradient(finite_dem, resolution_m, axis=0), resolution_m, axis=0)
    return SiteTileSample(
        sample_id=sample_id,
        site_id=sample_id,
        terrain=np.asarray(stack, dtype=np.float32),
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=mean_slope_deg,
        mean_elevation_m=float(np.mean(finite_dem)),
        curvature_std=float(np.std(curvature)),
        is_positive=is_positive,
        aerial=None,
    )


def _planted_crop_origin(
    *,
    full_size: int,
    size: int,
    center_yx: tuple[float, float] | None,
    jitter: tuple[int, int],
) -> tuple[int, int]:
    max_origin = full_size - size
    if center_yx is None:
        return ((max_origin // 2), (max_origin // 2))
    row_origin = round(center_yx[0]) - size // 2 + jitter[0]
    col_origin = round(center_yx[1]) - size // 2 + jitter[1]
    return (
        min(max(row_origin, 0), max_origin),
        min(max(col_origin, 0), max_origin),
    )


def _shift_planted_features(
    features: Sequence[PlantedFeature],
    *,
    y0: int,
    x0: int,
    size: int,
) -> list[PlantedFeature]:
    shifted: list[PlantedFeature] = []
    for feature in features:
        center_row = feature.center_yx[0] - y0
        center_col = feature.center_yx[1] - x0
        if 0.0 <= center_row < size and 0.0 <= center_col < size:
            shifted.append(replace(feature, center_yx=(center_row, center_col)))
    return shifted


def _planted_crop_jitter(*, seed: int, index: int, size: int) -> tuple[int, int]:
    rng = np.random.default_rng(seed + index * 7919 + 13)
    limit = size // 6
    return (
        int(rng.integers(-limit, limit + 1)),
        int(rng.integers(-limit, limit + 1)),
    )


def build_planted_aug_samples(
    count: int,
    *,
    size: int = 256,
    resolution_m: float = 0.5,
    seed: int = 42,
) -> list[SiteTileSample]:
    """Generate terrain-only planted augmentation samples with localized masks.

    Produces ``count`` positive tiles (all four positive earthwork kinds plus
    decoys, density stratum ``>=5``) and ``count // 3`` negative tiles
    (alternating decoy-only and bare gentle-hill terrain). ``aerial`` is
    always ``None`` so terrain-only robustness is reinforced.

    Odd positive indices plant features on a full-scale ``>= 512`` tile and crop
    a ``size`` window centered on the cycling positive feature, matching the
    physical extents used by ``planted-bench``. Even indices stay compact.
    Decoy-only negatives alternate compact (``index % 4 == 0``) and full-scale
    cropped around a decoy (``index % 4 == 2``).
    """
    if count < 0:
        msg = f"count must be non-negative, got {count}"
        raise ValueError(msg)
    if size < 8:
        msg = f"size must be at least 8, got {size}"
        raise ValueError(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolution_m}"
        raise ValueError(msg)
    full_size = max(size * 2, 512)
    samples: list[SiteTileSample] = []
    for index in range(count):
        features: Sequence[PlantedFeature]
        if index % 2 == 0:
            base_dem = generate_synthetic_hill_dem(
                size=size,
                resolution_m=resolution_m,
                seed=seed + index,
                relief_m=1.0,
            )
            tile = inject_planted_features(
                base_dem,
                tile_id=f"planted_aug_{index:03d}",
                resolution_m=resolution_m,
                density_stratum=">=5",
                seed=seed + index,
            )
            observed_dem = tile.dem_observed
            support = tile.support_pts_m2
            features = tile.features
        else:
            base_dem = generate_synthetic_hill_dem(
                size=full_size,
                resolution_m=resolution_m,
                seed=seed + index,
                relief_m=1.0,
            )
            tile = inject_planted_features(
                base_dem,
                tile_id=f"planted_aug_{index:03d}",
                resolution_m=resolution_m,
                density_stratum=">=5",
                seed=seed + index,
            )
            positives = [feature for feature in tile.features if feature.is_positive]
            target = positives[(index // 2) % len(positives)] if positives else None
            y0, x0 = _planted_crop_origin(
                full_size=full_size,
                size=size,
                center_yx=target.center_yx if target is not None else None,
                jitter=_planted_crop_jitter(seed=seed, index=index, size=size),
            )
            observed_dem = tile.dem_observed[y0 : y0 + size, x0 : x0 + size]
            support = tile.support_pts_m2[y0 : y0 + size, x0 : x0 + size]
            features = _shift_planted_features(tile.features, y0=y0, x0=x0, size=size)
        samples.append(
            _planted_aug_sample(
                sample_id=f"planted_aug_{index:03d}",
                observed_dem=observed_dem,
                support=support,
                features=features,
                resolution_m=resolution_m,
                is_positive=True,
            )
        )
    negative_seed_offset = 10_000
    for index in range(count // 3):
        base_size = full_size if index % 4 == 2 else size
        base_dem = generate_synthetic_hill_dem(
            size=base_size,
            resolution_m=resolution_m,
            seed=seed + negative_seed_offset + index,
            relief_m=1.0,
        )
        if index % 2 == 0:
            tile = inject_planted_features(
                base_dem,
                tile_id=f"planted_aug_neg_{index:03d}",
                resolution_m=resolution_m,
                density_stratum=">=5",
                positive_kinds=(),
                seed=seed + negative_seed_offset + index,
            )
            if index % 4 == 2:
                decoys = list(tile.features)
                target = decoys[(index // 4) % len(decoys)] if decoys else None
                y0, x0 = _planted_crop_origin(
                    full_size=full_size,
                    size=size,
                    center_yx=target.center_yx if target is not None else None,
                    jitter=_planted_crop_jitter(
                        seed=seed + negative_seed_offset,
                        index=index,
                        size=size,
                    ),
                )
                observed_dem = tile.dem_observed[y0 : y0 + size, x0 : x0 + size]
                support = tile.support_pts_m2[y0 : y0 + size, x0 : x0 + size]
                features = _shift_planted_features(tile.features, y0=y0, x0=x0, size=size)
            else:
                observed_dem = tile.dem_observed
                support = tile.support_pts_m2
                features = tile.features
        else:
            observed_dem = base_dem
            support = None
            features = ()
        samples.append(
            _planted_aug_sample(
                sample_id=f"planted_aug_neg_{index:03d}",
                observed_dem=observed_dem,
                support=support,
                features=features,
                resolution_m=resolution_m,
                is_positive=False,
            )
        )
    return samples


def safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_." else "_" for character in value
    )


def render_plate(
    *,
    dem: NDArray[np.float64],
    stack: NDArray[np.float32],
    support: NDArray[np.float64] | None,
    aerial: NDArray[np.float32] | None,
    resolution_m: float,
    candidate_bbox_yx: BoxPx | None,
    title: str,
    plate_path: Path,
    section: CrossSectionReport,
) -> NDArray[np.uint8]:
    report = section
    pos, neg, _ = topographic_openness_and_svf(dem, resolution_m)
    cfg = FixedMetricConfig()
    slope_deg = np.asarray(stack[6], dtype=np.float64) * cfg.slope_max_deg
    red_relief = render_chiba_red_relief(pos, neg, slope_deg, slope_max_deg=cfg.slope_max_deg)
    hillshade = render_multi_hillshade(dem, resolution_m)
    naip_rgb: NDArray[np.float32] | None = None
    if aerial is not None and tuple(np.asarray(aerial).shape[-2:]) == tuple(dem.shape):
        naip_rgb = np.moveaxis(np.asarray(aerial, dtype=np.float32), 0, -1)
    view = _CrossSectionView(
        distances_m=np.asarray(report.distances_m, dtype=np.float64),
        spokes_detrended_m=np.asarray(report.spokes_detrended_m, dtype=np.float64),
        max_delta_z_m=float(report.max_delta_z_m),
        closure_ratio=float(report.closure_ratio),
    )
    return render_six_panel_plate(
        dem,
        {"lrm": np.asarray(stack[PREVIEW_PLATE_LRM_BAND], dtype=np.float64)},
        view,
        naip_rgb=naip_rgb,
        support_pts_m2=support,
        red_relief=red_relief,
        hillshade=hillshade,
        resolution_m=resolution_m,
        title=title,
        candidate_bbox_yx=candidate_bbox_yx,
        out_path=plate_path,
    )


def _entry_path(mapping: Mapping[str, object], key: str, base: Path) -> Path | None:
    raw = mapping.get(key)
    if not isinstance(raw, str) or not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate


def _existing_entry_path(mapping: Mapping[str, object], key: str, base: Path) -> Path | None:
    path = _entry_path(mapping, key, base)
    if path is None or not path.is_file():
        return None
    return path


def _load_npy_array(path: Path) -> NDArray[np.generic]:
    return cast("NDArray[np.generic]", np.load(path, allow_pickle=False))


def _json_object(value: object, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        msg = f"{context} must be a JSON object"
        raise TypeError(msg)
    return cast("dict[str, Any]", cast("Any", value))


def _json_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        msg = f"{context} must be a JSON list"
        raise TypeError(msg)
    return cast("list[object]", cast("Any", value))


def _entry_notes(mapping: Mapping[str, object]) -> str:
    raw = mapping.get("notes")
    return raw if isinstance(raw, str) else ""


def _entry_positive(mapping: Mapping[str, object]) -> bool:
    raw = mapping.get("is_positive")
    if isinstance(raw, bool):
        return raw
    references = mapping.get("references")
    if isinstance(references, list) and len(cast("list[object]", references)) > 0:
        return True
    role = mapping.get("role")
    return isinstance(role, str) and role in {"train", "val", "test"}


def _manifest_entry_mapping(entry: object, *, context: str) -> dict[str, object]:
    return dict(_json_object(entry, context=context))


def _train_manifest_entries(path: Path) -> tuple[list[dict[str, object]], Path]:
    if not path.is_file():
        msg = f"train manifest not found: {path}"
        raise FileNotFoundError(msg)
    payload = read_json(path)
    entries: list[dict[str, object]] = []
    if isinstance(payload, dict):
        mapping = _json_object(payload, context="train manifest")
        for split in ("train", "val"):
            raw_entries = _json_list(mapping.get(split, []), context=f"train manifest {split!r}")
            for index, entry in enumerate(raw_entries):
                item = _manifest_entry_mapping(entry, context=f"{split} entry {index}")
                item.setdefault("role", split)
                entries.append(item)
    elif isinstance(payload, list):
        for index, entry in enumerate(_json_list(payload, context="train manifest")):
            entries.append(_manifest_entry_mapping(entry, context=f"manifest entry {index}"))
    else:
        msg = "train manifest must be a JSON object or list"
        raise TypeError(msg)
    return entries, path.parent


def _manifest_str(mapping: Mapping[str, object], key: str, *, default: str) -> str:
    raw = mapping.get(key)
    if isinstance(raw, str) and raw:
        return raw
    return default


def _manifest_float(mapping: Mapping[str, object], key: str, *, default: float) -> float:
    raw = mapping.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        msg = f"{key!r} must be a finite number"
        raise TypeError(msg)
    value = float(raw)
    if not math.isfinite(value):
        msg = f"{key!r} must be a finite number"
        raise ValueError(msg)
    return value


def _manifest_bool(mapping: Mapping[str, object], key: str, *, default: bool) -> bool:
    raw = mapping.get(key)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        msg = f"{key!r} must be a boolean"
        raise TypeError(msg)
    return raw


def _load_training_manifest_terrain(
    mapping: Mapping[str, object],
    *,
    base: Path,
    sample_id: str,
) -> NDArray[np.float32]:
    terrain_path = _existing_entry_path(mapping, "terrain", base)
    if terrain_path is not None:
        terrain = np.asarray(_load_npy_array(terrain_path), dtype=np.float32)
        if terrain.ndim != 3 or terrain.shape[0] != STACK_BAND_COUNT:
            msg = (
                f"manifest sample {sample_id!r} terrain must be "
                f"({STACK_BAND_COUNT}, H, W), got {terrain.shape}"
            )
            raise ValueError(msg)
        if not bool(np.isfinite(terrain).all()):
            msg = f"manifest sample {sample_id!r} terrain must contain finite values"
            raise ValueError(msg)
        return terrain
    dem_path = _existing_entry_path(mapping, "dem", base)
    if dem_path is None:
        msg = f"manifest sample {sample_id!r} requires an existing 'terrain' .npy path"
        raise FileNotFoundError(msg)
    dem = _fill_nonfinite_array(_load_npy_array(dem_path))
    resolution_m = _manifest_float(mapping, "resolution_m", default=0.5)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"manifest sample {sample_id!r} resolution_m must be positive"
        raise ValueError(msg)
    support_path = _existing_entry_path(mapping, "support", base)
    support: NDArray[np.float64] | None = None
    if support_path is not None:
        support = np.asarray(_load_npy_array(support_path), dtype=np.float64)
    return np.asarray(
        derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=support),
        dtype=np.float32,
    )


def _load_training_manifest_sample(
    entry: object,
    *,
    base: Path,
    index: int,
) -> SiteTileSample:
    mapping = _json_object(entry, context=f"manifest sample {index}")
    sample_id = _manifest_str(mapping, "sample_id", default=f"sample_{index:03d}")
    site_id = _manifest_str(mapping, "site_id", default=f"site_{index:03d}")
    terrain = _load_training_manifest_terrain(mapping, base=base, sample_id=sample_id)
    height, width = int(terrain.shape[1]), int(terrain.shape[2])
    fg_mask: NDArray[np.float32] = np.zeros((height, width), dtype=np.float32)
    fg_path = _existing_entry_path(mapping, "fg_mask", base)
    if fg_path is not None:
        fg_raw = np.asarray(_load_npy_array(fg_path), dtype=np.float32)
        if fg_raw.shape not in {(height, width), (1, height, width)}:
            msg = (
                f"manifest sample {sample_id!r} fg_mask shape {fg_raw.shape} "
                f"does not match terrain {(height, width)}"
            )
            raise ValueError(msg)
        fg_mask = fg_raw
    class_mask: NDArray[np.int64] = np.zeros((height, width), dtype=np.int64)
    class_path = _existing_entry_path(mapping, "class_mask", base)
    if class_path is not None:
        class_raw = np.asarray(_load_npy_array(class_path), dtype=np.int64)
        if class_raw.shape not in {(height, width), (1, height, width)}:
            msg = (
                f"manifest sample {sample_id!r} class_mask shape {class_raw.shape} "
                f"does not match terrain {(height, width)}"
            )
            raise ValueError(msg)
        class_mask = class_raw
    aerial: NDArray[np.float32] | None = None
    aerial_path = _existing_entry_path(mapping, "aerial", base)
    if aerial_path is not None:
        aerial_raw = np.asarray(_load_npy_array(aerial_path), dtype=np.float32)
        if aerial_raw.ndim != 3 or tuple(aerial_raw.shape[-2:]) != (height, width):
            msg = (
                f"manifest sample {sample_id!r} aerial shape {aerial_raw.shape} "
                f"does not match terrain {(height, width)}"
            )
            raise ValueError(msg)
        aerial = aerial_raw
    return SiteTileSample(
        sample_id=sample_id,
        site_id=site_id,
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=_manifest_float(mapping, "mean_slope_deg", default=0.0),
        mean_elevation_m=_manifest_float(mapping, "mean_elevation_m", default=0.0),
        curvature_std=_manifest_float(mapping, "curvature_std", default=0.0),
        is_positive=_manifest_bool(mapping, "is_positive", default=False),
        aerial=aerial,
    )


def _load_training_manifest(path: Path) -> tuple[list[SiteTileSample], list[SiteTileSample]]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        msg = f"manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)
    payload = read_json(manifest_path)
    base = manifest_path.parent
    train_entries: list[object] = []
    val_entries: list[object] = []
    if isinstance(payload, list):
        for index, entry in enumerate(_json_list(payload, context="manifest")):
            mapping = _json_object(entry, context=f"manifest entry {index}")
            split = mapping.get("split")
            if split == "train":
                train_entries.append(mapping)
            elif split == "val":
                val_entries.append(mapping)
            else:
                msg = f"unsupported split {split!r}; expected 'train' or 'val'"
                raise ValueError(msg)
    elif isinstance(payload, dict):
        mapping = _json_object(payload, context="manifest")
        raw_train = mapping.get("train")
        raw_val = mapping.get("val")
        if not isinstance(raw_train, list) or not isinstance(raw_val, list):
            msg = "manifest object must contain 'train' and 'val' lists"
            raise TypeError(msg)
        train_entries = list(cast("list[object]", raw_train))
        val_entries = list(cast("list[object]", raw_val))
    else:
        msg = "manifest must be a JSON object or list"
        raise TypeError(msg)
    train_samples = [
        _load_training_manifest_sample(entry, base=base, index=index)
        for index, entry in enumerate(train_entries)
    ]
    val_samples = [
        _load_training_manifest_sample(entry, base=base, index=index)
        for index, entry in enumerate(val_entries)
    ]
    return train_samples, val_samples


def filter_oversized_positive_samples(
    samples: Sequence[SiteTileSample],
    *,
    max_pos_fg_fraction: float = 0.45,
) -> tuple[list[SiteTileSample], int]:
    """Drop positive tiles whose foreground mask floods the tile.

    The filter is skipped when it would leave zero positive tiles so tiny
    fixtures still train.
    """
    if (
        not math.isfinite(max_pos_fg_fraction)
        or max_pos_fg_fraction <= 0.0
        or max_pos_fg_fraction > 1.0
    ):
        msg = f"max_pos_fg_fraction must lie in (0, 1], got {max_pos_fg_fraction}"
        raise ValueError(msg)
    positive_fractions: list[float] = []
    for sample in samples:
        if not sample.is_positive:
            continue
        mask = np.asarray(cast("Any", sample.fg_mask), dtype=np.float32)
        positive_fractions.append(float((mask > 0.5).mean()))
    if not positive_fractions:
        return list(samples), 0
    if not any(fraction <= max_pos_fg_fraction for fraction in positive_fractions):
        return list(samples), 0
    kept: list[SiteTileSample] = []
    excluded = 0
    positive_index = 0
    for sample in samples:
        if not sample.is_positive:
            kept.append(sample)
            continue
        fraction = positive_fractions[positive_index]
        positive_index += 1
        if fraction > max_pos_fg_fraction:
            excluded += 1
        else:
            kept.append(sample)
    if excluded > 0:
        logger.warning(
            "excluded %d oversized positive training tiles with fg_mask fraction > %.2f",
            excluded,
            max_pos_fg_fraction,
        )
    return kept, excluded


def _topography_matched_training_samples(
    samples: Sequence[SiteTileSample],
    *,
    seed: int,
) -> list[SiteTileSample]:
    positives = [sample for sample in samples if sample.is_positive]
    negatives = [sample for sample in samples if not sample.is_positive]
    if not positives or not negatives:
        return list(samples)
    sampler = TopographyMatchedSampler(positives, negatives, n_bins=4, seed=seed)
    drawn = sampler.draw_negatives(max(len(positives), len(negatives)))
    combined: list[SiteTileSample] = []
    seen: set[str] = set()
    for sample in [*positives, *drawn]:
        if sample.sample_id in seen:
            continue
        seen.add(sample.sample_id)
        combined.append(sample)
    return combined


def _manifest_tile_size(train_samples: Sequence[SiteTileSample], *, fallback: int) -> int:
    if not train_samples:
        return max(fallback, 256)
    shape = np.asarray(train_samples[0].terrain).shape
    if len(shape) != 3 or shape[1] != shape[2]:
        msg = f"manifest terrain tiles must be square (C, H, W), got {shape}"
        raise ValueError(msg)
    return int(shape[1])


def _augment_manifest_training_samples(
    train_samples: Sequence[SiteTileSample],
    val_samples: Sequence[SiteTileSample],
    *,
    planted_aug: int,
    size: int,
    resolution_m: float,
    seed: int,
) -> list[SiteTileSample]:
    if planted_aug <= 0:
        assert_site_disjoint(train_samples, val_samples)
        return list(train_samples)
    aug_size = _manifest_tile_size(train_samples, fallback=size)
    augmented = build_planted_aug_samples(
        planted_aug,
        size=aug_size,
        resolution_m=resolution_m,
        seed=seed,
    )
    candidate_train = [*train_samples, *augmented]
    assert_site_disjoint(candidate_train, val_samples)
    return candidate_train


def train_proposer_from_manifest(
    train_manifest: Path,
    out_dir: Path,
    *,
    epochs: int = 1,
    batch_size: int = 2,
    backbone: str = "resnet18",
    aerial_backbone: str = "resnet18",
    hidden_dim: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | torch.device | None = "auto",
    pretrained: bool = False,
    ssl_checkpoint: Path | None = None,
    hard_neg_rounds: int = 0,
    planted_aug: int = 0,
    size: int = 64,
    resolution_m: float = 0.5,
    max_pos_fg_fraction: float = 0.45,
) -> dict[str, object]:
    """Train the dual-stream proposer from a split train/val manifest."""
    if epochs <= 0 or batch_size <= 0:
        msg = "epochs and batch_size must be positive"
        raise ValueError(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolution_m}"
        raise ValueError(msg)
    if hard_neg_rounds < 0:
        msg = f"hard_neg_rounds must be non-negative, got {hard_neg_rounds}"
        raise ValueError(msg)
    if planted_aug < 0:
        msg = f"planted_aug must be non-negative, got {planted_aug}"
        raise ValueError(msg)
    if (
        not math.isfinite(max_pos_fg_fraction)
        or max_pos_fg_fraction <= 0.0
        or max_pos_fg_fraction > 1.0
    ):
        msg = f"max_pos_fg_fraction must lie in (0, 1], got {max_pos_fg_fraction}"
        raise ValueError(msg)
    train_samples, val_samples = _load_training_manifest(Path(train_manifest))
    train_samples, excluded_oversized = filter_oversized_positive_samples(
        train_samples,
        max_pos_fg_fraction=max_pos_fg_fraction,
    )
    train_samples = _topography_matched_training_samples(train_samples, seed=seed)
    train_samples = _augment_manifest_training_samples(
        train_samples,
        val_samples,
        planted_aug=planted_aug,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    has_aerial = any(sample.aerial is not None for sample in [*train_samples, *val_samples])
    torch.manual_seed(seed)
    model = DualStreamProposer(
        terrain_backbone=backbone,
        aerial_backbone=aerial_backbone if has_aerial else None,
        pretrained=pretrained,
        hidden_dim=hidden_dim,
    )
    ssl_matched = 0
    if ssl_checkpoint is not None:
        ssl_matched = load_ssl_encoder_weights(model, Path(ssl_checkpoint))
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    save_path = destination / "proposer.pt"
    if hard_neg_rounds > 0:
        metrics = mine_hard_negatives_and_finetune(
            model,
            train_samples,
            val_samples,
            rounds=hard_neg_rounds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
            save_path=save_path,
        )
    else:
        metrics = train_proposer(
            model,
            train_samples,
            val_samples,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
            save_path=save_path,
        )
    summary: dict[str, object] = {
        "metrics": metrics,
        "epochs": epochs,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "backbone": backbone,
        "aerial": has_aerial,
        "aerial_backbone": aerial_backbone if has_aerial else None,
        "pretrained": pretrained,
        "ssl_checkpoint": None if ssl_checkpoint is None else str(ssl_checkpoint),
        "ssl_matched_tensors": ssl_matched,
        "hard_neg_rounds": hard_neg_rounds,
        "planted_aug": planted_aug,
        "excluded_oversized_positives": excluded_oversized,
    }
    write_json(destination / "history.json", summary)
    return summary


def _estimate_calibrated_arch_prob(
    *,
    positive: bool,
    section: CrossSectionReport,
    lrm_max_residual_m: float,
) -> float:
    closure_term = min(max(section.closure_ratio, 0.0), 1.0)
    rim_term = min(max(section.mean_rim_relief_m / 0.60, 0.0), 1.0)
    relief_term = min(max(section.max_delta_z_m / 1.50, 0.0), 1.0)
    lrm_term = min(max(lrm_max_residual_m / 0.80, 0.0), 1.0)
    evidence = 0.35 * closure_term + 0.30 * rim_term + 0.20 * relief_term + 0.15 * lrm_term
    if positive:
        return round(0.62 + 0.30 * evidence, 3)
    return round(0.05 + 0.23 * evidence, 3)


def _positive_hypothesis_verdict(
    *,
    positive: bool,
    winner: HypothesisName,
    section: CrossSectionReport,
    mean_support_pts_m2: float,
    lrm_max_residual_m: float,
    mean_elevation_m: float,
    curvature_std: float,
    calibrated_arch_prob: float | None = None,
) -> CriticVerdict:
    scores: HypothesisScores = dict.fromkeys(HYPOTHESIS_NAMES, 0.05)
    section_observations = (
        f"max_delta_z_m={section.max_delta_z_m:.3f}, "
        f"mean_rim_relief_m={section.mean_rim_relief_m:.3f}, "
        f"interior_delta_z_m={section.interior_delta_z_m:.3f}, "
        f"closure_ratio={section.closure_ratio:.2f}, "
        f"mean_slope_deg={section.mean_slope_deg:.2f}"
    )
    context_observations = (
        f"support_pts_m2={mean_support_pts_m2:.2f}, "
        f"lrm_max_residual_m={lrm_max_residual_m:.3f}, "
        f"mean_elevation_m={mean_elevation_m:.1f}, "
        f"curvature_std={curvature_std:.4f}"
    )
    calibrated = (
        _estimate_calibrated_arch_prob(
            positive=positive,
            section=section,
            lrm_max_residual_m=lrm_max_residual_m,
        )
        if calibrated_arch_prob is None
        else calibrated_arch_prob
    )
    if positive:
        arch_score = round(min(0.95, calibrated + 0.04), 3)
        remainder = max(0.05, 1.0 - arch_score)
        scores["archaeological_earthwork"] = arch_score
        scores["natural_geology"] = round(0.40 * remainder, 3)
        scores["modern_ranching_or_mining"] = round(0.25 * remainder, 3)
        scores["hydrology_or_drainage"] = round(0.20 * remainder, 3)
        scores["lidar_artifact"] = round(0.15 * remainder, 3)
        winning: HypothesisName = "archaeological_earthwork"
        observations = [
            f"closed relief anomaly with coherent rim; {section_observations}",
            f"terrain and ground-support context; {context_observations}",
        ]
        falsifying = (
            "a deterministic radial cross-section on a blind re-survey showing "
            "no closed rim above 0.15 m (closure_ratio < 0.25 and mean_rim_relief_m < 0.15 m) "
            "would falsify archaeological_earthwork; measured closure_ratio="
            f"{section.closure_ratio:.2f} and mean_rim_relief_m="
            f"{section.mean_rim_relief_m:.3f} m"
        )
    else:
        scores["archaeological_earthwork"] = round(min(0.32, calibrated + 0.02), 3)
        scores[winner] = round(max(0.52, 0.82 - calibrated), 3)
        winning = winner
        observations = [
            f"terrain pattern best explained by {winner}; {section_observations}",
            f"terrain and ground-support context; {context_observations}",
        ]
        falsifying = (
            "excavation or 0.5 m LiDAR re-survey revealing a closed "
            "anthropogenic ring wall with mean_rim_relief_m >= 0.30 m and closure_ratio >= 0.70 "
            f"would overturn the {winner} verdict; measured closure_ratio="
            f"{section.closure_ratio:.2f} and mean_rim_relief_m="
            f"{section.mean_rim_relief_m:.3f} m"
        )
    return CriticVerdict.model_validate(
        {
            "scores": scores,
            "winning_hypothesis": winning,
            "calibrated_arch_prob": calibrated,
            "evidence_observations": observations,
            "falsifying_check": falsifying,
            "backend": "plate_sft",
        }
    )


def _choose_negative_hypothesis(
    *,
    site_id: str,
    notes: str,
    mean_slope_deg: float,
    curvature_std: float,
) -> HypothesisName:
    text = f"{site_id} {notes}".lower()
    if any(token in text for token in _NEGATIVE_MODERN_TOKENS):
        return "modern_ranching_or_mining"
    if any(token in text for token in _NEGATIVE_WATER_TOKENS):
        return "hydrology_or_drainage"
    if mean_slope_deg >= 12.0:
        return "natural_geology"
    if curvature_std >= 0.05:
        return "modern_ranching_or_mining"
    if mean_slope_deg < 6.0:
        return "natural_geology"
    return "hydrology_or_drainage"


def _sft_tile_center(
    shape: tuple[int, int],
    *,
    fg_mask: NDArray[np.float32] | None,
    references: Sequence[object],
    resolution_m: float,
    stack: NDArray[np.float32],
    positive: bool,
) -> tuple[tuple[float, float], float, BoxPx | None]:
    height, width = shape
    if fg_mask is not None and bool((fg_mask > 0.5).any()):
        ys, xs = np.nonzero(fg_mask > 0.5)
        y_min = int(ys.min())
        y_max = int(ys.max()) + 1
        x_min = int(xs.min())
        x_max = int(xs.max()) + 1
        center = (float(ys.mean()), float(xs.mean()))
        radius_m = max(math.sqrt(float(ys.size) / math.pi) * resolution_m, 2.0 * resolution_m)
        return center, radius_m, (float(y_min), float(x_min), float(y_max), float(x_max))
    for reference in references:
        if not isinstance(reference, dict):
            continue
        entry = cast("dict[str, object]", reference)
        bbox_raw = entry.get("bbox_px")
        if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
            values = [float(cast("float", value)) for value in cast("list[object]", bbox_raw)]
            x_min = max(0.0, values[0])
            y_min = max(0.0, values[1])
            x_max = min(float(width), values[2])
            y_max = min(float(height), values[3])
            if x_max > x_min and y_max > y_min:
                center = (0.5 * (y_min + y_max), 0.5 * (x_min + x_max))
                radius_raw = entry.get("radius_m", 10.0)
                radius_m = max(float(cast("float", radius_raw)), 2.0 * resolution_m)
                return center, radius_m, (y_min, x_min, y_max, x_max)
    radius_m = max(0.1 * min(height, width) * resolution_m, 2.0 * resolution_m)
    if not positive and stack.shape[1:] == shape:
        margin = min(48, min(height, width) // 4)
        band = np.asarray(stack[PREVIEW_PLATE_LRM_BAND], dtype=np.float64)
        relief = np.abs(band - np.median(band))
        interior = relief[margin : height - margin, margin : width - margin]
        if interior.size > 0:
            flat = int(np.argmax(interior))
            peak_row, peak_col = divmod(flat, int(interior.shape[1]))
            center = (float(margin + peak_row), float(margin + peak_col))
            return center, radius_m, None
    center = (height / 2.0, width / 2.0)
    return center, radius_m, None


def _load_sft_arrays(
    mapping: Mapping[str, object],
    *,
    base: Path,
    index: int,
) -> tuple[NDArray[np.float64], NDArray[np.float32], NDArray[np.float64] | None, float]:
    dem_path = _existing_entry_path(mapping, "dem", base)
    if dem_path is None:
        msg = f"SFT entry {index} requires an existing 'dem' .npy path"
        raise FileNotFoundError(msg)
    dem = _fill_nonfinite_array(_load_npy_array(dem_path))
    resolution_m = _parse_number(mapping.get("resolution_m", 0.5), name="resolution_m")
    if resolution_m <= 0.0:
        msg = f"SFT entry {index} resolution_m must be positive"
        raise ValueError(msg)
    support_path = _existing_entry_path(mapping, "support", base)
    support: NDArray[np.float64] | None = None
    if support_path is not None:
        support = np.asarray(_load_npy_array(support_path), dtype=np.float64)
        if tuple(support.shape) != (int(dem.shape[0]), int(dem.shape[1])):
            msg = f"SFT entry {index} support shape {support.shape} does not match dem {dem.shape}"
            raise ValueError(msg)
    terrain_path = _existing_entry_path(mapping, "terrain", base)
    if terrain_path is None:
        stack = derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=support)
    else:
        stack = np.asarray(_load_npy_array(terrain_path), dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] != STACK_BAND_COUNT or tuple(stack.shape[1:]) != dem.shape:
        msg = f"SFT entry {index} terrain shape {stack.shape} does not match dem {dem.shape}"
        raise ValueError(msg)
    return dem, stack, support, resolution_m


def _load_sft_optional_masks(
    mapping: Mapping[str, object],
    *,
    base: Path,
    shape: tuple[int, int],
) -> tuple[NDArray[np.float32] | None, NDArray[np.float32] | None]:
    fg_mask: NDArray[np.float32] | None = None
    fg_path = _existing_entry_path(mapping, "fg_mask", base)
    if fg_path is not None:
        fg_raw = np.asarray(_load_npy_array(fg_path), dtype=np.float32)
        if tuple(fg_raw.shape) == shape:
            fg_mask = fg_raw
    aerial: NDArray[np.float32] | None = None
    aerial_path = _existing_entry_path(mapping, "aerial", base)
    if aerial_path is not None:
        aerial_raw = np.asarray(_load_npy_array(aerial_path), dtype=np.float32)
        if aerial_raw.ndim == 3 and tuple(aerial_raw.shape[-2:]) == shape:
            aerial = aerial_raw
    return fg_mask, aerial


def _load_sft_entry(
    mapping: Mapping[str, object],
    *,
    base: Path,
    index: int,
) -> dict[str, object]:
    dem, stack, support, resolution_m = _load_sft_arrays(mapping, base=base, index=index)
    shape = (int(dem.shape[0]), int(dem.shape[1]))
    fg_mask, aerial = _load_sft_optional_masks(mapping, base=base, shape=shape)
    references_raw = mapping.get("references", [])
    references = cast("list[object]", references_raw) if isinstance(references_raw, list) else []
    site_id = str(mapping.get("site_id") or f"site_{index:03d}")
    sample_id = str(mapping.get("sample_id") or f"{site_id}_{index:03d}")
    positive = _entry_positive(mapping)
    center_yx, radius_m, bbox_yx = _sft_tile_center(
        shape,
        fg_mask=fg_mask,
        references=references,
        resolution_m=resolution_m,
        stack=stack,
        positive=positive,
    )
    return {
        "site_id": site_id,
        "sample_id": sample_id,
        "positive": positive,
        "notes": _entry_notes(mapping),
        "resolution_m": resolution_m,
        "dem": dem,
        "stack": stack,
        "support": support,
        "aerial": aerial,
        "center_yx": center_yx,
        "radius_m": radius_m,
        "bbox_yx": bbox_yx,
    }


def _lrm_max_residual_m(stack: NDArray[np.float32]) -> float:
    cfg = FixedMetricConfig()
    return float(
        np.max(np.asarray(stack[PREVIEW_PLATE_LRM_BAND], dtype=np.float64))
        * cfg.clips_m[PREVIEW_PLATE_LRM_BAND]
    )


def _terrain_summary_stats(
    dem: NDArray[np.float64],
    resolution_m: float,
) -> tuple[float, float]:
    mean_elevation_m = float(np.mean(dem))
    curvature = np.gradient(np.gradient(dem, resolution_m, axis=0), resolution_m, axis=0)
    return mean_elevation_m, float(np.std(curvature))


def _mean_support_pts_m2(
    stack: NDArray[np.float32],
    support: NDArray[np.float64] | None,
) -> float:
    cfg = FixedMetricConfig()
    if support is not None:
        clean_support = np.where(np.isfinite(support), np.maximum(support, 0.0), 0.0)
        return float(np.mean(clean_support))
    support_log = np.clip(np.asarray(stack[7], dtype=np.float64), 0.0, 1.0)
    decoded = np.expm1(support_log * math.log1p(cfg.support_max_pts_m2))
    return float(np.mean(decoded))


def _format_candidate_context(
    *,
    section: CrossSectionReport,
    support_pts_m2: float,
    lrm_max_residual_m: float,
    mean_elevation_m: float,
    curvature_std: float,
    class_name: str = "unlabeled",
    score: float | None = None,
) -> str:
    """Format the label-free measured candidate context shared by SFT and evaluation."""
    parts: list[str] = []
    if class_name and class_name != "unlabeled":
        parts.append(f"class={class_name}")
    if score is not None:
        parts.append(f"score={score:.3f}")
    parts.extend(
        (
            f"max_delta_z_m={section.max_delta_z_m:.3f}",
            f"mean_rim_relief_m={section.mean_rim_relief_m:.3f}",
            f"interior_delta_z_m={section.interior_delta_z_m:.3f}",
            f"closure_ratio={section.closure_ratio:.2f}",
            f"mean_slope_deg={section.mean_slope_deg:.2f}",
            f"support_pts_m2={support_pts_m2:.2f}",
            f"lrm_max_residual_m={lrm_max_residual_m:.3f}",
            f"mean_elevation_m={mean_elevation_m:.1f}",
            f"curvature_std={curvature_std:.4f}",
        )
    )
    return " ".join(parts)


def _append_sft_record(
    *,
    records: list[dict[str, object]],
    manifest_records: list[dict[str, object]],
    candidate_id: str,
    sample_id: str,
    site_id: str,
    positive: bool,
    winner: HypothesisName,
    class_name: str,
    dem: NDArray[np.float64],
    stack: NDArray[np.float32],
    support: NDArray[np.float64] | None,
    aerial: NDArray[np.float32] | None,
    resolution_m: float,
    center_yx: tuple[float, float],
    radius_m: float,
    bbox_yx: BoxPx | None,
    plate_path: Path,
    mean_elevation_m: float,
    curvature_std: float,
    calibrated_arch_prob: float | None = None,
) -> None:
    section = measure_candidate_sections(dem, center_yx, radius_m, resolution_m)
    render_plate(
        dem=dem,
        stack=stack,
        support=support,
        aerial=aerial,
        resolution_m=resolution_m,
        candidate_bbox_yx=bbox_yx,
        title=candidate_id,
        plate_path=plate_path,
        section=section,
    )
    lrm_max_residual_m = _lrm_max_residual_m(stack)
    mean_support_pts_m2 = _mean_support_pts_m2(stack, support)
    verdict = _positive_hypothesis_verdict(
        positive=positive,
        winner=winner,
        section=section,
        mean_support_pts_m2=mean_support_pts_m2,
        lrm_max_residual_m=lrm_max_residual_m,
        mean_elevation_m=mean_elevation_m,
        curvature_std=curvature_std,
        calibrated_arch_prob=calibrated_arch_prob,
    )
    context = _format_candidate_context(
        class_name=class_name,
        section=section,
        support_pts_m2=mean_support_pts_m2,
        lrm_max_residual_m=lrm_max_residual_m,
        mean_elevation_m=mean_elevation_m,
        curvature_std=curvature_std,
    )
    records.append({"images": [str(plate_path)], "verdict": verdict, "context": context})
    manifest_records.append(
        {
            "candidate_id": candidate_id,
            "images": [str(plate_path)],
            "context": context,
            "verdict": verdict.model_dump(mode="json"),
            "sample_id": sample_id,
            "site_id": site_id,
            "is_positive": positive,
            "hypothesis": str(winner),
        }
    )


def _load_sft_proposer(
    checkpoint: Path,
    *,
    backbone: str,
    aerial_backbone: str | None,
    hidden_dim: int,
    device: str | torch.device | None,
) -> tuple[DualStreamProposer, torch.device]:
    model, resolved_device, _effective_aerial = _load_proposer_model(
        Path(checkpoint),
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        device=device,
    )
    return model, resolved_device


def _negative_proposer_center(
    proposer_model: DualStreamProposer,
    proposer_device: torch.device,
    *,
    stack: NDArray[np.float32],
    aerial: NDArray[np.float32] | None,
    resolution_m: float,
) -> ProposerBox | None:
    aerial_tensor: Tensor | None = None
    if aerial is not None and proposer_model.has_aerial and int(aerial.shape[0]) == 4:
        aerial_tensor = _array_to_tensor(aerial)
    boxes = _predict_tile_boxes(
        proposer_model,
        _stack_to_tensor(stack),
        aerial_tensor,
        resolution_m=resolution_m,
        score_threshold=0.35,
        device=proposer_device,
    )
    if not boxes:
        return None
    return max(boxes, key=lambda item: float(item.score))


def _sample_sft_entries(
    entries: Sequence[dict[str, object]],
    *,
    max_pos: int,
    max_neg: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    positives = [entry for entry in entries if _entry_positive(entry)]
    negatives = [entry for entry in entries if not _entry_positive(entry)]
    rng = np.random.default_rng(seed)
    for subset in (positives, negatives):
        subset.sort(
            key=lambda entry: (
                str(entry.get("role", "")),
                str(entry.get("sample_id", entry.get("site_id", ""))),
            )
        )
    if positives and max_pos > 0:
        order = rng.permutation(len(positives))
        positives = [positives[int(index)] for index in order[:max_pos]]
    else:
        positives = []
    if negatives and max_neg > 0:
        order = rng.permutation(len(negatives))
        negatives = [negatives[int(index)] for index in order[:max_neg]]
    else:
        negatives = []
    return positives, negatives


def _hard_decoy_arrays(
    decoy_index: int,
    *,
    decoy_kind: FeatureKind | None,
    seed: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float32], NDArray[np.float64], tuple[float, float], float
]:
    decoy_size = 128
    decoy_resolution_m = 0.5
    tile_seed = seed + 20_000 + decoy_index
    base_dem = generate_synthetic_hill_dem(
        size=decoy_size,
        resolution_m=decoy_resolution_m,
        seed=tile_seed,
        relief_m=1.0,
    )
    if decoy_kind is None:
        tile = inject_planted_features(
            base_dem,
            tile_id=f"hard_decoy_{decoy_index:03d}",
            resolution_m=decoy_resolution_m,
            density_stratum="0.5-1",
            positive_kinds=(),
            decoy_kinds=(FeatureKind.NATURAL_OUTCROP,),
            seed=tile_seed,
        )
        dem = _fill_nonfinite_array(tile.dem_observed)
        height, width = int(dem.shape[0]), int(dem.shape[1])
        dem[:, width // 2 :] += 1.25
        support = np.asarray(tile.support_pts_m2, dtype=np.float64)
        center_yx = (height / 2.0, float(width // 2))
        radius_m = max(0.1 * min(height, width) * decoy_resolution_m, 2.0 * decoy_resolution_m)
    else:
        tile = inject_planted_features(
            base_dem,
            tile_id=f"hard_decoy_{decoy_index:03d}",
            resolution_m=decoy_resolution_m,
            density_stratum=">=5",
            positive_kinds=(),
            decoy_kinds=(decoy_kind,),
            seed=tile_seed,
        )
        dem = _fill_nonfinite_array(tile.dem_observed)
        support = np.asarray(tile.support_pts_m2, dtype=np.float64)
        feature = tile.features[0] if tile.features else None
        height, width = int(dem.shape[0]), int(dem.shape[1])
        if feature is None:
            center_yx = (height / 2.0, width / 2.0)
            radius_m = max(
                0.1 * min(height, width) * decoy_resolution_m,
                2.0 * decoy_resolution_m,
            )
        else:
            center_yx = feature.center_yx
            radius_m = max(float(feature.half_extent_m), 2.0 * decoy_resolution_m)
    stack = np.asarray(
        derive_fixed_metric_stack(dem, decoy_resolution_m, support_pts_m2=support),
        dtype=np.float32,
    )
    return dem, stack, support, center_yx, radius_m


def _append_hard_decoys(
    *,
    hard_decoys: int,
    seed: int,
    plates_dir: Path,
    records: list[dict[str, object]],
    manifest_records: list[dict[str, object]],
) -> None:
    hard_decoy_specs: tuple[tuple[HypothesisName, FeatureKind | None], ...] = (
        ("modern_ranching_or_mining", FeatureKind.RANCH_BERM),
        ("hydrology_or_drainage", FeatureKind.GULLY_CUT),
        ("natural_geology", FeatureKind.NATURAL_OUTCROP),
        ("lidar_artifact", None),
    )
    decoy_resolution_m = 0.5
    for decoy_index in range(hard_decoys):
        winner, decoy_kind = hard_decoy_specs[decoy_index % len(hard_decoy_specs)]
        dem, stack, support, center_yx, radius_m = _hard_decoy_arrays(
            decoy_index,
            decoy_kind=decoy_kind,
            seed=seed,
        )
        decoy_candidate_id = f"hard_decoy_{decoy_index:03d}"
        plate_path = plates_dir / f"{safe_name(decoy_candidate_id)}.png"
        mean_elevation_m, curvature_std = _terrain_summary_stats(dem, decoy_resolution_m)
        _append_sft_record(
            records=records,
            manifest_records=manifest_records,
            candidate_id=decoy_candidate_id,
            sample_id=decoy_candidate_id,
            site_id=decoy_candidate_id,
            positive=False,
            winner=winner,
            class_name="unlabeled",
            dem=dem,
            stack=stack,
            support=support,
            aerial=None,
            resolution_m=decoy_resolution_m,
            center_yx=center_yx,
            radius_m=radius_m,
            bbox_yx=None,
            plate_path=plate_path,
            mean_elevation_m=mean_elevation_m,
            curvature_std=curvature_std,
            calibrated_arch_prob=None,
        )


def _append_hard_positives(
    *,
    hard_positives: int,
    seed: int,
    plates_dir: Path,
    records: list[dict[str, object]],
    manifest_records: list[dict[str, object]],
) -> None:
    positive_kinds = (
        FeatureKind.STONE_RING,
        FeatureKind.RECTANGULAR_COMPOUND,
        FeatureKind.MOUND,
        FeatureKind.LINEAR_CANAL,
    )
    resolution_m = 0.5
    for pos_index in range(hard_positives):
        kind = positive_kinds[pos_index % len(positive_kinds)]
        tile_seed = seed + 30_000 + pos_index
        base_dem = generate_synthetic_hill_dem(
            size=128,
            resolution_m=resolution_m,
            seed=tile_seed,
            relief_m=1.0,
        )
        tile = inject_planted_features(
            base_dem,
            tile_id=f"hard_pos_{pos_index:03d}",
            resolution_m=resolution_m,
            density_stratum=">=5",
            positive_kinds=(kind,),
            decoy_kinds=(),
            seed=tile_seed,
        )
        dem = _fill_nonfinite_array(tile.dem_observed)
        support = np.asarray(tile.support_pts_m2, dtype=np.float64)
        feature = tile.features[0] if tile.features else None
        height, width = int(dem.shape[0]), int(dem.shape[1])
        if feature is None:
            center_yx = (height / 2.0, width / 2.0)
            radius_m = max(0.1 * min(height, width) * resolution_m, 2.0 * resolution_m)
        else:
            center_yx = feature.center_yx
            radius_m = max(float(feature.half_extent_m), 2.0 * resolution_m)
        stack = np.asarray(
            derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=support),
            dtype=np.float32,
        )
        candidate_id = f"hard_pos_{pos_index:03d}"
        plate_path = plates_dir / f"{safe_name(candidate_id)}.png"
        mean_elevation_m, curvature_std = _terrain_summary_stats(dem, resolution_m)
        _append_sft_record(
            records=records,
            manifest_records=manifest_records,
            candidate_id=candidate_id,
            sample_id=candidate_id,
            site_id=candidate_id,
            positive=True,
            winner="archaeological_earthwork",
            class_name=_PLANTED_CLASS_BY_KIND[kind],
            dem=dem,
            stack=stack,
            support=support,
            aerial=None,
            resolution_m=resolution_m,
            center_yx=center_yx,
            radius_m=radius_m,
            bbox_yx=None,
            plate_path=plate_path,
            mean_elevation_m=mean_elevation_m,
            curvature_std=curvature_std,
            calibrated_arch_prob=None,
        )


def build_vlm_sft_from_train_manifest(
    train_manifest: Path,
    out_dir: Path,
    *,
    max_pos: int = 12,
    max_neg: int = 12,
    seed: int = 42,
    proposer_checkpoint: Path | None = None,
    backbone: str = "convnext_small",
    aerial_backbone: str | None = "resnet18",
    hidden_dim: int = 128,
    device: str | torch.device | None = "auto",
    hard_decoys: int = 0,
    hard_positives: int = 0,
) -> int:
    """Render real train/val plates and export an mlx-tune/Unsloth JSONL dataset."""
    if max_pos < 0 or max_neg < 0 or hard_decoys < 0 or hard_positives < 0:
        msg = "max_pos, max_neg, hard_decoys, and hard_positives must be non-negative"
        raise ValueError(msg)
    entries, base = _train_manifest_entries(Path(train_manifest))
    positives, negatives = _sample_sft_entries(
        entries,
        max_pos=max_pos,
        max_neg=max_neg,
        seed=seed,
    )
    if not positives and not negatives and hard_decoys <= 0 and hard_positives <= 0:
        msg = "no train or val tiles available for SFT export"
        raise ValueError(msg)
    proposer_model: DualStreamProposer | None = None
    proposer_device = torch.device("cpu")
    if proposer_checkpoint is not None:
        proposer_model, proposer_device = _load_sft_proposer(
            proposer_checkpoint,
            backbone=backbone,
            aerial_backbone=aerial_backbone,
            hidden_dim=hidden_dim,
            device=device,
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plates_dir = out_dir / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    manifest_records: list[dict[str, object]] = []
    for index, (mapping, positive) in enumerate(
        [(entry, True) for entry in positives] + [(entry, False) for entry in negatives]
    ):
        loaded = _load_sft_entry(mapping, base=base, index=index)
        site_id = cast("str", loaded["site_id"])
        sample_id = cast("str", loaded["sample_id"])
        notes = cast("str", loaded["notes"])
        resolution_m = cast("float", loaded["resolution_m"])
        dem = cast("NDArray[np.float64]", loaded["dem"])
        stack = cast("NDArray[np.float32]", loaded["stack"])
        support = cast("NDArray[np.float64] | None", loaded["support"])
        aerial = cast("NDArray[np.float32] | None", loaded["aerial"])
        center_yx = cast("tuple[float, float]", loaded["center_yx"])
        radius_m = cast("float", loaded["radius_m"])
        bbox_yx = cast("BoxPx | None", loaded["bbox_yx"])
        candidate_id = f"{sample_id}__sft_{index:02d}"
        plate_path = plates_dir / f"{safe_name(candidate_id)}.png"
        if not positive and proposer_model is not None:
            predicted = _negative_proposer_center(
                proposer_model,
                proposer_device,
                stack=stack,
                aerial=aerial,
                resolution_m=resolution_m,
            )
            if predicted is not None:
                center_yx = predicted.center_yx
                radius_m = float(predicted.radius_m)
                bbox_yx = predicted.bbox_yx
        cfg = FixedMetricConfig()
        mean_slope_deg = float(np.mean(np.asarray(stack[6], dtype=np.float64)) * cfg.slope_max_deg)
        mean_elevation_m, curvature_std = _terrain_summary_stats(dem, resolution_m)
        if positive:
            winner: HypothesisName = "archaeological_earthwork"
        else:
            winner = _choose_negative_hypothesis(
                site_id=site_id,
                notes=f"{notes} {site_id}",
                mean_slope_deg=mean_slope_deg,
                curvature_std=curvature_std,
            )
        class_raw = mapping.get("class_name", mapping.get("class"))
        class_name = class_raw if isinstance(class_raw, str) and class_raw else "unlabeled"
        _append_sft_record(
            records=records,
            manifest_records=manifest_records,
            candidate_id=candidate_id,
            sample_id=sample_id,
            site_id=site_id,
            positive=positive,
            winner=winner,
            class_name=class_name,
            dem=dem,
            stack=stack,
            support=support,
            aerial=aerial,
            resolution_m=resolution_m,
            center_yx=center_yx,
            radius_m=radius_m,
            bbox_yx=bbox_yx,
            plate_path=plate_path,
            mean_elevation_m=mean_elevation_m,
            curvature_std=curvature_std,
        )
    _append_hard_positives(
        hard_positives=hard_positives,
        seed=seed,
        plates_dir=plates_dir,
        records=records,
        manifest_records=manifest_records,
    )
    _append_hard_decoys(
        hard_decoys=hard_decoys,
        seed=seed,
        plates_dir=plates_dir,
        records=records,
        manifest_records=manifest_records,
    )
    write_json(
        out_dir / "sft_manifest.json",
        {"count": len(manifest_records), "records": manifest_records},
    )
    return export_mlx_vlm_sft_dataset(records, out_dir / "dataset.jsonl")


# ---------------------------------------------------------------------------
# Site evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _EvalTile:
    site_id: str
    role: str
    lat: float
    lon: float
    bounds_32612: Bounds32612
    resolution_m: float
    dem_path: Path | None
    dem: NDArray[np.float64]
    terrain: NDArray[np.float32]
    support: NDArray[np.float64]
    aerial: NDArray[np.float32] | None
    vectors_dir: Path | None
    sensitivity: str
    references: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class _Candidate:
    candidate_id: str
    tile: _EvalTile
    box: ProposerBox
    lat: float
    lon: float
    decision: VetoDecision
    section: CrossSectionReport
    critic_verdict: dict[str, Any] | None = None


def _parse_number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a number"
        raise TypeError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    return number


def _parse_bounds(value: object, *, name: str) -> Bounds32612:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        msg = f"{name} must be four numbers"
        raise ValueError(msg)
    numbers = [_parse_number(item, name=name) for item in cast("list[object]", value)]
    min_x, min_y, max_x, max_y = numbers
    if min_x >= max_x or min_y >= max_y:
        msg = f"{name} must be increasing, got {tuple(numbers)}"
        raise ValueError(msg)
    return (min_x, min_y, max_x, max_y)


def _load_test_manifest_entries(
    path: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not path.is_file():
        msg = f"test manifest not found: {path}"
        raise FileNotFoundError(msg)
    payload = read_json(path)
    if not isinstance(payload, dict):
        msg = "test manifest must be a JSON object"
        raise TypeError(msg)
    mapping = _json_object(payload, context="test manifest")
    result: list[list[dict[str, object]]] = [[], []]
    for index, split in enumerate(("test", "negative_control")):
        raw = _json_list(mapping.get(split, []), context=f"test manifest {split!r}")
        for entry_index, item in enumerate(raw):
            entry = _manifest_entry_mapping(item, context=f"{split} entry {entry_index}")
            entry.setdefault("role", split)
            result[index].append(entry)
    return result[0], result[1]


def _eval_lat_lon(entry: Mapping[str, object], bounds: Bounds32612) -> tuple[float, float]:
    lat_raw = entry.get("lat")
    lon_raw = entry.get("lon")
    if isinstance(lat_raw, (int, float)) and isinstance(lon_raw, (int, float)):
        return (float(lat_raw), float(lon_raw))
    to_wgs84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    lon_value, lat_value = to_wgs84.transform(
        0.5 * (bounds[0] + bounds[2]),
        0.5 * (bounds[1] + bounds[3]),
    )
    return (float(lat_value), float(lon_value))


def _load_eval_support(
    entry: Mapping[str, object],
    *,
    base: Path,
    shape: tuple[int, int],
    site_id: str,
) -> NDArray[np.float64]:
    support_path = _existing_entry_path(entry, "support", base)
    if support_path is None:
        support = np.full(shape, 4.0, dtype=np.float64)
    else:
        support = np.asarray(_load_npy_array(support_path), dtype=np.float64)
        if support.shape != shape:
            msg = f"tile {site_id!r} support shape {support.shape} does not match dem {shape}"
            raise ValueError(msg)
    return np.where(np.isfinite(support), np.maximum(support, 0.0), 0.0)


def _load_eval_terrain(
    entry: Mapping[str, object],
    *,
    base: Path,
    dem: NDArray[np.float64],
    resolution_m: float,
    support: NDArray[np.float64],
    site_id: str,
) -> NDArray[np.float32]:
    terrain_path = _existing_entry_path(entry, "terrain", base)
    if terrain_path is None:
        terrain = derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=support)
    else:
        terrain = np.asarray(_load_npy_array(terrain_path), dtype=np.float32)
    if (
        terrain.ndim != 3
        or terrain.shape[0] != STACK_BAND_COUNT
        or tuple(terrain.shape[1:]) != dem.shape
    ):
        msg = f"tile {site_id!r} terrain shape {terrain.shape} does not match dem {dem.shape}"
        raise ValueError(msg)
    return terrain


def _load_eval_aerial(
    entry: Mapping[str, object],
    *,
    base: Path,
    shape: tuple[int, int],
) -> NDArray[np.float32] | None:
    aerial_path = _existing_entry_path(entry, "aerial", base)
    if aerial_path is None:
        return None
    aerial_raw = np.asarray(_load_npy_array(aerial_path), dtype=np.float32)
    if aerial_raw.ndim != 3 or tuple(aerial_raw.shape[-2:]) != shape:
        return None
    channels = int(aerial_raw.shape[0])
    if channels == 3:
        aerial_raw = np.concatenate(
            [aerial_raw, np.ones((1, shape[0], shape[1]), dtype=np.float32)],
            axis=0,
        )
    if int(aerial_raw.shape[0]) != 4:
        return None
    return np.nan_to_num(aerial_raw, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def _eval_references(entry: Mapping[str, object]) -> tuple[dict[str, Any], ...]:
    references_raw = entry.get("references", [])
    if not isinstance(references_raw, list):
        return ()
    references = [
        dict(cast("dict[str, Any]", cast("Any", raw_reference)))
        for raw_reference in cast("list[object]", references_raw)
        if isinstance(raw_reference, dict)
    ]
    return tuple(references)


def _load_eval_tile(
    entry: Mapping[str, object],
    *,
    role: str,
    base: Path,
    index: int,
) -> _EvalTile:
    site_id = str(entry.get("site_id") or f"{role}_{index:03d}")
    resolution_m = _parse_number(entry.get("resolution_m", 0.5), name="resolution_m")
    if resolution_m <= 0.0:
        msg = f"tile {site_id!r} resolution_m must be positive"
        raise ValueError(msg)
    dem_path = _existing_entry_path(entry, "dem", base)
    if dem_path is None:
        msg = f"tile {site_id!r} requires an existing 'dem' .npy path"
        raise FileNotFoundError(msg)
    dem_raw = np.asarray(_load_npy_array(dem_path), dtype=np.float64)
    if dem_raw.ndim != 2 or dem_raw.size == 0:
        msg = f"tile {site_id!r} dem must be non-empty 2-D"
        raise ValueError(msg)
    dem = _fill_nonfinite_array(dem_raw)
    shape = (int(dem.shape[0]), int(dem.shape[1]))
    bounds = _parse_bounds(entry.get("bounds_32612"), name="bounds_32612")
    lat, lon = _eval_lat_lon(entry, bounds)
    support = _load_eval_support(entry, base=base, shape=shape, site_id=site_id)
    terrain = _load_eval_terrain(
        entry,
        base=base,
        dem=dem,
        resolution_m=resolution_m,
        support=support,
        site_id=site_id,
    )
    aerial = _load_eval_aerial(entry, base=base, shape=shape)
    vectors_raw = _entry_path(entry, "vectors_dir", base)
    vectors_dir = vectors_raw if vectors_raw is not None and vectors_raw.is_dir() else None
    sensitivity = "public" if entry.get("sensitivity") == "public" else "restricted"
    return _EvalTile(
        site_id=site_id,
        role=role,
        lat=lat,
        lon=lon,
        bounds_32612=bounds,
        resolution_m=resolution_m,
        dem_path=dem_path,
        dem=dem,
        terrain=terrain,
        support=support,
        aerial=aerial,
        vectors_dir=vectors_dir,
        sensitivity=sensitivity,
        references=_eval_references(entry),
    )


def clamped_window(center: float, half: int, limit: int) -> tuple[int, int]:
    if limit < 8:
        msg = f"tile dimension {limit} is smaller than required veto window size 8"
        raise ValueError(msg)
    start = max(0, math.floor(center) - half)
    stop = min(limit, math.ceil(center) + half + 1)
    if stop - start < 8:
        start = min(start, limit - 8)
        stop = min(limit, start + 8)
    return start, stop


def _pixel_to_metric(
    pixel_yx: tuple[float, float],
    tile: _EvalTile,
) -> tuple[float, float]:
    min_x, _min_y, _max_x, max_y = tile.bounds_32612
    easting = min_x + pixel_yx[1] * tile.resolution_m
    northing = max_y - pixel_yx[0] * tile.resolution_m
    return (easting, northing)


def _unpadded_box_support(
    box: ProposerBox,
    support: NDArray[np.float64],
) -> NDArray[np.float64]:
    height, width = int(support.shape[0]), int(support.shape[1])
    y0 = max(0, min(height - 1, math.floor(float(box.bbox_yx[0]))))
    x0 = max(0, min(width - 1, math.floor(float(box.bbox_yx[1]))))
    y1 = max(y0 + 1, min(height, math.ceil(float(box.bbox_yx[2]))))
    x1 = max(x0 + 1, min(width, math.ceil(float(box.bbox_yx[3]))))
    return support[y0:y1, x0:x1]


def _evaluate_box(
    tile: _EvalTile,
    box: ProposerBox,
    *,
    vectors: VetoLayers | None,
) -> tuple[VetoDecision, CrossSectionReport]:
    height, width = int(tile.dem.shape[0]), int(tile.dem.shape[1])
    center_y, center_x = box.center_yx
    radius_m = max(box.radius_m, 2.0 * tile.resolution_m)
    radius_px = radius_m / tile.resolution_m
    window_half = max(math.ceil(1.6 * radius_px) + 2, 5)
    row_start, row_stop = clamped_window(center_y, window_half, height)
    col_start, col_stop = clamped_window(center_x, window_half, width)
    window_dem = tile.dem[row_start:row_stop, col_start:col_stop]
    support_window = tile.support[row_start:row_stop, col_start:col_stop]
    box_support_window = _unpadded_box_support(box, tile.support)
    support_mean = float(np.mean(np.where(np.isfinite(support_window), support_window, 0.0)))
    section = measure_candidate_sections(
        tile.dem,
        (center_y, center_x),
        radius_m,
        tile.resolution_m,
    )
    easting, northing = _pixel_to_metric((center_y, center_x), tile)
    geometry = Point(easting, northing) if vectors is not None else None
    decision = VetoStack(resolution_m=tile.resolution_m).evaluate(
        window_dem,
        support_pts_m2=support_mean,
        radius_m=radius_m,
        section=section,
        vectors=vectors,
        geometry=geometry,
        require_closure=box.class_name in ENCLOSURE_CLASS_NAMES,
        window_support=support_window,
        box_support=box_support_window,
    )
    return decision, section


def _build_critic(
    backend: str,
    *,
    model: str | None,
    adapter: Path | None,
) -> LocalVLMCritic:
    if backend not in CRITIC_BACKENDS or backend == "none":
        msg = f"unsupported critic backend {backend!r}"
        raise ValueError(msg)
    backend_literal = cast("CriticBackend", backend)
    kwargs: dict[str, object] = {"backend": backend_literal}
    if model is not None:
        if backend in {"mlx", "auto"}:
            kwargs["mlx_model"] = model
        if backend in {"ollama", "auto"}:
            kwargs["model"] = model
    if adapter is not None:
        kwargs["adapter_path"] = adapter
    return LocalVLMCritic(**cast("Any", kwargs))


def _clip_bbox_yx(box: ProposerBox, shape: tuple[int, int]) -> BoxPx | None:
    height, width = shape
    y_min = max(0.0, float(box.bbox_yx[0]))
    x_min = max(0.0, float(box.bbox_yx[1]))
    y_max = min(float(height), float(box.bbox_yx[2]))
    x_max = min(float(width), float(box.bbox_yx[3]))
    if y_max <= y_min or x_max <= x_min:
        return None
    return (y_min, x_min, y_max, x_max)


def _input_hashes(tile: _EvalTile) -> dict[str, str]:
    if tile.dem_path is not None and tile.dem_path.is_file():
        dem_hash = sha256_file(tile.dem_path)
    else:
        dem_hash = sha256_bytes(np.ascontiguousarray(tile.dem, dtype=np.float32).tobytes())
    hashes = {
        "dem": dem_hash,
        "terrain": sha256_bytes(np.ascontiguousarray(tile.terrain, dtype=np.float32).tobytes()),
        "support": sha256_bytes(np.ascontiguousarray(tile.support, dtype=np.float32).tobytes()),
    }
    if tile.aerial is not None:
        hashes["aerial"] = sha256_bytes(
            np.ascontiguousarray(tile.aerial, dtype=np.float32).tobytes()
        )
    return hashes


def _parse_bbox_optional(value: object) -> BoxPx | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        numbers = [_parse_number(item, name="bbox") for item in cast("list[object]", value)]
    except TypeError, ValueError:
        return None
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def _reference_items(tile: _EvalTile) -> list[ReferenceItem]:
    items: list[ReferenceItem] = []
    for index, raw in enumerate(tile.references):
        item_id = raw.get("item_id")
        site_id = raw.get("site_id")
        lat_raw = raw.get("lat")
        lon_raw = raw.get("lon")
        if not isinstance(lat_raw, (int, float)) or not isinstance(lon_raw, (int, float)):
            continue
        radius_raw = raw.get("radius_m", 10.0)
        radius_m = float(radius_raw) if isinstance(radius_raw, (int, float)) else 10.0
        bbox = _parse_bbox_optional(raw.get("bbox_px", raw.get("bbox")))
        items.append(
            ReferenceItem(
                item_id=str(item_id) if item_id is not None else f"{tile.site_id}_ref_{index:02d}",
                site_id=str(site_id) if site_id is not None else tile.site_id,
                lat=float(lat_raw),
                lon=float(lon_raw),
                radius_m=max(radius_m, 1e-3),
                bbox=bbox,
            )
        )
    return items


def _detection_item(candidate: _Candidate) -> DetectionItem:
    y_min, x_min, y_max, x_max = candidate.box.bbox_yx
    return DetectionItem(
        item_id=candidate.candidate_id,
        site_id=candidate.tile.site_id,
        lat=candidate.lat,
        lon=candidate.lon,
        score=float(candidate.box.score),
        bbox=(float(x_min), float(y_min), float(x_max), float(y_max)),
    )


def _decode_filter_tiles(
    model: DualStreamProposer,
    tiles: Sequence[_EvalTile],
    *,
    device: torch.device,
    score_threshold: float,
    tta: bool = DEFAULT_TTA,
    terrain_floor_weight: float = DEFAULT_TERRAIN_FLOOR_WEIGHT,
) -> tuple[dict[str, int], dict[str, float], list[_Candidate], list[_Candidate]]:
    to_wgs84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    decoded_by_site: dict[str, int] = {}
    max_score_by_site: dict[str, float] = {}
    decoded_candidates: list[_Candidate] = []
    survivors: list[_Candidate] = []
    for tile in tiles:
        terrain_tensor = torch.as_tensor(np.ascontiguousarray(tile.terrain, dtype=np.float32))
        aerial_tensor = (
            None
            if tile.aerial is None
            else torch.as_tensor(np.ascontiguousarray(tile.aerial, dtype=np.float32))
        )
        if tta and terrain_floor_weight == DEFAULT_TERRAIN_FLOOR_WEIGHT:
            boxes = _predict_tile_boxes(
                model,
                terrain_tensor,
                aerial_tensor,
                resolution_m=tile.resolution_m,
                score_threshold=score_threshold,
                device=device,
            )
        else:
            boxes = _predict_tile_boxes(
                model,
                terrain_tensor,
                aerial_tensor,
                resolution_m=tile.resolution_m,
                score_threshold=score_threshold,
                device=device,
                tta=tta,
                terrain_floor_weight=terrain_floor_weight,
            )
        decoded_by_site[tile.site_id] = decoded_by_site.get(tile.site_id, 0) + len(boxes)
        if boxes:
            best_score = max(float(box.score) for box in boxes)
            previous = max_score_by_site.get(tile.site_id)
            max_score_by_site[tile.site_id] = (
                best_score if previous is None else max(previous, best_score)
            )
        vectors: VetoLayers | None = None
        if tile.vectors_dir is not None:
            vectors = load_veto_layers_from_dir(tile.vectors_dir)
        for box_index, box in enumerate(boxes):
            decision, section = _evaluate_box(tile, box, vectors=vectors)
            easting, northing = _pixel_to_metric(box.center_yx, tile)
            lon, lat = to_wgs84.transform(easting, northing)
            candidate = _Candidate(
                candidate_id=f"{tile.site_id}__c{box_index:03d}",
                tile=tile,
                box=box,
                lat=float(lat),
                lon=float(lon),
                decision=decision,
                section=section,
            )
            decoded_candidates.append(candidate)
            if decision.passed:
                survivors.append(candidate)
    survivors.sort(key=lambda candidate: (-candidate.box.score, candidate.candidate_id))
    return decoded_by_site, max_score_by_site, decoded_candidates, survivors


def _write_candidate_plate(candidate: _Candidate, plates_dir: Path) -> Path:
    tile = candidate.tile
    plate_path = plates_dir / f"{safe_name(candidate.candidate_id)}.png"
    bbox_yx = _clip_bbox_yx(candidate.box, (int(tile.dem.shape[0]), int(tile.dem.shape[1])))
    render_plate(
        dem=tile.dem,
        stack=tile.terrain,
        support=tile.support,
        aerial=tile.aerial,
        resolution_m=tile.resolution_m,
        candidate_bbox_yx=bbox_yx,
        title=candidate.candidate_id,
        plate_path=plate_path,
        section=candidate.section,
    )
    return plate_path


def _render_and_critic(
    candidates: Sequence[_Candidate],
    out_dir: Path,
    *,
    max_critic_plates: int,
    critic_backend: str,
    critic_model: str | None,
    critic_adapter: Path | None,
) -> tuple[list[_Candidate], int, dict[str, int], dict[str, int]]:
    plates_dir = out_dir / "plates"
    critic: LocalVLMCritic | None = None
    if critic_backend != "none":
        critic = _build_critic(critic_backend, model=critic_model, adapter=critic_adapter)
    updated: list[_Candidate] = []
    plates_written = 0
    critic_verdicts_by_site: dict[str, int] = {}
    critic_failures_by_site: dict[str, int] = {}
    for index, candidate in enumerate(candidates):
        sealed = candidate
        if index < max_critic_plates:
            plate_path = _write_candidate_plate(candidate, plates_dir)
            plates_written += 1
            if critic is not None:
                site_id = candidate.tile.site_id
                mean_elevation_m, curvature_std = _terrain_summary_stats(
                    candidate.tile.dem,
                    candidate.tile.resolution_m,
                )
                context = _format_candidate_context(
                    class_name=candidate.box.class_name,
                    section=candidate.section,
                    support_pts_m2=float(candidate.decision.metrics["support_pts_m2"]),
                    lrm_max_residual_m=_lrm_max_residual_m(candidate.tile.terrain),
                    mean_elevation_m=mean_elevation_m,
                    curvature_std=curvature_std,
                )
                try:
                    verdict = critic.judge_plate(plate_path, context=context)
                except (ValueError, RuntimeError, OSError) as exc:
                    logger.warning(
                        "critic failed for candidate %s plate %s: %s",
                        candidate.candidate_id,
                        plate_path,
                        exc,
                    )
                    critic_failures_by_site[site_id] = critic_failures_by_site.get(site_id, 0) + 1
                else:
                    critic_verdicts_by_site[site_id] = critic_verdicts_by_site.get(site_id, 0) + 1
                    sealed = replace(candidate, critic_verdict=verdict.model_dump(mode="json"))
        updated.append(sealed)
    return updated, plates_written, critic_verdicts_by_site, critic_failures_by_site


def _evidence_record(candidate: _Candidate) -> EvidenceRecord:
    return EvidenceRecord(
        candidate_id=candidate.candidate_id,
        site_hint=candidate.tile.site_id,
        lat=candidate.lat,
        lon=candidate.lon,
        radius_m=max(candidate.box.radius_m, 1e-3),
        proposer_score=float(candidate.box.score),
        class_name=candidate.box.class_name,
        input_hashes=_input_hashes(candidate.tile),
        veto_passed=True,
        veto_reasons=list(candidate.decision.reasons),
        cross_section_summary=candidate.section.summary_dict(),
        critic_verdict=candidate.critic_verdict,
        sensitivity="public" if candidate.tile.sensitivity == "public" else "restricted",
    )


def _seal_evidence(
    candidates: Sequence[_Candidate],
    out_dir: Path,
) -> tuple[EvidenceLedger, list[EvidenceRecord], dict[str, Any]]:
    ledger = EvidenceLedger(out_dir / "evidence.jsonl")
    sealed_records = [
        ledger.append(_evidence_record(candidate))
        for candidate in sorted(candidates, key=lambda item: item.candidate_id)
    ]
    ledger_records = ledger.read_all(verify=True)
    if len(ledger_records) < len(sealed_records):
        msg = "evidence ledger verification count mismatch"
        raise ValueError(msg)
    catalog_payload = export_public_catalog(ledger_records, out_dir / "public_catalog.json")
    return ledger, sealed_records, catalog_payload


def _tile_area_km2(tiles: Sequence[_EvalTile]) -> float:
    return sum(
        float(tile.dem.shape[0] * tile.dem.shape[1]) * tile.resolution_m * tile.resolution_m / 1e6
        for tile in tiles
    )


def _site_metrics(
    tiles: Sequence[_EvalTile],
    survivors: Sequence[_Candidate],
) -> dict[str, object]:
    test_tiles = [tile for tile in tiles if tile.role == "test"]
    test_survivors = [candidate for candidate in survivors if candidate.tile.role == "test"]
    neg_tiles = [tile for tile in tiles if tile.role == "negative_control"]
    neg_survivors = [
        candidate for candidate in survivors if candidate.tile.role == "negative_control"
    ]
    test_area_km2 = _tile_area_km2(test_tiles)
    neg_area_km2 = _tile_area_km2(neg_tiles)
    test_metrics: dict[str, Any] | None = None
    if test_tiles and test_area_km2 > 0.0:
        references = [reference for tile in test_tiles for reference in _reference_items(tile)]
        detections = [_detection_item(candidate) for candidate in test_survivors]
        report = evaluate_site_detections(
            references,
            detections,
            area_km2=test_area_km2,
            resolution_m=float(np.mean([tile.resolution_m for tile in test_tiles])),
        )
        test_metrics = report.model_dump(mode="json")
    neg_fp_per_km2 = float(len(neg_survivors)) / neg_area_km2 if neg_area_km2 > 0.0 else 0.0
    return {
        "n_test_tiles": len(test_tiles),
        "n_negative_control_tiles": len(neg_tiles),
        "n_surviving_test": len(test_survivors),
        "n_surviving_negative_control": len(neg_survivors),
        "test_area_km2": test_area_km2,
        "negative_control_area_km2": neg_area_km2,
        "negative_control_fp_per_km2": neg_fp_per_km2,
        "test_metrics": test_metrics,
    }


def _critic_accepted(
    candidate: _Candidate,
    *,
    min_prob: float = DEFAULT_CRITIC_PROB_THRESHOLD,
) -> bool:
    verdict = candidate.critic_verdict
    if not isinstance(verdict, dict):
        return False
    if verdict.get("winning_hypothesis") != "archaeological_earthwork":
        return False
    probability = verdict.get("calibrated_arch_prob")
    return (
        isinstance(probability, (int, float))
        and not isinstance(probability, bool)
        and float(probability) >= min_prob
    )


def _stage_detection_metrics(
    tiles: Sequence[_EvalTile],
    candidates: Sequence[_Candidate],
) -> dict[str, float | int]:
    test_tiles = [tile for tile in tiles if tile.role == "test"]
    test_candidates = [candidate for candidate in candidates if candidate.tile.role == "test"]
    neg_tiles = [tile for tile in tiles if tile.role == "negative_control"]
    neg_candidates = [
        candidate for candidate in candidates if candidate.tile.role == "negative_control"
    ]
    test_area_km2 = _tile_area_km2(test_tiles)
    neg_area_km2 = _tile_area_km2(neg_tiles)
    recall = 0.0
    precision = 0.0
    n_matched = 0
    if test_tiles and test_area_km2 > 0.0:
        references = [reference for tile in test_tiles for reference in _reference_items(tile)]
        detections = [_detection_item(candidate) for candidate in test_candidates]
        report = evaluate_site_detections(
            references,
            detections,
            area_km2=test_area_km2,
            resolution_m=float(np.mean([tile.resolution_m for tile in test_tiles])),
            bootstrap_iters=1,
        )
        recall = float(report.recall)
        precision = float(report.precision)
        n_matched = int(report.n_matched)
    fp_per_km2 = float(len(neg_candidates)) / neg_area_km2 if neg_area_km2 > 0.0 else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "n_matched": n_matched,
        "n_test": len(test_candidates),
        "n_negative_control": len(neg_candidates),
        "negative_control_fp_per_km2": fp_per_km2,
    }


def _site_breakdown(
    tiles: Sequence[_EvalTile],
    survivors: Sequence[_Candidate],
    *,
    decoded_candidates: Sequence[_Candidate],
    decoded_by_site: Mapping[str, int],
    max_score_by_site: Mapping[str, float],
    critic_verdicts_by_site: Mapping[str, int],
    critic_failures_by_site: Mapping[str, int],
) -> dict[str, dict[str, object]]:
    tiles_by_site: dict[str, list[_EvalTile]] = {}
    for tile in tiles:
        tiles_by_site.setdefault(tile.site_id, []).append(tile)
    survivors_by_site: dict[str, list[_Candidate]] = {}
    for candidate in survivors:
        survivors_by_site.setdefault(candidate.tile.site_id, []).append(candidate)
    decoded_by_site_candidates: dict[str, list[_Candidate]] = {}
    for candidate in decoded_candidates:
        decoded_by_site_candidates.setdefault(candidate.tile.site_id, []).append(candidate)
    breakdown: dict[str, dict[str, object]] = {}
    for site_id, site_tiles in tiles_by_site.items():
        site_survivors = survivors_by_site.get(site_id, [])
        references = [reference for tile in site_tiles for reference in _reference_items(tile)]
        detections = [_detection_item(candidate) for candidate in site_survivors]
        report = evaluate_site_detections(
            references,
            detections,
            area_km2=_tile_area_km2(site_tiles),
            resolution_m=float(np.mean([tile.resolution_m for tile in site_tiles])),
            bootstrap_iters=1,
        )
        veto_reasons = sorted(
            {
                reason
                for candidate in decoded_by_site_candidates.get(site_id, [])
                if not candidate.decision.passed
                for reason in candidate.decision.reasons
            }
        )
        breakdown[site_id] = {
            "role": site_tiles[0].role,
            "n_decoded": int(decoded_by_site.get(site_id, 0)),
            "n_veto_passed": len(site_survivors),
            "n_matched": int(report.n_matched),
            "n_critic_verdicts": int(critic_verdicts_by_site.get(site_id, 0)),
            "n_critic_failures": int(critic_failures_by_site.get(site_id, 0)),
            "max_score": float(max_score_by_site.get(site_id, 0.0)),
            "veto_reasons": veto_reasons,
        }
    return breakdown


def run_site_evaluation(
    *,
    checkpoint: Path,
    test_manifest: Path,
    out_dir: Path,
    backbone: str = "convnext_small",
    aerial_backbone: str | None = "resnet18",
    hidden_dim: int = 128,
    device: str | torch.device | None = "auto",
    score_threshold: float = 0.35,
    critic_backend: str = "none",
    critic_model: str | None = None,
    critic_adapter: Path | None = None,
    max_critic_plates: int = 8,
    tta: bool = DEFAULT_TTA,
    terrain_floor_weight: float = DEFAULT_TERRAIN_FLOOR_WEIGHT,
    critic_prob_threshold: float = DEFAULT_CRITIC_PROB_THRESHOLD,
) -> dict[str, object]:
    """Run proposer, vetoes, critic plates, sealed evidence, and site metrics on test sites."""
    if not 0.0 <= score_threshold <= 1.0:
        msg = f"score_threshold must lie in [0, 1], got {score_threshold}"
        raise ValueError(msg)
    if not 0.0 <= terrain_floor_weight <= 1.0:
        msg = f"terrain_floor_weight must lie in [0, 1], got {terrain_floor_weight}"
        raise ValueError(msg)
    if not 0.0 <= critic_prob_threshold <= 1.0:
        msg = f"critic_prob_threshold must lie in [0, 1], got {critic_prob_threshold}"
        raise ValueError(msg)
    if max_critic_plates < 0:
        msg = f"max_critic_plates must be non-negative, got {max_critic_plates}"
        raise ValueError(msg)
    if critic_backend not in CRITIC_BACKENDS:
        msg = f"unsupported critic backend {critic_backend!r}"
        raise ValueError(msg)
    manifest_path = Path(test_manifest)
    test_entries, neg_entries = _load_test_manifest_entries(manifest_path)
    base = manifest_path.parent
    tiles = [
        _load_eval_tile(entry, role="test", base=base, index=index)
        for index, entry in enumerate(test_entries)
    ] + [
        _load_eval_tile(entry, role="negative_control", base=base, index=index)
        for index, entry in enumerate(neg_entries)
    ]
    checkpoint_path = Path(checkpoint)
    model, resolved_device, effective_aerial = _load_proposer_model(
        checkpoint_path,
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        device=device,
    )
    decoded_by_site, max_score_by_site, decoded_candidates, survivors = _decode_filter_tiles(
        model,
        tiles,
        device=resolved_device,
        score_threshold=score_threshold,
        tta=tta,
        terrain_floor_weight=terrain_floor_weight,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    survivors, plates_written, critic_verdicts_by_site, critic_failures_by_site = (
        _render_and_critic(
            survivors,
            out_dir,
            max_critic_plates=max_critic_plates,
            critic_backend=critic_backend,
            critic_model=critic_model,
            critic_adapter=critic_adapter,
        )
    )
    ledger, sealed_records, catalog_payload = _seal_evidence(survivors, out_dir)
    summary: dict[str, object] = {
        "checkpoint": str(checkpoint_path),
        "test_manifest": str(manifest_path),
        "backbone": backbone,
        "aerial_backbone": effective_aerial,
        "hidden_dim": hidden_dim,
        "score_threshold": score_threshold,
        "tta": tta,
        "terrain_floor_weight": terrain_floor_weight,
        "critic_prob_threshold": critic_prob_threshold,
        "n_tiles": len(tiles),
        "n_decoded_candidates": sum(decoded_by_site.values()),
        "n_veto_passed": len(survivors),
        "critic_backend": critic_backend,
        "n_plates": plates_written,
        "n_critic_verdicts": sum(critic_verdicts_by_site.values()),
        "n_critic_failures": sum(critic_failures_by_site.values()),
        "evidence_records": len(sealed_records),
        "evidence_ledger_records": len(sealed_records),
        "public_catalog_records": int(cast("int", catalog_payload.get("record_count", 0))),
        "public_catalog_withheld": int(cast("int", catalog_payload.get("withheld_count", 0))),
        "evidence_ledger": str(ledger.path),
        "public_catalog": str(out_dir / "public_catalog.json"),
    }
    summary.update(_site_metrics(tiles, survivors))
    proposer_stage = _stage_detection_metrics(tiles, decoded_candidates)
    summary["proposer_only_metrics"] = {
        "recall": proposer_stage["recall"],
        "precision": proposer_stage["precision"],
        "n_matched": proposer_stage["n_matched"],
        "n_decoded_test": proposer_stage["n_test"],
        "n_decoded_negative_control": proposer_stage["n_negative_control"],
        "negative_control_fp_per_km2": proposer_stage["negative_control_fp_per_km2"],
    }
    critic_survivors = [
        candidate
        for candidate in survivors
        if _critic_accepted(candidate, min_prob=critic_prob_threshold)
    ]
    post_critic_stage = _stage_detection_metrics(tiles, critic_survivors)
    summary["post_critic_metrics"] = {
        "recall": post_critic_stage["recall"],
        "precision": post_critic_stage["precision"],
        "n_matched": post_critic_stage["n_matched"],
        "n_surviving_test": post_critic_stage["n_test"],
        "n_surviving_negative_control": post_critic_stage["n_negative_control"],
        "negative_control_fp_per_km2": post_critic_stage["negative_control_fp_per_km2"],
    }
    summary["by_site"] = _site_breakdown(
        tiles,
        survivors,
        decoded_candidates=decoded_candidates,
        decoded_by_site=decoded_by_site,
        max_score_by_site=max_score_by_site,
        critic_verdicts_by_site=critic_verdicts_by_site,
        critic_failures_by_site=critic_failures_by_site,
    )
    write_json(out_dir / "eval_summary.json", summary)
    return summary
