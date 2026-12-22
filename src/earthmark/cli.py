"""Typer command-line interface for Earthmark v2."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import rasterio
import torch
import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from earthmark.arrays import fill_nonfinite_nearest
from earthmark.config import ROOT, load_region_config
from earthmark.critic import (
    HYPOTHESIS_NAMES,
    CriticVerdict,
    export_mlx_vlm_sft_dataset,
)
from earthmark.eval import (
    DetectionItem,
    ReferenceItem,
    evaluate_site_detections,
    run_planted_calibration,
)
from earthmark.jsonio import read_json, write_json
from earthmark.models import (
    CLASS_NAMES,
    DinoCVModel,
    DinoCVTrainer,
    DualStreamProposer,
    SiteTileSample,
    TopographyMatchedSampler,
    assert_site_disjoint,
    resolve_device,
    train_proposer,
)
from earthmark.pipeline import (
    ScanConfig,
    build_discovery_explorer,
    build_proposer_detector,
    build_vlm_sft_from_train_manifest,
    ingest_southwest,
    load_ssl_encoder_weights,
    mine_hard_negatives_and_finetune,
    run_arizona_scan,
    run_site_evaluation,
)
from earthmark.pipeline.infer import (
    CRITIC_BACKENDS,
    _load_checkpoint_tensors,
    _load_matching_tensors,
    build_planted_aug_samples,
    clamped_window,
    filter_oversized_positive_samples,
    render_plate,
    safe_name,
)
from earthmark.pipeline.ingest import refresh_overpass_vectors
from earthmark.pipeline.scan import ARIZONA_PRIORITY_CORRIDORS
from earthmark.release import ReleaseSpec, export_hf_release_bundle
from earthmark.sources import load_preserved_southwest_labels
from earthmark.terrain import (
    DENSITY_STRATA,
    METRIC_BAND_NAMES,
    CrossSectionReport,
    FeatureKind,
    FixedMetricConfig,
    PlantedFeature,
    PlantedTile,
    derive_fixed_metric_stack,
    find_pdal_binary,
    generate_synthetic_hill_dem,
    inject_planted_features,
    measure_candidate_sections,
    render_chiba_red_relief,
    render_multi_hillshade,
    topographic_openness_and_svf,
)
from earthmark.vetoes import VetoDecision, VetoStack

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from earthmark.eval import PlantedCalibrationReport
    from earthmark.pipeline.infer import DetectorFn
    from earthmark.pipeline.scan import PriorityCorridor

type BoxPx = tuple[float, float, float, float]

PLANTED_BASE_RELIEF_M = 1.0

app = typer.Typer(no_args_is_help=True, help="Earthmark v2 earthwork detection pipeline CLI.")
console = Console()


@dataclass(frozen=True, slots=True)
class _PlantedFeatureAdapter:
    """Adapter presenting a planted feature with tile pixel bounding boxes."""

    class_name: str
    bbox: BoxPx


@dataclass(frozen=True, slots=True)
class _PlantedTileAdapter:
    """Adapter wrapping a ``PlantedTile`` for the calibration harness protocols."""

    raw: PlantedTile
    features: tuple[_PlantedFeatureAdapter, ...]
    decoys: tuple[_PlantedFeatureAdapter, ...]
    ground_density_pts_per_m2: float

    @property
    def tile_id(self) -> str:
        """Unique tile identifier."""
        return self.raw.tile_id

    @property
    def dem(self) -> NDArray[np.float32]:
        """Observed LiDAR DEM in metres."""
        return self.raw.dem_observed

    @property
    def resolution_m(self) -> float:
        """Square pixel resolution in metres."""
        return self.raw.resolution_m

    @property
    def density_stratum(self) -> str:
        """Simulated LiDAR density stratum name."""
        return self.raw.density_stratum


def _preserved_labels_path() -> Path | None:
    relative = Path("data_v2/preserved_v1_labels/labels_arch.geojson")
    for candidate in (Path.cwd() / relative, ROOT / relative):
        if candidate.is_file():
            return candidate
    return None


def _load_geotiff_dem(path: Path) -> tuple[NDArray[np.float64], float]:
    if not path.is_file():
        msg = f"DEM GeoTIFF not found: {path}"
        raise typer.BadParameter(msg)
    with rasterio.open(path) as dataset:
        raw = dataset.read(1)
        nodata = dataset.nodata
        transform = dataset.transform
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        msg = f"DEM GeoTIFF must hold a non-empty 2-D band, got shape {array.shape}"
        raise ValueError(msg)
    if nodata is not None and math.isfinite(float(nodata)):
        array = np.where(np.isclose(array, float(nodata), rtol=0.0, atol=0.0), np.nan, array)
    resolution = abs(float(transform.a))
    if not math.isfinite(resolution) or resolution <= 0.0:
        resolution = 0.0
    return array, resolution


def _write_rgb_png(path: Path, rgb: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path, format="PNG")


def _feature_bbox(feature: PlantedFeature, resolution_m: float, shape: tuple[int, int]) -> BoxPx:
    height, width = shape
    row, col = feature.center_yx
    half_px = feature.half_extent_m / resolution_m
    x_min = float(np.clip(col - half_px, 0.0, float(width)))
    x_max = float(np.clip(col + half_px, 0.0, float(width)))
    y_min = float(np.clip(row - half_px, 0.0, float(height)))
    y_max = float(np.clip(row + half_px, 0.0, float(height)))
    return (x_min, y_min, x_max, y_max)


def _adapt_feature(
    feature: PlantedFeature,
    resolution_m: float,
    shape: tuple[int, int],
) -> _PlantedFeatureAdapter:
    return _PlantedFeatureAdapter(
        class_name=feature.kind.value,
        bbox=_feature_bbox(feature, resolution_m, shape),
    )


def _adapt_planted_tile(tile: PlantedTile) -> _PlantedTileAdapter:
    shape = (int(tile.dem_observed.shape[0]), int(tile.dem_observed.shape[1]))
    features: list[_PlantedFeatureAdapter] = []
    decoys: list[_PlantedFeatureAdapter] = []
    for feature in tile.features:
        adapted = _adapt_feature(feature, tile.resolution_m, shape)
        if feature.is_positive:
            features.append(adapted)
        else:
            decoys.append(adapted)
    density = float(np.mean(np.asarray(tile.support_pts_m2, dtype=np.float64)))
    return _PlantedTileAdapter(
        raw=tile,
        features=tuple(features),
        decoys=tuple(decoys),
        ground_density_pts_per_m2=density,
    )


def _as_planted_adapter(tile: object) -> _PlantedTileAdapter:
    if not isinstance(tile, _PlantedTileAdapter):
        msg = f"expected adapted planted tile, got {type(tile).__name__}"
        raise TypeError(msg)
    return tile


def _planted_relief_fn(tile: object) -> Sequence[np.ndarray]:
    adapter = _as_planted_adapter(tile)
    raw = adapter.raw
    stack = derive_fixed_metric_stack(
        raw.dem_observed,
        raw.resolution_m,
        support_pts_m2=raw.support_pts_m2,
    )
    return [np.asarray(band) for band in stack]


def _candidate_veto(
    adapter: _PlantedTileAdapter,
    bbox: BoxPx,
) -> VetoDecision:
    raw = adapter.raw
    resolution = raw.resolution_m
    dem = np.asarray(raw.dem_observed, dtype=np.float64)
    support = np.asarray(raw.support_pts_m2, dtype=np.float64)
    height, width = dem.shape
    x_min, y_min, x_max, y_max = bbox
    center_x = 0.5 * (x_min + x_max)
    center_y = 0.5 * (y_min + y_max)
    half_x = max(0.5 * (x_max - x_min), 1.0)
    half_y = max(0.5 * (y_max - y_min), 1.0)
    radius_px = max(half_x, half_y)
    radius_m = max(radius_px * resolution, 2.0 * resolution)
    window_half = max(math.ceil(1.6 * radius_px) + 2, 5)
    row_start, row_stop = clamped_window(center_y, window_half, height)
    col_start, col_stop = clamped_window(center_x, window_half, width)
    window_dem = fill_nonfinite_nearest(
        dem[row_start:row_stop, col_start:col_stop],
        context="DEM",
    )
    support_window = support[row_start:row_stop, col_start:col_stop]
    support_mean = float(np.mean(np.where(np.isfinite(support_window), support_window, 0.0)))
    section = measure_candidate_sections(
        raw.dem_observed,
        (center_y, center_x),
        radius_m,
        resolution,
    )
    return VetoStack(resolution_m=resolution).evaluate(
        window_dem,
        support_pts_m2=support_mean,
        radius_m=radius_m,
        section=section,
        require_closure=False,
    )


def _planted_veto_fn(tile: object, bbox: BoxPx) -> VetoDecision:
    return _candidate_veto(_as_planted_adapter(tile), bbox)


def _stratum_summary(report: PlantedCalibrationReport) -> dict[str, int | float]:
    return {
        "tiles": report.tiles,
        "total_positives": report.total_positives,
        "found_positives": report.found_positives,
        "positive_recall": report.positive_recall,
        "total_decoys": report.total_decoys,
        "triggered_decoys": report.triggered_decoys,
        "decoy_fp_rate": report.decoy_fp_rate,
    }


def _generate_planted_tiles(
    tiles: int,
    *,
    size: int,
    resolution_m: float,
    seed: int,
) -> list[_PlantedTileAdapter]:
    adapted: list[_PlantedTileAdapter] = []
    for index in range(tiles):
        stratum = DENSITY_STRATA[index % len(DENSITY_STRATA)][0]
        base_dem = generate_synthetic_hill_dem(
            size=size,
            resolution_m=resolution_m,
            seed=seed + index,
            relief_m=PLANTED_BASE_RELIEF_M,
        )
        tile = inject_planted_features(
            base_dem,
            tile_id=f"planted_{index:03d}",
            resolution_m=resolution_m,
            density_stratum=stratum,
            seed=seed + index,
        )
        adapted.append(_adapt_planted_tile(tile))
    return adapted


def _run_planted_subset(
    adapted: Sequence[_PlantedTileAdapter],
    detector: DetectorFn | None,
) -> PlantedCalibrationReport:
    if detector is None:
        return run_planted_calibration(
            adapted,
            relief_fn=_planted_relief_fn,
            veto_fn=_planted_veto_fn,
        )
    return run_planted_calibration(
        adapted,
        relief_fn=_planted_relief_fn,
        detector_fn=detector,
        veto_fn=_planted_veto_fn,
    )


def _print_report_table(
    report: PlantedCalibrationReport,
    by_stratum: Mapping[str, dict[str, int | float]],
) -> None:
    table = Table(title="Planted calibration benchmark")
    table.add_column("Scope")
    table.add_column("Tiles", justify="right")
    table.add_column("Found/Labels", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("Decoys triggered", justify="right")
    table.add_row(
        "overall",
        str(report.tiles),
        f"{report.found_positives}/{report.total_positives}",
        f"{report.positive_recall:.3f}",
        f"{report.triggered_decoys}/{report.total_decoys}",
    )
    for name, summary in sorted(report.by_density.items()):
        table.add_row(
            f"density {name}",
            str(summary["tiles"]),
            f"{summary['found']}/{summary['positives']}",
            f"{float(summary['recall']):.3f}",
            f"{summary['triggered_decoys']}/{summary['decoys']}",
        )
    for stratum, summary in by_stratum.items():
        table.add_row(
            f"stratum {stratum}",
            str(summary["tiles"]),
            f"{summary['found_positives']}/{summary['total_positives']}",
            f"{summary['positive_recall']:.3f}",
            f"{summary['triggered_decoys']}/{summary['total_decoys']}",
        )
    console.print(table)


def _load_npy_array(path: Path, *, context: str) -> np.ndarray:
    if not path.is_file():
        msg = f"{context} file not found: {path}"
        raise typer.BadParameter(msg)
    return np.asarray(np.load(path, allow_pickle=False))


def _require_terrain_stack(array: np.ndarray, *, context: str) -> NDArray[np.float32]:
    stack = np.asarray(array, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] != len(METRIC_BAND_NAMES):
        msg = f"{context} must be an ({len(METRIC_BAND_NAMES)}, H, W) stack, got {stack.shape}"
        raise ValueError(msg)
    if not np.isfinite(stack).all():
        msg = f"{context} must contain only finite values"
        raise ValueError(msg)
    return stack


def _stack_batches(stacks: Sequence[NDArray[np.float32]], batch_size: int) -> list[torch.Tensor]:
    batches: list[torch.Tensor] = []
    for start in range(0, len(stacks), batch_size):
        chunk = stacks[start : start + batch_size]
        array = np.asarray(np.stack(chunk, axis=0), dtype=np.float32)
        batches.append(torch.from_numpy(array))
    return batches


def _synthetic_ssl_stacks(
    count: int,
    *,
    size: int,
    resolution_m: float,
    seed: int,
) -> list[NDArray[np.float32]]:
    stacks: list[NDArray[np.float32]] = []
    for index in range(count):
        dem = generate_synthetic_hill_dem(
            size=size,
            resolution_m=resolution_m,
            seed=seed + index,
        )
        stacks.append(derive_fixed_metric_stack(dem, resolution_m))
    return stacks


def _class_index_for_feature(kind: FeatureKind) -> int:
    mapping: dict[FeatureKind, str] = {
        FeatureKind.STONE_RING: "enclosure",
        FeatureKind.RECTANGULAR_COMPOUND: "compound",
        FeatureKind.MOUND: "mound",
        FeatureKind.LINEAR_CANAL: "linear_earthwork",
    }
    return CLASS_NAMES.index(mapping[kind])


def _synthetic_training_sample(
    index: int,
    *,
    size: int,
    resolution_m: float,
    seed: int,
    positive: bool,
    site_id: str,
) -> SiteTileSample:
    base_dem = generate_synthetic_hill_dem(
        size=size,
        resolution_m=resolution_m,
        seed=seed + index,
    )
    if positive:
        tile = inject_planted_features(
            base_dem,
            tile_id=f"synthetic_{index:03d}",
            resolution_m=resolution_m,
            density_stratum=">=5",
            seed=seed + index,
        )
        stack = derive_fixed_metric_stack(
            tile.dem_observed,
            resolution_m,
            support_pts_m2=tile.support_pts_m2,
        )
        fg_mask = np.zeros((size, size), dtype=np.float32)
        class_mask = np.zeros((size, size), dtype=np.int64)
        for feature in tile.features:
            if not feature.is_positive:
                continue
            bbox = _feature_bbox(feature, resolution_m, (size, size))
            x_min = max(0, math.floor(bbox[0]))
            y_min = max(0, math.floor(bbox[1]))
            x_max = min(size, math.ceil(bbox[2]))
            y_max = min(size, math.ceil(bbox[3]))
            if x_max <= x_min or y_max <= y_min:
                continue
            fg_mask[y_min:y_max, x_min:x_max] = 1.0
            class_mask[y_min:y_max, x_min:x_max] = _class_index_for_feature(feature.kind)
        dem = np.asarray(tile.dem_true, dtype=np.float64)
    else:
        stack = derive_fixed_metric_stack(base_dem, resolution_m)
        fg_mask = np.zeros((size, size), dtype=np.float32)
        class_mask = np.zeros((size, size), dtype=np.int64)
        dem = np.asarray(base_dem, dtype=np.float64)
    finite_dem = fill_nonfinite_nearest(dem, context="DEM")
    cfg = FixedMetricConfig()
    slope_deg = float(np.mean(np.asarray(stack[6], dtype=np.float64) * cfg.slope_max_deg))
    curvature = np.gradient(np.gradient(finite_dem, resolution_m, axis=0), resolution_m, axis=0)
    return SiteTileSample(
        sample_id=f"synthetic_{index:03d}",
        site_id=site_id,
        terrain=np.asarray(stack, dtype=np.float32),
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=slope_deg,
        mean_elevation_m=float(np.mean(finite_dem)),
        curvature_std=float(np.std(curvature)),
        is_positive=positive,
        aerial=None,
    )


def _synthetic_train_fixture(
    *,
    size: int,
    resolution_m: float,
    seed: int,
) -> tuple[list[SiteTileSample], list[SiteTileSample]]:
    train_samples = [
        _synthetic_training_sample(
            0,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=True,
            site_id="train_site_a",
        ),
        _synthetic_training_sample(
            1,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=True,
            site_id="train_site_b",
        ),
        _synthetic_training_sample(
            2,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=False,
            site_id="train_site_c",
        ),
        _synthetic_training_sample(
            3,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=False,
            site_id="train_site_d",
        ),
    ]
    val_samples = [
        _synthetic_training_sample(
            10,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=True,
            site_id="val_site_a",
        ),
        _synthetic_training_sample(
            11,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
            positive=False,
            site_id="val_site_b",
        ),
    ]
    return train_samples, val_samples


def _apply_topography_sampler(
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


def _as_mapping(value: object, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        msg = f"{context} must be a JSON object"
        raise TypeError(msg)
    return cast("dict[str, Any]", value)


def _optional_str(mapping: Mapping[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        msg = f"{key!r} must be a non-empty string"
        raise ValueError(msg)
    return value


def _require_str(mapping: Mapping[str, Any], key: str) -> str:
    value = _optional_str(mapping, key)
    if value is None:
        msg = f"missing required string field {key!r}"
        raise ValueError(msg)
    return value


def _optional_float(mapping: Mapping[str, Any], key: str, *, default: float) -> float:
    value = mapping.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{key!r} must be a finite number"
        raise TypeError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"{key!r} must be a finite number"
        raise ValueError(msg)
    return number


def _optional_bool(mapping: Mapping[str, Any], key: str, *, default: bool) -> bool:
    value = mapping.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        msg = f"{key!r} must be a boolean"
        raise TypeError(msg)
    return value


def _optional_path(mapping: Mapping[str, Any], key: str, *, base: Path) -> Path | None:
    raw = _optional_str(mapping, key)
    if raw is None:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate


def _parse_vec2(value: object, *, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        msg = f"{name} must be a list of two numbers"
        raise ValueError(msg)
    items = cast("list[object] | tuple[object, ...]", value)
    first, second = items[0], items[1]
    if (
        isinstance(first, bool)
        or isinstance(second, bool)
        or not isinstance(first, (int, float))
        or not isinstance(second, (int, float))
    ):
        msg = f"{name} must contain numbers"
        raise TypeError(msg)
    return (float(first), float(second))


def _parse_vec4(value: object, *, name: str) -> BoxPx:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        msg = f"{name} must be a list of four numbers"
        raise ValueError(msg)
    items = cast("list[object] | tuple[object, ...]", value)
    numbers: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            msg = f"{name} must contain numbers"
            raise TypeError(msg)
        numbers.append(float(item))
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def _load_manifest_sample(entry: object, *, base: Path, index: int) -> SiteTileSample:
    mapping = _as_mapping(entry, context=f"manifest sample {index}")
    sample_id = _optional_str(mapping, "sample_id") or f"sample_{index:03d}"
    site_id = _optional_str(mapping, "site_id") or f"site_{index:03d}"
    terrain_path = _optional_path(mapping, "terrain", base=base)
    if terrain_path is None:
        msg = f"manifest sample {sample_id!r} requires a 'terrain' .npy path"
        raise ValueError(msg)
    terrain = _require_terrain_stack(
        _load_npy_array(terrain_path, context="terrain"),
        context=f"sample {sample_id!r} terrain",
    )
    height, width = int(terrain.shape[-2]), int(terrain.shape[-1])
    fg_path = _optional_path(mapping, "fg_mask", base=base)
    if fg_path is None:
        fg_mask: NDArray[np.float32] = np.zeros((height, width), dtype=np.float32)
    else:
        fg_raw = np.asarray(_load_npy_array(fg_path, context="fg_mask"), dtype=np.float32)
        if fg_raw.shape not in {(height, width), (1, height, width)}:
            msg = (
                f"sample {sample_id!r} fg_mask shape {fg_raw.shape} does not match "
                f"terrain {(height, width)}"
            )
            raise ValueError(msg)
        fg_mask = fg_raw
    class_path = _optional_path(mapping, "class_mask", base=base)
    if class_path is None:
        class_mask: NDArray[np.int64] = np.zeros((height, width), dtype=np.int64)
    else:
        class_raw = np.asarray(_load_npy_array(class_path, context="class_mask"), dtype=np.int64)
        if class_raw.shape not in {(height, width), (1, height, width)}:
            msg = (
                f"sample {sample_id!r} class_mask shape {class_raw.shape} does not match "
                f"terrain {(height, width)}"
            )
            raise ValueError(msg)
        class_mask = class_raw
    aerial_path = _optional_path(mapping, "aerial", base=base)
    aerial: NDArray[np.float32] | None = None
    if aerial_path is not None:
        aerial_raw = np.asarray(_load_npy_array(aerial_path, context="aerial"), dtype=np.float32)
        if aerial_raw.ndim != 3 or aerial_raw.shape[-2:] != (height, width):
            msg = (
                f"sample {sample_id!r} aerial shape {aerial_raw.shape} does not match "
                f"terrain {(height, width)}"
            )
            raise ValueError(msg)
        aerial = aerial_raw
    return SiteTileSample(
        sample_id=sample_id,
        site_id=site_id,
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=_optional_float(mapping, "mean_slope_deg", default=0.0),
        mean_elevation_m=_optional_float(mapping, "mean_elevation_m", default=0.0),
        curvature_std=_optional_float(mapping, "curvature_std", default=0.0),
        is_positive=_optional_bool(mapping, "is_positive", default=False),
        aerial=aerial,
    )


def _load_train_manifest(path: Path) -> tuple[list[SiteTileSample], list[SiteTileSample]]:
    if not path.is_file():
        msg = f"manifest not found: {path}"
        raise typer.BadParameter(msg)
    payload = read_json(path)
    base = path.parent
    train_entries: list[object] = []
    val_entries: list[object] = []
    if isinstance(payload, list):
        for entry in payload:
            mapping = _as_mapping(entry, context="manifest entry")
            split = _require_str(mapping, "split")
            if split == "train":
                train_entries.append(mapping)
            elif split == "val":
                val_entries.append(mapping)
            else:
                msg = f"unsupported split {split!r}; expected 'train' or 'val'"
                raise ValueError(msg)
    elif isinstance(payload, dict):
        mapping = cast("dict[str, Any]", payload)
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
        _load_manifest_sample(entry, base=base, index=index)
        for index, entry in enumerate(train_entries)
    ]
    val_samples = [
        _load_manifest_sample(entry, base=base, index=index)
        for index, entry in enumerate(val_entries)
    ]
    return train_samples, val_samples


def _render_candidate_plate(
    *,
    candidate_id: str,
    dem: np.ndarray,
    stack: NDArray[np.float32],
    support_pts_m2: np.ndarray | None,
    resolution_m: float,
    center_yx: tuple[float, float],
    radius_m: float,
    candidate_bbox_yx: BoxPx | None,
    plate_path: Path,
) -> CrossSectionReport:
    filled = fill_nonfinite_nearest(dem, context="DEM")
    report = measure_candidate_sections(filled, center_yx, radius_m, resolution_m)
    render_plate(
        dem=filled,
        stack=stack,
        support=support_pts_m2,
        aerial=None,
        resolution_m=resolution_m,
        candidate_bbox_yx=candidate_bbox_yx,
        title=candidate_id,
        plate_path=plate_path,
        section=report,
    )
    return report


def _synthetic_verdict(candidate_id: str) -> CriticVerdict:
    scores: dict[str, float] = dict.fromkeys(HYPOTHESIS_NAMES, 0.05)
    scores["archaeological_earthwork"] = 0.82
    scores["natural_geology"] = 0.08
    return CriticVerdict.model_validate(
        {
            "scores": scores,
            "winning_hypothesis": "archaeological_earthwork",
            "calibrated_arch_prob": 0.74,
            "evidence_observations": [
                f"{candidate_id}: closed circular LRM anomaly with coherent radial rim"
            ],
            "falsifying_check": "field survey reports no wall or compaction anomaly",
            "backend": "synthetic",
        }
    )


def _synthetic_sft_records(
    destination: Path,
    *,
    size: int,
    resolution_m: float,
    seed: int,
) -> list[dict[str, object]]:
    base_dem = generate_synthetic_hill_dem(
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    tile = inject_planted_features(
        base_dem,
        tile_id="sft_synthetic",
        resolution_m=resolution_m,
        density_stratum=">=5",
        seed=seed,
    )
    height, width = int(tile.dem_true.shape[0]), int(tile.dem_true.shape[1])
    positives = [feature for feature in tile.features if feature.is_positive]
    if positives:
        feature = positives[0]
        center_yx = (float(feature.center_yx[0]), float(feature.center_yx[1]))
        radius_m = max(float(feature.half_extent_m), 2.0 * resolution_m)
        bbox_xy = _feature_bbox(feature, resolution_m, (height, width))
        candidate_bbox_yx: BoxPx | None = (bbox_xy[1], bbox_xy[0], bbox_xy[3], bbox_xy[2])
    else:
        center_yx = (height / 2.0, width / 2.0)
        radius_m = max(0.1 * min(height, width) * resolution_m, 2.0 * resolution_m)
        candidate_bbox_yx = None
    dem = np.asarray(tile.dem_true, dtype=np.float64)
    stack = derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=tile.support_pts_m2)
    plate_path = destination / "plates" / "synthetic_plate.png"
    _render_candidate_plate(
        candidate_id="synthetic_plate",
        dem=dem,
        stack=stack,
        support_pts_m2=np.asarray(tile.support_pts_m2, dtype=np.float64),
        resolution_m=resolution_m,
        center_yx=center_yx,
        radius_m=radius_m,
        candidate_bbox_yx=candidate_bbox_yx,
        plate_path=plate_path,
    )
    verdict = _synthetic_verdict("synthetic_plate")
    return [
        {
            "images": [str(plate_path)],
            "verdict": verdict,
            "context": "Synthetic planted tile offline smoke candidate",
        }
    ]


def _resolve_image_paths(mapping: Mapping[str, Any], *, base: Path) -> list[str]:
    for key in ("images", "plate_paths", "plate_path"):
        value = mapping.get(key)
        if value is None:
            continue
        raw_items: list[object]
        if isinstance(value, (str, Path)):
            raw_items = [value]
        elif isinstance(value, (list, tuple)):
            raw_items = list(cast("list[object] | tuple[object, ...]", value))
        else:
            msg = f"{key!r} must be a path or list of paths"
            raise TypeError(msg)
        paths: list[str] = []
        for item in raw_items:
            if not isinstance(item, str):
                msg = f"{key!r} entries must be paths"
                raise TypeError(msg)
            candidate = Path(item)
            if not candidate.is_absolute() and (base / candidate).is_file():
                candidate = base / candidate
            paths.append(str(candidate))
        if paths:
            return paths
    msg = "manifest candidate must provide at least one image path"
    raise ValueError(msg)


def _load_sft_dem(
    mapping: Mapping[str, Any],
    *,
    base: Path,
) -> tuple[NDArray[np.float64], float | None]:
    raw_path = _optional_path(mapping, "dem", base=base)
    if raw_path is None:
        msg = "manifest candidate requires a 'dem' path when images are absent"
        raise ValueError(msg)
    if raw_path.suffix.lower() == ".npy":
        array = np.asarray(_load_npy_array(raw_path, context="dem"), dtype=np.float64)
        if array.ndim != 2 or array.size == 0:
            msg = f"dem must be a non-empty 2-D array, got shape {array.shape}"
            raise ValueError(msg)
        return array, None
    dem, resolution = _load_geotiff_dem(raw_path)
    return dem, resolution


def _manifest_sft_record(
    entry: object,
    *,
    index: int,
    base: Path,
    destination: Path,
    default_resolution_m: float,
) -> dict[str, object]:
    mapping = _as_mapping(entry, context=f"SFT candidate {index}")
    candidate_id = _optional_str(mapping, "candidate_id") or f"candidate_{index:03d}"
    verdict_raw = mapping.get("verdict", mapping.get("critic_verdict"))
    if verdict_raw is None:
        msg = f"candidate {candidate_id!r} requires a 'verdict'"
        raise ValueError(msg)
    verdict = CriticVerdict.model_validate(verdict_raw)
    context = _optional_str(mapping, "context") or ""
    if "images" in mapping or "plate_paths" in mapping or "plate_path" in mapping:
        images = _resolve_image_paths(mapping, base=base)
    else:
        dem, file_resolution = _load_sft_dem(mapping, base=base)
        resolution = _optional_float(
            mapping,
            "resolution_m",
            default=default_resolution_m,
        )
        if "resolution_m" not in mapping and file_resolution is not None and file_resolution > 0.0:
            resolution = file_resolution
        filled = fill_nonfinite_nearest(dem, context="DEM")
        stack_path = _optional_path(mapping, "stack", base=base)
        if stack_path is not None:
            stack = _require_terrain_stack(
                _load_npy_array(stack_path, context="stack"),
                context=f"candidate {candidate_id!r} stack",
            )
            if stack.shape[-2:] != filled.shape:
                msg = (
                    f"candidate {candidate_id!r} stack shape {stack.shape[-2:]} does not match "
                    f"dem shape {filled.shape}"
                )
                raise ValueError(msg)
        else:
            stack = derive_fixed_metric_stack(filled, resolution)
        support_path = _optional_path(mapping, "support_pts_m2", base=base)
        support: NDArray[np.float64] | None = None
        if support_path is not None:
            support_raw = np.asarray(
                _load_npy_array(support_path, context="support_pts_m2"),
                dtype=np.float64,
            )
            if support_raw.shape != filled.shape:
                msg = (
                    f"candidate {candidate_id!r} support shape {support_raw.shape} does not match "
                    f"dem shape {filled.shape}"
                )
                raise ValueError(msg)
            support = support_raw
        height, width = filled.shape
        center_raw = mapping.get("center_yx")
        center_yx = (
            _parse_vec2(center_raw, name="center_yx")
            if center_raw is not None
            else (height / 2.0, width / 2.0)
        )
        default_radius = max(0.1 * min(height, width) * resolution, 2.0 * resolution)
        radius_m = _optional_float(mapping, "radius_m", default=default_radius)
        bbox_raw = mapping.get("candidate_bbox_yx")
        candidate_bbox_yx = (
            _parse_vec4(bbox_raw, name="candidate_bbox_yx") if bbox_raw is not None else None
        )
        plate_path = destination / "plates" / f"{safe_name(candidate_id)}.png"
        _render_candidate_plate(
            candidate_id=candidate_id,
            dem=filled,
            stack=stack,
            support_pts_m2=support,
            resolution_m=resolution,
            center_yx=center_yx,
            radius_m=radius_m,
            candidate_bbox_yx=candidate_bbox_yx,
            plate_path=plate_path,
        )
        images = [str(plate_path)]
    record: dict[str, object] = {"images": images, "verdict": verdict}
    if context:
        record["context"] = context
    return record


def _sft_records_from_manifest(
    manifest: Path,
    *,
    destination: Path,
    default_resolution_m: float,
) -> list[dict[str, object]]:
    if not manifest.is_file():
        msg = f"manifest not found: {manifest}"
        raise typer.BadParameter(msg)
    payload = read_json(manifest)
    entries: list[object]
    if isinstance(payload, list):
        entries = list(cast("list[Any]", payload))
    elif isinstance(payload, dict):
        mapping = cast("dict[str, Any]", payload)
        raw_entries = mapping.get("candidates", mapping.get("records"))
        if not isinstance(raw_entries, list):
            msg = "manifest object must contain a 'candidates' or 'records' list"
            raise TypeError(msg)
        entries = list(cast("list[object]", raw_entries))
    else:
        msg = "manifest must be a JSON object or list"
        raise TypeError(msg)
    return [
        _manifest_sft_record(
            entry,
            index=index,
            base=manifest.parent,
            destination=destination,
            default_resolution_m=default_resolution_m,
        )
        for index, entry in enumerate(entries)
    ]


def _geojson_feature_entry(feature: object, *, source: Path) -> dict[str, Any]:
    feature_map = _as_mapping(feature, context=f"{source.name} feature")
    props_raw = feature_map.get("properties")
    entry: dict[str, Any] = (
        dict(_as_mapping(props_raw, context=f"{source.name} feature properties"))
        if props_raw is not None
        else {}
    )
    geometry_raw = feature_map.get("geometry")
    if geometry_raw is None:
        return entry
    geometry = _as_mapping(geometry_raw, context=f"{source.name} feature geometry")
    if geometry.get("type") != "Point":
        msg = f"{source.name} only Point geometries are supported"
        raise ValueError(msg)
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
        msg = f"{source.name} Point geometry requires [lon, lat] coordinates"
        raise ValueError(msg)
    coord_items = cast("list[object] | tuple[object, ...]", coordinates)
    lon, lat = coord_items[0], coord_items[1]
    if (
        isinstance(lon, bool)
        or isinstance(lat, bool)
        or not isinstance(lon, (int, float))
        or not isinstance(lat, (int, float))
    ):
        msg = f"{source.name} Point coordinates must be numbers"
        raise TypeError(msg)
    entry.setdefault("lon", float(lon))
    entry.setdefault("lat", float(lat))
    return entry


def _iter_eval_entries(payload: object, *, source: Path) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [
            _as_mapping(item, context=f"{source.name} entry")
            for item in cast("list[object]", payload)
        ]
    if not isinstance(payload, dict):
        msg = f"evaluation input {source} must be a JSON object or list"
        raise TypeError(msg)
    mapping = cast("dict[str, Any]", payload)
    if mapping.get("type") == "FeatureCollection":
        features = mapping.get("features")
        if not isinstance(features, list):
            msg = f"{source.name} FeatureCollection requires a 'features' list"
            raise TypeError(msg)
        return [
            _geojson_feature_entry(feature, source=source)
            for feature in cast("list[object]", features)
        ]
    return [mapping]


def _build_eval_records(payload: object, *, source: Path, kind: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, entry in enumerate(_iter_eval_entries(payload, source=source)):
        record = dict(entry)
        record.setdefault("item_id", f"{kind}_{index:03d}")
        record.setdefault("site_id", "site")
        if "lat" not in record or "lon" not in record:
            msg = f"{source.name} {kind} entry {record['item_id']!r} requires lat and lon"
            raise ValueError(msg)
        if kind == "detection":
            record.setdefault("score", 1.0)
        else:
            record.setdefault("radius_m", 10.0)
        records.append(record)
    return records


@app.command("info")
def info() -> None:
    """Report runtime, device, PDAL, region, preserved labels, and optional VLM availability."""
    device = resolve_device("auto")
    pdal = find_pdal_binary()
    region = load_region_config("us_southwest")
    labels_path = _preserved_labels_path()
    if labels_path is None:
        label_summary = "not found"
    else:
        labels = load_preserved_southwest_labels(labels_path)
        label_summary = f"{len(labels)} labels ({labels_path})"
    mlx_vlm = "available" if importlib.util.find_spec("mlx_vlm") is not None else "unavailable"
    table = Table(title="Earthmark v2 environment", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    region_summary = (
        f"{region.region} | {region.name} | AOIs={len(region.aois)} | "
        f"CRS={region.metric_crs} | resolution={region.resolution_m} m"
    )
    rows = (
        ("Python", f"{platform.python_version()} ({sys.executable})"),
        ("PyTorch", str(torch.__version__)),
        ("Device", str(device)),
        ("PDAL", pdal if pdal is not None else "not found"),
        ("Region", region_summary),
        ("Preserved labels", label_summary),
        ("mlx_vlm", mlx_vlm),
    )
    for item, value in rows:
        table.add_row(item, value)
    console.print(table)


@app.command("terrain")
def terrain_command(
    *,
    dem: Annotated[Path | None, typer.Option("--dem", help="Input GeoTIFF DEM path.")] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Generate a synthetic offline DEM tile."),
    ] = False,
    size: Annotated[int, typer.Option("--size", help="Synthetic tile size in pixels.")] = 512,
    resolution_m: Annotated[
        float | None,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Synthetic DEM seed.")] = 42,
    radius_m: Annotated[
        float,
        typer.Option("--radius-m", help="Cross-section radius in metres."),
    ] = 25.0,
    out: Annotated[Path | None, typer.Option("--out", help="Output directory.")] = None,
) -> None:
    """Derive the fixed-metric relief stack, renders, and radial cross-section."""
    if (dem is None) == (not synthetic):
        msg = "provide exactly one of --dem or --synthetic"
        raise typer.BadParameter(msg)
    file_resolution: float | None = None
    if dem is not None:
        dem_array, file_resolution = _load_geotiff_dem(dem)
        source = str(dem)
    else:
        fallback_resolution = 0.5 if resolution_m is None else resolution_m
        dem_array = np.asarray(
            generate_synthetic_hill_dem(
                size=size,
                resolution_m=fallback_resolution,
                seed=seed,
            ),
            dtype=np.float64,
        )
        source = f"synthetic({size}x{size})"
    if resolution_m is not None:
        resolved_resolution = resolution_m
    elif file_resolution is not None and file_resolution > 0.0:
        resolved_resolution = file_resolution
    else:
        resolved_resolution = 0.5
    if not math.isfinite(resolved_resolution) or resolved_resolution <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolved_resolution}"
        raise typer.BadParameter(msg)
    stack = derive_fixed_metric_stack(dem_array, resolved_resolution)
    pos_deg, neg_deg, _ = topographic_openness_and_svf(dem_array, resolved_resolution)
    cfg = FixedMetricConfig()
    slope_deg = np.asarray(stack[6], dtype=np.float64) * cfg.slope_max_deg
    chiba = render_chiba_red_relief(
        pos_deg,
        neg_deg,
        slope_deg,
        slope_max_deg=cfg.slope_max_deg,
    )
    hillshade = render_multi_hillshade(dem_array, resolved_resolution)
    height, width = dem_array.shape
    cross_section = measure_candidate_sections(
        dem_array,
        (height / 2.0, width / 2.0),
        radius_m,
        resolved_resolution,
    )
    destination = out if out is not None else Path("runs_v2/terrain")
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "terrain_stack.npy", stack)
    _write_rgb_png(destination / "chiba_red_relief.png", chiba)
    _write_rgb_png(destination / "multi_hillshade.png", hillshade)
    cross_summary = cross_section.summary_dict()
    write_json(destination / "cross_section.json", cross_summary)
    summary: dict[str, object] = {
        "source": source,
        "shape": [int(height), int(width)],
        "resolution_m": resolved_resolution,
        "band_names": list(METRIC_BAND_NAMES),
        "radius_m": radius_m,
        "cross_section": cross_summary,
    }
    write_json(destination / "terrain_summary.json", summary)
    table = Table(title="Terrain relief outputs", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Source", source)
    table.add_row("Shape", f"{height}x{width}")
    table.add_row("Resolution", f"{resolved_resolution} m")
    table.add_row("Bands", ", ".join(METRIC_BAND_NAMES))
    table.add_row("Output", str(destination))
    table.add_row("max |dz|", f"{cross_section.max_delta_z_m:.3f} m")
    console.print(table)


@app.command("planted-bench")
def planted_bench_command(
    *,
    tiles: Annotated[int, typer.Option("--tiles", help="Number of planted tiles.")] = 6,
    size: Annotated[int, typer.Option("--size", help="Tile size in pixels.")] = 512,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Proposer checkpoint for learned detection."),
    ] = None,
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Terrain backbone matching the checkpoint."),
    ] = "convnext_small",
    aerial_backbone: Annotated[
        str,
        typer.Option("--aerial-backbone", help="Aerial backbone matching the checkpoint."),
    ] = "resnet18",
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="FPN hidden dimension matching the checkpoint."),
    ] = 128,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    score_threshold: Annotated[
        float,
        typer.Option("--score-threshold", help="Foreground probability threshold."),
    ] = 0.35,
    out: Annotated[Path | None, typer.Option("--out", help="Optional report directory.")] = None,
) -> None:
    """Run the planted calibration benchmark with fixed-metric relief and vetoes."""
    if tiles <= 0:
        msg = f"--tiles must be positive, got {tiles}"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    if not 0.0 <= score_threshold <= 1.0:
        msg = f"--score-threshold must lie in [0, 1], got {score_threshold}"
        raise typer.BadParameter(msg)
    detector: DetectorFn | None = None
    if checkpoint is not None:
        if not checkpoint.is_file():
            msg = f"--checkpoint file not found: {checkpoint}"
            raise typer.BadParameter(msg)
        detector = build_proposer_detector(
            checkpoint,
            backbone=backbone,
            aerial_backbone=aerial_backbone,
            hidden_dim=hidden_dim,
            device=device,
            score_threshold=score_threshold,
        )
    adapted = _generate_planted_tiles(
        tiles,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    report = _run_planted_subset(adapted, detector)
    by_stratum: dict[str, dict[str, int | float]] = {}
    for stratum_name, _, _ in DENSITY_STRATA:
        subset = [tile for tile in adapted if tile.density_stratum == stratum_name]
        if not subset:
            continue
        stratum_report = _run_planted_subset(subset, detector)
        by_stratum[stratum_name] = _stratum_summary(stratum_report)
    _print_report_table(report, by_stratum)
    if out is not None:
        payload = report.as_dict()
        payload["settings"] = {
            "tiles": tiles,
            "size": size,
            "resolution_m": resolution_m,
            "seed": seed,
            "checkpoint": None if checkpoint is None else str(checkpoint),
            "backbone": backbone if checkpoint is not None else None,
            "aerial_backbone": aerial_backbone if checkpoint is not None else None,
            "hidden_dim": hidden_dim if checkpoint is not None else None,
            "device": device if checkpoint is not None else None,
            "score_threshold": score_threshold if checkpoint is not None else None,
        }
        payload["by_stratum"] = by_stratum
        write_json(out / "report.json", payload)
        console.print(f"Wrote {out / 'report.json'}")


def _ssl_stacks(
    *,
    data_dir: Path | None,
    synthetic_tiles: int,
    size: int,
    resolution_m: float,
    seed: int,
) -> list[NDArray[np.float32]]:
    if data_dir is None:
        return _synthetic_ssl_stacks(
            synthetic_tiles,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
        )
    if not data_dir.is_dir():
        msg = f"data directory not found: {data_dir}"
        raise typer.BadParameter(msg)
    paths = sorted(data_dir.glob("*.npy"))
    if not paths:
        msg = f"no .npy terrain stacks found in {data_dir}"
        raise typer.BadParameter(msg)
    stacks: list[NDArray[np.float32]] = []
    reference_shape: tuple[int, ...] | None = None
    for path in paths:
        stack = _require_terrain_stack(
            _load_npy_array(path, context="terrain stack"),
            context=str(path),
        )
        if reference_shape is None:
            reference_shape = tuple(int(dimension) for dimension in stack.shape)
        elif stack.shape != reference_shape:
            msg = f"stack {path} shape {stack.shape} does not match {reference_shape}"
            raise ValueError(msg)
        stacks.append(stack)
    return stacks


@app.command("pretrain-ssl")
def pretrain_ssl_command(
    *,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Directory of 8-band .npy terrain stacks."),
    ] = None,
    synthetic_tiles: Annotated[
        int,
        typer.Option("--synthetic-tiles", help="Generate N synthetic terrain tiles offline."),
    ] = 0,
    size: Annotated[int, typer.Option("--size", help="Synthetic tile size in pixels.")] = 128,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    epochs: Annotated[int, typer.Option("--epochs", help="Training epochs.")] = 1,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Batch size.")] = 2,
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Timm backbone name."),
    ] = "resnet18",
    embedding_dim: Annotated[
        int,
        typer.Option("--embedding-dim", help="DINO embedding dimension."),
    ] = 16,
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="DINO head hidden dimension."),
    ] = 32,
    lr: Annotated[float, typer.Option("--lr", help="Learning rate.")] = 1e-3,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    out: Annotated[Path | None, typer.Option("--out", help="Output directory.")] = None,
) -> None:
    """Run local DINO-CV self-distillation over .npy terrain stacks or synthetic tiles."""
    if data_dir is None and synthetic_tiles <= 0:
        msg = "provide either --data-dir or a positive --synthetic-tiles count"
        raise typer.BadParameter(msg)
    if data_dir is not None and synthetic_tiles > 0:
        msg = "provide only one of --data-dir or --synthetic-tiles"
        raise typer.BadParameter(msg)
    if epochs <= 0 or batch_size <= 0:
        msg = "--epochs and --batch-size must be positive"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    stacks = _ssl_stacks(
        data_dir=data_dir,
        synthetic_tiles=synthetic_tiles,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    batches = _stack_batches(stacks, batch_size)
    torch.manual_seed(seed)
    model = DinoCVModel(
        backbone_name=backbone,
        in_channels=len(METRIC_BAND_NAMES),
        pretrained=False,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    )
    trainer = DinoCVTrainer(
        model,
        lr=lr,
        device=device,
        total_epochs=epochs,
        warmup_epochs=min(2, max(0, epochs - 1)),
    )
    losses = [float(trainer.train_epoch(batches)) for _ in range(epochs)]
    destination = out if out is not None else Path("runs_v2/pretrain_ssl")
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = trainer.model.save_encoder(destination / "encoder.pt")
    metrics: dict[str, object] = {
        "backbone": backbone,
        "device": str(trainer.device),
        "epochs": epochs,
        "tiles": len(stacks),
        "batch_size": batch_size,
        "losses": losses,
        "final_loss": losses[-1],
    }
    write_json(destination / "metrics.json", metrics)
    table = Table(title="DINO-CV pretraining", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Tiles", str(len(stacks)))
    table.add_row("Epochs", str(epochs))
    table.add_row("Device", str(trainer.device))
    table.add_row("Final loss", f"{losses[-1]:.4f}")
    table.add_row("Checkpoint", str(checkpoint))
    console.print(table)


def _load_training_samples(
    *,
    manifest: Path | None,
    synthetic: bool,
    size: int,
    resolution_m: float,
    seed: int,
) -> tuple[list[SiteTileSample], list[SiteTileSample]]:
    if synthetic:
        return _synthetic_train_fixture(
            size=size,
            resolution_m=resolution_m,
            seed=seed,
        )
    if manifest is None:
        msg = "provide exactly one of --manifest or --synthetic"
        raise typer.BadParameter(msg)
    return _load_train_manifest(manifest)


def _build_training_model(
    *,
    backbone: str,
    aerial_backbone: str,
    pretrained: bool,
    hidden_dim: int,
    has_aerial: bool,
    ssl_checkpoint: Path | None,
    init_checkpoint: Path | None,
) -> tuple[DualStreamProposer, int, int]:
    model = DualStreamProposer(
        terrain_backbone=backbone,
        aerial_backbone=aerial_backbone if has_aerial else None,
        pretrained=pretrained,
        hidden_dim=hidden_dim,
    )
    ssl_matched = 0 if ssl_checkpoint is None else load_ssl_encoder_weights(model, ssl_checkpoint)
    init_matched = 0
    if init_checkpoint is not None:
        init_matched = _load_matching_tensors(
            model,
            _load_checkpoint_tensors(init_checkpoint),
            label="warm-start",
            checkpoint_path=init_checkpoint,
        )
    return model, ssl_matched, init_matched


def _train_from_samples(
    *,
    model: DualStreamProposer,
    train_samples: Sequence[SiteTileSample],
    val_samples: Sequence[SiteTileSample],
    epochs: int,
    batch_size: int,
    lr: float,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    device: str,
    seed: int,
    hard_neg_rounds: int,
    save_path: Path,
) -> dict[str, float]:
    if hard_neg_rounds > 0:
        return mine_hard_negatives_and_finetune(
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
    return train_proposer(
        model,
        train_samples,
        val_samples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        device=device,
        seed=seed,
        save_path=save_path,
    )


def _validate_train_loss_args(
    *,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
) -> None:
    if not math.isfinite(pos_weight) or pos_weight <= 0.0:
        msg = f"--pos-weight must be positive and finite, got {pos_weight}"
        raise typer.BadParameter(msg)
    if not math.isfinite(neg_peak_weight) or neg_peak_weight < 0.0:
        msg = f"--neg-peak-weight must be non-negative and finite, got {neg_peak_weight}"
        raise typer.BadParameter(msg)
    if not math.isfinite(tversky_alpha) or tversky_alpha <= 0.0:
        msg = f"--tversky-alpha must be positive and finite, got {tversky_alpha}"
        raise typer.BadParameter(msg)
    if not math.isfinite(tversky_beta) or tversky_beta <= 0.0:
        msg = f"--tversky-beta must be positive and finite, got {tversky_beta}"
        raise typer.BadParameter(msg)


def _validate_train_command(
    *,
    manifest: Path | None,
    synthetic: bool,
    epochs: int,
    batch_size: int,
    resolution_m: float,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    hard_neg_rounds: int,
    planted_aug: int,
    max_pos_fg_fraction: float,
    ssl_checkpoint: Path | None,
    init_checkpoint: Path | None,
) -> None:
    if (manifest is None) == (not synthetic):
        msg = "provide exactly one of --manifest or --synthetic"
        raise typer.BadParameter(msg)
    if epochs <= 0 or batch_size <= 0:
        msg = "--epochs and --batch-size must be positive"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    _validate_train_loss_args(
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
    )
    if hard_neg_rounds < 0:
        msg = f"--hard-neg-rounds must be non-negative, got {hard_neg_rounds}"
        raise typer.BadParameter(msg)
    if planted_aug < 0:
        msg = f"--planted-aug must be non-negative, got {planted_aug}"
        raise typer.BadParameter(msg)
    if (
        not math.isfinite(max_pos_fg_fraction)
        or max_pos_fg_fraction <= 0.0
        or max_pos_fg_fraction > 1.0
    ):
        msg = f"--max-pos-fg-fraction must lie in (0, 1], got {max_pos_fg_fraction}"
        raise typer.BadParameter(msg)
    if ssl_checkpoint is not None and not ssl_checkpoint.is_file():
        msg = f"--ssl-checkpoint file not found: {ssl_checkpoint}"
        raise typer.BadParameter(msg)
    if init_checkpoint is not None and not init_checkpoint.is_file():
        msg = f"--init-checkpoint file not found: {init_checkpoint}"
        raise typer.BadParameter(msg)


def _run_synthetic_training(
    *,
    size: int,
    resolution_m: float,
    epochs: int,
    batch_size: int,
    backbone: str,
    aerial_backbone: str,
    hidden_dim: int,
    lr: float,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    seed: int,
    device: str,
    pretrained: bool,
    ssl_checkpoint: Path | None,
    init_checkpoint: Path | None,
    hard_neg_rounds: int,
    planted_aug: int,
    max_pos_fg_fraction: float,
    destination: Path,
) -> dict[str, object]:
    train_samples, val_samples = _load_training_samples(
        manifest=None,
        synthetic=True,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    train_samples, excluded_oversized = filter_oversized_positive_samples(
        train_samples,
        max_pos_fg_fraction=max_pos_fg_fraction,
    )
    train_samples = _apply_topography_sampler(train_samples, seed=seed)
    train_samples = _apply_planted_augmentation(
        train_samples,
        val_samples,
        planted_aug=planted_aug,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
        synthetic=True,
    )
    has_aerial = any(sample.aerial is not None for sample in [*train_samples, *val_samples])
    torch.manual_seed(seed)
    model, ssl_matched, init_matched = _build_training_model(
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        pretrained=pretrained,
        hidden_dim=hidden_dim,
        has_aerial=has_aerial,
        ssl_checkpoint=ssl_checkpoint,
        init_checkpoint=init_checkpoint,
    )
    destination.mkdir(parents=True, exist_ok=True)
    metrics = _train_from_samples(
        model=model,
        train_samples=train_samples,
        val_samples=val_samples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        device=device,
        seed=seed,
        hard_neg_rounds=hard_neg_rounds,
        save_path=destination / "proposer.pt",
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
        "init_checkpoint": None if init_checkpoint is None else str(init_checkpoint),
        "init_matched_tensors": init_matched,
        "hard_neg_rounds": hard_neg_rounds,
        "planted_aug": planted_aug,
        "excluded_oversized_positives": excluded_oversized,
        "pos_weight": pos_weight,
        "neg_peak_weight": neg_peak_weight,
        "tversky_alpha": tversky_alpha,
        "tversky_beta": tversky_beta,
    }
    write_json(destination / "history.json", summary)
    return summary


def _run_manifest_training(
    *,
    manifest: Path,
    size: int,
    resolution_m: float,
    epochs: int,
    batch_size: int,
    backbone: str,
    aerial_backbone: str,
    hidden_dim: int,
    lr: float,
    pos_weight: float,
    neg_peak_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    seed: int,
    device: str,
    pretrained: bool,
    ssl_checkpoint: Path | None,
    init_checkpoint: Path | None,
    hard_neg_rounds: int,
    planted_aug: int,
    max_pos_fg_fraction: float,
    destination: Path,
) -> dict[str, object]:
    train_samples, val_samples = _load_training_samples(
        manifest=manifest,
        synthetic=False,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
    )
    train_samples, excluded_oversized = filter_oversized_positive_samples(
        train_samples,
        max_pos_fg_fraction=max_pos_fg_fraction,
    )
    train_samples = _apply_topography_sampler(train_samples, seed=seed)
    train_samples = _apply_planted_augmentation(
        train_samples,
        val_samples,
        planted_aug=planted_aug,
        size=size,
        resolution_m=resolution_m,
        seed=seed,
        synthetic=False,
    )
    has_aerial = any(sample.aerial is not None for sample in [*train_samples, *val_samples])
    torch.manual_seed(seed)
    model, ssl_matched, init_matched = _build_training_model(
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        pretrained=pretrained,
        hidden_dim=hidden_dim,
        has_aerial=has_aerial,
        ssl_checkpoint=ssl_checkpoint,
        init_checkpoint=init_checkpoint,
    )
    destination.mkdir(parents=True, exist_ok=True)
    metrics = _train_from_samples(
        model=model,
        train_samples=train_samples,
        val_samples=val_samples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        device=device,
        seed=seed,
        hard_neg_rounds=hard_neg_rounds,
        save_path=destination / "proposer.pt",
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
        "init_checkpoint": None if init_checkpoint is None else str(init_checkpoint),
        "init_matched_tensors": init_matched,
        "hard_neg_rounds": hard_neg_rounds,
        "planted_aug": planted_aug,
        "excluded_oversized_positives": excluded_oversized,
        "pos_weight": pos_weight,
        "neg_peak_weight": neg_peak_weight,
        "tversky_alpha": tversky_alpha,
        "tversky_beta": tversky_beta,
    }
    write_json(destination / "history.json", summary)
    return summary


def _print_training_summary(
    summary: Mapping[str, object],
    *,
    destination: Path,
    ssl_checkpoint: Path | None,
    init_checkpoint: Path | None,
    hard_neg_rounds: int,
    planted_aug: int,
) -> None:
    metrics = cast("dict[str, float]", summary["metrics"])
    train_count = int(cast("int", summary["train_samples"]))
    val_count = int(cast("int", summary["val_samples"]))
    ssl_matched_count = int(cast("int", summary["ssl_matched_tensors"]))
    init_matched_count = int(cast("int", summary["init_matched_tensors"]))
    excluded_count = int(cast("int", summary["excluded_oversized_positives"]))
    table = Table(title="Proposer training", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Train samples", str(train_count))
    table.add_row("Val samples", str(val_count))
    table.add_row("Train loss", f"{metrics['train_loss']:.4f}")
    table.add_row("Val loss", f"{metrics['val_loss']:.4f}")
    table.add_row("Best val loss", f"{metrics['best_val_loss']:.4f}")
    if ssl_checkpoint is not None:
        table.add_row("SSL matched tensors", str(ssl_matched_count))
    if init_checkpoint is not None:
        table.add_row("Init matched tensors", str(init_matched_count))
    if hard_neg_rounds > 0:
        table.add_row("Hard-negative rounds", str(hard_neg_rounds))
    if planted_aug > 0:
        table.add_row("Planted augmentation", str(planted_aug))
    if excluded_count > 0:
        table.add_row("Excluded oversized positives", str(excluded_count))
    table.add_row("Checkpoint", str(destination / "proposer.pt"))
    console.print(table)


@app.command("train")
def train_command(
    *,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Dataset manifest JSON path."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Run the offline synthetic smoke fixture."),
    ] = False,
    size: Annotated[int, typer.Option("--size", help="Synthetic tile size in pixels.")] = 64,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    epochs: Annotated[int, typer.Option("--epochs", help="Training epochs.")] = 1,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Batch size.")] = 2,
    backbone: Annotated[str, typer.Option("--backbone", help="Timm backbone name.")] = "resnet18",
    hidden_dim: Annotated[int, typer.Option("--hidden-dim", help="FPN hidden dimension.")] = 16,
    lr: Annotated[float, typer.Option("--lr", help="Learning rate.")] = 1e-3,
    pos_weight: Annotated[
        float,
        typer.Option("--pos-weight", help="Positive-class BCE weight."),
    ] = 3.5,
    neg_peak_weight: Annotated[
        float,
        typer.Option("--neg-peak-weight", help="Background top-k peak loss weight."),
    ] = 0.45,
    tversky_alpha: Annotated[
        float,
        typer.Option("--tversky-alpha", help="Tversky false-positive weight."),
    ] = 0.45,
    tversky_beta: Annotated[
        float,
        typer.Option("--tversky-beta", help="Tversky false-negative weight."),
    ] = 0.55,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    ssl_checkpoint: Annotated[
        Path | None,
        typer.Option("--ssl-checkpoint", help="DINO-CV encoder checkpoint for terrain init."),
    ] = None,
    init_checkpoint: Annotated[
        Path | None,
        typer.Option(
            "--init-checkpoint",
            help="Optional trained DualStreamProposer checkpoint (.pt) to warm-start from.",
        ),
    ] = None,
    pretrained: Annotated[
        bool,
        typer.Option(
            "--pretrained/--no-pretrained",
            help="Use pretrained timm weights (downloads weights).",
        ),
    ] = False,
    aerial_backbone: Annotated[
        str,
        typer.Option("--aerial-backbone", help="Aerial stream timm backbone."),
    ] = "resnet18",
    hard_neg_rounds: Annotated[
        int,
        typer.Option("--hard-neg-rounds", help="Hard-negative mining fine-tune rounds."),
    ] = 0,
    planted_aug: Annotated[
        int,
        typer.Option(
            "--planted-aug",
            help="Planted terrain-only augmentation samples appended to train_samples.",
        ),
    ] = 0,
    max_pos_fg_fraction: Annotated[
        float,
        typer.Option(
            "--max-pos-fg-fraction",
            help="Maximum foreground fraction allowed on positive training masks.",
        ),
    ] = 0.45,
    out: Annotated[Path | None, typer.Option("--out", help="Output directory.")] = None,
) -> None:
    """Train the dual-stream proposer with site-disjoint splits and topography matching."""
    _validate_train_command(
        manifest=manifest,
        synthetic=synthetic,
        epochs=epochs,
        batch_size=batch_size,
        resolution_m=resolution_m,
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        hard_neg_rounds=hard_neg_rounds,
        planted_aug=planted_aug,
        max_pos_fg_fraction=max_pos_fg_fraction,
        ssl_checkpoint=ssl_checkpoint,
        init_checkpoint=init_checkpoint,
    )
    destination = out if out is not None else Path("runs_v2/train")
    if synthetic:
        summary = _run_synthetic_training(
            size=size,
            resolution_m=resolution_m,
            epochs=epochs,
            batch_size=batch_size,
            backbone=backbone,
            aerial_backbone=aerial_backbone,
            hidden_dim=hidden_dim,
            lr=lr,
            pos_weight=pos_weight,
            neg_peak_weight=neg_peak_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            seed=seed,
            device=device,
            pretrained=pretrained,
            ssl_checkpoint=ssl_checkpoint,
            init_checkpoint=init_checkpoint,
            hard_neg_rounds=hard_neg_rounds,
            planted_aug=planted_aug,
            max_pos_fg_fraction=max_pos_fg_fraction,
            destination=destination,
        )
    else:
        assert manifest is not None
        if not manifest.is_file():
            msg = f"--manifest file not found: {manifest}"
            raise typer.BadParameter(msg)
        summary = _run_manifest_training(
            manifest=manifest,
            size=size,
            resolution_m=resolution_m,
            epochs=epochs,
            batch_size=batch_size,
            backbone=backbone,
            aerial_backbone=aerial_backbone,
            hidden_dim=hidden_dim,
            lr=lr,
            pos_weight=pos_weight,
            neg_peak_weight=neg_peak_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            seed=seed,
            device=device,
            pretrained=pretrained,
            ssl_checkpoint=ssl_checkpoint,
            init_checkpoint=init_checkpoint,
            hard_neg_rounds=hard_neg_rounds,
            planted_aug=planted_aug,
            max_pos_fg_fraction=max_pos_fg_fraction,
            destination=destination,
        )
    _print_training_summary(
        summary,
        destination=destination,
        ssl_checkpoint=ssl_checkpoint,
        init_checkpoint=init_checkpoint,
        hard_neg_rounds=hard_neg_rounds,
        planted_aug=planted_aug,
    )


def _manifest_tile_size(samples: Sequence[SiteTileSample], *, fallback: int) -> int:
    if not samples:
        return max(fallback, 256)
    shape = np.asarray(samples[0].terrain).shape
    if len(shape) != 3 or shape[1] != shape[2]:
        msg = f"manifest terrain tiles must be square (C, H, W), got {shape}"
        raise typer.BadParameter(msg)
    return int(shape[1])


def _apply_planted_augmentation(
    train_samples: Sequence[SiteTileSample],
    val_samples: Sequence[SiteTileSample],
    *,
    planted_aug: int,
    size: int,
    resolution_m: float,
    seed: int,
    synthetic: bool,
) -> list[SiteTileSample]:
    if planted_aug <= 0:
        assert_site_disjoint(train_samples, val_samples)
        return list(train_samples)
    aug_size = size if synthetic else _manifest_tile_size(train_samples, fallback=size)
    augmented = build_planted_aug_samples(
        planted_aug,
        size=aug_size,
        resolution_m=resolution_m,
        seed=seed,
    )
    candidate_train = [*train_samples, *augmented]
    assert_site_disjoint(candidate_train, val_samples)
    return candidate_train


@app.command("export-vlm-sft")
def export_vlm_sft_command(
    *,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Candidate/verdict manifest JSON path."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Run an offline synthetic smoke export."),
    ] = False,
    size: Annotated[int, typer.Option("--size", help="Synthetic tile size in pixels.")] = 128,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    seed: Annotated[int, typer.Option("--seed", help="Synthetic seed.")] = 42,
    out: Annotated[Path | None, typer.Option("--out", help="Output directory.")] = None,
) -> None:
    """Render six-panel critic plates and export mlx-vlm multimodal JSONL."""
    if (manifest is None) == (not synthetic):
        msg = "provide exactly one of --manifest or --synthetic"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    destination = out if out is not None else Path("runs_v2/vlm_sft")
    if synthetic:
        records = _synthetic_sft_records(
            destination,
            size=size,
            resolution_m=resolution_m,
            seed=seed,
        )
    else:
        assert manifest is not None
        records = _sft_records_from_manifest(
            manifest,
            destination=destination,
            default_resolution_m=resolution_m,
        )
    if not records:
        msg = "no candidate records available for SFT export"
        raise ValueError(msg)
    out_jsonl = destination / "dataset.jsonl"
    count = export_mlx_vlm_sft_dataset(records, out_jsonl)
    table = Table(title="VLM SFT export", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Records", str(count))
    table.add_row("JSONL", str(out_jsonl))
    table.add_row("Plates", str(destination / "plates"))
    console.print(table)


@app.command("export-release")
def export_release_command(
    *,
    proposer_checkpoint: Annotated[
        Path,
        typer.Option(
            "--proposer-checkpoint",
            help="PyTorch proposer checkpoint (.pt) to package.",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for the release bundle."),
    ],
    repo_id: Annotated[
        str,
        typer.Option("--repo-id", help="Target HuggingFace repository id."),
    ],
    version: Annotated[
        str,
        typer.Option("--version", help="Release version label."),
    ],
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Terrain backbone architecture name."),
    ] = "convnext_small",
    aerial_backbone: Annotated[
        str | None,
        typer.Option("--aerial-backbone", help="Aerial backbone architecture name."),
    ] = "resnet18",
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="FPN hidden channel dimension."),
    ] = 128,
    score_threshold: Annotated[
        float,
        typer.Option("--score-threshold", help="Calibrated inference score threshold."),
    ] = 0.35,
    ssl_checkpoint: Annotated[
        Path | None,
        typer.Option("--ssl-checkpoint", help="Optional SSL encoder checkpoint (.pt)."),
    ] = None,
    critic_lora_dir: Annotated[
        Path | None,
        typer.Option("--critic-lora-dir", help="Optional critic LoRA adapter directory."),
    ] = None,
    critic_base_model: Annotated[
        str | None,
        typer.Option("--critic-base-model", help="Optional critic base model identifier."),
    ] = None,
    eval_report: Annotated[
        Path | None,
        typer.Option("--eval-report", help="Optional public evaluation report JSON."),
    ] = None,
    showcase_plate: Annotated[
        list[Path] | None,
        typer.Option(
            "--showcase-plate",
            help="Repeatable PNG showcase plate copied into assets/.",
        ),
    ] = None,
) -> None:
    """Package proposer weights, configs, model card, and checksums for release."""
    if not proposer_checkpoint.is_file():
        msg = f"--proposer-checkpoint file not found: {proposer_checkpoint}"
        raise typer.BadParameter(msg)
    if not repo_id.strip():
        msg = "--repo-id must be non-empty"
        raise typer.BadParameter(msg)
    if not version.strip():
        msg = "--version must be non-empty"
        raise typer.BadParameter(msg)
    if hidden_dim <= 0:
        msg = f"--hidden-dim must be positive, got {hidden_dim}"
        raise typer.BadParameter(msg)
    if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
        msg = f"--score-threshold must be in [0, 1], got {score_threshold}"
        raise typer.BadParameter(msg)
    spec = ReleaseSpec(
        repo_id=repo_id,
        version=version,
        proposer_checkpoint=proposer_checkpoint,
        out_dir=out,
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        score_threshold=score_threshold,
        ssl_checkpoint=ssl_checkpoint,
        critic_lora_dir=critic_lora_dir,
        critic_base_model=critic_base_model,
        eval_report_path=eval_report,
        showcase_plates=tuple(showcase_plate or ()),
    )
    summary = export_hf_release_bundle(spec)
    table = Table(title="HuggingFace release bundle", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Output", str(summary["out_dir"]))
    table.add_row("Proposer", str(summary["proposer_safetensors"]))
    table.add_row("Files", str(summary["checksum_count"]))
    table.add_row("SSL encoder", "yes" if bool(summary["has_ssl"]) else "no")
    table.add_row("Critic LoRA", "yes" if bool(summary["has_critic_lora"]) else "no")
    table.add_row("Checksums", "SHA256SUMS.txt")
    console.print(table)


@app.command("ingest-sw")
def ingest_sw_command(
    *,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for manifests, tiles, and vectors."),
    ] = Path("runs_v2/ingest_sw"),
    max_train_sites: Annotated[
        int,
        typer.Option("--max-train-sites", help="Maximum training sites."),
    ] = 16,
    max_val_sites: Annotated[
        int,
        typer.Option("--max-val-sites", help="Maximum validation sites."),
    ] = 8,
    max_neg_sites: Annotated[
        int,
        typer.Option("--max-neg-sites", help="Maximum negative-control sites."),
    ] = 4,
    max_ql1_sites: Annotated[
        int,
        typer.Option("--max-ql1-sites", help="Maximum non-test sites attempting QL1 LiDAR."),
    ] = 80,
    tile_size: Annotated[int, typer.Option("--tile-size", help="Tile side in pixels.")] = 256,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    skip_overpass: Annotated[
        bool,
        typer.Option("--skip-overpass", help="Skip OSM Overpass vector fetching."),
    ] = False,
    skip_ql1: Annotated[
        bool,
        typer.Option("--skip-ql1", help="Skip all QL1 LiDAR and use 1 m DEM COGs."),
    ] = False,
    allow_slow_laz: Annotated[
        bool,
        typer.Option(
            "--allow-slow-laz",
            help="Allow slow .laz downloads when EPT streaming is unavailable.",
        ),
    ] = False,
    include_known_sites: Annotated[
        bool,
        typer.Option(
            "--include-known-sites/--no-include-known-sites",
            help="Append expanded training sites from known_sites.json.",
        ),
    ] = False,
    known_sites_path: Annotated[
        Path | None,
        typer.Option("--known-sites-path", help="Optional known_sites.json path override."),
    ] = None,
    max_hard_neg_buildings: Annotated[
        int,
        typer.Option(
            "--max-hard-neg-buildings",
            help="Maximum hard-negative buildings mined per site.",
        ),
    ] = 40,
) -> None:
    """Ingest US Southwest tiles, labels, NAIP, LiDAR/DEM, and OSM veto vectors."""
    if tile_size <= 0:
        msg = f"--tile-size must be positive, got {tile_size}"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    if max_hard_neg_buildings < 0:
        msg = f"--max-hard-neg-buildings must be non-negative, got {max_hard_neg_buildings}"
        raise typer.BadParameter(msg)
    summary = asyncio.run(
        ingest_southwest(
            out_dir=out,
            max_train_sites=max_train_sites,
            max_val_sites=max_val_sites,
            max_neg_sites=max_neg_sites,
            max_ql1_sites=max_ql1_sites,
            tile_size=tile_size,
            resolution_m=resolution_m,
            skip_overpass=skip_overpass,
            skip_ql1=skip_ql1,
            allow_slow_laz=allow_slow_laz,
            include_known_sites=include_known_sites,
            known_sites_path=known_sites_path,
            max_hard_neg_buildings=max_hard_neg_buildings,
        )
    )
    split_counts = summary.get("split_counts")
    table = Table(title="Southwest ingestion", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Output", str(out))
    table.add_row("Splits", str(split_counts))
    table.add_row("Source modes", str(summary.get("source_mode_counts")))
    table.add_row("NAIP hits", str(summary.get("naip_hits")))
    table.add_row("Overpass hits", str(summary.get("overpass_hits")))
    table.add_row("Skipped sites", str(len(cast("list[object]", summary.get("skipped_sites", [])))))
    table.add_row("Disk bytes", str(summary.get("total_disk_bytes")))
    console.print(table)


@app.command("refresh-vectors")
def refresh_vectors_command(
    *,
    test_manifest: Annotated[
        Path,
        typer.Option("--test-manifest", help="Ingested test_manifest.json path."),
    ],
    timeout_s: Annotated[
        float,
        typer.Option("--timeout-s", help="Per-mirror Overpass timeout in seconds."),
    ] = 45.0,
    skip_if_nonempty: Annotated[
        bool,
        typer.Option(
            "--skip-if-nonempty",
            help="Skip sites whose veto vector layers already contain features.",
        ),
    ] = False,
) -> None:
    """Refresh OSM Overpass veto vectors for test and negative-control sites."""
    if not test_manifest.is_file():
        msg = f"--test-manifest file not found: {test_manifest}"
        raise typer.BadParameter(msg)
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        msg = f"--timeout-s must be positive and finite, got {timeout_s}"
        raise typer.BadParameter(msg)
    summary = refresh_overpass_vectors(
        test_manifest,
        timeout_s=timeout_s,
        skip_if_nonempty=skip_if_nonempty,
    )
    table = Table(title="Overpass vector refresh", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Manifest", str(test_manifest))
    table.add_row("Sites", str(summary["sites"]))
    table.add_row("Hits", str(summary["hits"]))
    table.add_row("Layer counts", str(summary["layer_counts"]))
    console.print(table)


@app.command("build-vlm-sft")
def build_vlm_sft_command(
    *,
    train_manifest: Annotated[
        Path,
        typer.Option("--train-manifest", help="Ingested train_manifest.json path."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for plates and dataset.jsonl."),
    ] = Path("runs_v2/vlm_sft_real"),
    max_pos: Annotated[
        int,
        typer.Option("--max-pos", help="Maximum positive train/val plates."),
    ] = 12,
    max_neg: Annotated[
        int,
        typer.Option("--max-neg", help="Maximum negative train/val plates."),
    ] = 12,
    seed: Annotated[int, typer.Option("--seed", help="Sampling seed.")] = 42,
    proposer_checkpoint: Annotated[
        Path | None,
        typer.Option(
            "--proposer-checkpoint",
            help="Optional proposer checkpoint for false-positive negative centering.",
        ),
    ] = None,
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Terrain backbone matching the checkpoint."),
    ] = "convnext_small",
    aerial_backbone: Annotated[
        str,
        typer.Option("--aerial-backbone", help="Aerial backbone matching the checkpoint."),
    ] = "resnet18",
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="FPN hidden dimension matching the checkpoint."),
    ] = 128,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    hard_decoys: Annotated[
        int,
        typer.Option("--hard-decoys", help="Number of synthetic hard-negative decoy plates."),
    ] = 0,
    hard_positives: Annotated[
        int,
        typer.Option("--hard-positives", help="Number of synthetic hard-positive plates."),
    ] = 0,
) -> None:
    """Render real six-panel plates from train/val tiles and export VLM SFT JSONL."""
    if not train_manifest.is_file():
        msg = f"--train-manifest file not found: {train_manifest}"
        raise typer.BadParameter(msg)
    if proposer_checkpoint is not None and not proposer_checkpoint.is_file():
        msg = f"--proposer-checkpoint file not found: {proposer_checkpoint}"
        raise typer.BadParameter(msg)
    if hard_decoys < 0:
        msg = f"--hard-decoys must be non-negative, got {hard_decoys}"
        raise typer.BadParameter(msg)
    if hard_positives < 0:
        msg = f"--hard-positives must be non-negative, got {hard_positives}"
        raise typer.BadParameter(msg)
    if hidden_dim <= 0:
        msg = f"--hidden-dim must be positive, got {hidden_dim}"
        raise typer.BadParameter(msg)
    count = build_vlm_sft_from_train_manifest(
        train_manifest,
        out,
        max_pos=max_pos,
        max_neg=max_neg,
        seed=seed,
        proposer_checkpoint=proposer_checkpoint,
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        device=device,
        hard_decoys=hard_decoys,
        hard_positives=hard_positives,
    )
    table = Table(title="VLM SFT build", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Records", str(count))
    table.add_row("Manifest", str(out / "sft_manifest.json"))
    table.add_row("JSONL", str(out / "dataset.jsonl"))
    table.add_row("Plates", str(out / "plates"))
    console.print(table)


@app.command("run-eval")
def run_eval_command(
    *,
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", help="Trained proposer checkpoint path."),
    ],
    test_manifest: Annotated[
        Path,
        typer.Option("--test-manifest", help="Ingested test_manifest.json path."),
    ],
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Terrain backbone matching the checkpoint."),
    ] = "convnext_small",
    aerial_backbone: Annotated[
        str,
        typer.Option("--aerial-backbone", help="Aerial backbone matching the checkpoint."),
    ] = "resnet18",
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="FPN hidden dimension matching the checkpoint."),
    ] = 128,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    score_threshold: Annotated[
        float,
        typer.Option("--score-threshold", help="Foreground probability threshold."),
    ] = 0.35,
    critic_backend: Annotated[
        str,
        typer.Option("--critic-backend", help="Critic backend: none, auto, mlx, or ollama."),
    ] = "none",
    critic_model: Annotated[
        str | None,
        typer.Option("--critic-model", help="Optional critic model override."),
    ] = None,
    critic_adapter: Annotated[
        Path | None,
        typer.Option("--critic-adapter", help="Optional LoRA adapter path."),
    ] = None,
    max_critic_plates: Annotated[
        int,
        typer.Option("--max-critic-plates", help="Maximum surviving candidates to render."),
    ] = 8,
    tta: Annotated[
        bool,
        typer.Option(
            "--tta/--no-tta",
            help="Average four D4 rotations at inference for rotation-stable scores.",
        ),
    ] = True,
    terrain_floor_weight: Annotated[
        float,
        typer.Option(
            "--terrain-floor-weight",
            help="Minimum fraction of the terrain-only probability kept when aerial is present.",
        ),
    ] = 0.75,
    critic_prob_threshold: Annotated[
        float,
        typer.Option(
            "--critic-prob-threshold",
            help="Minimum calibrated archive probability for critic acceptance.",
        ),
    ] = 0.55,
    out: Annotated[Path, typer.Option("--out", help="Evaluation output directory.")] = Path(
        "runs_v2/site_eval"
    ),
) -> None:
    """Evaluate proposer, vetoes, plates, critic, sealed evidence, and catalog on test sites."""
    for path, label in ((checkpoint, "--checkpoint"), (test_manifest, "--test-manifest")):
        if not path.is_file():
            msg = f"{label} file not found: {path}"
            raise typer.BadParameter(msg)
    if not 0.0 <= score_threshold <= 1.0:
        msg = f"--score-threshold must lie in [0, 1], got {score_threshold}"
        raise typer.BadParameter(msg)
    if not 0.0 <= terrain_floor_weight <= 1.0:
        msg = f"--terrain-floor-weight must lie in [0, 1], got {terrain_floor_weight}"
        raise typer.BadParameter(msg)
    if not 0.0 <= critic_prob_threshold <= 1.0:
        msg = f"--critic-prob-threshold must lie in [0, 1], got {critic_prob_threshold}"
        raise typer.BadParameter(msg)
    if critic_backend not in CRITIC_BACKENDS:
        msg = f"unsupported --critic-backend {critic_backend!r}"
        raise typer.BadParameter(msg)
    summary = run_site_evaluation(
        checkpoint=checkpoint,
        test_manifest=test_manifest,
        out_dir=out,
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        device=device,
        score_threshold=score_threshold,
        critic_backend=critic_backend,
        critic_model=critic_model,
        critic_adapter=critic_adapter,
        max_critic_plates=max_critic_plates,
        tta=tta,
        terrain_floor_weight=terrain_floor_weight,
        critic_prob_threshold=critic_prob_threshold,
    )
    table = Table(title="Site evaluation", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Tiles", str(summary.get("n_tiles")))
    table.add_row("Decoded candidates", str(summary.get("n_decoded_candidates")))
    table.add_row("Veto passed", str(summary.get("n_veto_passed")))
    table.add_row("Surviving test", str(summary.get("n_surviving_test")))
    table.add_row("Surviving negative control", str(summary.get("n_surviving_negative_control")))
    negative_fp = summary.get("negative_control_fp_per_km2")
    negative_fp_value = float(negative_fp) if isinstance(negative_fp, (int, float)) else 0.0
    table.add_row("Negative-control FP/km^2", f"{negative_fp_value:.4f}")
    table.add_row("Evidence records", str(summary.get("evidence_records")))
    table.add_row("Public catalog records", str(summary.get("public_catalog_records")))
    table.add_row("Summary", str(out / "eval_summary.json"))
    console.print(table)


@app.command("eval")
def eval_command(
    *,
    pred: Annotated[Path, typer.Option("--pred", help="Predicted detections GeoJSON/JSON.")],
    ref: Annotated[Path, typer.Option("--ref", help="Reference labels GeoJSON/JSON.")],
    out: Annotated[Path | None, typer.Option("--out", help="Output directory.")] = None,
    area_km2: Annotated[float, typer.Option("--area-km2", help="Evaluated area.")] = 1.0,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    iou_threshold: Annotated[
        float,
        typer.Option("--iou-threshold", help="Minimum IoU for a match."),
    ] = 0.3,
    bootstrap_iters: Annotated[
        int,
        typer.Option("--bootstrap-iters", help="Site bootstrap iterations."),
    ] = 500,
    seed: Annotated[int, typer.Option("--seed", help="Bootstrap seed.")] = 42,
) -> None:
    """Evaluate predicted detections against reference labels at site level."""
    for path, label in ((pred, "--pred"), (ref, "--ref")):
        if not path.is_file():
            msg = f"{label} file not found: {path}"
            raise typer.BadParameter(msg)
    reference_records = _build_eval_records(
        read_json(ref),
        source=ref,
        kind="reference",
    )
    detection_records = _build_eval_records(
        read_json(pred),
        source=pred,
        kind="detection",
    )
    references = [ReferenceItem.model_validate(record) for record in reference_records]
    detections = [DetectionItem.model_validate(record) for record in detection_records]
    report = evaluate_site_detections(
        references,
        detections,
        area_km2=area_km2,
        resolution_m=resolution_m,
        iou_threshold=iou_threshold,
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )
    destination = out if out is not None else Path("runs_v2/eval")
    write_json(destination / "site_eval.json", report.model_dump(mode="json"))
    table = Table(title="Site evaluation")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("References", str(report.n_references))
    table.add_row("Detections", str(report.n_detections))
    table.add_row("Matched", str(report.n_matched))
    table.add_row("Recall", f"{report.recall:.4f}")
    table.add_row("Precision", f"{report.precision:.4f}")
    table.add_row("FP / km^2", f"{report.fp_per_km2:.4f}")
    table.add_row("Precision@10", f"{report.precision_at_10:.4f}")
    table.add_row("Output", str(destination / "site_eval.json"))
    console.print(table)


def _parse_bbox_wgs84(value: str) -> tuple[float, float, float, float]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        msg = f"--bbox must be 'min_lon,min_lat,max_lon,max_lat', got {value!r}"
        raise typer.BadParameter(msg)
    try:
        numbers = tuple(float(part) for part in parts)
    except ValueError:
        msg = f"--bbox contains non-numeric values: {value!r}"
        raise typer.BadParameter(msg) from None
    min_lon, min_lat, max_lon, max_lat = numbers[0], numbers[1], numbers[2], numbers[3]
    if not all(math.isfinite(number) for number in numbers):
        msg = f"--bbox requires finite coordinates, got {value!r}"
        raise typer.BadParameter(msg)
    if min_lon >= max_lon or min_lat >= max_lat:
        msg = "--bbox requires min_lon < max_lon and min_lat < max_lat"
        raise typer.BadParameter(msg)
    return (min_lon, min_lat, max_lon, max_lat)


def _validate_scan_inputs(
    checkpoint: Path,
    ept_project: str | None,
    bbox: str | None,
) -> tuple[float, float, float, float] | None:
    if not checkpoint.is_file():
        msg = f"--checkpoint file not found: {checkpoint}"
        raise typer.BadParameter(msg)
    if ept_project is None and bbox is None:
        msg = "at least one of --ept-project or --bbox is required"
        raise typer.BadParameter(msg)
    if ept_project is not None and not ept_project.strip():
        msg = "--ept-project must be non-empty when provided"
        raise typer.BadParameter(msg)
    return _parse_bbox_wgs84(bbox) if bbox is not None else None


def _validate_scan_intervals(
    *,
    coarse_threshold: float,
    fine_threshold: float,
    critic_min_prob: float,
    terrain_floor_weight: float,
) -> None:
    for label, value in (
        ("--coarse-threshold", coarse_threshold),
        ("--fine-threshold", fine_threshold),
        ("--critic-min-prob", critic_min_prob),
        ("--terrain-floor-weight", terrain_floor_weight),
    ):
        if not 0.0 <= value <= 1.0:
            msg = f"{label} must lie in [0, 1], got {value}"
            raise typer.BadParameter(msg)


def _validate_scan_numeric(
    *,
    tile_size: int,
    stride_px: int,
    hidden_dim: int,
    resolution_m: float,
    max_tiles: int | None,
    max_critic_plates: int,
    known_match_radius_m: float,
    critic_backend: str,
    concurrency: int,
) -> None:
    if tile_size <= 0:
        msg = f"--tile-size must be positive, got {tile_size}"
        raise typer.BadParameter(msg)
    if concurrency < 1:
        msg = f"--concurrency must be at least 1, got {concurrency}"
        raise typer.BadParameter(msg)
    if stride_px <= 0:
        msg = f"--stride-px must be positive, got {stride_px}"
        raise typer.BadParameter(msg)
    if hidden_dim <= 0:
        msg = f"--hidden-dim must be positive, got {hidden_dim}"
        raise typer.BadParameter(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"--resolution-m must be positive and finite, got {resolution_m}"
        raise typer.BadParameter(msg)
    if max_tiles is not None and max_tiles < 0:
        msg = f"--max-tiles must be non-negative, got {max_tiles}"
        raise typer.BadParameter(msg)
    if max_critic_plates < 0:
        msg = f"--max-critic-plates must be non-negative, got {max_critic_plates}"
        raise typer.BadParameter(msg)
    if not math.isfinite(known_match_radius_m) or known_match_radius_m < 0.0:
        msg = f"--known-match-radius-m must be non-negative and finite, got {known_match_radius_m}"
        raise typer.BadParameter(msg)
    if critic_backend not in CRITIC_BACKENDS:
        msg = f"unsupported --critic-backend {critic_backend!r}"
        raise typer.BadParameter(msg)


def _run_scan_config(config: ScanConfig) -> dict[str, object]:
    return asyncio.run(run_arizona_scan(config))


def _resolve_priority_corridors(raw: list[str] | None) -> list[PriorityCorridor]:
    if raw is None or len(raw) == 0:
        return list(ARIZONA_PRIORITY_CORRIDORS)
    requested: set[str] = set()
    for item in raw:
        for part in item.split(","):
            slug = part.strip()
            if slug:
                requested.add(slug)
    if not requested:
        msg = "--corridors requires at least one corridor slug"
        raise typer.BadParameter(msg)
    known = {corridor.slug: corridor for corridor in ARIZONA_PRIORITY_CORRIDORS}
    unknown = sorted(requested - set(known))
    if unknown:
        msg = (
            f"unknown --corridors slug(s): {', '.join(unknown)}; "
            f"available: {', '.join(sorted(known))}"
        )
        raise typer.BadParameter(msg)
    return [corridor for corridor in ARIZONA_PRIORITY_CORRIDORS if corridor.slug in requested]


@app.command("scan")
def scan_command(
    *,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for scan state, discoveries, and report."),
    ],
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", help="Trained proposer checkpoint path."),
    ],
    ept_project: Annotated[
        str | None,
        typer.Option("--ept-project", help="Optional 3DEP EPT project filter."),
    ] = None,
    bbox: Annotated[
        str | None,
        typer.Option("--bbox", help="Bounding box as min_lon,min_lat,max_lon,max_lat."),
    ] = None,
    backbone: Annotated[
        str,
        typer.Option("--backbone", help="Terrain backbone matching the checkpoint."),
    ] = "convnext_small",
    aerial_backbone: Annotated[
        str,
        typer.Option("--aerial-backbone", help="Aerial backbone matching the checkpoint."),
    ] = "resnet18",
    hidden_dim: Annotated[
        int,
        typer.Option("--hidden-dim", help="FPN hidden dimension matching the checkpoint."),
    ] = 128,
    tile_size: Annotated[int, typer.Option("--tile-size", help="Tile side in pixels.")] = 512,
    stride_px: Annotated[int, typer.Option("--stride-px", help="Grid stride in pixels.")] = 448,
    resolution_m: Annotated[
        float,
        typer.Option("--resolution-m", help="Pixel size in metres."),
    ] = 0.5,
    coarse_threshold: Annotated[
        float,
        typer.Option("--coarse-threshold", help="Coarse proposal probability threshold."),
    ] = 0.25,
    fine_threshold: Annotated[
        float,
        typer.Option("--fine-threshold", help="Fine proposal probability threshold."),
    ] = 0.25,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", help="Maximum concurrent coarse-stage fetch/scoring tasks."),
    ] = 4,
    critic_backend: Annotated[
        str,
        typer.Option("--critic-backend", help="Critic backend: none, auto, mlx, or ollama."),
    ] = "mlx",
    critic_model: Annotated[
        str | None,
        typer.Option("--critic-model", help="Optional critic model override."),
    ] = None,
    critic_adapter: Annotated[
        Path | None,
        typer.Option("--critic-adapter", help="Optional LoRA adapter path."),
    ] = None,
    critic_min_prob: Annotated[
        float,
        typer.Option("--critic-min-prob", help="Minimum critic probability for acceptance."),
    ] = 0.65,
    max_tiles: Annotated[
        int | None,
        typer.Option("--max-tiles", help="Optional cap on scanned tiles per run."),
    ] = None,
    max_critic_plates: Annotated[
        int,
        typer.Option("--max-critic-plates", help="Maximum coarse hits sent to fine/critic stage."),
    ] = 100,
    known_sites_path: Annotated[
        Path | None,
        typer.Option("--known-sites-path", help="Optional known_sites.json path override."),
    ] = None,
    known_match_radius_m: Annotated[
        float,
        typer.Option("--known-match-radius-m", help="Known-site match radius in metres."),
    ] = 150.0,
    ept_cache_path: Annotated[
        Path | None,
        typer.Option("--ept-cache-path", help="Optional cached EPT resources GeoJSON path."),
    ] = None,
    device: Annotated[str, typer.Option("--device", help="Device preference.")] = "auto",
    tta: Annotated[
        bool,
        typer.Option(
            "--tta/--no-tta",
            help="Average four D4 rotations at inference for rotation-stable scores.",
        ),
    ] = True,
    terrain_floor_weight: Annotated[
        float,
        typer.Option(
            "--terrain-floor-weight",
            help="Minimum fraction of the terrain-only probability kept when aerial is present.",
        ),
    ] = 0.75,
) -> None:
    """Run the resumable coarse-to-fine Arizona 3DEP EPT discovery scan."""
    bbox_wgs84 = _validate_scan_inputs(checkpoint, ept_project, bbox)
    _validate_scan_intervals(
        coarse_threshold=coarse_threshold,
        fine_threshold=fine_threshold,
        critic_min_prob=critic_min_prob,
        terrain_floor_weight=terrain_floor_weight,
    )
    _validate_scan_numeric(
        tile_size=tile_size,
        stride_px=stride_px,
        hidden_dim=hidden_dim,
        resolution_m=resolution_m,
        max_tiles=max_tiles,
        max_critic_plates=max_critic_plates,
        known_match_radius_m=known_match_radius_m,
        critic_backend=critic_backend,
        concurrency=concurrency,
    )
    config = ScanConfig(
        out_dir=out,
        proposer_checkpoint=checkpoint,
        bbox_wgs84=bbox_wgs84,
        ept_project=ept_project,
        backbone=backbone,
        aerial_backbone=aerial_backbone,
        hidden_dim=hidden_dim,
        tile_size=tile_size,
        stride_px=stride_px,
        resolution_m=resolution_m,
        coarse_threshold=coarse_threshold,
        fine_threshold=fine_threshold,
        coarse_concurrency=concurrency,
        critic_backend=critic_backend,
        critic_model=critic_model,
        critic_adapter=critic_adapter,
        critic_min_prob=critic_min_prob,
        max_tiles=max_tiles,
        max_critic_plates=max_critic_plates,
        known_sites_path=known_sites_path,
        known_match_radius_m=known_match_radius_m,
        ept_cache_path=ept_cache_path,
        device=device,
        tta=tta,
        terrain_floor_weight=terrain_floor_weight,
    )
    payload = _run_scan_config(config)
    summary_raw = payload.get("summary")
    summary: Mapping[str, object] = (
        cast("Mapping[str, object]", summary_raw) if isinstance(summary_raw, dict) else {}
    )
    redacted = payload.get("redacted_restricted_matches")
    table = Table(title="Arizona scan", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Cells planned", str(summary.get("n_cells_planned")))
    table.add_row("Cells scanned", str(summary.get("n_cells_in_state")))
    table.add_row("Coarse hits", str(summary.get("n_coarse_hits")))
    table.add_row("Novel discoveries", str(summary.get("n_novel_candidates")))
    table.add_row("Known confirmations", str(summary.get("n_known_confirmations")))
    table.add_row("Redacted restricted matches", str(redacted))
    table.add_row("Discoveries JSON", str(out / "discoveries.json"))
    table.add_row("Discoveries GeoJSON", str(out / "discoveries.geojson"))
    table.add_row("Report", str(out / "report.html"))
    console.print(table)


@app.command("scan-az")
def scan_az_command(
    *,
    proposer_checkpoint: Annotated[
        Path,
        typer.Option("--proposer-checkpoint", help="Trained proposer checkpoint path."),
    ],
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Output directory for per-corridor scan runs."),
    ] = Path("runs_v2/az_statewide"),
    corridors: Annotated[
        list[str] | None,
        typer.Option(
            "--corridors",
            help="Optional comma-separated or repeatable corridor slugs to scan.",
        ),
    ] = None,
    tiles_per_corridor: Annotated[
        int,
        typer.Option("--tiles-per-corridor", help="Maximum scanned tiles per corridor."),
    ] = 250,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", help="Maximum concurrent coarse-stage tasks."),
    ] = 4,
    tile_size: Annotated[int, typer.Option("--tile-size", help="Tile side in pixels.")] = 512,
    stride_px: Annotated[int, typer.Option("--stride-px", help="Grid stride in pixels.")] = 448,
    coarse_threshold: Annotated[
        float,
        typer.Option("--coarse-threshold", help="Coarse proposal probability threshold."),
    ] = 0.25,
    fine_threshold: Annotated[
        float,
        typer.Option("--fine-threshold", help="Fine proposal probability threshold."),
    ] = 0.25,
    terrain_floor_weight: Annotated[
        float,
        typer.Option(
            "--terrain-floor-weight",
            help="Minimum fraction of the terrain-only probability kept when aerial is present.",
        ),
    ] = 0.75,
    tta: Annotated[
        bool,
        typer.Option(
            "--tta/--no-tta",
            help="Average four D4 rotations at inference for rotation-stable scores.",
        ),
    ] = True,
    critic_backend: Annotated[
        str,
        typer.Option("--critic-backend", help="Critic backend: none, auto, mlx, or ollama."),
    ] = "mlx",
    critic_model: Annotated[
        str | None,
        typer.Option("--critic-model", help="Optional critic model override."),
    ] = None,
    critic_adapter: Annotated[
        Path | None,
        typer.Option("--critic-adapter", help="Optional LoRA adapter path."),
    ] = None,
    critic_min_prob: Annotated[
        float,
        typer.Option("--critic-min-prob", help="Minimum critic probability for acceptance."),
    ] = 0.65,
    known_sites_path: Annotated[
        Path | None,
        typer.Option("--known-sites-path", help="Optional known_sites.json path override."),
    ] = None,
    ept_cache_path: Annotated[
        Path | None,
        typer.Option("--ept-cache-path", help="Optional cached EPT resources GeoJSON path."),
    ] = None,
    explorer_dir: Annotated[
        Path | None,
        typer.Option(
            "--explorer-dir",
            help="Explorer output directory (default: <out-dir>/explorer).",
        ),
    ] = None,
) -> None:
    """Scan Arizona priority corridors sequentially and rebuild the explorer after each."""
    if not proposer_checkpoint.is_file():
        msg = f"--proposer-checkpoint file not found: {proposer_checkpoint}"
        raise typer.BadParameter(msg)
    _validate_scan_intervals(
        coarse_threshold=coarse_threshold,
        fine_threshold=fine_threshold,
        critic_min_prob=critic_min_prob,
        terrain_floor_weight=terrain_floor_weight,
    )
    _validate_scan_numeric(
        tile_size=tile_size,
        stride_px=stride_px,
        hidden_dim=128,
        resolution_m=0.5,
        max_tiles=tiles_per_corridor,
        max_critic_plates=100,
        known_match_radius_m=150.0,
        critic_backend=critic_backend,
        concurrency=concurrency,
    )
    selected = _resolve_priority_corridors(corridors)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    explorer_out = Path(explorer_dir) if explorer_dir is not None else out_path / "explorer"
    explorer_scan_dirs = [
        child
        for child in sorted(out_path.iterdir())
        if child.is_dir()
        and child.resolve() != explorer_out.resolve()
        and (child / "discoveries.json").is_file()
    ]
    summary_rows: list[tuple[str, str, str, str]] = []
    index_path: Path | None = None
    for corridor in selected:
        corridor_out = out_path / corridor.slug
        config = ScanConfig(
            out_dir=corridor_out,
            proposer_checkpoint=proposer_checkpoint,
            bbox_wgs84=corridor.bbox,
            tile_size=tile_size,
            stride_px=stride_px,
            coarse_threshold=coarse_threshold,
            fine_threshold=fine_threshold,
            coarse_concurrency=concurrency,
            critic_backend=critic_backend,
            critic_model=critic_model,
            critic_adapter=critic_adapter,
            critic_min_prob=critic_min_prob,
            max_tiles=tiles_per_corridor,
            known_sites_path=known_sites_path,
            ept_cache_path=ept_cache_path,
            tta=tta,
            terrain_floor_weight=terrain_floor_weight,
        )
        payload = _run_scan_config(config)
        if not any(path.resolve() == corridor_out.resolve() for path in explorer_scan_dirs):
            explorer_scan_dirs.append(corridor_out)
        index_path = build_discovery_explorer(explorer_scan_dirs, explorer_out)
        summary_raw = payload.get("summary")
        summary: Mapping[str, object] = (
            cast("Mapping[str, object]", summary_raw) if isinstance(summary_raw, dict) else {}
        )
        summary_rows.append(
            (
                corridor.label,
                str(summary.get("n_cells_in_state")),
                str(summary.get("n_novel_candidates")),
                str(summary.get("n_known_confirmations")),
            )
        )
    table = Table(title="Arizona priority corridor scan")
    table.add_column("Corridor")
    table.add_column("Cells scanned", justify="right")
    table.add_column("Novel", justify="right")
    table.add_column("Known", justify="right")
    for label, cells, novel, known in summary_rows:
        table.add_row(label, cells, novel, known)
    console.print(table)
    if index_path is not None:
        console.print(f"Explorer: {index_path}")


@app.command("build-report")
def build_report_command(
    *,
    scan_dir: Annotated[
        list[Path],
        typer.Option(
            "--scan-dir",
            help="Scan output directory containing discoveries.json (repeatable).",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for the discovery explorer."),
    ],
    title: Annotated[
        str,
        typer.Option("--title", help="Title shown in the discovery explorer."),
    ] = "Earthmark Arizona Discovery Explorer",
) -> None:
    """Aggregate one or more scan directories into a discovery explorer bundle."""
    if not scan_dir:
        msg = "--scan-dir requires at least one directory"
        raise typer.BadParameter(msg)
    for directory in scan_dir:
        if not directory.is_dir():
            msg = f"--scan-dir directory not found: {directory}"
            raise typer.BadParameter(msg)
        if not (directory / "discoveries.json").is_file():
            msg = f"--scan-dir missing discoveries.json: {directory}"
            raise typer.BadParameter(msg)
    index_path = build_discovery_explorer(scan_dir, out, title=title)
    combined_json = out / "discoveries_combined.json"
    combined_geojson = out / "discoveries_combined.geojson"
    combined_raw = read_json(combined_json)
    combined: Mapping[str, object] = (
        cast("Mapping[str, object]", combined_raw) if isinstance(combined_raw, dict) else {}
    )
    summary_raw = combined.get("summary")
    summary: Mapping[str, object] = (
        cast("Mapping[str, object]", summary_raw) if isinstance(summary_raw, dict) else {}
    )
    table = Table(title="Discovery explorer", show_header=False)
    table.add_column("Item", style="bold")
    table.add_column("Value")
    table.add_row("Index HTML", str(index_path))
    table.add_row("Combined JSON", str(combined_json))
    table.add_row("Combined GeoJSON", str(combined_geojson))
    table.add_row("Scans", str(summary.get("n_scans")))
    table.add_row("Cells scanned", str(summary.get("n_cells_in_state")))
    table.add_row("Novel candidates", str(summary.get("n_novel_candidates")))
    table.add_row("Known confirmations", str(summary.get("n_known_confirmations")))
    table.add_row("High confidence", str(summary.get("n_high_confidence")))
    table.add_row(
        "Restricted matches redacted",
        str(summary.get("redacted_restricted_matches")),
    )
    console.print(table)
