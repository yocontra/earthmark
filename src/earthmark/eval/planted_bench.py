"""Planted calibration benchmark with structural protocols for Stage 2 terrain and vetoes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import cv2
import numpy as np

from earthmark.terrain.relief import METRIC_BAND_NAMES, FixedMetricConfig
from earthmark.vetoes.stack import VetoThresholds

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

type BoxPx = tuple[float, float, float, float]

_METRIC_CONFIG = FixedMetricConfig()
LRM_BAND_2M = METRIC_BAND_NAMES.index("lrm_2m")
LRM_BAND_6M = METRIC_BAND_NAMES.index("lrm_6m")
SUPPORT_BAND = METRIC_BAND_NAMES.index("support_log")
MIN_STACK_BANDS = len(METRIC_BAND_NAMES)
LRM_2M_CLIP_M = _METRIC_CONFIG.clips_m[0]
LRM_6M_CLIP_M = _METRIC_CONFIG.clips_m[1]
DEFAULT_SUPPORT_MAX_PTS_M2 = _METRIC_CONFIG.support_max_pts_m2
NORMALIZED_CENTER = 0.5
NORMALIZED_MIN_MEDIAN = 0.1
NORMALIZED_MAX_MEDIAN = 0.9
NORMALIZED_LOW_BOUND = -0.05
NORMALIZED_HIGH_BOUND = 1.05
MIN_SUPPORT_PTS_PER_M2 = VetoThresholds().min_support_pts_m2
MIN_LRM_RESIDUAL_M = 0.18
MAX_LRM_RESIDUAL_M = 0.27
NOISE_SIGMA_FACTOR = 5.0
MAD_SCALE = 1.4826
CLOSE_RADIUS_M = 2.0
MIN_COMPONENT_AREA_M2 = 40.0
MAX_COMPONENT_AREA_M2 = 10_000.0
FEATURE_MATCH_IOU = 0.05
FEATURE_MATCH_TOLERANCE_M = 3.0
VOID_DENSITY_PTS_PER_M2 = 2.0
LOW_DENSITY_PTS_PER_M2 = 5.0
MEDIUM_DENSITY_PTS_PER_M2 = 10.0


class PlantedFeatureLike(Protocol):
    """A planted positive or decoy feature in tile pixel coordinates."""

    @property
    def class_name(self) -> str:
        """Feature class name, for example ring, mound, compound, or canal."""
        ...

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Pixel bounding box as (x_min, y_min, x_max, y_max)."""
        ...


class PlantedTileLike(Protocol):
    """Synthetic planted tile consumed by the calibration harness."""

    @property
    def tile_id(self) -> str:
        """Unique tile identifier."""
        ...

    @property
    def dem(self) -> np.ndarray:
        """Digital elevation model in meters with shape (height, width)."""
        ...

    @property
    def resolution_m(self) -> float:
        """Square pixel resolution in meters."""
        ...

    @property
    def features(self) -> Sequence[PlantedFeatureLike]:
        """Planted positive features in pixel coordinates."""
        ...

    @property
    def decoys(self) -> Sequence[PlantedFeatureLike]:
        """Planted decoy features in pixel coordinates."""
        ...

    @property
    def ground_density_pts_per_m2(self) -> float:
        """Tile ground point density in points per square meter."""
        ...


class VetoDecisionLike(Protocol):
    """Outcome of one veto stack evaluation for one detection."""

    @property
    def passed(self) -> bool:
        """Whether the detection survived the veto stack."""
        ...

    @property
    def reasons(self) -> Sequence[str]:
        """Veto reason codes that fired, empty when passed."""
        ...


@dataclass(frozen=True, slots=True)
class PlantedCalibrationReport:
    """Aggregate recall and decoy false-positive summary for planted calibration tiles."""

    tiles: int
    total_positives: int
    found_positives: int
    positive_recall: float
    total_decoys: int
    triggered_decoys: int
    decoy_fp_rate: float
    by_class: dict[str, dict[str, int | float]]
    by_density: dict[str, dict[str, int | float]]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of the report."""
        return {
            "tiles": self.tiles,
            "total_positives": self.total_positives,
            "found_positives": self.found_positives,
            "positive_recall": self.positive_recall,
            "total_decoys": self.total_decoys,
            "triggered_decoys": self.triggered_decoys,
            "decoy_fp_rate": self.decoy_fp_rate,
            "by_class": {key: dict(value) for key, value in sorted(self.by_class.items())},
            "by_density": {key: dict(value) for key, value in sorted(self.by_density.items())},
        }


@dataclass(slots=True)
class _Tally:
    tiles: int = 0
    positives: int = 0
    found: int = 0
    decoys: int = 0
    triggered: int = 0


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _physical_residual_m(
    band: np.ndarray,
    valid: np.ndarray,
    *,
    clip_m: float,
) -> np.ndarray:
    """Convert an LRM band to background-centered meters, accepting clipped or [0, 1] bands."""
    values = band[valid]
    median = float(np.median(values))
    low = float(np.percentile(values, 0.5))
    high = float(np.percentile(values, 99.5))
    normalized = (
        NORMALIZED_MIN_MEDIAN <= median <= NORMALIZED_MAX_MEDIAN
        and low >= NORMALIZED_LOW_BOUND
        and high <= NORMALIZED_HIGH_BOUND
    )
    if normalized:
        full_range_m = 2.0 * clip_m
        physical = (band - NORMALIZED_CENTER) * full_range_m
        background = (median - NORMALIZED_CENTER) * full_range_m
    else:
        physical = band
        background = median
    residual = np.where(valid, physical - background, 0.0)
    return np.where(np.isfinite(residual), residual, 0.0)


def baseline_relief_detector(
    dem: np.ndarray,
    stack: Sequence[np.ndarray],
    resolution_m: float,
    *,
    support_max_pts_m2: float | None = DEFAULT_SUPPORT_MAX_PTS_M2,
) -> list[tuple[float, float, float, float]]:
    """Detect fixed-metric local-relief anomalies with a support-aware zero-ML baseline.

    When ``support_max_pts_m2`` is provided, band 7 is treated as
    ``log1p(pts/m^2) / log1p(support_max_pts_m2)`` normalized into [0, 1], matching
    ``earthmark.terrain.relief.derive_fixed_metric_stack``. When it is ``None``,
    band 7 is read as raw ``log1p(pts/m^2)``.
    """
    if not resolution_m > 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise ValueError(msg)
    if support_max_pts_m2 is not None and not support_max_pts_m2 > 0.0:
        msg = f"support_max_pts_m2 must be positive when provided, got {support_max_pts_m2}"
        raise ValueError(msg)
    if len(stack) < MIN_STACK_BANDS:
        msg = f"relief stack must have at least {MIN_STACK_BANDS} bands, got {len(stack)}"
        raise ValueError(msg)
    dem_array = np.asarray(dem, dtype=np.float64)
    lrm_2m = np.asarray(stack[LRM_BAND_2M], dtype=np.float64)
    lrm_6m = np.asarray(stack[LRM_BAND_6M], dtype=np.float64)
    support_log = np.asarray(stack[SUPPORT_BAND], dtype=np.float64)
    if (
        lrm_2m.shape != dem_array.shape
        or lrm_6m.shape != dem_array.shape
        or support_log.shape != dem_array.shape
    ):
        msg = "dem and relief stack bands must share one shape"
        raise ValueError(msg)
    if support_max_pts_m2 is None:
        support_pts = np.expm1(support_log)
    else:
        normalized_support = np.clip(support_log, 0.0, 1.0)
        support_pts = np.expm1(normalized_support * math.log1p(support_max_pts_m2))
    valid = (
        np.isfinite(dem_array)
        & np.isfinite(support_pts)
        & (support_pts >= MIN_SUPPORT_PTS_PER_M2)
        & np.isfinite(lrm_2m)
        & np.isfinite(lrm_6m)
    )
    if not np.any(valid):
        return []
    residual_2m = _physical_residual_m(lrm_2m, valid, clip_m=LRM_2M_CLIP_M)
    residual_6m = _physical_residual_m(lrm_6m, valid, clip_m=LRM_6M_CLIP_M)
    response_m = np.where(valid, np.maximum(np.abs(residual_2m), np.abs(residual_6m)), 0.0)
    sigma_m = MAD_SCALE * float(np.median(response_m[valid]))
    threshold_m = float(
        np.clip(NOISE_SIGMA_FACTOR * sigma_m, MIN_LRM_RESIDUAL_M, MAX_LRM_RESIDUAL_M)
    )
    mask = valid & (response_m >= threshold_m)
    if not np.any(mask):
        return []
    close_px = max(1, round(CLOSE_RADIUS_M / resolution_m))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * close_px + 1, 2 * close_px + 1),
    )
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    pixel_area_m2 = resolution_m * resolution_m
    boxes: list[BoxPx] = []
    for label in range(1, count):
        area_px = int(stats[label, cv2.CC_STAT_AREA])
        area_m2 = float(area_px) * pixel_area_m2
        if not MIN_COMPONENT_AREA_M2 <= area_m2 <= MAX_COMPONENT_AREA_M2:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        boxes.append((float(left), float(top), float(left + width), float(top + height)))
    boxes.sort()
    return boxes


def _normalize_box(raw: Sequence[float]) -> BoxPx:
    if len(raw) != 4:
        msg = f"bounding box must have four coordinates, got {len(raw)}"
        raise ValueError(msg)
    x_min, y_min, x_max, y_max = (float(value) for value in raw)
    if x_max < x_min or y_max < y_min:
        msg = f"bounding box must have ordered corners, got {(x_min, y_min, x_max, y_max)}"
        raise ValueError(msg)
    return (x_min, y_min, x_max, y_max)


def _box_iou(first: BoxPx, second: BoxPx) -> float:
    inter_x = min(first[2], second[2]) - max(first[0], second[0])
    inter_y = min(first[3], second[3]) - max(first[1], second[1])
    if inter_x <= 0.0 or inter_y <= 0.0:
        return 0.0
    intersection = inter_x * inter_y
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _box_center(box: BoxPx) -> tuple[float, float]:
    return (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5


def _detection_hits(detection: BoxPx, target: BoxPx, tolerance_px: float) -> tuple[bool, float]:
    iou = _box_iou(detection, target)
    center_x, center_y = _box_center(detection)
    inside = (
        target[0] - tolerance_px <= center_x <= target[2] + tolerance_px
        and target[1] - tolerance_px <= center_y <= target[3] + tolerance_px
    )
    if iou < FEATURE_MATCH_IOU and not inside:
        return False, 0.0
    target_center_x, target_center_y = _box_center(target)
    offset = abs(center_x - target_center_x) + abs(center_y - target_center_y)
    return True, iou + 1.0 / (1.0 + offset)


def _count_found_features(
    detections: Sequence[BoxPx],
    features: Sequence[PlantedFeatureLike],
    tolerance_px: float,
) -> int:
    feature_boxes = [_normalize_box(feature.bbox) for feature in features]
    pairs: list[tuple[float, float, int, int]] = []
    for feature_index, target in enumerate(feature_boxes):
        for detection_index, detection in enumerate(detections):
            hit, quality = _detection_hits(detection, target, tolerance_px)
            if hit:
                pairs.append((-quality, float(feature_index), feature_index, detection_index))
    pairs.sort()
    matched_features: set[int] = set()
    used_detections: set[int] = set()
    for _, _, feature_index, detection_index in pairs:
        if feature_index in matched_features or detection_index in used_detections:
            continue
        matched_features.add(feature_index)
        used_detections.add(detection_index)
    return len(matched_features)


def _count_triggered_decoys(
    detections: Sequence[BoxPx],
    decoys: Sequence[PlantedFeatureLike],
    tolerance_px: float,
) -> int:
    triggered = 0
    for decoy in decoys:
        target = _normalize_box(decoy.bbox)
        if any(_detection_hits(detection, target, tolerance_px)[0] for detection in detections):
            triggered += 1
    return triggered


def _density_bucket(ground_density_pts_per_m2: float) -> str:
    if ground_density_pts_per_m2 < VOID_DENSITY_PTS_PER_M2:
        return "void"
    if ground_density_pts_per_m2 < LOW_DENSITY_PTS_PER_M2:
        return "low"
    if ground_density_pts_per_m2 < MEDIUM_DENSITY_PTS_PER_M2:
        return "medium"
    return "high"


def _tally_for(tallies: dict[str, _Tally], key: str) -> _Tally:
    tally = tallies.get(key)
    if tally is None:
        tally = _Tally()
        tallies[key] = tally
    return tally


def run_planted_calibration(
    tiles: Iterable[PlantedTileLike],
    *,
    relief_fn: Callable[[PlantedTileLike], Sequence[np.ndarray]],
    detector_fn: Callable[
        [np.ndarray, Sequence[np.ndarray], float],
        Sequence[tuple[float, float, float, float]],
    ] = baseline_relief_detector,
    veto_fn: Callable[[PlantedTileLike, tuple[float, float, float, float]], VetoDecisionLike]
    | None = None,
) -> PlantedCalibrationReport:
    """Run relief, detection, and optional vetoes over planted tiles and aggregate recall."""
    total_tiles = 0
    total_positives = 0
    found_positives = 0
    total_decoys = 0
    triggered_decoys = 0
    class_tallies: dict[str, _Tally] = {}
    density_tallies: dict[str, _Tally] = {}

    for tile in sorted(tiles, key=lambda item: item.tile_id):
        if not tile.resolution_m > 0.0:
            msg = f"tile {tile.tile_id!r} resolution_m must be positive, got {tile.resolution_m}"
            raise ValueError(msg)
        stack = tuple(relief_fn(tile))
        raw_detections = detector_fn(tile.dem, stack, tile.resolution_m)
        detections = [_normalize_box(box) for box in raw_detections]
        if veto_fn is not None:
            detections = [box for box in detections if veto_fn(tile, box).passed]
        tolerance_px = FEATURE_MATCH_TOLERANCE_M / tile.resolution_m
        features = list(tile.features)
        decoys = list(tile.decoys)
        found = _count_found_features(detections, features, tolerance_px)
        triggered = _count_triggered_decoys(detections, decoys, tolerance_px)

        total_tiles += 1
        total_positives += len(features)
        found_positives += found
        total_decoys += len(decoys)
        triggered_decoys += triggered

        bucket = _density_bucket(tile.ground_density_pts_per_m2)
        density_tally = _tally_for(density_tallies, bucket)
        density_tally.tiles += 1
        density_tally.positives += len(features)
        density_tally.found += found
        density_tally.decoys += len(decoys)
        density_tally.triggered += triggered

        feature_class = _feature_class_tallies(features, detections, tolerance_px)
        for class_name, (class_total, class_found) in feature_class.items():
            class_tally = _tally_for(class_tallies, class_name)
            class_tally.positives += class_total
            class_tally.found += class_found

    by_class = {
        class_name: {
            "positives": tally.positives,
            "found": tally.found,
            "recall": _ratio(tally.found, tally.positives),
        }
        for class_name, tally in sorted(class_tallies.items())
    }
    by_density = {
        bucket: {
            "tiles": tally.tiles,
            "positives": tally.positives,
            "found": tally.found,
            "recall": _ratio(tally.found, tally.positives),
            "decoys": tally.decoys,
            "triggered_decoys": tally.triggered,
            "decoy_fp_rate": _ratio(tally.triggered, tally.decoys),
        }
        for bucket, tally in sorted(density_tallies.items())
    }
    return PlantedCalibrationReport(
        tiles=total_tiles,
        total_positives=total_positives,
        found_positives=found_positives,
        positive_recall=_ratio(found_positives, total_positives),
        total_decoys=total_decoys,
        triggered_decoys=triggered_decoys,
        decoy_fp_rate=_ratio(triggered_decoys, total_decoys),
        by_class=by_class,
        by_density=by_density,
    )


def _feature_class_tallies(
    features: Sequence[PlantedFeatureLike],
    detections: Sequence[BoxPx],
    tolerance_px: float,
) -> dict[str, tuple[int, int]]:
    grouped: dict[str, list[PlantedFeatureLike]] = {}
    for feature in features:
        grouped.setdefault(feature.class_name, []).append(feature)
    return {
        class_name: (
            len(class_features),
            _count_found_features(detections, class_features, tolerance_px),
        )
        for class_name, class_features in sorted(grouped.items())
    }
