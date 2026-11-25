"""HiRes 0.5 m structure-polygon pipeline: constants, metrics, and acceptance.

The hi-res model predicts a filled structure footprint, not a coarse candidate
centre. Everything in this module is measured in a region metric CRS (metres)
after projecting both the prediction and the manual reference polygon, so the
same code transfers to Arizona, Mexico, Colorado, and Alaska.

Canonical constants live here. Commands import them; tests assert they match
the plan and the YAML gate block.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from shapely import transform as shapely_transform_coords
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .config import GateConfig, RegionConfig
from .geo import bbox_around

SAMPLE_FEATURES: Final[tuple[str, ...]] = (
    "circlestone",
    "cane_spring_a",
    "cane_spring_b",
    "queen_valley",
)
SAMPLE_IOU_MIN: Final[float] = 0.50
SAMPLE_BBOX_CENTER_MAX_M: Final[float] = 5.0
SAMPLE_BBOX_CORNER_MAX_M: Final[float] = 10.0
SAMPLE_BBOX_IOU_MIN: Final[float] = 0.60
SAMPLE_BOUNDARY_P95_M: Final[float] = 5.0
SAMPLE_MAX_ORDINAL_RANK: Final[int] = 3
SAMPLE_MAX_DENSITY_PER_KM2: Final[float] = 1.0
CITY_MAX_DENSITY_PER_KM2: Final[float] = 0.2
CITY_TOP20_MAX_PLAUSIBLE: Final[int] = 1
NEGATIVE_MIN_AOIS: Final[int] = 8
NEGATIVE_MAX_FP_PER_KM2: Final[float] = 0.5
HELDOUT_MIN_FEATURES: Final[int] = 50
HELDOUT_MIN_SITES: Final[int] = 20
HELDOUT_MIN_SITE_RECALL: Final[float] = 0.80
HELDOUT_MAX_FP_PER_KM2: Final[float] = 0.5
HELDOUT_BBOX_PASS_FRACTION: Final[float] = 0.90
HELDOUT_BBOX_CENTER_MAX_M: Final[float] = 10.0
HELDOUT_BBOX_CORNER_MAX_M: Final[float] = 10.0
GLOBAL_REGIONS: Final[tuple[str, ...]] = ("mx_maya", "us_co", "us_ak")
GLOBAL_FEATURES_PER_REGION: Final[int] = 20
GLOBAL_MIN_SITES_PER_REGION: Final[int] = 5
GLOBAL_ZERO_SHOT_MIN_RECALL: Final[float] = 0.30
GLOBAL_FEW_SHOT_MIN_RECALL: Final[float] = 0.70
GLOBAL_BBOX_PASS_FRACTION: Final[float] = 0.80
GLOBAL_MAX_FP_PER_KM2: Final[float] = 0.5
FIELD_MIN_CANDIDATES: Final[int] = 50
FIELD_MIN_CONFIRMED: Final[int] = 10
FIELD_BBOX_CENTER_MAX_M: Final[float] = 10.0
PATCH_FOV_M: Final[float] = 112.0
UNET_FOV_M: Final[float] = 512.0
PATCH_INPUT_PX: Final[int] = 224
UNET_INPUT_PX: Final[int] = 1024
HIRES_RESOLUTION_M: Final[float] = 0.5
CITY_RESOLUTION_M: Final[float] = 1.0
STATEWIDE_RESOLUTION_M: Final[float] = 1.0
STACK_BANDS: Final[tuple[str, ...]] = (
    "dem",
    "slrm_5m",
    "svf_5m",
    "positive_openness_5m",
    "slope",
    "hillshade_315",
)
AZIMUTHS: Final[tuple[int, ...]] = (45, 135, 225, 315)
CHIP_STRIDE_PX: Final[int] = 256
CHIP_FOLD_BUFFER_M: Final[float] = 520.0
COMPONENT_MIN_AREA_M2: Final[float] = 5.0
COMPONENT_MERGE_M: Final[float] = 5.0
COMPONENT_MAX_AREA_M2: Final[float] = 5000.0
PATCH_WEIGHT: Final[float] = 0.6
UNET_WEIGHT: Final[float] = 0.4
BOUNDARY_DENSIFY_M: Final[float] = 0.5
COORDINATE_PAIR_LEN: Final[int] = 2
UTM_MIN_ZONE: Final[int] = 1
UTM_MAX_ZONE: Final[int] = 60
OCCLUSION_ND_M: Final[float] = 10.0
HIRES_DATA_DIRNAME: Final[str] = "data_hires"
HIRES_RUNS_DIRNAME: Final[str] = "runs/hires"

EVAL_ROLES: Final[frozenset[str]] = frozenset({"sample", "heldout"})
TRAIN_ROLES: Final[frozenset[str]] = frozenset({"train", "train_negative", "city_negative"})
NO_TRAIN_ROLES: Final[frozenset[str]] = frozenset({"city_test", "negative_control"})
LEGACY_ROLE_MAP: Final[dict[str, str]] = {
    "test": "sample",
    "test_extra": "sample",
    "negative": "negative_control",
}
LEGACY_AOI_ROLES: Final[frozenset[str]] = frozenset(LEGACY_ROLE_MAP)
FOLD_COUNT: Final[int] = 5
FOLD_ROLES: Final[dict[int, str]] = {
    0: "sample",
    1: "validation",
    2: "train",
    3: "train",
    4: "train",
}

#: Canonical gate values mirrored into GateConfig and configs/train_az_hires.yaml.
GATE_TOLERANCE: Final[float] = 1e-9
GATE_CONSTANTS: Final[dict[str, float | int]] = {
    "sample_iou_min": SAMPLE_IOU_MIN,
    "sample_bbox_center_max_m": SAMPLE_BBOX_CENTER_MAX_M,
    "sample_bbox_corner_max_m": SAMPLE_BBOX_CORNER_MAX_M,
    "sample_bbox_iou_min": SAMPLE_BBOX_IOU_MIN,
    "sample_boundary_p95_m": SAMPLE_BOUNDARY_P95_M,
    "sample_max_ordinal_rank": SAMPLE_MAX_ORDINAL_RANK,
    "sample_max_density_per_km2": SAMPLE_MAX_DENSITY_PER_KM2,
    "city_max_density_per_km2": CITY_MAX_DENSITY_PER_KM2,
    "city_top20_max_plausible": CITY_TOP20_MAX_PLAUSIBLE,
    "negative_min_aois": NEGATIVE_MIN_AOIS,
    "negative_max_fp_per_km2": NEGATIVE_MAX_FP_PER_KM2,
    "heldout_min_features": HELDOUT_MIN_FEATURES,
    "heldout_min_sites": HELDOUT_MIN_SITES,
    "heldout_min_site_recall": HELDOUT_MIN_SITE_RECALL,
    "heldout_max_fp_per_km2": HELDOUT_MAX_FP_PER_KM2,
    "heldout_bbox_pass_fraction": HELDOUT_BBOX_PASS_FRACTION,
    "global_zero_shot_min_recall": GLOBAL_ZERO_SHOT_MIN_RECALL,
    "global_few_shot_min_recall": GLOBAL_FEW_SHOT_MIN_RECALL,
    "global_bbox_pass_fraction": GLOBAL_BBOX_PASS_FRACTION,
    "global_max_fp_per_km2": GLOBAL_MAX_FP_PER_KM2,
}


class HiresError(RuntimeError):
    """Raised when a hi-res artifact or gate cannot be evaluated."""


class ThresholdError(HiresError):
    """Raised when frozen thresholds are missing, modified, or inconsistent."""


# --------------------------------------------------------------------------
# Roles and fold policy
# --------------------------------------------------------------------------


def normalize_role(role: str) -> str:
    """Map legacy pilot roles onto the hi-res role vocabulary."""
    return LEGACY_ROLE_MAP.get(role, role)


def role_fold(role: str) -> int:
    """Return the fixed fold for a role, or ``-1`` when the AOI is eval-only.

    ``train`` returns ``-1`` as well: training AOIs are split 2-4 by grouped
    assignment, not by a fixed role. Callers distinguish ``train`` first.
    """
    canonical = normalize_role(role)
    if canonical in EVAL_ROLES:
        return 0
    if canonical == "validation":
        return 1
    if canonical in {"train_negative", "city_negative"}:
        return 2
    if canonical in NO_TRAIN_ROLES:
        return -1
    if canonical == "train":
        return -1
    msg = f"unknown AOI role: {role}"
    raise HiresError(msg)


def aoi_kind(aoi_role: str) -> str:
    """Normalise a role to one of sample/heldout/validation/train/negative/eval."""
    canonical = normalize_role(aoi_role)
    if canonical in EVAL_ROLES or canonical == "validation":
        return canonical
    if canonical in TRAIN_ROLES:
        return "train"
    if canonical in NO_TRAIN_ROLES:
        return "eval"
    return canonical


def load_private_seed_coordinates(path: Path) -> dict[str, tuple[float, float]]:
    """Read restricted seed coordinates from a gitignored local JSON file."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"private seed coordinates must be a mapping: {path}"
        raise HiresError(msg)
    result: dict[str, tuple[float, float]] = {}
    for name, value in raw.items():
        if (
            isinstance(value, (list, tuple))
            and len(value) == COORDINATE_PAIR_LEN
            and all(isinstance(item, (int, float)) for item in value)
        ):
            result[str(name)] = (float(value[0]), float(value[1]))
    return result


# --------------------------------------------------------------------------
# Metric CRS and geometry
# --------------------------------------------------------------------------


def utm_epsg(lon: float, lat: float) -> str:
    """Return the WGS84 UTM EPSG code containing a lon/lat point."""
    zone = max(UTM_MIN_ZONE, min(UTM_MAX_ZONE, math.floor((lon + 180.0) / 6.0) + 1))
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def metric_crs_for(cfg: RegionConfig, lon: float, lat: float) -> str:
    """Resolve the metric CRS: explicit region value, else local UTM."""
    if cfg.metric_crs:
        return cfg.metric_crs
    return utm_epsg(lon, lat)


def _transformer(src: str, dst: str) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def project_geometry(
    geometry: BaseGeometry,
    dst_crs: str,
    *,
    src_crs: str = "EPSG:4326",
) -> BaseGeometry:
    """Project a shapely geometry between arbitrary CRSs."""
    if geometry.is_empty:
        return geometry
    if src_crs == dst_crs:
        return geometry
    transformer = _transformer(src_crs, dst_crs)

    def _fn(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely_transform_coords(geometry, _fn)


def load_geometry(value: str | BaseGeometry) -> BaseGeometry:
    """Load WKT or pass a shapely geometry through, rejecting empty results."""
    geometry = wkt.loads(value) if isinstance(value, str) else value
    if geometry.is_empty:
        msg = "empty reference geometry"
        raise HiresError(msg)
    return geometry


def filled_outer_footprint(geometry: BaseGeometry) -> BaseGeometry:
    """Return the filled outer footprint of a polygon or polygon collection."""
    if isinstance(geometry, Polygon):
        return geometry if geometry.is_valid else geometry.buffer(0)
    if isinstance(geometry, MultiPolygon):
        merged = unary_union(list(geometry.geoms))
        return filled_outer_footprint(merged)
    msg = f"reference must be polygonal, got {geometry.geom_type}"
    raise HiresError(msg)


# --------------------------------------------------------------------------
# BBox and boundary metrics
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BBoxMetrics:
    """All bbox/polygon metrics for one prediction/reference pair, in metres."""

    center_error_m: float
    max_corner_error_m: float
    bbox_iou: float
    polygon_iou: float
    boundary_p95_m: float
    centroid_inside: bool
    predicted_bbox: tuple[float, float, float, float]
    reference_bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "center_error_m": self.center_error_m,
            "max_corner_error_m": self.max_corner_error_m,
            "bbox_iou": self.bbox_iou,
            "polygon_iou": self.polygon_iou,
            "boundary_p95_m": self.boundary_p95_m,
            "centroid_inside": self.centroid_inside,
            "predicted_bbox": list(self.predicted_bbox),
            "reference_bbox": list(self.reference_bbox),
        }


def _bounds(polygon: BaseGeometry) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = polygon.bounds
    return float(minx), float(miny), float(maxx), float(maxy)


def bbox_corners(bounds: Sequence[float]) -> tuple[tuple[float, float], ...]:
    """Fixed corner order: (minx,miny), (minx,maxy), (maxx,maxy), (maxx,miny)."""
    minx, miny, maxx, maxy = bounds
    return ((minx, miny), (minx, maxy), (maxx, maxy), (maxx, miny))


def _box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    ix1, iy1 = max(left[0], right[0]), max(left[1], right[1])
    ix2, iy2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - inter
    return float(inter / union) if union > 0.0 else 0.0


def _polygon_iou(left: BaseGeometry, right: BaseGeometry) -> float:
    try:
        intersection = left.intersection(right).area
        union = left.union(right).area
    except Exception as exc:
        msg = f"polygon IoU failed: {exc}"
        raise HiresError(msg) from exc
    return float(intersection / union) if union > 0.0 else 0.0


def _boundary_points(polygon: BaseGeometry, step_m: float) -> np.ndarray:
    densified = polygon.segmentize(step_m)
    coords: list[tuple[float, float]] = []
    if isinstance(densified, Polygon):
        coords.extend(densified.exterior.coords)
        for ring in densified.interiors:
            coords.extend(ring.coords)
    else:
        for part in densified.geoms:
            coords.extend(part.exterior.coords)
            for ring in part.interiors:
                coords.extend(ring.coords)
    points = np.asarray(coords, dtype=np.float64)
    if points.size == 0:
        msg = "polygon boundary has no coordinates"
        raise HiresError(msg)
    return points


def _distances_to(points: np.ndarray, polygon: BaseGeometry) -> np.ndarray:
    boundary = polygon.boundary
    return np.asarray(
        [boundary.distance(_point(float(x), float(y))) for x, y in points],
        dtype=np.float64,
    )


def _point(x: float, y: float) -> BaseGeometry:
    from shapely.geometry import Point  # noqa: PLC0415 - cheap, keeps import list short

    return Point(x, y)


def symmetric_boundary_p95(
    predicted: BaseGeometry, reference: BaseGeometry, *, step_m: float = BOUNDARY_DENSIFY_M
) -> float:
    """Symmetric 95th-percentile boundary distance in metres."""
    pred_points = _boundary_points(predicted, step_m)
    ref_points = _boundary_points(reference, step_m)
    forward = _distances_to(pred_points, reference)
    reverse = _distances_to(ref_points, predicted)
    return float(max(np.percentile(forward, 95), np.percentile(reverse, 95)))


def bbox_metrics(
    predicted: BaseGeometry,
    reference: BaseGeometry,
    *,
    metric_crs: str,
    src_crs: str = "EPSG:4326",
) -> BBoxMetrics:
    """Project both polygons and compute every bbox/IoU/boundary metric."""
    pred = fill_polygon(predicted)
    ref = fill_polygon(reference)
    pred_m = project_geometry(pred, metric_crs, src_crs=src_crs)
    ref_m = project_geometry(ref, metric_crs, src_crs=src_crs)
    pred_box = _bounds(pred_m)
    ref_box = _bounds(ref_m)
    pred_center = ((pred_box[0] + pred_box[2]) / 2.0, (pred_box[1] + pred_box[3]) / 2.0)
    ref_center = ((ref_box[0] + ref_box[2]) / 2.0, (ref_box[1] + ref_box[3]) / 2.0)
    center_error = math.hypot(pred_center[0] - ref_center[0], pred_center[1] - ref_center[1])
    corner_error = max(
        math.hypot(left[0] - right[0], left[1] - right[1])
        for left, right in zip(
            bbox_corners(pred_box), bbox_corners(ref_box), strict=True
        )
    )
    return BBoxMetrics(
        center_error_m=center_error,
        max_corner_error_m=corner_error,
        bbox_iou=_box_iou(pred_box, ref_box),
        polygon_iou=_polygon_iou(pred_m, ref_m),
        boundary_p95_m=symmetric_boundary_p95(pred_m, ref_m),
        centroid_inside=bool(ref_m.covers(pred_m.centroid)),
        predicted_bbox=pred_box,
        reference_bbox=ref_box,
    )


def fill_polygon(geometry: BaseGeometry) -> BaseGeometry:
    """Return a valid polygonal version of a geometry."""
    if not geometry.is_valid:
        repaired = geometry.buffer(0)
        if repaired.is_empty:
            msg = "cannot repair invalid reference polygon"
            raise HiresError(msg)
        geometry = repaired
    if not isinstance(geometry, (Polygon, MultiPolygon)):
        msg = f"expected polygon, got {geometry.geom_type}"
        raise HiresError(msg)
    return geometry


# --------------------------------------------------------------------------
# Sample scoring (one-to-one assignment)
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SampleMatch:
    """One reference feature assigned to one candidate."""

    feature: str
    candidate_id: str
    metrics: BBoxMetrics
    ordinal_rank: int
    center_max_m: float = SAMPLE_BBOX_CENTER_MAX_M

    @property
    def passes(self) -> bool:
        return (
            self.metrics.center_error_m <= self.center_max_m
            and self.metrics.max_corner_error_m <= SAMPLE_BBOX_CORNER_MAX_M
            and self.metrics.bbox_iou >= SAMPLE_BBOX_IOU_MIN
            and self.metrics.polygon_iou >= SAMPLE_IOU_MIN
            and self.metrics.boundary_p95_m <= SAMPLE_BOUNDARY_P95_M
            and self.metrics.centroid_inside
            and 1 <= self.ordinal_rank <= SAMPLE_MAX_ORDINAL_RANK
        )


@dataclass(frozen=True, slots=True)
class SampleReport:
    """One-to-one sample result for one AOI/run."""

    features: Mapping[str, SampleMatch | None]
    candidate_count: int
    area_km2: float
    density_per_km2: float
    failures: tuple[str, ...] = ()

    @property
    def hit_count(self) -> int:
        return sum(1 for match in self.features.values() if match is not None)

    @property
    def bbox_pass_count(self) -> int:
        return sum(1 for match in self.features.values() if match is not None and match.passes)

    @property
    def all_hit(self) -> bool:
        return self.hit_count == len(SAMPLE_FEATURES)

    @property
    def passes(self) -> bool:
        return self.all_hit and self.bbox_pass_count == len(SAMPLE_FEATURES)

    def to_dict(self) -> dict[str, object]:
        return {
            "features": {
                name: (
                    None
                    if match is None
                    else {
                        "feature": match.feature,
                        "candidate_id": match.candidate_id,
                        "ordinal_rank": match.ordinal_rank,
                        "passes": match.passes,
                        **match.metrics.to_dict(),
                    }
                )
                for name, match in self.features.items()
            },
            "hit_count": self.hit_count,
            "bbox_pass_count": self.bbox_pass_count,
            "all_hit": self.all_hit,
            "candidate_count": self.candidate_count,
            "area_km2": self.area_km2,
            "density_per_km2": self.density_per_km2,
            "failures": list(self.failures),
            "passes": self.passes,
        }


def _candidate_geometry(candidate: object) -> BaseGeometry:
    geometry_wkt = getattr(candidate, "geometry_wkt", "")
    if isinstance(geometry_wkt, str) and geometry_wkt:
        return fill_polygon(wkt.loads(geometry_wkt))
    bbox = getattr(candidate, "bbox", None)
    if bbox is None:
        msg = "candidate has neither geometry_wkt nor bbox"
        raise HiresError(msg)
    return box(*geometry_bbox_4326(candidate))


def geometry_bbox_4326(candidate: object) -> tuple[float, float, float, float]:
    """Return a candidate bbox; infer from geometry when only WKT exists."""
    bbox = tuple(getattr(candidate, "bbox", (0.0, 0.0, 0.0, 0.0)))
    if bbox and any(abs(value) > 0.0 for value in bbox):
        return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    geometry_wkt = getattr(candidate, "geometry_wkt", "")
    if not isinstance(geometry_wkt, str) or not geometry_wkt:
        msg = "candidate has no usable bbox"
        raise HiresError(msg)
    minx, miny, maxx, maxy = wkt.loads(geometry_wkt).bounds
    return float(minx), float(miny), float(maxx), float(maxy)


def score_sample(
    references: Mapping[str, BaseGeometry],
    candidates: Sequence[object],
    *,
    metric_crs: str,
    aoi_area_km2: float,
    src_crs: str = "EPSG:4326",
    center_max_m: float = SAMPLE_BBOX_CENTER_MAX_M,
) -> SampleReport:
    """Assign candidates to reference features one-to-one, maximising IoU.

    A candidate is used at most once and a reference is matched at most once,
    so one component can never satisfy Cane Spring A and B simultaneously.
    """
    names = tuple(references)
    if not candidates or not names:
        density = 0.0 if aoi_area_km2 <= 0.0 else len(candidates) / aoi_area_km2
        return SampleReport(
            features=dict.fromkeys(names),
            candidate_count=len(candidates),
            area_km2=aoi_area_km2,
            density_per_km2=density,
            failures=("no candidates",) if not candidates else (),
        )
    ref_metric = {
        name: fill_polygon(project_geometry(fill_polygon(geometry), metric_crs, src_crs=src_crs))
        for name, geometry in references.items()
    }
    candidate_metric = [
        fill_polygon(project_geometry(_candidate_geometry(candidate), metric_crs, src_crs=src_crs))
        for candidate in candidates
    ]
    iou = np.zeros((len(names), len(candidates)), dtype=np.float64)
    for row, name in enumerate(names):
        for col, predicted in enumerate(candidate_metric):
            iou[row, col] = _polygon_iou(predicted, ref_metric[name])
    rows, cols = linear_sum_assignment(-iou)
    matches: dict[str, SampleMatch | None] = dict.fromkeys(names)
    for row, col in zip(rows, cols, strict=True):
        if iou[row, col] <= 0.0:
            continue
        candidate = candidates[col]
        matches[names[row]] = SampleMatch(
            feature=names[row],
            candidate_id=str(getattr(candidate, "candidate_id", "")),
            metrics=bbox_metrics(
                _candidate_geometry(candidate),
                references[names[row]],
                metric_crs=metric_crs,
                src_crs=src_crs,
            ),
            ordinal_rank=int(getattr(candidate, "ordinal_rank", 0) or 0),
            center_max_m=center_max_m,
        )
    density = 0.0 if aoi_area_km2 <= 0.0 else len(candidates) / aoi_area_km2
    failures: list[str] = []
    if density > SAMPLE_MAX_DENSITY_PER_KM2:
        failures.append(
            f"density {density:.3f}/km2 exceeds {SAMPLE_MAX_DENSITY_PER_KM2:.3f}/km2"
        )
    for name, match in matches.items():
        if match is None:
            failures.append(f"{name}: no candidate")
        elif not match.passes:
            failures.append(f"{name}: bbox/IoU/rank gate failed")
    return SampleReport(
        features=matches,
        candidate_count=len(candidates),
        area_km2=aoi_area_km2,
        density_per_km2=density,
        failures=tuple(failures),
    )


# --------------------------------------------------------------------------
# Frozen thresholds
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Thresholds:
    patch: float
    mask: float
    unet_min: float
    score: float
    objective: str
    fold: int
    n: int
    created_at: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "patch": self.patch,
            "mask": self.mask,
            "unet_min": self.unet_min,
            "score": self.score,
            "objective": self.objective,
            "fold": self.fold,
            "n": self.n,
            "created_at": self.created_at,
        }

    @property
    def sha256(self) -> str:
        import hashlib  # noqa: PLC0415 - only used when freezing

        payload = {key: value for key, value in self.to_dict().items() if key != "created_at"}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def write_thresholds(run_dir: Path, thresholds: Thresholds) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = thresholds.to_dict()
    payload["sha256"] = thresholds.sha256
    path = run_dir / "thresholds.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_thresholds(run_dir: Path, *, expected_sha: str | None = None) -> Thresholds:
    path = run_dir / "thresholds.json"
    if not path.exists():
        msg = f"missing frozen thresholds: {path}"
        raise ThresholdError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = f"thresholds must be a mapping: {path}"
        raise ThresholdError(msg)
    try:
        thresholds = Thresholds(
            patch=float(payload["patch"]),
            mask=float(payload["mask"]),
            unet_min=float(payload["unet_min"]),
            score=float(payload["score"]),
            objective=str(payload["objective"]),
            fold=int(payload["fold"]),
            n=int(payload["n"]),
            created_at=str(payload.get("created_at", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"malformed thresholds at {path}: {exc}"
        raise ThresholdError(msg) from exc
    recorded = str(payload.get("sha256", ""))
    if recorded and recorded != thresholds.sha256:
        msg = f"thresholds were modified after freezing: {path}"
        raise ThresholdError(msg)
    if expected_sha and expected_sha != thresholds.sha256:
        msg = f"thresholds sha256 mismatch for {path}"
        raise ThresholdError(msg)
    return thresholds


# --------------------------------------------------------------------------
# AOI geometry helpers
# --------------------------------------------------------------------------


def aoi_bbox(cfg: RegionConfig, aoi: str) -> tuple[float, float, float, float]:
    """Return an AOI bbox in lon/lat, honouring center+buffer or explicit bbox."""
    aoi_cfg = cfg.aois[aoi]
    if aoi_cfg.bbox is not None:
        return aoi_cfg.bbox
    if aoi_cfg.center is None:
        msg = f"AOI {aoi} has no extent"
        raise HiresError(msg)
    lat, lon = aoi_cfg.center
    return bbox_around(lat, lon, float(aoi_cfg.buffer_m))


def aoi_polygon_4326(cfg: RegionConfig, aoi: str) -> Polygon:
    return box(*aoi_bbox(cfg, aoi))


def aoi_area_km2(cfg: RegionConfig, aoi: str, metric_crs: str | None = None) -> float:
    lat = (aoi_bbox(cfg, aoi)[1] + aoi_bbox(cfg, aoi)[3]) / 2.0
    lon = (aoi_bbox(cfg, aoi)[0] + aoi_bbox(cfg, aoi)[2]) / 2.0
    crs = metric_crs or metric_crs_for(cfg, lon, lat)
    projected = project_geometry(aoi_polygon_4326(cfg, aoi), crs)
    return float(projected.area / 1_000_000.0)


def tokens_for_role(cfg: RegionConfig, role: str) -> tuple[str, ...]:
    canonical = normalize_role(role)
    return tuple(
        name for name, aoi in cfg.aois.items() if normalize_role(aoi.role) == canonical
    )


# --------------------------------------------------------------------------
# Acceptance records
# --------------------------------------------------------------------------


@dataclass(slots=True)
class AcceptanceRow:
    gate: str
    requirement: str
    command: str
    artifact: str
    expected: str
    actual: str
    passed: bool
    reviewer: str = ""
    date: str = field(default_factory=lambda: datetime.now(UTC).date().isoformat())


@dataclass(frozen=True, slots=True)
class Acceptance:
    rows: tuple[AcceptanceRow, ...]

    @property
    def passed(self) -> bool:
        return all(row.passed for row in self.rows)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "rows": [
                {
                    "gate": row.gate,
                    "requirement": row.requirement,
                    "command": row.command,
                    "artifact": row.artifact,
                    "expected": row.expected,
                    "actual": row.actual,
                    "pass": row.passed,
                    "reviewer": row.reviewer,
                    "date": row.date,
                }
                for row in self.rows
            ],
        }

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path


def gate_rows(gate: GateConfig) -> dict[str, float | int]:
    """Return every gate value, asserting the config matches the constants."""
    mismatched: list[str] = []
    for key, expected in GATE_CONSTANTS.items():
        actual = getattr(gate, key)
        if isinstance(expected, int) and not isinstance(expected, bool):
            matches = int(actual) == expected
        else:
            matches = abs(float(actual) - float(expected)) < GATE_TOLERANCE
        if not matches:
            mismatched.append(f"{key}={actual!r} expected {expected!r}")
    if mismatched:
        msg = "gate config diverges from canonical constants: " + "; ".join(mismatched)
        raise HiresError(msg)
    return dict(GATE_CONSTANTS)


def feature_site(name: str) -> str:
    """Deterministic site group for a sample feature name."""
    if name.startswith("cane_spring"):
        return "cane_spring"
    return name


def merge_estimates(estimates: Iterable[tuple[float, int]]) -> tuple[float, int]:
    """Combine per-AOI candidate counts into a density and total area."""
    total_candidates = sum(count for _, count in estimates)
    total_area = sum(area for area, _ in estimates)
    if total_area <= 0.0:
        return 0.0, 0
    return total_candidates / total_area, total_candidates
