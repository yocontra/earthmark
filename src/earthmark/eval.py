"""Evaluation harness for candidate detectors.

The core is a deterministic one-to-one matcher between predicted candidates and
annotated ground-truth features.  Everything above it (threshold metrics, AP,
bootstrap CIs, per-class/fold breakdowns, reports, galleries) is derived from
that single matching pass so the numbers in a report are mutually consistent.

Coordinates are always WGS84 (EPSG:4326).  Feature geometry may be plain WKT
in 4326 or EWKT with any projected ``SRID`` (for example a GeoPackage layer in
EPSG:32612); projected geometry is transformed before matching.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely import wkt
from shapely.errors import ShapelyError
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from earthmark.config import CONFIG_DIR, EvalConfig, RegionConfig, project_path
from earthmark.geo import haversine_m
from earthmark.types import Candidate, Confidence, Feature, Rank

LOGGER = logging.getLogger(__name__)

DEFAULT_OPERATING_THRESHOLD = 0.55
SITE_DETECTION_M = 50.0
STRUCTURE_HIT_M = 30.0
EARTH_RADIUS_M = 6_371_008.8
METERS_PER_DEGREE = 111_320.0
GALLERY_LIMIT = 20
CROP_HALF_SIZE = 128

WGS84_EPSG = 4326
LON_MIN = -180.0
LON_MAX = 180.0
LAT_MIN = -90.0
LAT_MAX = 90.0
BBOX_LENGTH = 4
BOOTSTRAP_MIN_VALUES = 2
SPATIAL_DIMS = 2
CROP_MIN_FINITE = 64
FMT_LARGE_VALUE = 100.0

_SRID_RE = re.compile(r"^\s*SRID=(\d+);(.*)$", re.DOTALL | re.IGNORECASE)
_SAFE_KEY_RE = re.compile(r"[^a-z0-9]+")

PREDICTION_COLUMNS = (
    "candidate_id",
    "aoi",
    "lon",
    "lat",
    "score",
    "patch_score",
    "unet_score",
    "rank",
    "area_m2",
    "bbox",
    "source",
    "model_run_id",
)


class EvalError(RuntimeError):
    """Raised when evaluation inputs are missing, malformed, or ambiguous."""


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Outcome of one-to-one prediction/ground-truth matching."""

    tp: int
    fp: int
    fn: int
    matches: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True, slots=True)
class _GroundTruth:
    feature: Feature
    lat: float
    lon: float
    diameter_m: float
    radius_m: float


# ---------------------------------------------------------------------------
# Geometry and matching


def _loads_wgs84(geometry_wkt: str) -> BaseGeometry:
    """Parse WKT/EWKT and return geometry in EPSG:4326."""
    text = geometry_wkt.strip()
    if not text:
        msg = "feature geometry is empty"
        raise EvalError(msg)
    srid = WGS84_EPSG
    match = _SRID_RE.match(text)
    if match is not None:
        srid = int(match.group(1))
        text = match.group(2)
    try:
        geom = wkt.loads(text)
    except (ShapelyError, ValueError) as exc:
        msg = f"invalid WKT geometry: {exc}"
        raise EvalError(msg) from exc
    if geom.is_empty:
        msg = "feature geometry is empty"
        raise EvalError(msg)
    if srid != WGS84_EPSG:
        from pyproj import CRS, Transformer

        try:
            transformer = Transformer.from_crs(
                CRS.from_epsg(srid), CRS.from_epsg(WGS84_EPSG), always_xy=True
            )
            geom = shapely_transform(transformer.transform, geom)
        except (ValueError, RuntimeError) as exc:
            msg = f"could not transform SRID {srid} geometry to EPSG:4326: {exc}"
            raise EvalError(msg) from exc
    else:
        minx, miny, maxx, maxy = geom.bounds
        if not (LON_MIN <= minx <= LON_MAX and LON_MIN <= maxx <= LON_MAX):
            msg = "WKT longitude outside EPSG:4326 bounds; prefix projected WKT with SRID=<epsg>"
            raise EvalError(msg)
        if not (LAT_MIN <= miny <= LAT_MAX and LAT_MIN <= maxy <= LAT_MAX):
            msg = "WKT latitude outside EPSG:4326 bounds; prefix projected WKT with SRID=<epsg>"
            raise EvalError(msg)
    # cast: shapely.ops.transform is stubbed as returning Any.
    return cast("BaseGeometry", geom)


def _ground_truth(feature: Feature, max_m: float, diameter_factor: float) -> _GroundTruth:
    geom = _loads_wgs84(feature.geometry_wkt)
    centroid = geom.centroid
    minx, miny, maxx, maxy = geom.bounds
    mid_lat = (miny + maxy) / 2.0
    width_m = (maxx - minx) * METERS_PER_DEGREE * math.cos(math.radians(mid_lat))
    height_m = (maxy - miny) * METERS_PER_DEGREE
    diameter_m = max(width_m, height_m)
    radius_m = max(max_m, diameter_factor * diameter_m)
    return _GroundTruth(
        feature=feature,
        lat=float(centroid.y),
        lon=float(centroid.x),
        diameter_m=diameter_m,
        radius_m=radius_m,
    )


def _validate_unique(values: Sequence[str], kind: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            msg = f"duplicate {kind} id: {value}"
            raise EvalError(msg)
        seen.add(value)


def _validate_candidate(candidate: Candidate) -> None:
    if not math.isfinite(candidate.score):
        msg = f"candidate {candidate.candidate_id} has a non-finite score"
        raise EvalError(msg)
    if not (math.isfinite(candidate.lat) and math.isfinite(candidate.lon)):
        msg = f"candidate {candidate.candidate_id} has non-finite coordinates"
        raise EvalError(msg)


def match_predictions(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    *,
    max_m: float = 15.0,
    diameter_factor: float = 0.5,
) -> MatchResult:
    """Greedy one-to-one matching, highest score first.

    A prediction may match a ground-truth feature when it lies within
    ``max(max_m, diameter_factor * feature_diameter)`` of the feature centroid.
    Equal distances are broken by feature id; equal scores by candidate id, so
    the result is deterministic for any input order.
    """
    if max_m <= 0.0:
        msg = "max_m must be positive"
        raise EvalError(msg)
    _validate_unique([candidate.candidate_id for candidate in preds], "candidate")
    _validate_unique([feature.feature_id for feature in gts], "feature")
    for candidate in preds:
        _validate_candidate(candidate)
    gt_points = [_ground_truth(feature, max_m, diameter_factor) for feature in gts]
    ordered = sorted(preds, key=lambda candidate: (-candidate.score, candidate.candidate_id))
    remaining: list[int] = list(range(len(gt_points)))
    matches: list[tuple[str, str, float]] = []
    for candidate in ordered:
        best_key: tuple[float, str] | None = None
        best_index = -1
        for index in remaining:
            gt = gt_points[index]
            distance = haversine_m(candidate.lat, candidate.lon, gt.lat, gt.lon)
            if distance > gt.radius_m:
                continue
            key = (distance, gt.feature.feature_id)
            if best_key is None or key < best_key:
                best_key = key
                best_index = index
        if best_key is None:
            continue
        matches.append(
            (candidate.candidate_id, gt_points[best_index].feature.feature_id, best_key[0])
        )
        remaining.remove(best_index)
    tp = len(matches)
    return MatchResult(
        tp=tp,
        fp=len(preds) - tp,
        fn=len(gts) - tp,
        matches=tuple(matches),
    )


# ---------------------------------------------------------------------------
# Metrics


def _divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _pr_from_matched(
    preds: Sequence[Candidate],
    matched: set[str],
    total_gt: int,
) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(preds, key=lambda candidate: (-candidate.score, candidate.candidate_id))
    precisions = [1.0]
    recalls = [0.0]
    tp = 0
    fp = 0
    for candidate in ordered:
        if candidate.candidate_id in matched:
            tp += 1
        else:
            fp += 1
        precisions.append(_divide(float(tp), float(tp + fp)))
        recalls.append(_divide(float(tp), float(total_gt)))
    return np.asarray(precisions, dtype=np.float64), np.asarray(recalls, dtype=np.float64)


def _pr_arrays(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    *,
    max_m: float,
    diameter_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return precision and recall at every score-prefix of the ranked list."""
    result = match_predictions(preds, gts, max_m=max_m, diameter_factor=diameter_factor)
    matched = {prediction_id for prediction_id, _, _ in result.matches}
    return _pr_from_matched(preds, matched, len(gts))


def _average_precision_from_matched(
    preds: Sequence[Candidate],
    matched: set[str],
    total_gt: int,
) -> float:
    if not preds or total_gt == 0:
        return 0.0
    ordered = sorted(preds, key=lambda candidate: (-candidate.score, candidate.candidate_id))
    tp = 0
    total = 0.0
    for rank, candidate in enumerate(ordered, start=1):
        if candidate.candidate_id in matched:
            tp += 1
            total += tp / rank
    return total / total_gt


def average_precision(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    *,
    max_m: float = 15.0,
    diameter_factor: float = 0.5,
) -> float:
    """Step-wise average precision over the score-ranked candidate list."""
    if not preds or not gts:
        return 0.0
    result = match_predictions(preds, gts, max_m=max_m, diameter_factor=diameter_factor)
    matched = {prediction_id for prediction_id, _, _ in result.matches}
    return _average_precision_from_matched(preds, matched, len(gts))


def _recall_at_precision_arrays(
    precisions: np.ndarray,
    recalls: np.ndarray,
    target_precision: float,
) -> float:
    mask = precisions >= target_precision
    return float(recalls[mask].max()) if mask.any() else 0.0


def _precision_at_recall_arrays(
    precisions: np.ndarray,
    recalls: np.ndarray,
    target_recall: float,
) -> float:
    mask = recalls >= target_recall
    return float(precisions[mask].max()) if mask.any() else 0.0


def recall_at_precision(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    target_precision: float,
    *,
    max_m: float = 15.0,
    diameter_factor: float = 0.5,
) -> float:
    precisions, recalls = _pr_arrays(preds, gts, max_m=max_m, diameter_factor=diameter_factor)
    return _recall_at_precision_arrays(precisions, recalls, target_precision)


def precision_at_recall(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    target_recall: float,
    *,
    max_m: float = 15.0,
    diameter_factor: float = 0.5,
) -> float:
    precisions, recalls = _pr_arrays(preds, gts, max_m=max_m, diameter_factor=diameter_factor)
    return _precision_at_recall_arrays(precisions, recalls, target_recall)


def metrics_at(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    threshold: float,
    *,
    area_km2: float | None = None,
    max_m: float = 15.0,
    diameter_factor: float = 0.5,
) -> dict[str, float]:
    """Point metrics for predictions scoring at or above ``threshold``."""
    selected = [candidate for candidate in preds if candidate.score >= threshold]
    result = match_predictions(selected, gts, max_m=max_m, diameter_factor=diameter_factor)
    precision = _divide(float(result.tp), float(result.tp + result.fp))
    recall = _divide(float(result.tp), float(result.tp + result.fn))
    f1 = _divide(2.0 * precision * recall, precision + recall)
    fp_per_km2 = (
        _divide(float(result.fp), area_km2) if area_km2 is not None and area_km2 > 0.0 else math.nan
    )
    return {
        "threshold": float(threshold),
        "n_predictions": float(len(selected)),
        "n_ground_truth": float(len(gts)),
        "tp": float(result.tp),
        "fp": float(result.fp),
        "fn": float(result.fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_per_km2": fp_per_km2,
    }


def _distance_recall(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    radius_m: float,
) -> tuple[int, int]:
    """Count ground-truth features with any prediction within ``radius_m``."""
    if not gts:
        return 0, 0
    if not preds:
        return 0, len(gts)
    points = np.asarray([[candidate.lat, candidate.lon] for candidate in preds], dtype=np.float64)
    hits = 0
    for feature in gts:
        geom = _loads_wgs84(feature.geometry_wkt)
        centroid = geom.centroid
        distances = [
            haversine_m(float(centroid.y), float(centroid.x), float(lat), float(lon))
            for lat, lon in points
        ]
        if min(distances) <= radius_m:
            hits += 1
    return hits, len(gts)


def _site_flags(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    radius_m: float,
) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    centroids: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for feature in gts:
        geom = _loads_wgs84(feature.geometry_wkt)
        centroid = geom.centroid
        centroids[feature.site_id].append((float(centroid.y), float(centroid.x)))
    for site_id, points in centroids.items():
        flags[site_id] = any(
            haversine_m(candidate.lat, candidate.lon, lat, lon) <= radius_m
            for candidate in preds
            for lat, lon in points
        )
    return flags


def _safe_key(value: str) -> str:
    return _SAFE_KEY_RE.sub("_", value.lower()).strip("_") or "unknown"


def _bootstrap_ci(
    values: Sequence[float],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    if not values:
        return math.nan, math.nan, math.nan
    point = float(np.mean(values))
    if samples <= 0 or len(values) < BOOTSTRAP_MIN_VALUES:
        return point, point, point
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    draws = rng.integers(0, array.size, size=(samples, array.size))
    means = array[draws].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper), point


def _bootstrap_site_metrics(
    gts: Sequence[Feature],
    matched_gt_ids: set[str],
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap recall and site detection by resampling sites, not features."""
    by_site: dict[str, list[bool]] = defaultdict(list)
    for feature in gts:
        by_site[feature.site_id].append(feature.feature_id in matched_gt_ids)
    site_values = [float(np.mean(flags)) for flags in by_site.values()]
    detection_values = [1.0 if any(flags) else 0.0 for flags in by_site.values()]
    recall_lo, recall_hi, recall_mean = _bootstrap_ci(site_values, samples=samples, seed=seed)
    det_lo, det_hi, det_mean = _bootstrap_ci(detection_values, samples=samples, seed=seed + 1)
    return {
        "bootstrap.sites": float(len(by_site)),
        "bootstrap.recall_lower": recall_lo,
        "bootstrap.recall_upper": recall_hi,
        "bootstrap.recall_mean": recall_mean,
        "bootstrap.site_detection_lower": det_lo,
        "bootstrap.site_detection_upper": det_hi,
        "bootstrap.site_detection_mean": det_mean,
    }


def compute_metrics(
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    *,
    cfg: EvalConfig | None = None,
    area_km2: float | None = None,
    operating_threshold: float = DEFAULT_OPERATING_THRESHOLD,
    pred_folds: Mapping[str, int] | None = None,
    include_bootstrap: bool = True,
    reviewer_minutes: float | None = None,
) -> dict[str, float]:
    """Full flat metric dictionary used by reports and run comparison."""
    config = cfg if cfg is not None else EvalConfig()
    selected = [candidate for candidate in preds if candidate.score >= operating_threshold]
    selected_ids = {candidate.candidate_id for candidate in selected}
    all_result = match_predictions(
        preds,
        gts,
        max_m=config.match_min_m,
        diameter_factor=config.match_diameter_factor,
    )
    selected_matches = [match for match in all_result.matches if match[0] in selected_ids]
    tp = len(selected_matches)
    fp = len(selected) - tp
    fn = len(gts) - tp
    precision = _divide(float(tp), float(tp + fp))
    recall = _divide(float(tp), float(tp + fn))
    f1 = _divide(2.0 * precision * recall, precision + recall)
    matched_pred_ids = {prediction_id for prediction_id, _, _ in selected_matches}
    matched_gt_ids = {feature_id for _, feature_id, _ in selected_matches}
    all_matched_pred_ids = {prediction_id for prediction_id, _, _ in all_result.matches}
    precisions, recalls = _pr_from_matched(preds, all_matched_pred_ids, len(gts))
    ap = _average_precision_from_matched(preds, all_matched_pred_ids, len(gts))
    metrics: dict[str, float] = {
        "n_predictions": float(len(preds)),
        "n_selected": float(len(selected)),
        "n_ground_truth": float(len(gts)),
        "operating_threshold": float(operating_threshold),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": ap,
        "ap": ap,
        "area_km2": area_km2 if area_km2 is not None else math.nan,
        "fp_per_km2": (
            _divide(float(fp), area_km2) if area_km2 is not None and area_km2 > 0.0 else math.nan
        ),
    }
    for index, target in enumerate(config.thresholds):
        threshold_metrics = metrics_at(
            preds,
            gts,
            target,
            area_km2=area_km2,
            max_m=config.match_min_m,
            diameter_factor=config.match_diameter_factor,
        )
        prefix = f"threshold_{index}_{target:.2f}"
        metrics[f"{prefix}.precision"] = threshold_metrics["precision"]
        metrics[f"{prefix}.recall"] = threshold_metrics["recall"]
        metrics[f"{prefix}.f1"] = threshold_metrics["f1"]
        metrics[f"{prefix}.fp"] = threshold_metrics["fp"]
    for target in (0.3, 0.5, 0.7):
        metrics[f"recall_at_precision_{target:.1f}"] = _recall_at_precision_arrays(
            precisions, recalls, target
        )
    for target in (0.5, 0.7):
        metrics[f"precision_at_recall_{target:.1f}"] = _precision_at_recall_arrays(
            precisions, recalls, target
        )
    metrics.update(_screening_metrics(selected, gts, tp, matched_pred_ids, reviewer_minutes))
    metrics.update(_breakdown_metrics(gts, matched_gt_ids, pred_folds, selected, matched_pred_ids))
    if include_bootstrap:
        metrics.update(
            _bootstrap_site_metrics(
                gts,
                matched_gt_ids,
                samples=config.bootstrap,
                seed=config.bootstrap_seed,
            )
        )
    return metrics


def _screening_metrics(
    selected: Sequence[Candidate],
    gts: Sequence[Feature],
    tp: int,
    matched_pred_ids: set[str],
    reviewer_minutes: float | None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    hits_30, total_30 = _distance_recall(selected, gts, STRUCTURE_HIT_M)
    hits_50, total_50 = _distance_recall(selected, gts, SITE_DETECTION_M)
    metrics["recall_within_30m"] = _divide(float(hits_30), float(total_30))
    metrics["recall_within_50m"] = _divide(float(hits_50), float(total_50))
    site_flags = _site_flags(selected, gts, SITE_DETECTION_M)
    sites_detected = sum(1 for detected in site_flags.values() if detected)
    sites_total = len(site_flags)
    metrics["sites_detected"] = float(sites_detected)
    metrics["sites_total"] = float(sites_total)
    metrics["site_detection_rate"] = _divide(float(sites_detected), float(sites_total))
    for site_id in sorted(site_flags):
        metrics[f"site.{_safe_key(site_id)}.detected"] = 1.0 if site_flags[site_id] else 0.0
    metrics["suggestions_per_desk_verified_finding"] = (
        float(len(selected)) / float(tp) if tp > 0 else math.nan
    )
    if reviewer_minutes is not None and math.isfinite(reviewer_minutes):
        metrics["reviewer_minutes"] = float(reviewer_minutes)
        metrics["reviewer_minutes_per_desk_verified_finding"] = (
            float(reviewer_minutes) / float(tp) if tp > 0 else math.nan
        )
    else:
        metrics["reviewer_minutes"] = math.nan
        metrics["reviewer_minutes_per_desk_verified_finding"] = math.nan
    for rank_label, key in (("I", "rank1"), ("II", "rank2"), ("III", "rank3")):
        ranked = [candidate for candidate in selected if candidate.rank == rank_label]
        matched_ranked = sum(
            1 for candidate in ranked if candidate.candidate_id in matched_pred_ids
        )
        metrics[f"{key}_count"] = float(len(ranked))
        metrics[f"{key}_precision"] = (
            _divide(float(matched_ranked), float(len(ranked))) if ranked else math.nan
        )
    metrics["high_potential_count"] = metrics["rank1_count"]
    return metrics


def _breakdown_metrics(
    gts: Sequence[Feature],
    matched_gt_ids: set[str],
    pred_folds: Mapping[str, int] | None,
    selected: Sequence[Candidate],
    matched_pred_ids: set[str],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for type_name, features in _group_by_type(gts).items():
        matched = sum(1 for feature in features if feature.feature_id in matched_gt_ids)
        key = _safe_key(type_name)
        metrics[f"class.{key}.n"] = float(len(features))
        metrics[f"class.{key}.tp"] = float(matched)
        metrics[f"class.{key}.fn"] = float(len(features) - matched)
        metrics[f"class.{key}.recall"] = _divide(float(matched), float(len(features)))
    for split, features in _group_by_fold(gts).items():
        matched = sum(1 for feature in features if feature.feature_id in matched_gt_ids)
        key = str(split) if split >= 0 else "unassigned"
        metrics[f"fold.{key}.n"] = float(len(features))
        metrics[f"fold.{key}.tp"] = float(matched)
        metrics[f"fold.{key}.fn"] = float(len(features) - matched)
        metrics[f"fold.{key}.recall"] = _divide(float(matched), float(len(features)))
    if pred_folds is not None:
        fold_predictions: dict[int, list[Candidate]] = defaultdict(list)
        for candidate in selected:
            fold = pred_folds.get(candidate.candidate_id)
            if fold is not None and fold >= 0:
                fold_predictions[fold].append(candidate)
        for fold, candidates in sorted(fold_predictions.items()):
            matched = sum(
                1 for candidate in candidates if candidate.candidate_id in matched_pred_ids
            )
            metrics[f"fold.{fold}.precision"] = _divide(float(matched), float(len(candidates)))
            metrics[f"fold.{fold}.n_predictions"] = float(len(candidates))
    return metrics


def _group_by_type(gts: Sequence[Feature]) -> dict[str, list[Feature]]:
    groups: dict[str, list[Feature]] = defaultdict(list)
    for feature in gts:
        groups[feature.type].append(feature)
    return dict(sorted(groups.items()))


def _group_by_fold(gts: Sequence[Feature]) -> dict[int, list[Feature]]:
    groups: dict[int, list[Feature]] = defaultdict(list)
    for feature in gts:
        groups[feature.split].append(feature)
    return dict(sorted(groups.items()))


def cell_metrics(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Cell-level precision/recall for a probability grid and binary target."""
    if probability.shape != target.shape:
        msg = f"probability shape {probability.shape} != target shape {target.shape}"
        raise EvalError(msg)
    predicted = np.asarray(probability) >= threshold
    truth = np.asarray(target) > 0
    tp = float(np.logical_and(predicted, truth).sum())
    fp = float(np.logical_and(predicted, np.logical_not(truth)).sum())
    fn = float(np.logical_and(np.logical_not(predicted), truth).sum())
    precision = _divide(tp, tp + fp)
    recall = _divide(tp, tp + fn)
    f1 = _divide(2.0 * precision * recall, precision + recall)
    union = tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": _divide(tp, union),
    }


# ---------------------------------------------------------------------------
# Prediction I/O


def _bbox_payload(bbox: Sequence[float]) -> str:
    return json.dumps([float(value) for value in bbox])


def write_predictions(
    path: Path,
    candidates: Sequence[Candidate],
    *,
    fold: int | None = None,
) -> Path:
    """Write candidates in the canonical evaluation table format."""
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        row: dict[str, object] = {
            "candidate_id": candidate.candidate_id,
            "aoi": candidate.aoi,
            "lon": candidate.lon,
            "lat": candidate.lat,
            "score": candidate.score,
            "patch_score": candidate.patch_score,
            "unet_score": candidate.unet_score,
            "rank": candidate.rank,
            "area_m2": candidate.area_m2,
            "bbox": _bbox_payload(candidate.bbox),
            "source": candidate.source,
            "model_run_id": candidate.model_run_id,
        }
        if fold is not None:
            row["fold"] = fold
        rows.append(row)
    columns = list(PREDICTION_COLUMNS)
    if fold is not None:
        columns.append("fold")
    frame = pd.DataFrame(rows, columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def _as_float(value: object, default: float = math.nan) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else default
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return default
        return number if math.isfinite(number) else default
    return default


def _as_int(value: object, default: int = -1) -> int:
    number = _as_float(value, math.nan)
    if not math.isfinite(number):
        return default
    return int(number)


def _as_bool(value: object, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return default


def _as_str(value: object, default: str = "") -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    if value is pd.NA:
        return default
    return str(value)


def _bbox_values(raw: object) -> tuple[float, float, float, float] | None:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        parsed: object = None
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return None
        else:
            parsed = [part.strip() for part in text.split(",")]
    else:
        parsed = raw
    if not isinstance(parsed, (list, tuple, np.ndarray)) or len(parsed) != BBOX_LENGTH:
        return None
    values = [_as_float(item) for item in parsed]
    if not all(math.isfinite(item) for item in values):
        return None
    return (values[0], values[1], values[2], values[3])


def _parse_bbox(value: object) -> tuple[float, float, float, float]:
    parsed = _bbox_values(value)
    return parsed if parsed is not None else (0.0, 0.0, 0.0, 0.0)


def _rank(value: object) -> Rank:
    if value in {"I", "II", "III"}:
        return cast("Rank", value)
    return "III"


def _confidence(value: object) -> Confidence:
    if value in {"high", "medium", "low"}:
        return cast("Confidence", value)
    return "medium"


def _point_from_record(record: Mapping[str, object]) -> tuple[float, float] | None:
    lon = _as_float(record.get("lon"))
    if not math.isfinite(lon):
        lon = _as_float(record.get("longitude"))
    lat = _as_float(record.get("lat"))
    if not math.isfinite(lat):
        lat = _as_float(record.get("latitude"))
    if math.isfinite(lon) and math.isfinite(lat):
        return lat, lon
    geometry = record.get("geometry")
    if isinstance(geometry, BaseGeometry) and not geometry.is_empty:
        centroid = geometry.centroid
        return float(centroid.y), float(centroid.x)
    if isinstance(geometry, str) and geometry.strip():
        try:
            parsed = _loads_wgs84(geometry)
        except EvalError:
            return None
        centroid = parsed.centroid
        return float(centroid.y), float(centroid.x)
    x = _as_float(record.get("x"))
    y = _as_float(record.get("y"))
    if (
        math.isfinite(x)
        and math.isfinite(y)
        and LON_MIN <= x <= LON_MAX
        and LAT_MIN <= y <= LAT_MAX
    ):
        return y, x
    return None


def _candidate_from_record(
    record: Mapping[str, object],
    *,
    index: int,
    default_aoi: str,
) -> Candidate:
    point = _point_from_record(record)
    if point is None:
        msg = f"prediction row {index} has no usable lon/lat or point geometry"
        raise EvalError(msg)
    lat, lon = point
    candidate_id = _as_str(record.get("candidate_id")) or _as_str(record.get("id"))
    if not candidate_id:
        candidate_id = f"prediction_{index}"
    bbox = _parse_bbox(record.get("bbox"))
    if bbox == (0.0, 0.0, 0.0, 0.0):
        corners = [
            _as_float(record.get("bbox_minx")),
            _as_float(record.get("bbox_miny")),
            _as_float(record.get("bbox_maxx")),
            _as_float(record.get("bbox_maxy")),
        ]
        if all(math.isfinite(value) for value in corners):
            bbox = (corners[0], corners[1], corners[2], corners[3])
    return Candidate(
        candidate_id=candidate_id,
        aoi=_as_str(record.get("aoi"), default_aoi),
        lon=lon,
        lat=lat,
        score=_as_float(record.get("score"), 0.0),
        patch_score=_as_float(record.get("patch_score"), 0.0),
        unet_score=_as_float(record.get("unet_score"), 0.0),
        rank=_rank(record.get("rank")),
        area_m2=_as_float(record.get("area_m2"), 0.0),
        bbox=bbox,
        source=_as_str(record.get("source")),
        model_run_id=_as_str(record.get("model_run_id")),
    )


def _read_geodata(path: Path) -> list[dict[str, object]]:
    import geopandas as gpd

    frame: gpd.GeoDataFrame | None = None
    if path.suffix.lower() == ".gpkg":
        layers = gpd.list_layers(path)["name"].tolist()
        preferred = "candidates" if "candidates" in layers else (layers[0] if layers else None)
        if preferred is not None:
            # cast: the geopandas stub does not narrow read_file to GeoDataFrame.
            frame = cast("gpd.GeoDataFrame", gpd.read_file(path, layer=str(preferred)))
    if frame is None:
        frame = cast("gpd.GeoDataFrame", gpd.read_file(path))
    if frame.crs is not None and frame.crs.to_epsg() != WGS84_EPSG:  # ty: ignore[redundant-condition-strict] - runtime CRS may be unset
        frame = frame.to_crs(WGS84_EPSG)
    records: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        record = cast("dict[str, object]", row.to_dict())
        geometry = row.geometry
        if isinstance(geometry, BaseGeometry) and not geometry.is_empty:
            record["geometry"] = geometry
        records.append(record)
    return records


def _read_prediction_records(path: Path) -> list[dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
        return cast("list[dict[str, object]]", frame.to_dict(orient="records"))
    if suffix == ".csv":
        frame = pd.read_csv(path)
        return cast("list[dict[str, object]]", frame.to_dict(orient="records"))
    return _read_geodata(path)


def _find_prediction_path(run_dir: Path) -> Path:
    names = (
        "predictions.parquet",
        "candidates.parquet",
        "predictions.csv",
        "predictions.geojson",
        "candidates.geojson",
        "predictions.json",
        "candidates.json",
        "predictions.gpkg",
        "candidates.gpkg",
    )
    for name in names:
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    loose = sorted(
        path
        for path in run_dir.iterdir()
        if path.suffix.lower() in {".gpkg", ".geojson"} and path.is_file()
    )
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        msg = f"ambiguous predictions in {run_dir}: {', '.join(path.name for path in loose)}"
        raise EvalError(msg)
    msg = f"no predictions file in {run_dir}; expected one of {', '.join(names)}"
    raise EvalError(msg)


def _load_predictions(
    run_dir: Path,
) -> tuple[list[Candidate], dict[str, int], dict[str, object]]:
    meta = _load_meta(run_dir)
    default_aoi = _as_str(meta.get("aoi"))
    records = _read_prediction_records(_find_prediction_path(run_dir))
    candidates: list[Candidate] = []
    folds: dict[str, int] = {}
    for index, record in enumerate(records):
        candidate = _candidate_from_record(record, index=index, default_aoi=default_aoi)
        candidates.append(candidate)
        fold = _as_int(record.get("fold"), -1)
        if fold >= 0:
            folds[candidate.candidate_id] = fold
    return candidates, folds, meta


def _read_json(path: Path) -> dict[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"expected JSON object in {path}"
        raise TypeError(msg)
    return cast("dict[str, object]", raw)


def _load_meta(run_dir: Path) -> dict[str, object]:
    for name in ("meta.json", "run_meta.json"):
        path = run_dir / name
        if path.exists():
            return _read_json(path)
    for pattern in ("manifest.json", "*_manifest.json"):
        manifests = sorted(run_dir.glob(pattern))
        if manifests:
            return _read_json(manifests[0])
    return {}


def _raster_area_km2(path: Path) -> float:
    import rasterio

    try:
        with rasterio.open(path) as dataset:
            left, bottom, right, top = dataset.bounds
            if dataset.crs is not None and dataset.crs.is_projected:
                return float(abs((right - left) * (top - bottom)) / 1_000_000.0)
            mid_lat = (bottom + top) / 2.0
            width_m = (right - left) * METERS_PER_DEGREE * math.cos(math.radians(mid_lat))
            height_m = (top - bottom) * METERS_PER_DEGREE
            return float(abs(width_m * height_m) / 1_000_000.0)
    except OSError, ValueError:
        LOGGER.warning("could not read stack extent from %s", path)
        return math.nan


def _area_km2_from_meta(meta: Mapping[str, object]) -> float:
    area = _as_float(meta.get("area_km2"))
    if math.isfinite(area) and area > 0.0:
        return area
    resolution = _as_float(meta.get("resolution_m"))
    stride = _as_float(meta.get("stride"))
    if not math.isfinite(stride) or stride <= 0.0:
        stride = 1.0
    shape = meta.get("grid_shape")
    if (
        isinstance(shape, (list, tuple))
        and len(shape) == SPATIAL_DIMS
        and math.isfinite(resolution)
        and resolution > 0.0
    ):
        rows = _as_float(shape[0])
        cols = _as_float(shape[1])
        if math.isfinite(rows) and math.isfinite(cols):
            cell_m = resolution * stride
            return rows * cols * cell_m * cell_m / 1_000_000.0
    stack = _as_str(meta.get("stack"))
    if stack and Path(stack).exists():
        return _raster_area_km2(Path(stack))
    return math.nan


def _load_region_for_run(meta: Mapping[str, object]) -> RegionConfig | None:
    """Load the region config named in run metadata when available."""
    region = _as_str(meta.get("region"))
    if not region:
        return None
    path = CONFIG_DIR / "regions" / f"{region}.yaml"
    if not path.exists():
        return None
    import yaml

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return RegionConfig.model_validate(raw)
    except (OSError, ValueError, TypeError) as exc:
        LOGGER.warning("could not load region config %s: %s", path, exc)
        return None


def _run_aois(meta: Mapping[str, object], preds: Sequence[Candidate]) -> list[str]:
    """AOIs covered by a run, preferring an explicit metadata list."""
    names: list[str] = []
    raw = meta.get("aois")
    if isinstance(raw, (list, tuple)):
        names.extend(str(item) for item in raw if str(item))
    if not names:
        for candidate in preds:
            if candidate.aoi and candidate.aoi not in names:
                names.append(candidate.aoi)
    single = _as_str(meta.get("aoi"))
    if not names and single:
        names.append(single)
    return names


def _filter_predictions(preds: Sequence[Candidate], aois: Sequence[str]) -> list[Candidate]:
    if not aois:
        return list(preds)
    allowed = set(aois)
    kept = [candidate for candidate in preds if not candidate.aoi or candidate.aoi in allowed]
    if len(kept) != len(preds):
        LOGGER.info("ignoring %d predictions outside run AOIs", len(preds) - len(kept))
    return kept


def _feature_latlon(feature: Feature) -> tuple[float, float]:
    geometry = _loads_wgs84(feature.geometry_wkt)
    point = geometry if geometry.geom_type == "Point" else geometry.representative_point()
    return float(point.y), float(point.x)


def _filter_ground_truth(
    gts: Sequence[Feature],
    *,
    fold: int,
    aois: Sequence[str],
    region_cfg: RegionConfig | None,
) -> list[Feature]:
    """Restrict GT to the evaluated fold and AOIs, asserting coverage.

    A fold-0 run must never be scored against validation/training labels: the
    pilot's recall was capped by evaluating all 47 labels instead of the 6-10
    held-out ones. When the run names AOIs, features inside other AOIs are not
    false negatives either.
    """
    selected = list(gts)
    if fold >= 0:
        with_fold = [feature for feature in selected if feature.split == fold]
        if not with_fold and selected:
            msg = (
                f"no ground-truth features in fold {fold}; "
                "the labels GeoPackage has no split matching the run"
            )
            raise EvalError(msg)
        selected = with_fold
    if aois and region_cfg is not None:
        from earthmark.labels import aoi_bbox

        boxes: list[tuple[float, float, float, float]] = []
        for name in aois:
            aoi = region_cfg.aois.get(name)
            if aoi is not None:
                boxes.append(aoi_bbox(aoi))
        if boxes:
            inside = []
            for feature in selected:
                lat, lon = _feature_latlon(feature)
                if any(box[0] <= lon <= box[2] and box[1] <= lat <= box[3] for box in boxes):
                    inside.append(feature)
            selected = inside
    if not selected and gts:
        msg = f"ground-truth coverage is empty after filtering to fold={fold} aois={sorted(aois)}"
        raise EvalError(msg)
    if len(selected) != len(gts):
        LOGGER.info("ground truth filtered %d -> %d features", len(gts), len(selected))
    return selected


def _stack_for_aoi(
    aoi: str,
    meta: Mapping[str, object],
    derived_dir: Path,
) -> Path | None:
    raw_stacks = meta.get("stacks")
    if isinstance(raw_stacks, Mapping):
        value = _as_str(raw_stacks.get(aoi))
        if value and Path(value).exists():
            return Path(value)
    stack = _as_str(meta.get("stack"))
    if stack and _as_str(meta.get("aoi")) == aoi and Path(stack).exists():
        return Path(stack)
    candidate = derived_dir / aoi / "stack.tif"
    return candidate if candidate.exists() else None


def _area_km2_for_run(
    meta: Mapping[str, object],
    preds: Sequence[Candidate],
    *,
    derived_dir: Path,
) -> tuple[float, str]:
    """Derive evaluated area from the AOI stacks, falling back to metadata.

    Metadata ``area_km2`` was recorded for the whole label set (9 km² in the
    pilot) while a fold-0 run covered three stacks (34.66 km²); using it made
    FP/km² roughly four times too high. The stack extent of the AOIs actually
    scored is authoritative.
    """
    aois = _run_aois(meta, preds)
    if aois:
        found: list[tuple[str, Path]] = []
        missing: list[str] = []
        for aoi in aois:
            path = _stack_for_aoi(aoi, meta, derived_dir)
            if path is None:
                missing.append(aoi)
            else:
                found.append((aoi, path))
        if found:
            areas = [_raster_area_km2(path) for _, path in found]
            usable = [area for area in areas if math.isfinite(area) and area > 0.0]
            if usable:
                source = "stacks" if not missing else "stacks_partial"
                if missing:
                    LOGGER.warning(
                        "area derived from %d/%d AOI stacks; missing: %s",
                        len(found),
                        len(aois),
                        ", ".join(sorted(missing)),
                    )
                return float(sum(usable)), source
    area = _area_km2_from_meta(meta)
    source = "meta" if math.isfinite(area) and area > 0.0 else "unknown"
    return area, source


def _warn_if_stale_metrics(run_dir: Path) -> None:
    """Warn when stored metrics predate the predictions they describe."""
    metrics_path = run_dir / "metrics.json"
    try:
        pred_path = _find_prediction_path(run_dir)
    except EvalError:
        return
    if not metrics_path.exists() or not pred_path.exists():
        return
    if metrics_path.stat().st_mtime < pred_path.stat().st_mtime:
        LOGGER.warning(
            "stale metrics for %s: metrics.json is older than %s",
            run_dir.name,
            pred_path.name,
        )


def _load_features(labels_gpkg: Path) -> list[Feature]:
    import geopandas as gpd

    if not labels_gpkg.exists():
        msg = f"labels file does not exist: {labels_gpkg}"
        raise EvalError(msg)
    layers: list[str] = []
    if labels_gpkg.suffix.lower() == ".gpkg":
        layers = [str(name) for name in gpd.list_layers(labels_gpkg)["name"].tolist()]
    if layers:
        layer = "features" if "features" in layers else layers[0]
        frame = gpd.read_file(labels_gpkg, layer=str(layer))
    else:
        frame = gpd.read_file(labels_gpkg)
    if frame.crs is not None and frame.crs.to_epsg() != WGS84_EPSG:
        frame = frame.to_crs(WGS84_EPSG)
    features: list[Feature] = []
    for index, (_, row) in enumerate(frame.iterrows()):
        geometry = row.geometry
        if not isinstance(geometry, BaseGeometry) or geometry.is_empty:
            msg = f"label row {index} has no geometry"
            raise EvalError(msg)
        feature_id = _as_str(row.get("feature_id")) or _as_str(row.get("id"))
        if not feature_id:
            feature_id = f"feature_{index}"
        payload: dict[str, object] = {
            "feature_id": feature_id,
            "site_id": _as_str(row.get("site_id"), feature_id),
            "type": _as_str(row.get("type"), "unknown_structure") or "unknown_structure",
            "geometry_wkt": geometry.wkt,
            "confidence": _confidence(row.get("confidence")),
            "annotator": _as_str(row.get("annotator"), "unknown"),
            "date": _as_str(row.get("date")),
            "notes": _as_str(row.get("notes")),
            "split": _as_int(row.get("split"), -1),
            "sensitive": _as_bool(row.get("sensitive")),
        }
        features.append(Feature.model_validate(payload))
    return features


# ---------------------------------------------------------------------------
# Error gallery and report artifacts


def _aoi_for_feature(
    lat: float,
    lon: float,
    *,
    aois: Sequence[str],
    region_cfg: RegionConfig | None,
) -> str | None:
    names = list(aois)
    if region_cfg is not None:
        if not names:
            names = list(region_cfg.aois)
        from earthmark.labels import aoi_bbox

        matches: list[tuple[float, str]] = []
        for name in names:
            aoi = region_cfg.aois.get(name)
            if aoi is None:
                continue
            bounds = aoi_bbox(aoi)
            if bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]:
                area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
                matches.append((float(area), name))
        if not matches:
            return None
        matches.sort()
        return matches[0][1]
    if len(names) == 1:
        return names[0]
    return None


def _save_crop(stack_path: Path, lat: float, lon: float, out_path: Path) -> bool:
    """Save a 256 px LRM crop with a center crosshair; return success."""
    import rasterio
    from pyproj import CRS, Transformer

    try:
        with rasterio.open(stack_path) as dataset:
            x, y = lon, lat
            source_crs = CRS.from_user_input(dataset.crs) if dataset.crs is not None else None
            if source_crs is not None and source_crs.to_epsg() != WGS84_EPSG:
                transformer = Transformer.from_crs(
                    CRS.from_epsg(WGS84_EPSG), source_crs, always_xy=True
                )
                x, y = transformer.transform(lon, lat)
            row, col = dataset.index(x, y)
            window = (
                (row - CROP_HALF_SIZE, row + CROP_HALF_SIZE),
                (col - CROP_HALF_SIZE, col + CROP_HALF_SIZE),
            )
            data = dataset.read(1, window=window, boundless=True, masked=True)
            array = np.asarray(data.filled(np.nan), dtype=np.float64)
            if np.isfinite(array).sum() < CROP_MIN_FINITE:
                return False
            finite = array[np.isfinite(array)]
            low, high = np.percentile(finite, [2.0, 98.0])
            if high <= low:
                high = low + 1.0
            array = np.clip((array - low) / (high - low), 0.0, 1.0)
    except OSError, ValueError, IndexError:
        LOGGER.warning("could not crop %s at %s,%s", stack_path, lat, lon)
        return False
    pixels = (np.nan_to_num(array, nan=0.0) * 255.0).astype(np.uint8)
    image = Image.fromarray(pixels, mode="L").convert("RGB")
    draw = ImageDraw.Draw(image)
    center = CROP_HALF_SIZE
    draw.line((center - 6, center, center + 6, center), fill=(255, 59, 48), width=1)
    draw.line((center, center - 6, center, center + 6), fill=(255, 59, 48), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return True


def _write_error_gallery(
    run_dir: Path,
    fps: Sequence[Candidate],
    fns: Sequence[Feature],
    meta: Mapping[str, object],
    *,
    aois: Sequence[str],
    region_cfg: RegionConfig | None,
    derived_dir: Path,
) -> list[dict[str, object]]:
    gallery_dir = run_dir / "error_gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    stack_cache: dict[str, Path | None] = {}
    bounds_cache: dict[str, tuple[float, float, float, float] | None] = {}

    def stack_for(aoi: str) -> Path | None:
        if not aoi:
            return None
        if aoi not in stack_cache:
            stack_cache[aoi] = _stack_for_aoi(aoi, meta, derived_dir)
        return stack_cache[aoi]

    def stack_bounds(aoi: str) -> tuple[float, float, float, float] | None:
        if aoi in bounds_cache:
            return bounds_cache[aoi]
        path = stack_for(aoi)
        if path is None:
            bounds_cache[aoi] = None
            return None
        import rasterio
        from rasterio.warp import transform_bounds

        try:
            with rasterio.open(path) as dataset:
                if dataset.crs is None:
                    bounds_cache[aoi] = None
                    return None
                bounds = transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)
        except OSError, ValueError:
            bounds_cache[aoi] = None
            return None
        result = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        bounds_cache[aoi] = result
        return result

    def resolve_feature_aoi(lat: float, lon: float) -> str | None:
        resolved = _aoi_for_feature(lat, lon, aois=aois, region_cfg=region_cfg)
        if resolved is not None or region_cfg is not None:
            return resolved
        matches: list[tuple[float, str]] = []
        for name in aois:
            bounds = stack_bounds(name)
            if bounds is None:
                continue
            if bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]:
                matches.append(((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]), name))
        if not matches:
            return None
        matches.sort()
        return matches[0][1]

    for rank, candidate in enumerate(fps[:GALLERY_LIMIT], start=1):
        safe_id = _SAFE_KEY_RE.sub("_", candidate.candidate_id) or "candidate"
        crop_name = f"fp_{rank:02d}_{safe_id}.png"
        stack = stack_for(candidate.aoi)
        crop_ok = stack is not None and _save_crop(
            stack, candidate.lat, candidate.lon, gallery_dir / crop_name
        )
        entry: dict[str, object] = {
            "kind": "fp",
            "candidate_id": candidate.candidate_id,
            "aoi": candidate.aoi,
            "score": candidate.score,
            "patch_score": candidate.patch_score,
            "unet_score": candidate.unet_score,
            "rank": candidate.rank,
            "crop": crop_name if crop_ok else None,
        }
        (gallery_dir / f"fp_{rank:02d}.json").write_text(
            json.dumps(entry, indent=2) + "\n", encoding="utf-8"
        )
        entries.append(entry)

    for rank, feature in enumerate(fns[:GALLERY_LIMIT], start=1):
        safe_id = _SAFE_KEY_RE.sub("_", feature.feature_id) or "feature"
        crop_name = f"fn_{rank:02d}_{safe_id}.png"
        geom = _loads_wgs84(feature.geometry_wkt)
        centroid = geom.centroid
        lat, lon = float(centroid.y), float(centroid.x)
        aoi = resolve_feature_aoi(lat, lon)
        if aoi is None:
            LOGGER.warning(
                "could not resolve AOI for false negative %s; skipping crop",
                feature.feature_id,
            )
            stack = None
        else:
            stack = stack_for(aoi)
            if stack is None:
                LOGGER.warning(
                    "no terrain stack for AOI %s (false negative %s); skipping crop",
                    aoi,
                    feature.feature_id,
                )
        crop_ok = stack is not None and _save_crop(stack, lat, lon, gallery_dir / crop_name)
        entry = {
            "kind": "fn",
            "feature_id": feature.feature_id,
            "site_id": feature.site_id,
            "type": feature.type,
            "split": feature.split,
            "aoi": aoi,
            "crop": crop_name if crop_ok else None,
        }
        (gallery_dir / f"fn_{rank:02d}.json").write_text(
            json.dumps(entry, indent=2) + "\n", encoding="utf-8"
        )
        entries.append(entry)

    (gallery_dir / "index.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return entries


def _fmt(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if abs(value) >= FMT_LARGE_VALUE:
        return f"{value:.1f}"
    return f"{value:.3f}"


def _plot_point(
    recall: float,
    precision: float,
    width: int,
    height: int,
    margin: int,
) -> tuple[float, float]:
    x = margin + recall * (width - 2 * margin)
    y = height - margin - precision * (height - 2 * margin)
    return x, y


def _write_pr_curve(
    path: Path,
    preds: Sequence[Candidate],
    gts: Sequence[Feature],
    cfg: EvalConfig,
    ap: float,
) -> None:
    precisions, recalls = _pr_arrays(
        preds,
        gts,
        max_m=cfg.match_min_m,
        diameter_factor=cfg.match_diameter_factor,
    )
    width = 640
    height = 480
    margin = 56
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((margin, margin, width - margin, height - margin), outline=(0, 0, 0))
    for step in range(1, 4):
        fraction = step / 4.0
        grid_x, _ = _plot_point(fraction, 0.0, width, height, margin)
        _, grid_y = _plot_point(0.0, fraction, width, height, margin)
        draw.line((grid_x, margin, grid_x, height - margin), fill=(220, 220, 220), width=1)
        draw.line((margin, grid_y, width - margin, grid_y), fill=(220, 220, 220), width=1)
    _, threshold_y = _plot_point(0.0, 0.3, width, height, margin)
    for start in range(margin, width - margin, 16):
        draw.line(
            (start, threshold_y, min(start + 8, width - margin), threshold_y),
            fill=(178, 58, 72),
            width=1,
        )
    points = [
        _plot_point(float(recall), float(precision), width, height, margin)
        for recall, precision in zip(recalls, precisions, strict=True)
    ]
    if len(points) > 1:
        draw.line(points, fill=(11, 110, 79), width=2)
    draw.text((margin, 16), f"Precision-recall (AP = {ap:.3f})", fill=(0, 0, 0))
    draw.text((width // 2 - 18, height - 22), "Recall", fill=(0, 0, 0))
    draw.text((8, height // 2), "Precision", fill=(0, 0, 0))
    draw.text((margin + 6, threshold_y - 14), "P = 0.3", fill=(178, 58, 72))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _write_report(
    path: Path,
    *,
    run_dir: Path,
    metrics: Mapping[str, float],
    status: Mapping[str, object],
    gallery: Sequence[Mapping[str, object]],
    pred_count: int,
    gt_count: int,
) -> None:
    threshold_prefixes = sorted(
        {
            key.removeprefix("threshold_").removesuffix(".precision")
            for key in metrics
            if key.startswith("threshold_") and key.endswith(".precision")
        }
    )
    lines = [
        f"# Evaluation report: {run_dir.name}",
        "",
        "Matching: greedy one-to-one, highest score first; a candidate matches a",
        "feature within `max(15 m, 0.5 x feature diameter)` of its centroid.",
        "Ties are broken by feature id, then candidate id.",
        "",
        "## Headline",
        "",
        f"- Candidates scored: {pred_count}",
        f"- Ground-truth features: {gt_count}",
        f"- Area: {_fmt(_as_float(status.get('area_km2')))} km2",
        f"- Area source: {_as_str(status.get('area_source')) or 'unknown'}",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    headline = (
        "average_precision",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
        "fp_per_km2",
        "recall_within_30m",
        "site_detection_rate",
        "suggestions_per_desk_verified_finding",
        "reviewer_minutes_per_desk_verified_finding",
        "rank1_precision",
    )
    lines.extend(f"| {key} | {_fmt(metrics.get(key, math.nan))} |" for key in headline)
    lines.extend(
        [
            "",
            "## Threshold sweep",
            "",
            "| Threshold | Precision | Recall | F1 | FP |",
            "|---|---|---|---|---|",
        ]
    )
    for prefix in threshold_prefixes:
        threshold_label = prefix.split("_", 1)[-1]
        lines.append(
            "| {threshold} | {precision} | {recall} | {f1} | {fp} |".format(
                threshold=threshold_label,
                precision=_fmt(metrics.get(f"threshold_{prefix}.precision", math.nan)),
                recall=_fmt(metrics.get(f"threshold_{prefix}.recall", math.nan)),
                f1=_fmt(metrics.get(f"threshold_{prefix}.f1", math.nan)),
                fp=_fmt(metrics.get(f"threshold_{prefix}.fp", math.nan)),
            )
        )
    class_keys = sorted({key.split(".")[1] for key in metrics if key.startswith("class.")})
    if class_keys:
        lines.extend(
            ["", "## Per class", "", "| Class | Features | Matched | Recall |", "|---|---|---|---|"]
        )
        lines.extend(
            f"| {key} | {_fmt(metrics.get(f'class.{key}.n', math.nan))} | "
            f"{_fmt(metrics.get(f'class.{key}.tp', math.nan))} | "
            f"{_fmt(metrics.get(f'class.{key}.recall', math.nan))} |"
            for key in class_keys
        )
    fold_keys = sorted(
        {
            key.split(".")[1]
            for key in metrics
            if key.startswith("fold.") and key.endswith(".recall")
        }
    )
    if fold_keys:
        lines.extend(
            ["", "## Per fold", "", "| Fold | Features | Matched | Recall |", "|---|---|---|---|"]
        )
        lines.extend(
            f"| {key} | {_fmt(metrics.get(f'fold.{key}.n', math.nan))} | "
            f"{_fmt(metrics.get(f'fold.{key}.tp', math.nan))} | "
            f"{_fmt(metrics.get(f'fold.{key}.recall', math.nan))} |"
            for key in fold_keys
        )
    site_keys = sorted(
        {
            key.split(".")[1]
            for key in metrics
            if key.startswith("site.") and key.endswith(".detected")
        }
    )
    if site_keys:
        lines.extend(
            [
                "",
                "## Per site (detected within 50 m)",
                "",
                "| Site | Detected |",
                "|---|---|",
            ]
        )
        lines.extend(
            f"| {key} | {'yes' if metrics.get(f'site.{key}.detected', 0.0) else 'no'} |"
            for key in site_keys
        )
    lines.extend(
        [
            "",
            "## Bootstrap (by site, 95% CI)",
            "",
            (
                f"- Recall: {_fmt(metrics.get('bootstrap.recall_lower', math.nan))} "
                f"to {_fmt(metrics.get('bootstrap.recall_upper', math.nan))}"
            ),
            (
                f"- Site detection: "
                f"{_fmt(metrics.get('bootstrap.site_detection_lower', math.nan))} "
                f"to {_fmt(metrics.get('bootstrap.site_detection_upper', math.nan))}"
            ),
            "",
            "## Error gallery",
            "",
        ]
    )
    if gallery:
        lines.extend(
            (
                f"{len(gallery)} entries written to `error_gallery/index.json`.",
                "",
                "| Kind | Id | Score | Crop |",
                "|---|---|---|---|",
            )
        )
        for entry in gallery:
            kind = _as_str(entry.get("kind"))
            identifier = _as_str(entry.get("candidate_id")) or _as_str(entry.get("feature_id"))
            score = _fmt(_as_float(entry.get("score")))
            crop = _as_str(entry.get("crop")) or "none"
            lines.append(f"| {kind} | {identifier} | {score} | {crop} |")
    else:
        lines.append("No false positives or false negatives at the operating threshold.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _json_metrics(metrics: Mapping[str, float]) -> dict[str, float | None]:
    return {key: (float(value) if math.isfinite(value) else None) for key, value in metrics.items()}


def _evaluate_run_sync(
    run_dir: Path,
    labels_gpkg: Path,
    cfg: EvalConfig,
    *,
    region_cfg: RegionConfig | None = None,
    derived_dir: Path | None = None,
) -> dict[str, float]:
    if not run_dir.exists():
        msg = f"run directory does not exist: {run_dir}"
        raise EvalError(msg)
    _warn_if_stale_metrics(run_dir)
    preds, pred_folds, meta = _load_predictions(run_dir)
    if region_cfg is None:
        region_cfg = _load_region_for_run(meta)
    aois = _run_aois(meta, preds)
    preds = _filter_predictions(preds, aois)
    fold = _as_int(meta.get("fold"), -1)
    gts = _filter_ground_truth(
        _load_features(labels_gpkg),
        fold=fold,
        aois=aois,
        region_cfg=region_cfg,
    )
    stack_dir = derived_dir if derived_dir is not None else project_path("data", "derived")
    area, area_source = _area_km2_for_run(meta, preds, derived_dir=stack_dir)
    area_km2 = area if math.isfinite(area) and area > 0.0 else None
    threshold = _as_float(meta.get("operating_threshold"))
    if not math.isfinite(threshold):
        threshold = _as_float(meta.get("threshold"), DEFAULT_OPERATING_THRESHOLD)
    reviewer_minutes = _as_float(meta.get("reviewer_minutes"))
    status = dict(meta)
    status["area_source"] = area_source
    if area_km2 is not None:
        status["area_km2"] = area_km2
    metrics = compute_metrics(
        preds,
        gts,
        cfg=cfg,
        area_km2=area_km2,
        operating_threshold=threshold,
        pred_folds=pred_folds,
        reviewer_minutes=reviewer_minutes if math.isfinite(reviewer_minutes) else None,
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(_json_metrics(metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    selected = [candidate for candidate in preds if candidate.score >= threshold]
    result = match_predictions(
        selected,
        gts,
        max_m=cfg.match_min_m,
        diameter_factor=cfg.match_diameter_factor,
    )
    matched_pred_ids = {prediction_id for prediction_id, _, _ in result.matches}
    matched_gt_ids = {feature_id for _, feature_id, _ in result.matches}
    fps = sorted(
        (candidate for candidate in selected if candidate.candidate_id not in matched_pred_ids),
        key=lambda candidate: (-candidate.score, candidate.candidate_id),
    )
    fns = sorted(
        (feature for feature in gts if feature.feature_id not in matched_gt_ids),
        key=lambda feature: feature.feature_id,
    )
    gallery = _write_error_gallery(
        run_dir,
        fps,
        fns,
        status,
        aois=aois,
        region_cfg=region_cfg,
        derived_dir=stack_dir,
    )
    _write_pr_curve(
        run_dir / "pr_curve.png",
        preds,
        gts,
        cfg,
        metrics["average_precision"],
    )
    _write_report(
        run_dir / "report.md",
        run_dir=run_dir,
        metrics=metrics,
        status=status,
        gallery=gallery,
        pred_count=len(preds),
        gt_count=len(gts),
    )
    LOGGER.info(
        "evaluated %s: TP=%d FP=%d FN=%d AP=%.3f",
        run_dir.name,
        result.tp,
        result.fp,
        result.fn,
        metrics["average_precision"],
    )
    return metrics


async def evaluate_run(
    run_dir: Path,
    labels_gpkg: Path,
    cfg: EvalConfig,
    *,
    region_cfg: RegionConfig | None = None,
    derived_dir: Path | None = None,
) -> dict[str, float]:
    """Evaluate a run directory and write metrics, report, curve, and gallery."""
    return await asyncio.to_thread(
        _evaluate_run_sync,
        run_dir,
        labels_gpkg,
        cfg,
        region_cfg=region_cfg,
        derived_dir=derived_dir,
    )


# ---------------------------------------------------------------------------
# Run comparison


def _resolve_run_dir(name: str) -> Path | None:
    direct = Path(name)
    if direct.is_dir():
        return direct
    if direct.is_file() and direct.name == "metrics.json":
        return direct.parent
    candidate = project_path("runs", name)
    if candidate.is_dir():
        return candidate
    return None


def _metric(metrics: Mapping[str, object], *keys: str) -> float:
    for key in keys:
        value = _as_float(metrics.get(key))
        if math.isfinite(value):
            return value
    return math.nan


def _compare_rows(names: Sequence[str]) -> tuple[list[dict[str, float | str]], list[str]]:
    rows: list[dict[str, float | str]] = []
    missing: list[str] = []
    for name in names:
        run_dir = _resolve_run_dir(name)
        metrics_path = run_dir / "metrics.json" if run_dir is not None else None
        if metrics_path is None or not metrics_path.exists():
            missing.append(name)
            continue
        metrics = _read_json(metrics_path)
        rows.append(
            {
                "model": name,
                "average_precision": _metric(metrics, "average_precision", "ap"),
                "recall_at_precision_0.3": _metric(
                    metrics, "recall_at_precision_0.3", "recall_at_precision_0.30"
                ),
                "recall_at_precision_0.5": _metric(
                    metrics, "recall_at_precision_0.5", "recall_at_precision_0.50"
                ),
                "recall_at_precision_0.7": _metric(
                    metrics, "recall_at_precision_0.7", "recall_at_precision_0.70"
                ),
                "precision_at_recall_0.5": _metric(
                    metrics, "precision_at_recall_0.5", "precision_at_recall_0.50"
                ),
                "precision_at_recall_0.7": _metric(
                    metrics, "precision_at_recall_0.7", "precision_at_recall_0.70"
                ),
                "precision": _metric(metrics, "precision"),
                "recall": _metric(metrics, "recall"),
                "f1": _metric(metrics, "f1"),
                "fp_per_km2": _metric(metrics, "fp_per_km2"),
                "suggestions_per_desk_verified_finding": _metric(
                    metrics, "suggestions_per_desk_verified_finding"
                ),
                "rank1_precision": _metric(metrics, "rank1_precision"),
            }
        )
    return rows, missing


def _compare_output_paths(out: Path) -> tuple[Path, Path]:
    if out.suffix.lower() == ".md":
        return out, out.with_suffix(".csv")
    return out / "comparison.md", out / "comparison.csv"


def _compare_sync(names: Sequence[str], out: Path) -> Path:
    rows, missing = _compare_rows(names)
    if not rows:
        msg = f"no runs with metrics.json found among: {', '.join(names)}"
        raise EvalError(msg)
    markdown_path, csv_path = _compare_output_paths(out)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "average_precision",
        "recall_at_precision_0.3",
        "recall_at_precision_0.5",
        "recall_at_precision_0.7",
        "precision_at_recall_0.5",
        "precision_at_recall_0.7",
        "precision",
        "recall",
        "f1",
        "fp_per_km2",
        "suggestions_per_desk_verified_finding",
        "rank1_precision",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    lines = [
        "# Baseline and model comparison",
        "",
        (
            "| Model | AP | R@P0.3 | R@P0.5 | R@P0.7 | P@R0.5 | P@R0.7 "
            "| Precision | Recall | FP/km2 | Screening | Rank I prec |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        cells = [
            _as_str(row["model"]),
            _fmt(_as_float(row["average_precision"])),
            _fmt(_as_float(row["recall_at_precision_0.3"])),
            _fmt(_as_float(row["recall_at_precision_0.5"])),
            _fmt(_as_float(row["recall_at_precision_0.7"])),
            _fmt(_as_float(row["precision_at_recall_0.5"])),
            _fmt(_as_float(row["precision_at_recall_0.7"])),
            _fmt(_as_float(row["precision"])),
            _fmt(_as_float(row["recall"])),
            _fmt(_as_float(row["fp_per_km2"])),
            _fmt(_as_float(row["suggestions_per_desk_verified_finding"])),
            _fmt(_as_float(row["rank1_precision"])),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if missing:
        lines.extend(["", f"Missing runs (no metrics.json): {', '.join(missing)}"])
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return markdown_path


async def compare_runs(run_names: Sequence[str], out: Path) -> Path:
    """Write a markdown + CSV comparison of completed runs; return markdown path."""
    return await asyncio.to_thread(_compare_sync, run_names, out)
