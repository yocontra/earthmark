"""Site-level detection metrics with greedy matching and site-cluster bootstrap CIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic import Field, field_validator

from earthmark.config import FrozenModel
from earthmark.geo import haversine_m

if TYPE_CHECKING:
    from collections.abc import Sequence

type Box = tuple[float, float, float, float]

MIN_MATCH_DISTANCE_M = 15.0
CONFIDENCE_LOW_PERCENT = 2.5
CONFIDENCE_HIGH_PERCENT = 97.5
PRECISION_K_VALUES: tuple[int, int, int] = (10, 25, 50)


def _validate_box(value: Box | None) -> Box | None:
    if value is None:
        return None
    x_min, y_min, x_max, y_max = value
    if x_max < x_min or y_max < y_min:
        msg = f"bbox must have x_max >= x_min and y_max >= y_min, got {value}"
        raise ValueError(msg)
    return value


def _box_iou(first: Box | None, second: Box | None) -> float:
    if first is None or second is None:
        return 0.0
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


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def _percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [CONFIDENCE_LOW_PERCENT, CONFIDENCE_HIGH_PERCENT])
    return float(lower), float(upper)


def _bounded_rate_ci(values: np.ndarray) -> tuple[float, float]:
    lower, upper = _percentile_ci(values)
    return min(1.0, max(0.0, lower)), min(1.0, max(0.0, upper))


class ReferenceItem(FrozenModel):
    """One annotated reference feature at a site."""

    item_id: str = Field(min_length=1)
    site_id: str = Field(default="site", min_length=1)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(default=10.0, gt=0.0)
    bbox: Box | None = None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: Box | None) -> Box | None:
        """Validate box corner ordering."""
        return _validate_box(value)


class DetectionItem(FrozenModel):
    """One scored candidate detection at a site."""

    item_id: str = Field(min_length=1)
    site_id: str = Field(default="site", min_length=1)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    score: float = 1.0
    bbox: Box | None = None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: Box | None) -> Box | None:
        """Validate box corner ordering."""
        return _validate_box(value)


class SiteEvalReport(FrozenModel):
    """Consistent site-level detection metrics and bootstrap confidence intervals."""

    area_km2: float = Field(gt=0.0)
    resolution_m: float = Field(gt=0.0)
    iou_threshold: float = Field(ge=0.0, le=1.0)
    bootstrap_iters: int = Field(gt=0)
    n_sites: int = Field(ge=0)
    n_references: int = Field(ge=0)
    n_detections: int = Field(ge=0)
    n_matched: int = Field(ge=0)
    n_false_positives: int = Field(ge=0)
    n_false_negatives: int = Field(ge=0)
    recall: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    fp_per_km2: float = Field(ge=0.0)
    precision_at_10: float = Field(ge=0.0, le=1.0)
    precision_at_25: float = Field(ge=0.0, le=1.0)
    precision_at_50: float = Field(ge=0.0, le=1.0)
    recall_ci: tuple[float, float]
    precision_ci: tuple[float, float]
    fp_per_km2_ci: tuple[float, float]


def _precision_at_k(matched_by_rank: Sequence[bool], k: int) -> float:
    if k <= 0 or not matched_by_rank:
        return 0.0
    considered = matched_by_rank[: min(k, len(matched_by_rank))]
    return _ratio(float(sum(1 for flag in considered if flag)), float(len(considered)))


def _bootstrap_site_cis(
    ordered_refs: Sequence[ReferenceItem],
    ordered_dets: Sequence[DetectionItem],
    matched_ref: Sequence[bool],
    matched_ref_for_det: Sequence[int | None],
    *,
    area_km2: float,
    bootstrap_iters: int,
    seed: int,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    site_ids = sorted({ref.site_id for ref in ordered_refs} | {det.site_id for det in ordered_dets})
    if not site_ids:
        zero = (0.0, 0.0)
        return zero, zero, zero
    index_by_site = {site_id: index for index, site_id in enumerate(site_ids)}
    # Columns: references, detections assigned to the cluster, matched detections.
    counts = np.zeros((len(site_ids), 3), dtype=np.float64)
    for ref in ordered_refs:
        counts[index_by_site[ref.site_id], 0] += 1.0
    for det_index, det in enumerate(ordered_dets):
        ref_index = matched_ref_for_det[det_index]
        cluster = det.site_id if ref_index is None else ordered_refs[ref_index].site_id
        counts[index_by_site[cluster], 1] += 1.0
    for ref_index, flag in enumerate(matched_ref):
        if flag:
            counts[index_by_site[ordered_refs[ref_index].site_id], 2] += 1.0
    return _bootstrap_draws(
        counts,
        area_km2=area_km2,
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )


def _bootstrap_draws(
    counts: np.ndarray,
    *,
    area_km2: float,
    bootstrap_iters: int,
    seed: int,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    rng = np.random.default_rng(seed)
    site_count = counts.shape[0]
    draws = rng.integers(0, site_count, size=(bootstrap_iters, site_count))
    sums = counts[draws].sum(axis=1)
    ref_totals = sums[:, 0]
    det_totals = sums[:, 1]
    matched_totals = sums[:, 2]
    recall_draws = np.divide(
        matched_totals,
        ref_totals,
        out=np.zeros_like(matched_totals),
        where=ref_totals > 0.0,
    )
    precision_draws = np.divide(
        matched_totals,
        det_totals,
        out=np.zeros_like(matched_totals),
        where=det_totals > 0.0,
    )
    fp_draws = (det_totals - matched_totals) / area_km2
    fp_low, fp_high = _percentile_ci(fp_draws)
    return (
        _bounded_rate_ci(recall_draws),
        _bounded_rate_ci(precision_draws),
        (max(0.0, fp_low), max(0.0, fp_high)),
    )


def _validate_eval_inputs(
    references: Sequence[ReferenceItem],
    detections: Sequence[DetectionItem],
    *,
    area_km2: float,
    resolution_m: float,
    iou_threshold: float,
    bootstrap_iters: int,
) -> None:
    if not area_km2 > 0.0:
        msg = f"area_km2 must be positive, got {area_km2}"
        raise ValueError(msg)
    if not resolution_m > 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise ValueError(msg)
    if not 0.0 <= iou_threshold <= 1.0:
        msg = f"iou_threshold must lie in [0, 1], got {iou_threshold}"
        raise ValueError(msg)
    if bootstrap_iters <= 0:
        msg = f"bootstrap_iters must be positive, got {bootstrap_iters}"
        raise ValueError(msg)
    if len({ref.item_id for ref in references}) != len(references):
        msg = "reference item_id values must be unique"
        raise ValueError(msg)
    if len({det.item_id for det in detections}) != len(detections):
        msg = "detection item_id values must be unique"
        raise ValueError(msg)


def evaluate_site_detections(
    references: Sequence[ReferenceItem],
    detections: Sequence[DetectionItem],
    *,
    area_km2: float,
    resolution_m: float = 0.5,
    iou_threshold: float = 0.30,
    bootstrap_iters: int = 500,
    seed: int = 42,
) -> SiteEvalReport:
    """Match detections to references greedily and report site metrics with bootstrap CIs."""
    _validate_eval_inputs(
        references,
        detections,
        area_km2=area_km2,
        resolution_m=resolution_m,
        iou_threshold=iou_threshold,
        bootstrap_iters=bootstrap_iters,
    )

    ordered_refs = sorted(references, key=lambda ref: ref.item_id)
    ordered_dets = sorted(detections, key=lambda det: (-det.score, det.item_id))
    matched_ref = [False] * len(ordered_refs)
    matched_det = [False] * len(ordered_dets)
    matched_ref_for_det: list[int | None] = [None] * len(ordered_dets)

    for det_index, det in enumerate(ordered_dets):
        best_ref = -1
        best_key: tuple[float, float] | None = None
        for ref_index, ref in enumerate(ordered_refs):
            if matched_ref[ref_index]:
                continue
            iou = _box_iou(ref.bbox, det.bbox)
            distance = haversine_m(ref.lat, ref.lon, det.lat, det.lon)
            if iou < iou_threshold and distance > max(MIN_MATCH_DISTANCE_M, ref.radius_m):
                continue
            key = (iou, -distance)
            if best_key is None or key > best_key:
                best_key = key
                best_ref = ref_index
        if best_ref >= 0:
            matched_ref[best_ref] = True
            matched_det[det_index] = True
            matched_ref_for_det[det_index] = best_ref

    n_references = len(ordered_refs)
    n_detections = len(ordered_dets)
    n_matched = sum(1 for flag in matched_ref if flag)
    n_false_positives = n_detections - n_matched
    n_false_negatives = n_references - n_matched
    recall = _ratio(float(n_matched), float(n_references))
    precision = _ratio(float(n_matched), float(n_detections))
    fp_per_km2 = float(n_false_positives) / area_km2

    recall_ci, precision_ci, fp_per_km2_ci = _bootstrap_site_cis(
        ordered_refs,
        ordered_dets,
        matched_ref,
        matched_ref_for_det,
        area_km2=area_km2,
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )
    precision_at = [_precision_at_k(matched_det, k) for k in PRECISION_K_VALUES]
    return SiteEvalReport(
        area_km2=area_km2,
        resolution_m=resolution_m,
        iou_threshold=iou_threshold,
        bootstrap_iters=bootstrap_iters,
        n_sites=len({ref.site_id for ref in ordered_refs} | {det.site_id for det in ordered_dets}),
        n_references=n_references,
        n_detections=n_detections,
        n_matched=n_matched,
        n_false_positives=n_false_positives,
        n_false_negatives=n_false_negatives,
        recall=recall,
        precision=precision,
        fp_per_km2=fp_per_km2,
        precision_at_10=precision_at[0],
        precision_at_25=precision_at[1],
        precision_at_50=precision_at[2],
        recall_ci=recall_ci,
        precision_ci=precision_ci,
        fp_per_km2_ci=fp_per_km2_ci,
    )
