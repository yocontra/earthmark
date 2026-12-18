"""Tests for sealed evidence ledger, site metrics, and planted calibration benchmark."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.ndimage import gaussian_filter

from earthmark.eval import (
    DetectionItem,
    PlantedCalibrationReport,
    PlantedTileLike,
    ReferenceItem,
    baseline_relief_detector,
    evaluate_site_detections,
    run_planted_calibration,
)
from earthmark.evidence import (
    EvidenceLedger,
    EvidenceRecord,
    export_public_catalog,
)
from earthmark.jsonio import read_json

if TYPE_CHECKING:
    from pathlib import Path

RECORDED_AT = datetime(2026, 1, 15, 12, 30, tzinfo=UTC)


def _record(**overrides: Any) -> EvidenceRecord:
    payload: dict[str, Any] = {
        "candidate_id": "cand-001",
        "site_hint": "chaco_bonito",
        "lat": 36.060123,
        "lon": -107.961234,
        "radius_m": 12.0,
        "proposer_score": 0.82,
        "class_name": "ring",
        "input_hashes": {"dem": "a" * 64, "ortho": "b" * 64},
        "veto_passed": True,
        "veto_reasons": ["slope_ok"],
        "cross_section_summary": {"crest_m": 0.42, "width_m": 7.5},
        "critic_verdict": {"label": "ring", "confidence": 0.71},
        "human_review_status": "unreviewed",
        "sensitivity": "restricted",
        "recorded_at": RECORDED_AT,
    }
    payload.update(overrides)
    return EvidenceRecord.model_validate(payload)


# ---------------------------------------------------------------------------
# Evidence ledger and public catalog


def test_seal_computation_and_tamper_detection() -> None:
    record = _record()
    assert record.sealed() is False
    assert record.verify_seal() is False
    seal = record.compute_seal()
    assert len(seal) == 64
    assert all(character in "0123456789abcdef" for character in seal)
    assert record.compute_seal() == seal

    sealed = record.model_copy(update={"record_seal": seal})
    assert sealed.sealed() is True
    assert sealed.verify_seal() is True
    assert sealed.compute_seal() == seal

    tampered = sealed.model_copy(update={"lat": 36.1})
    assert tampered.sealed() is True
    assert tampered.verify_seal() is False

    assert record.model_copy(update={"proposer_score": 0.5}).compute_seal() != seal
    with pytest.raises(ValidationError):
        _record(lat=95.0)

    live = EvidenceRecord.model_validate(
        {
            "candidate_id": "cand-live",
            "site_hint": "wupatki_pueblo",
            "lat": 35.5,
            "lon": -111.3,
            "radius_m": 8.0,
            "proposer_score": 0.4,
            "class_name": "mound",
            "input_hashes": {"dem": "c" * 64},
        }
    )
    live_sealed = live.model_copy(update={"record_seal": live.compute_seal()})
    roundtrip = EvidenceRecord.model_validate_json(live_sealed.model_dump_json())
    assert roundtrip.verify_seal() is True


def test_ledger_append_read_and_tamper_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "evidence.jsonl"
    ledger = EvidenceLedger(path)
    assert ledger.read_all() == []
    assert ledger.path == path

    first = _record(candidate_id="cand-001")
    returned = ledger.append(first)
    assert returned.candidate_id == "cand-001"
    assert returned.sealed() is True
    assert returned.verify_seal() is True
    assert returned.record_seal == first.compute_seal()

    second = _record(candidate_id="cand-002", site_hint="casa_grande", lat=32.99, lon=-111.75)
    ledger.append(second)
    records = ledger.read_all()
    assert [record.candidate_id for record in records] == ["cand-001", "cand-002"]
    assert all(record.verify_seal() for record in records)

    lines_before = path.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == 2
    ledger.append(_record(candidate_id="cand-003"))
    lines_after = path.read_text(encoding="utf-8").splitlines()
    assert len(lines_after) == 3
    assert lines_after[:2] == lines_before

    tampered_line = json.loads(lines_after[1])
    assert isinstance(tampered_line, dict)
    tampered_line["lat"] = 34.0
    lines_after[1] = json.dumps(tampered_line, sort_keys=True)
    path.write_text("\n".join(lines_after) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="seal mismatch"):
        ledger.read_all()
    unverified = ledger.read_all(verify=False)
    assert len(unverified) == 3
    assert unverified[1].verify_seal() is False

    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        ledger.read_all()

    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid evidence record"):
        ledger.read_all()

    path.write_text('{"candidate_id": "cand-001"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid evidence record"):
        ledger.read_all()


def test_export_public_catalog_rounds_and_withholds(tmp_path: Path) -> None:
    public = _record(
        candidate_id="cand-public",
        sensitivity="public",
        lat=36.123456,
        lon=-107.987654,
    )
    restricted = _record(candidate_id="cand-restricted", sensitivity="restricted")
    sensitive = _record(
        candidate_id="cand-sensitive",
        sensitivity="sensitive",
        lat=36.5,
        lon=-107.5,
    )
    out_path = tmp_path / "catalog" / "public_catalog.json"
    payload = export_public_catalog([restricted, public, sensitive], out_path)
    assert payload["record_count"] == 1
    assert payload["withheld_count"] == 2
    assert payload["coordinate_decimals"] == 2
    entries = payload["records"]
    assert isinstance(entries, list)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["candidate_id"] == "cand-public"
    assert entry["lat"] == 36.12
    assert entry["lon"] == -107.99
    assert entry["sensitivity"] == "public"
    assert "record_seal" not in entry

    disk_payload = read_json(out_path)
    assert disk_payload == payload
    serialized = out_path.read_text(encoding="utf-8")
    assert "cand-restricted" not in serialized
    assert "cand-sensitive" not in serialized
    assert "36.123456" not in serialized
    assert "-107.987654" not in serialized

    precise = export_public_catalog([public], tmp_path / "precise.json", decimals=3)
    precise_entry = precise["records"][0]
    assert precise_entry["lat"] == 36.123
    assert precise_entry["lon"] == -107.988


# ---------------------------------------------------------------------------
# Site metrics


def test_site_detection_matching_paths_and_bootstrap_ci() -> None:
    references = [
        ReferenceItem(item_id="r1", site_id="s1", lat=35.0, lon=-106.0, radius_m=10.0),
        ReferenceItem(
            item_id="r2",
            site_id="s2",
            lat=35.002,
            lon=-106.002,
            radius_m=10.0,
            bbox=(0.0, 0.0, 20.0, 20.0),
        ),
        ReferenceItem(item_id="r3", site_id="s3", lat=35.004, lon=-106.004, radius_m=50.0),
        ReferenceItem(item_id="r4", site_id="s4", lat=35.006, lon=-106.006, radius_m=10.0),
    ]
    detections = [
        DetectionItem(item_id="d1", site_id="s1", lat=35.0, lon=-106.0, score=0.95),
        DetectionItem(
            item_id="d2",
            site_id="s2",
            lat=35.09,
            lon=-106.0,
            score=0.90,
            bbox=(2.0, 2.0, 18.0, 18.0),
        ),
        DetectionItem(item_id="d3", site_id="s3", lat=35.00436, lon=-106.004, score=0.85),
        DetectionItem(item_id="d4", site_id="s4", lat=35.2, lon=-106.0, score=0.60),
        DetectionItem(item_id="d5", site_id="s1", lat=35.0, lon=-106.0, score=0.40),
    ]
    report = evaluate_site_detections(
        references,
        detections,
        area_km2=2.0,
        resolution_m=0.5,
        iou_threshold=0.30,
        bootstrap_iters=500,
        seed=42,
    )
    assert report.n_sites == 4
    assert report.n_references == 4
    assert report.n_detections == 5
    assert report.n_matched == 3
    assert report.n_false_positives == 2
    assert report.n_false_negatives == 1
    assert report.recall == 0.75
    assert report.precision == 0.6
    assert report.fp_per_km2 == 1.0
    assert report.precision_at_10 == 0.6
    assert report.precision_at_25 == 0.6
    assert report.precision_at_50 == 0.6
    assert report.resolution_m == 0.5
    for interval in (report.recall_ci, report.precision_ci):
        assert 0.0 <= interval[0] <= interval[1] <= 1.0
    assert 0.0 <= report.fp_per_km2_ci[0] <= report.fp_per_km2_ci[1]

    repeated = evaluate_site_detections(
        references,
        detections,
        area_km2=2.0,
        resolution_m=0.5,
        iou_threshold=0.30,
        bootstrap_iters=500,
        seed=42,
    )
    assert repeated.model_dump() == report.model_dump()

    strict = evaluate_site_detections(
        references,
        detections,
        area_km2=2.0,
        iou_threshold=0.9,
        bootstrap_iters=100,
        seed=42,
    )
    assert strict.n_matched == 2
    assert strict.recall == 0.5
    assert strict.precision == 0.4


def test_precision_at_k_ranking() -> None:
    references = [
        ReferenceItem(item_id="r1", lat=35.0, lon=-106.0, radius_m=10.0),
        ReferenceItem(item_id="r2", lat=35.001, lon=-106.0, radius_m=10.0),
    ]
    detections = [
        DetectionItem(
            item_id=f"fp-{index}",
            lat=35.1,
            lon=-106.0,
            score=1.0 - index * 0.01,
        )
        for index in range(10)
    ]
    detections.extend(
        [
            DetectionItem(item_id="low-a", lat=35.0, lon=-106.0, score=0.10),
            DetectionItem(item_id="low-b", lat=35.001, lon=-106.0, score=0.09),
        ]
    )
    report = evaluate_site_detections(
        references,
        detections,
        area_km2=1.0,
        bootstrap_iters=50,
        seed=7,
    )
    assert report.n_matched == 2
    assert report.recall == 1.0
    assert report.precision == 2 / 12
    assert report.precision_at_10 == 0.0
    assert report.precision_at_25 == 2 / 12
    assert report.precision_at_50 == 2 / 12


def test_site_eval_empty_and_validation() -> None:
    empty = evaluate_site_detections([], [], area_km2=1.0, bootstrap_iters=10)
    assert empty.n_sites == 0
    assert empty.recall == 0.0
    assert empty.precision == 0.0
    assert empty.fp_per_km2 == 0.0
    assert empty.precision_at_10 == 0.0
    assert empty.recall_ci == (0.0, 0.0)
    assert empty.precision_ci == (0.0, 0.0)
    assert empty.fp_per_km2_ci == (0.0, 0.0)

    only_dets = evaluate_site_detections(
        [],
        [DetectionItem(item_id="d1", lat=35.0, lon=-106.0)],
        area_km2=1.0,
        bootstrap_iters=10,
    )
    assert only_dets.recall == 0.0
    assert only_dets.precision == 0.0
    assert only_dets.fp_per_km2 == 1.0

    with pytest.raises(ValueError, match="area_km2 must be positive"):
        evaluate_site_detections([], [], area_km2=0.0)
    with pytest.raises(ValueError, match="bootstrap_iters must be positive"):
        evaluate_site_detections([], [], area_km2=1.0, bootstrap_iters=0)
    with pytest.raises(ValueError, match="unique"):
        evaluate_site_detections(
            [
                ReferenceItem(item_id="r1", lat=35.0, lon=-106.0),
                ReferenceItem(item_id="r1", lat=35.0, lon=-106.0),
            ],
            [],
            area_km2=1.0,
        )
    with pytest.raises(ValidationError):
        ReferenceItem(item_id="bad", lat=35.0, lon=-106.0, bbox=(10.0, 0.0, 0.0, 10.0))


# ---------------------------------------------------------------------------
# Planted calibration benchmark


@dataclass
class _Feature:
    class_name: str
    bbox: tuple[float, float, float, float]


@dataclass
class _Tile:
    tile_id: str
    dem: np.ndarray
    resolution_m: float
    features: tuple[_Feature, ...]
    decoys: tuple[_Feature, ...]
    ground_density_pts_per_m2: float


@dataclass(frozen=True)
class _Decision:
    passed: bool
    reasons: tuple[str, ...] = ()


def _bbox_px(
    center_x_m: float,
    center_y_m: float,
    half_extent_m: float,
    resolution_m: float,
) -> tuple[float, float, float, float]:
    return (
        (center_x_m - half_extent_m) / resolution_m,
        (center_y_m - half_extent_m) / resolution_m,
        (center_x_m + half_extent_m) / resolution_m,
        (center_y_m + half_extent_m) / resolution_m,
    )


def _synthetic_relief(tile: PlantedTileLike) -> tuple[np.ndarray, ...]:
    dem = np.asarray(tile.dem, dtype=np.float64)
    resolution_m = tile.resolution_m
    lrm_2m = dem - gaussian_filter(dem, sigma=2.0 / resolution_m, mode="nearest")
    lrm_6m = dem - gaussian_filter(dem, sigma=6.0 / resolution_m, mode="nearest")

    def normalize(band: np.ndarray, clip_m: float) -> np.ndarray:
        return np.clip(band, -clip_m, clip_m) / (2.0 * clip_m) + 0.5

    zeros = np.zeros_like(dem)
    support_log = np.full(
        dem.shape,
        float(np.log1p(tile.ground_density_pts_per_m2) / math.log1p(25.0)),
        dtype=np.float64,
    )
    return (
        normalize(lrm_2m, 1.5),
        normalize(lrm_6m, 3.0),
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        support_log,
    )


def _synthetic_tile(*, tile_id: str, ground_density_pts_per_m2: float) -> _Tile:
    resolution_m = 0.5
    size = 192
    rows, cols = np.mgrid[0:size, 0:size]
    x_m = cols.astype(np.float64) * resolution_m
    y_m = rows.astype(np.float64) * resolution_m
    rng = np.random.default_rng(7)
    dem = 0.004 * x_m + 0.002 * y_m + 0.03 * np.sin(x_m / 9.0) * np.cos(y_m / 11.0)
    dem += rng.normal(0.0, 0.004, size=dem.shape)
    features: list[_Feature] = []

    ring_cx, ring_cy = 20.0, 20.0
    ring_radius = 8.0
    ring_half_width = 0.9
    radial = np.hypot(x_m - ring_cx, y_m - ring_cy)
    dem += 0.35 * np.exp(-0.5 * ((radial - ring_radius) / ring_half_width) ** 2)
    features.append(
        _Feature(
            class_name="ring",
            bbox=_bbox_px(ring_cx, ring_cy, ring_radius + 2.0 * ring_half_width, resolution_m),
        )
    )

    mound_cx, mound_cy = 70.0, 20.0
    mound_sigma = 4.0
    mound_r2 = (x_m - mound_cx) ** 2 + (y_m - mound_cy) ** 2
    dem += 0.5 * np.exp(-0.5 * mound_r2 / mound_sigma**2)
    features.append(
        _Feature(class_name="mound", bbox=_bbox_px(mound_cx, mound_cy, 8.5, resolution_m))
    )

    compound_cx, compound_cy = 25.0, 68.0
    compound_half = 6.0
    wall_half_width = 0.75
    offset_x = np.abs(x_m - compound_cx) - compound_half
    offset_y = np.abs(y_m - compound_cy) - compound_half
    box_distance = np.hypot(
        np.maximum(offset_x, 0.0),
        np.maximum(offset_y, 0.0),
    ) + np.minimum(np.maximum(offset_x, offset_y), 0.0)
    dem += 0.45 * np.exp(-0.5 * (box_distance / wall_half_width) ** 2)
    features.append(
        _Feature(
            class_name="compound",
            bbox=_bbox_px(compound_cx, compound_cy, compound_half + 1.5, resolution_m),
        )
    )

    canal_y = 68.0
    canal_center = 68.0
    canal_half_length = 15.0
    canal_half_width = 1.25
    along = (
        0.5
        * (1.0 + np.tanh((x_m - (canal_center - canal_half_length)) / 0.75))
        * 0.5
        * (1.0 + np.tanh(((canal_center + canal_half_length) - x_m) / 0.75))
    )
    cross = np.exp(-0.5 * ((y_m - canal_y) / canal_half_width) ** 2)
    dem -= 0.45 * along * cross
    features.append(
        _Feature(
            class_name="canal",
            bbox=(
                (canal_center - canal_half_length) / resolution_m,
                (canal_y - 2.5) / resolution_m,
                (canal_center + canal_half_length) / resolution_m,
                (canal_y + 2.5) / resolution_m,
            ),
        )
    )

    decoy_cx, decoy_cy = 80.0, 45.0
    decoy_r2 = (x_m - decoy_cx) ** 2 + (y_m - decoy_cy) ** 2
    dem += 0.06 * np.exp(-0.5 * decoy_r2 / 2.5**2)
    decoys = (_Feature(class_name="decoy", bbox=_bbox_px(decoy_cx, decoy_cy, 5.0, resolution_m)),)
    return _Tile(
        tile_id=tile_id,
        dem=dem,
        resolution_m=resolution_m,
        features=tuple(features),
        decoys=decoys,
        ground_density_pts_per_m2=ground_density_pts_per_m2,
    )


def test_baseline_detector_rejects_low_support_and_bad_stack() -> None:
    tile = _synthetic_tile(tile_id="tile-high", ground_density_pts_per_m2=12.0)
    stack = _synthetic_relief(tile)
    boxes = baseline_relief_detector(tile.dem, stack, tile.resolution_m)
    assert len(boxes) >= 4
    void_tile = _synthetic_tile(tile_id="tile-void", ground_density_pts_per_m2=0.5)
    assert baseline_relief_detector(void_tile.dem, _synthetic_relief(void_tile), 0.5) == []

    with pytest.raises(ValueError, match="at least 8 bands"):
        baseline_relief_detector(tile.dem, stack[:4], 0.5)
    with pytest.raises(ValueError, match="resolution_m must be positive"):
        baseline_relief_detector(tile.dem, stack, 0.0)
    with pytest.raises(ValueError, match="must share one shape"):
        baseline_relief_detector(tile.dem[:-1], stack, 0.5)
    with pytest.raises(ValueError, match="support_max_pts_m2 must be positive"):
        baseline_relief_detector(tile.dem, stack, 0.5, support_max_pts_m2=0.0)


def test_baseline_detector_supports_raw_log_support() -> None:
    tile = _synthetic_tile(tile_id="tile-high", ground_density_pts_per_m2=12.0)
    normalized_stack = _synthetic_relief(tile)
    raw_support = np.full(
        normalized_stack[7].shape,
        float(np.log1p(tile.ground_density_pts_per_m2)),
        dtype=np.float64,
    )
    raw_stack = (*normalized_stack[:7], raw_support)
    boxes = baseline_relief_detector(
        tile.dem,
        raw_stack,
        tile.resolution_m,
        support_max_pts_m2=None,
    )
    assert len(boxes) >= 4

    void = _synthetic_tile(tile_id="tile-void", ground_density_pts_per_m2=0.5)
    void_stack = _synthetic_relief(void)
    void_raw_support = np.full(
        void_stack[7].shape,
        float(np.log1p(void.ground_density_pts_per_m2)),
        dtype=np.float64,
    )
    void_raw_stack = (*void_stack[:7], void_raw_support)
    assert (
        baseline_relief_detector(
            void.dem,
            void_raw_stack,
            void.resolution_m,
            support_max_pts_m2=None,
        )
        == []
    )


def test_run_planted_calibration_high_density_and_void() -> None:
    high = _synthetic_tile(tile_id="tile-high", ground_density_pts_per_m2=12.0)
    void = _synthetic_tile(tile_id="tile-void", ground_density_pts_per_m2=0.5)
    report = run_planted_calibration([high, void], relief_fn=_synthetic_relief)
    assert isinstance(report, PlantedCalibrationReport)
    assert report.tiles == 2
    assert report.total_positives == 8
    assert report.found_positives == 4
    assert report.positive_recall == 0.5
    assert report.total_decoys == 2
    assert report.triggered_decoys == 0
    assert report.decoy_fp_rate == 0.0

    high_stats = report.by_density["high"]
    void_stats = report.by_density["void"]
    assert high_stats["positives"] == 4
    assert high_stats["recall"] > 0.5
    assert high_stats["found"] == 4
    assert void_stats["positives"] == 4
    assert void_stats["found"] == 0
    assert void_stats["recall"] == 0.0
    assert void_stats["decoy_fp_rate"] == 0.0

    for class_name in ("ring", "mound", "compound", "canal"):
        assert report.by_class[class_name]["positives"] == 2
        assert report.by_class[class_name]["found"] == 1
        assert report.by_class[class_name]["recall"] == 0.5

    payload = report.as_dict()
    assert payload["tiles"] == 2
    assert payload["by_density"]["void"]["recall"] == 0.0
    assert json.dumps(payload)


def test_run_planted_calibration_applies_veto_filter() -> None:
    tile = _synthetic_tile(tile_id="tile-high", ground_density_pts_per_m2=12.0)

    def reject_all(
        _tile: PlantedTileLike,
        _box: tuple[float, float, float, float],
    ) -> _Decision:
        return _Decision(passed=False, reasons=("support_void",))

    def accept_all(
        _tile: PlantedTileLike,
        _box: tuple[float, float, float, float],
    ) -> _Decision:
        return _Decision(passed=True)

    baseline = run_planted_calibration([tile], relief_fn=_synthetic_relief)
    accepted = run_planted_calibration([tile], relief_fn=_synthetic_relief, veto_fn=accept_all)
    rejected = run_planted_calibration([tile], relief_fn=_synthetic_relief, veto_fn=reject_all)
    assert accepted.as_dict() == baseline.as_dict()
    assert rejected.found_positives == 0
    assert rejected.positive_recall == 0.0
    assert rejected.by_density["high"]["recall"] == 0.0
