"""Tests for hi-res constants, bbox metrics, one-to-one assignment, and folds."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import geopandas as gpd
import pytest
from shapely import wkt
from shapely.geometry import box

if TYPE_CHECKING:
    from pathlib import Path

from earthmark.config import AoiConfig, GateConfig, RegionConfig
from earthmark.hires import (
    GATE_CONSTANTS,
    SAMPLE_BBOX_CENTER_MAX_M,
    SAMPLE_FEATURES,
    ThresholdError,
    Thresholds,
    bbox_metrics,
    read_thresholds,
    role_fold,
    score_sample,
    write_thresholds,
)
from earthmark.labels import assign_splits, cross_fold_isolation_errors
from earthmark.types import Feature


def _cfg() -> RegionConfig:
    return RegionConfig(
        region="az_hires",
        name="Arizona hi-res",
        state="ARIZONA",
        bounds=(-114.82, 31.33, -109.04, 37.0),
        metric_crs="EPSG:32612",
        aois={
            "circlestone": AoiConfig(center=(33.4775, -111.1343), buffer_m=1200, role="sample"),
            "cane_spring": AoiConfig(center=(33.546686, -111.049225), buffer_m=1200, role="sample"),
            "train_a": AoiConfig(bbox=(-112.0, 34.0, -111.98, 34.02), role="train"),
        },
    )


def _box_feature(name: str, lon: float, lat: float, size_deg: float = 0.0002) -> Feature:
    return Feature(
        feature_id=name,
        site_id=name,
        type="unknown_structure",
        geometry_wkt=box(lon, lat, lon + size_deg, lat + size_deg).wkt,
        split=0,
    )


def test_gate_constants_match_config() -> None:
    gate = GateConfig()
    for key, expected in GATE_CONSTANTS.items():
        assert getattr(gate, key) == expected


def test_bbox_metrics_identity_and_offset() -> None:
    ref = box(-111.0, 33.0, -110.999, 33.0005)
    metrics = bbox_metrics(ref, ref, metric_crs="EPSG:32612")
    assert metrics.center_error_m == pytest.approx(0.0, abs=1e-6)
    assert metrics.max_corner_error_m == pytest.approx(0.0, abs=1e-6)
    assert metrics.bbox_iou == pytest.approx(1.0)
    assert metrics.polygon_iou == pytest.approx(1.0)
    assert metrics.centroid_inside


def test_one_to_one_assignment_cannot_reuse_a_candidate() -> None:
    ref_a = box(-111.0, 33.0, -110.999, 33.0003)
    ref_b = box(-111.0, 33.00031, -110.999, 33.00061)
    candidate = type(
        "C",
        (),
        {
            "candidate_id": "c1",
            "geometry_wkt": ref_a.wkt,
            "ordinal_rank": 1,
            "bbox": ref_a.bounds,
        },
    )()
    report = score_sample(
        {"cane_spring_a": ref_a, "cane_spring_b": ref_b},
        [candidate],
        metric_crs="EPSG:32612",
        aoi_area_km2=1.0,
    )
    assert report.features["cane_spring_a"] is not None
    assert report.features["cane_spring_b"] is None


def test_thresholds_hash_rejects_modification(tmp_path: Path) -> None:
    path = write_thresholds(
        tmp_path,
        Thresholds(patch=0.5, mask=0.5, unet_min=0.3, score=0.5, objective="x", fold=1, n=4),
    )
    payload = json.loads(path.read_text())
    payload["mask"] = 0.9
    path.write_text(json.dumps(payload))
    with pytest.raises(ThresholdError):
        read_thresholds(tmp_path)


def test_role_fold_mapping() -> None:
    assert role_fold("sample") == 0
    assert role_fold("heldout") == 0
    assert role_fold("validation") == 1
    assert role_fold("train_negative") == 2
    assert role_fold("negative_control") == -1
    assert role_fold("test") == 0


def test_hi_res_groups_sites_within_520m_and_forces_sample() -> None:
    cfg = _cfg()
    features = [
        _box_feature("circlestone", -111.1343, 33.4775),
        _box_feature("train-a", -111.99, 34.01),
        _box_feature("train-b", -111.9885, 34.01),
    ]
    assigned = assign_splits(features, cfg)
    assert assigned[0].split == 0
    assert assigned[1].split == assigned[2].split
    frame = gpd.GeoDataFrame(
        {
            "feature_id": [feature.feature_id for feature in assigned],
            "site_id": [feature.site_id for feature in assigned],
            "split": [feature.split for feature in assigned],
        },
        geometry=[wkt.loads(feature.geometry_wkt) for feature in assigned],
        crs="EPSG:4326",
    )
    errors = cross_fold_isolation_errors(frame, cfg)
    assert not errors


def test_sample_features_are_the_four_named_targets() -> None:
    assert SAMPLE_FEATURES == ("circlestone", "cane_spring_a", "cane_spring_b", "queen_valley")
    assert SAMPLE_BBOX_CENTER_MAX_M == 5.0  # ruff: ignore[float-equality-comparison] -- exact plan constant
