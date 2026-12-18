"""Tests for hi-res constants, bbox metrics, one-to-one assignment, and folds."""

from __future__ import annotations

import asyncio
import csv
import json
import math
import struct
from pathlib import Path
from typing import cast

import geopandas as gpd
import pytest
import yaml
from shapely import wkt
from shapely.geometry import box

import earthmark.config as config_module
from earthmark.config import AoiConfig, GateConfig, RegionConfig, TrainConfig
from earthmark.hires import (
    GATE_CONSTANTS,
    HiresError,
    ThresholdError,
    Thresholds,
    aoi_bbox,
    bbox_metrics,
    read_thresholds,
    role_fold,
    score_sample,
    write_thresholds,
)
from earthmark.hires_acceptance import build_acceptance
from earthmark.hires_data import _las_counts, aoi_clip_bbox  # ruff: ignore[import-private-name]
from earthmark.hires_eval import cross_region_evaluation, verify_frozen_labels
from earthmark.hires_train import TrainGateError, select_thresholds
from earthmark.labels import assign_splits, cross_fold_isolation_errors, freeze_label_subset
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


def test_aoi_clip_bbox_expands_explicit_bbox() -> None:
    cfg = _cfg()
    original = aoi_bbox(cfg, "train_a")
    expanded = aoi_clip_bbox(cfg, "train_a", clip_m=200.0)
    lat = (original[1] + original[3]) / 2.0
    dlat = 200.0 / 111_320.0
    dlon = 200.0 / (111_320.0 * math.cos(math.radians(lat)))
    assert expanded == pytest.approx(
        (original[0] - dlon, original[1] - dlat, original[2] + dlon, original[3] + dlat)
    )
    assert expanded[2] - expanded[0] > original[2] - original[0]
    assert expanded[3] - expanded[1] > original[3] - original[1]


def _las_header(major: int, minor: int, header_size: int, legacy: int, modern: int) -> bytes:
    payload = bytearray(375)
    payload[:4] = b"LASF"
    payload[24] = major
    payload[25] = minor
    struct.pack_into("<H", payload, 94, header_size)
    struct.pack_into("<I", payload, 107, legacy)
    struct.pack_into("<Q", payload, 247, modern)
    return bytes(payload)


def test_las_counts_reads_modern_only_for_las_1_4_header() -> None:
    assert _las_counts(_las_header(1, 2, 227, 123, 999)) == 123
    assert _las_counts(_las_header(1, 3, 235, 321, 999)) == 321
    assert _las_counts(_las_header(1, 4, 375, 0, 456)) == 456
    assert _las_counts(_las_header(1, 4, 255, 10, 456)) == 10
    assert _las_counts(b"not a las header") is None


def test_read_thresholds_requires_hash_and_selected_fold(tmp_path: Path) -> None:
    path = write_thresholds(
        tmp_path,
        Thresholds(patch=0.5, mask=0.5, unet_min=0.3, score=0.5, objective="x", fold=1, n=4),
    )
    assert read_thresholds(tmp_path).fold == 1
    payload = json.loads(path.read_text())
    del payload["sha256"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ThresholdError, match="sha256"):
        read_thresholds(tmp_path)
    write_thresholds(
        tmp_path,
        Thresholds(
            patch=0.5,
            mask=0.5,
            unet_min=0.3,
            score=0.5,
            objective="unselected",
            fold=-1,
            n=0,
        ),
    )
    with pytest.raises(ThresholdError, match="unselected"):
        read_thresholds(tmp_path)


def _source_gpkg(tmp_path: Path) -> Path:
    frame = gpd.GeoDataFrame(
        {
            "feature_id": ["circlestone"],
            "site_id": ["circlestone"],
            "type": ["unknown_structure"],
            "split": [0],
        },
        geometry=[box(-111.135, 33.476, -111.134, 33.477)],
        crs="EPSG:4326",
    )
    path = tmp_path / "source.gpkg"
    frame.to_file(path, layer="features", driver="GPKG")
    return path


def test_frozen_label_hash_is_verified(tmp_path: Path) -> None:
    source = _source_gpkg(tmp_path)
    frozen, _payload = freeze_label_subset(
        source,
        tmp_path / "sample_frozen.gpkg",
        names=("circlestone",),
        metadata={"annotator": "test"},
        expected_role="sample",
    )
    assert len(verify_frozen_labels(frozen)) == 1

    tampered = gpd.read_file(frozen, layer="features")
    tampered.loc[0, tampered.geometry.name] = box(-111.135, 34.0, -111.134, 34.001)
    tampered_path = tmp_path / "tampered.gpkg"
    tampered.to_file(tampered_path, layer="features", driver="GPKG")
    with pytest.raises(HiresError, match="hash mismatch"):
        verify_frozen_labels(tampered_path)

    no_hash_path = tmp_path / "no_hash.gpkg"
    gpd.read_file(frozen, layer="features").drop(columns=["sha256"]).to_file(
        no_hash_path, layer="features", driver="GPKG"
    )
    with pytest.raises(HiresError, match="sha256"):
        verify_frozen_labels(no_hash_path)


def test_acceptance_field_gate_counts_confirmed_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "hires" / "iter1"
    field_path = tmp_path / "review_hires" / "field" / "field_results.csv"
    field_path.parent.mkdir(parents=True)
    columns = [
        "candidate_id",
        "visit_date",
        "landowner_permission",
        "tribal_permission",
        "shpo_permission",
        "gps_lat",
        "gps_lon",
        "gps_accuracy_m",
        "bbox_center_error_m",
        "observed_type",
        "condition",
        "photo_paths",
        "form_path",
        "status",
        "reviewer",
        "notes",
    ]
    rows = [
        {
            **dict.fromkeys(columns, ""),
            "candidate_id": f"c-{index}",
            "visit_date": "2026-12-01",
            "status": "confirmed_archaeological" if index < 10 else "not_archaeological",
        }
        for index in range(50)
    ]
    with field_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    acceptance = build_acceptance(run_dir, GateConfig())
    field_row = next(row for row in acceptance.rows if row.gate == "field")
    assert field_row.passed
    assert "50 visited, 10 confirmed" in field_row.actual

    with field_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[:49])
    acceptance = build_acceptance(run_dir, GateConfig())
    field_row = next(row for row in acceptance.rows if row.gate == "field")
    assert not field_row.passed


def test_select_thresholds_rejects_missing_fold_one(tmp_path: Path) -> None:
    labels = tmp_path / "labels.gpkg"
    gpd.GeoDataFrame(
        {"feature_id": [], "site_id": [], "split": []},
        geometry=[],
        crs="EPSG:4326",
    ).to_file(labels, layer="features", driver="GPKG")
    with pytest.raises(TrainGateError, match="no fold-1"):
        select_thresholds(_cfg(), tmp_path / "run", data_root=tmp_path, labels_gpkg=labels)


def test_cross_region_reports_blocked_and_never_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = RegionConfig(
        region="mx_maya",
        name="Yucatan",
        state="YUCATAN",
        bounds=(-89.85, 18.05, -89.65, 18.25),
        aois={
            "mx_heldout": AoiConfig(bbox=(-89.75, 18.15, -89.65, 18.25), role="heldout"),
        },
        data_root=str(tmp_path),
    )

    async def _load(region: str) -> RegionConfig:
        await asyncio.sleep(0)
        assert region == "mx_maya"
        return cfg

    monkeypatch.setattr(config_module, "load_region", _load)
    payload = asyncio.run(cross_region_evaluation(tmp_path / "run", regions=("mx_maya",)))
    assert payload["passes"] is False
    regions = cast("dict[str, object]", payload["regions"])
    region = cast("dict[str, object]", regions["mx_maya"])
    assert region["blocked"] is True


def test_train_config_ssl_exposes_only_used_fields() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = yaml.safe_load((root / "configs" / "train_az_hires.yaml").read_text())
    cfg = TrainConfig.model_validate(payload)
    assert set(payload["ssl"]) == {"enabled"}
    assert cfg.ssl.enabled is False
    assert cfg.patch.in_channels == 6
    assert cfg.unet.in_channels == 6
    assert "sigma_manual" not in payload["unet"]
    assert "sigma_weak" not in payload["unet"]
