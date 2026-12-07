"""Synthetic, network-free tests for matching, metrics, reports, and baselines."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely import wkt
from shapely.geometry import Point, box

from earthmark import baselines
from earthmark.baselines import run_baseline

if TYPE_CHECKING:
    from pathlib import Path
from earthmark.config import EvalConfig, RegionConfig
from earthmark.eval import (
    EvalError,
    average_precision,
    cell_metrics,
    compare_runs,
    compute_metrics,
    evaluate_run,
    match_predictions,
    metrics_at,
    precision_at_recall,
    recall_at_precision,
    write_predictions,
)
from earthmark.types import Candidate, Feature, Rank

BASE_LAT = 33.4775
BASE_LON = -111.1343
METERS_PER_DEGREE = 111_320.0


def _offset(north_m: float, east_m: float) -> tuple[float, float]:
    lat = BASE_LAT + north_m / METERS_PER_DEGREE
    lon = BASE_LON + east_m / (METERS_PER_DEGREE * math.cos(math.radians(BASE_LAT)))
    return lat, lon


def _feature(
    feature_id: str,
    lat: float,
    lon: float,
    *,
    site_id: str = "site_a",
    feature_type: str = "circular_enclosure",
    split: int = 0,
    geometry_wkt: str | None = None,
) -> Feature:
    return Feature(
        feature_id=feature_id,
        site_id=site_id,
        type=feature_type,
        geometry_wkt=geometry_wkt or Point(lon, lat).wkt,
        split=split,
    )


def _candidate(
    candidate_id: str,
    lat: float,
    lon: float,
    score: float,
    *,
    rank: Rank = "III",
    aoi: str = "circlestone",
) -> Candidate:
    return Candidate(
        candidate_id=candidate_id,
        aoi=aoi,
        lat=lat,
        lon=lon,
        score=score,
        rank=rank,
    )


def _three_features() -> list[Feature]:
    lat2, lon2 = _offset(300.0, 0.0)
    lat3, lon3 = _offset(0.0, 600.0)
    return [
        _feature("g1", BASE_LAT, BASE_LON),
        _feature("g2", lat2, lon2, site_id="site_b", feature_type="canal", split=1),
        _feature("g3", lat3, lon3, site_id="site_c", feature_type="canal", split=1),
    ]


def _three_predictions() -> list[Candidate]:
    lat2, lon2 = _offset(310.0, 10.0)
    far_lat, far_lon = _offset(900.0, 0.0)
    return [
        _candidate("p1", BASE_LAT, BASE_LON, 0.9),
        _candidate("p2", lat2, lon2, 0.8),
        _candidate("p3", far_lat, far_lon, 0.7),
    ]


def test_match_predictions_exact_counts() -> None:
    result = match_predictions(_three_predictions(), _three_features())
    assert result.tp == 2
    assert result.fp == 1
    assert result.fn == 1
    assert [match[0] for match in result.matches] == ["p1", "p2"]
    assert [match[1] for match in result.matches] == ["g1", "g2"]
    assert all(match[2] < 20.0 for match in result.matches)


def test_match_distance_threshold_is_fifteen_metres_for_points() -> None:
    feature = _feature("gt", BASE_LAT, BASE_LON)
    inside = _candidate("inside", *_offset(14.0, 0.0), 0.9)
    outside = _candidate("outside", *_offset(20.0, 0.0), 0.9)
    assert match_predictions([inside], [feature]).tp == 1
    assert match_predictions([outside], [feature]).tp == 0


def test_match_threshold_uses_half_gt_diameter() -> None:
    half = 50.0 / METERS_PER_DEGREE
    half_lon = 50.0 / (METERS_PER_DEGREE * math.cos(math.radians(BASE_LAT)))
    square = box(BASE_LON - half_lon, BASE_LAT - half, BASE_LON + half_lon, BASE_LAT + half)
    feature = _feature("poly", BASE_LAT, BASE_LON, geometry_wkt=square.wkt)
    near = _candidate("near", *_offset(40.0, 0.0), 0.9)
    far = _candidate("far", *_offset(60.0, 0.0), 0.9)
    assert match_predictions([near], [feature]).tp == 1
    assert match_predictions([far], [feature]).tp == 0


def test_match_prefers_higher_score_and_breaks_ties_by_id() -> None:
    feature = _feature("gt", BASE_LAT, BASE_LON)
    lower_nearer = _candidate("a_near", *_offset(5.0, 0.0), 0.5)
    higher_farther = _candidate("b_high", *_offset(10.0, 0.0), 0.9)
    result = match_predictions([lower_nearer, higher_farther], [feature])
    assert result.matches[0][0] == "b_high"
    assert result.fp == 1

    first = _candidate("aaa", *_offset(8.0, 0.0), 0.7)
    second = _candidate("bbb", *_offset(8.0, 0.0), 0.7)
    tied = match_predictions([second, first], [feature])
    assert tied.matches[0][0] == "aaa"


def test_metrics_at_threshold_counts() -> None:
    point_metrics = metrics_at(_three_predictions(), _three_features(), 0.75)
    assert point_metrics["tp"] == 2
    assert point_metrics["fp"] == 0
    assert point_metrics["fn"] == 1
    assert point_metrics["precision"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert point_metrics["recall"] == pytest.approx(2.0 / 3.0)


def test_average_precision_perfect_and_ordering() -> None:
    gts = _three_features()[:2]
    good = [
        _candidate("a", BASE_LAT, BASE_LON, 0.9),
        _candidate("b", *_offset(300.0, 0.0), 0.8),
        _candidate("z", *_offset(900.0, 0.0), 0.1),
    ]
    bad = [
        _candidate("z", *_offset(900.0, 0.0), 0.95),
        _candidate("a", BASE_LAT, BASE_LON, 0.6),
        _candidate("b", *_offset(300.0, 0.0), 0.5),
    ]
    assert average_precision(good, gts) == pytest.approx(1.0)
    assert average_precision(bad, gts) < average_precision(good, gts)
    assert recall_at_precision(good, gts, 0.7) >= recall_at_precision(good, gts, 0.3)
    assert precision_at_recall(bad, gts, 0.5) <= precision_at_recall(bad, gts, 0.1)


def test_compute_metrics_includes_class_fold_and_site_breakdowns() -> None:
    gts = _three_features()
    preds = _three_predictions()
    pred_folds = {"p1": 0, "p2": 1, "p3": 1}
    metrics = compute_metrics(
        preds,
        gts,
        cfg=EvalConfig(bootstrap=100),
        area_km2=2.0,
        operating_threshold=0.75,
        pred_folds=pred_folds,
    )
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 1
    assert metrics["class.circular_enclosure.n"] == 1
    assert metrics["class.canal.n"] == 2
    assert metrics["fold.0.n"] == 1
    assert metrics["fold.1.n"] == 2
    assert metrics["fold.1.precision"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["sites_total"] == 3
    assert metrics["sites_detected"] == 2
    assert metrics["site_detection_rate"] == pytest.approx(2.0 / 3.0)
    assert metrics["site.site_a.detected"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["site.site_c.detected"] == 0.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["fp_per_km2"] == 0.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["suggestions_per_desk_verified_finding"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value


def test_bootstrap_is_deterministic_and_privacy_free() -> None:
    gts = _three_features()
    preds = _three_predictions()
    cfg = EvalConfig(bootstrap=200, bootstrap_seed=7)
    first = compute_metrics(preds, gts, cfg=cfg, area_km2=2.0)
    second = compute_metrics(preds, gts, cfg=cfg, area_km2=2.0)
    keys = [key for key in first if key.startswith("bootstrap.")]
    assert keys
    for key in keys:
        assert first[key] == second[key]
    assert first["bootstrap.recall_lower"] <= first["bootstrap.recall_upper"]
    assert not any("lat" in key or "lon" in key for key in first)


def test_cell_metrics() -> None:
    probability = np.array([[0.9, 0.1], [0.6, 0.2]], dtype=np.float32)
    target = np.array([[1, 0], [0, 0]], dtype=np.float32)
    metrics = cell_metrics(probability, target, threshold=0.5)
    assert metrics["tp"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["fp"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["fn"] == 0.0  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["precision"] == 0.5  # ruff: ignore[float-equality-comparison] -- exact metric value
    assert metrics["recall"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact metric value


def _write_labels(path: Path, gts: list[Feature]) -> None:
    frame = gpd.GeoDataFrame(
        {
            "feature_id": [feature.feature_id for feature in gts],
            "site_id": [feature.site_id for feature in gts],
            "type": [feature.type for feature in gts],
            "split": [feature.split for feature in gts],
            "confidence": [feature.confidence for feature in gts],
            "sensitive": [feature.sensitive for feature in gts],
        },
        geometry=[Point(*_point_from_wkt(feature.geometry_wkt)) for feature in gts],
        crs="EPSG:4326",
    )
    frame.to_file(path, layer="features", driver="GPKG")


def _point_from_wkt(geometry_wkt: str) -> tuple[float, float]:
    point = wkt.loads(geometry_wkt)
    return float(point.x), float(point.y)


async def test_evaluate_run_writes_artifacts_without_coordinates_in_metrics(
    tmp_path: Path,
) -> None:
    gts = _three_features()
    labels = tmp_path / "labels.gpkg"
    _write_labels(labels, gts)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_predictions(run_dir / "predictions.parquet", _three_predictions(), fold=0)
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "aoi": "circlestone",
                "area_km2": 2.0,
                "operating_threshold": 0.75,
                "fold": 0,
            }
        ),
        encoding="utf-8",
    )
    metrics = await evaluate_run(
        run_dir, labels, EvalConfig(bootstrap=50), derived_dir=tmp_path / "derived"
    )
    # meta fold=0 restricts GT to g1; g2/g3 are validation labels and must not
    # count as false negatives.
    assert metrics["n_ground_truth"] == 1
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "pr_curve.png").exists()
    assert (run_dir / "error_gallery" / "index.json").exists()
    stored = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert not any("lat" in key or "lon" in key for key in stored)
    gallery = json.loads((run_dir / "error_gallery" / "index.json").read_text(encoding="utf-8"))
    assert gallery
    assert "lat" not in json.dumps(gallery)
    assert "lon" not in json.dumps(gallery)
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "fn" in report
    assert "Area source: meta" in report


async def test_compare_runs_writes_markdown_and_csv(tmp_path: Path) -> None:
    metrics = {
        "average_precision": 0.5,
        "recall_at_precision_0.3": 0.7,
        "recall_at_precision_0.5": 0.6,
        "recall_at_precision_0.7": 0.4,
        "precision_at_recall_0.5": 0.55,
        "precision_at_recall_0.7": 0.35,
        "precision": 0.6,
        "recall": 0.5,
        "f1": 0.54,
        "fp_per_km2": 1.2,
        "suggestions_per_desk_verified_finding": 12.0,
        "rank1_precision": 0.8,
    }
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (second / "metrics.json").write_text(
        json.dumps({**metrics, "average_precision": 0.7}), encoding="utf-8"
    )
    out = tmp_path / "comparison"
    result = await compare_runs([str(first), str(second)], out)
    assert result == out / "comparison.md"
    assert result.exists()
    assert (out / "comparison.csv").exists()
    text = result.read_text(encoding="utf-8")
    assert "first" in text
    assert "second" in text
    assert "0.700" in text


async def test_random_baseline_is_deterministic_and_in_bounds(tmp_path: Path) -> None:
    bbox = (-111.2, 33.4, -111.1, 33.5)
    cfg = RegionConfig(
        region="zz",
        name="Synthetic",
        state="ARIZONA",
        bounds=bbox,
        aois={
            "circlestone": {
                "bbox": bbox,
                "role": "test",
                "sensitivity": "public",
            }
        },
    )
    out_a = tmp_path / "random_a"
    out_b = tmp_path / "random_b"
    returned = await run_baseline("random", cfg, "zz", 0, out_a)
    await run_baseline("random", cfg, "zz", 0, out_b)
    assert returned == out_a
    assert (out_a / "predictions.parquet").exists()
    assert (out_a / "meta.json").exists()
    frame = pd.read_parquet(out_a / "predictions.parquet")
    assert len(frame) >= 10
    assert frame["lat"].between(bbox[1], bbox[3]).all()
    assert frame["lon"].between(bbox[0], bbox[2]).all()
    meta = json.loads((out_a / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "ok"
    assert meta["prediction_count"] == len(frame)
    repeat = pd.read_parquet(out_b / "predictions.parquet")
    assert frame["candidate_id"].tolist() == repeat["candidate_id"].tolist()
    assert frame["score"].tolist() == repeat["score"].tolist()


async def test_classical_baseline_detects_synthetic_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = 400
    centre_lat, centre_lon = BASE_LAT, BASE_LON
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    x, y = to_utm.transform(centre_lon, centre_lat)
    grid_y, grid_x = np.mgrid[0:size, 0:size]
    radius = np.hypot(grid_x - size / 2, grid_y - size / 2)
    relief = np.random.default_rng(0).normal(0.0, 0.1, (size, size)).astype("float32")
    relief[(radius > 60) & (radius < 70)] += 3.0
    raster = tmp_path / "lrm.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=1,
        dtype="float32",
        crs="EPSG:32612",
        transform=from_origin(x - size / 2, y + size / 2, 1.0, 1.0),
    ) as dataset:
        dataset.write(relief, 1)

    bbox = (-111.2, 33.4, -111.1, 33.5)
    cfg = RegionConfig(
        region="zz",
        name="Synthetic",
        state="ARIZONA",
        bounds=bbox,
        aois={
            "circlestone": {
                "bbox": bbox,
                "role": "test",
                "sensitivity": "public",
            }
        },
    )

    def fake_fold_aois(config: RegionConfig, fold: int) -> list[str]:
        del config, fold
        return ["circlestone"]

    def fake_raster(aoi: str) -> Path:
        del aoi
        return raster

    monkeypatch.setattr(baselines, "_fold_aois", fake_fold_aois)
    monkeypatch.setattr(baselines, "_raster_for_aoi", fake_raster)
    out = tmp_path / "classical"
    await run_baseline("classical", cfg, "zz", 0, out)
    frame = pd.read_parquet(out / "predictions.parquet")
    assert not frame.empty
    top = frame.sort_values("score", ascending=False).iloc[0]
    distance = np.hypot(
        (float(top["lat"]) - centre_lat) * 111_320.0,
        (float(top["lon"]) - centre_lon) * 111_320.0 * math.cos(math.radians(centre_lat)),
    )
    assert distance < 100.0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "ok"


def test_chip_meta_is_parsed_and_projected_center_is_converted() -> None:
    payload = json.dumps(
        {
            "aoi": "cane_spring",
            "transform": [1.0, 0.0, 495007.9999830144, 0.0, -1.0, 3712311.0000157305],
        }
    )
    raw = np.asarray([payload], dtype="<U256")
    meta = baselines._meta_for_chip(raw, 0)
    assert meta["aoi"] == "cane_spring"
    centre = baselines._chip_center(meta, default_epsg=26912)
    assert centre is not None
    lat, lon = centre
    assert math.isclose(lat, 33.5481, abs_tol=0.005)
    assert math.isclose(lon, -111.0510, abs_tol=0.005)


def _write_stack(path: Path, lat: float, lon: float, size: int = 1000) -> None:
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    x, y = to_utm.transform(lon, lat)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=6,
        dtype="float32",
        crs="EPSG:32612",
        transform=from_origin(x - size / 2, y + size / 2, 1.0, 1.0),
    ) as dataset:
        dataset.write(np.ones((6, size, size), dtype="float32"))


async def test_evaluate_run_filters_gt_to_fold_and_run_aois(tmp_path: Path) -> None:
    box_a = (-111.20, 33.40, -111.10, 33.50)
    box_b = (-111.05, 33.40, -110.95, 33.50)
    cfg = RegionConfig(
        region="zz",
        name="Synthetic",
        state="ARIZONA",
        bounds=(-112.0, 33.0, -110.0, 34.0),
        aois={
            "circlestone": {"bbox": box_a, "role": "test", "sensitivity": "public"},
            "cane_spring": {"bbox": box_b, "role": "test", "sensitivity": "public"},
        },
    )
    gts = [
        _feature("g1", 33.4775, -111.1343, split=0),
        _feature("g2", 33.4776, -111.1340, split=1),
        _feature("g3", 33.4775, -111.0000, split=0),
    ]
    labels = tmp_path / "labels.gpkg"
    _write_labels(labels, gts)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_predictions(
        run_dir / "predictions.parquet",
        [
            _candidate("p1", 33.4775, -111.1343, 0.9, aoi="circlestone"),
            _candidate("p2", 33.4775, -111.0000, 0.9, aoi="cane_spring"),
        ],
        fold=0,
    )
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "aois": ["circlestone"],
                "area_km2": 9.0,
                "operating_threshold": 0.5,
                "fold": 0,
            }
        ),
        encoding="utf-8",
    )
    metrics = await evaluate_run(
        run_dir,
        labels,
        EvalConfig(bootstrap=10),
        region_cfg=cfg,
        derived_dir=tmp_path / "derived",
    )
    # fold 0 and the run's AOI leave exactly g1; the cane_spring prediction is
    # outside the evaluated AOI and must not be counted as a false positive.
    assert metrics["n_ground_truth"] == 1
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0


async def test_evaluate_run_rejects_empty_ground_truth_coverage(tmp_path: Path) -> None:
    labels = tmp_path / "labels.gpkg"
    _write_labels(labels, [_feature("g1", 33.4775, -111.1343, split=0)])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_predictions(run_dir / "predictions.parquet", [_candidate("p1", 33.4775, -111.1343, 0.9)])
    (run_dir / "meta.json").write_text(json.dumps({"fold": 4, "area_km2": 1.0}), encoding="utf-8")
    with pytest.raises(EvalError, match="no ground-truth features in fold 4"):
        await evaluate_run(run_dir, labels, EvalConfig(bootstrap=10))


async def test_evaluate_run_derives_area_from_scored_stacks(tmp_path: Path) -> None:
    gts = [_feature("g1", BASE_LAT, BASE_LON, split=0)]
    labels = tmp_path / "labels.gpkg"
    _write_labels(labels, gts)
    derived = tmp_path / "derived"
    _write_stack(derived / "circlestone" / "stack.tif", BASE_LAT, BASE_LON)
    _write_stack(derived / "cane_spring" / "stack.tif", BASE_LAT + 0.05, BASE_LON + 0.05)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fp_lat, fp_lon = _offset(5000.0, 5000.0)
    write_predictions(
        run_dir / "predictions.parquet",
        [
            _candidate("p1", BASE_LAT, BASE_LON, 0.9, aoi="circlestone"),
            _candidate("p2", fp_lat, fp_lon, 0.9, aoi="cane_spring"),
        ],
        fold=0,
    )
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "aois": ["circlestone", "cane_spring"],
                "area_km2": 9.0,
                "operating_threshold": 0.5,
                "fold": 0,
            }
        ),
        encoding="utf-8",
    )
    metrics = await evaluate_run(run_dir, labels, EvalConfig(bootstrap=10), derived_dir=derived)
    assert metrics["area_km2"] == pytest.approx(2.0)
    assert metrics["fp_per_km2"] == pytest.approx(0.5)
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Area source: stacks" in report
