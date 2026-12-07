"""Synthetic tests for patch crops and context chips."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import Point

from earthmark.chips import build_chips, build_patches, dataset_stats
from earthmark.config import AoiConfig, RegionConfig
from earthmark.geo import haversine_m

if TYPE_CHECKING:
    from pathlib import Path

UTM = "EPSG:32612"
STACK_SIZE = 1536
PATCH_SIZE = 32
CHIP_SIZE = 64
CHIP_STRIDE = 32
TEST_PIXEL = (50.0, 50.0)
TRAIN_PIXEL = (1450.0, 1450.0)


def _transform() -> Affine:
    projector = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    center_x, center_y = projector.transform(-111.1343, 33.4775)
    return Affine(
        1.0,
        0.0,
        center_x - STACK_SIZE / 2,
        0.0,
        -1.0,
        center_y + STACK_SIZE / 2,
    )


def _latlon(transform: Affine, row: float, col: float) -> tuple[float, float]:
    inverse = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    x, y = transform @ (col, row)
    lon, lat = inverse.transform(x, y)
    return float(lat), float(lon)


def _write_stack(path: Path) -> None:
    transform = _transform()
    bands = np.ones((6, STACK_SIZE, STACK_SIZE), dtype=np.float32)
    rows = np.arange(STACK_SIZE, dtype=np.float32)[:, None]
    bands[0] += rows / STACK_SIZE
    bands[2] += np.linspace(0.0, 1.0, STACK_SIZE, dtype=np.float32)[None, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=STACK_SIZE,
        width=STACK_SIZE,
        count=6,
        dtype="float32",
        crs=UTM,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(bands)


def _fixture(tmp_path: Path) -> tuple[RegionConfig, Path, Path]:
    transform = _transform()
    test_lat, test_lon = _latlon(transform, *TEST_PIXEL)
    train_lat, train_lon = _latlon(transform, *TRAIN_PIXEL)
    corners = [_latlon(transform, r, c) for r in (0.0, STACK_SIZE) for c in (0.0, STACK_SIZE)]
    lats = [lat for lat, _ in corners]
    lons = [lon for _, lon in corners]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    cfg = RegionConfig(
        region="az",
        name="Arizona",
        state="ARIZONA",
        bounds=(-115.0, 31.0, -109.0, 37.5),
        aois={
            "circlestone": AoiConfig(bbox=bbox, role="test"),
            "perry_mesa": AoiConfig(bbox=(-112.10, 34.14, -111.95, 34.26), role="train"),
            "neg_lava": AoiConfig(bbox=(-111.70, 35.55, -111.55, 35.65), role="negative"),
        },
        test_sites=("circlestone",),
        seed_coordinates={"circlestone": (test_lat, test_lon)},
    )

    derived = tmp_path / "derived"
    _write_stack(derived / "circlestone" / "stack.tif")
    labels = tmp_path / "labels" / "az_labels.gpkg"
    labels.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame(
        {
            "feature_id": ["test-feature", "train-feature"],
            "site_id": ["test-site", "train-site"],
            "type": ["circular_enclosure", "platform_mound"],
            "confidence": ["high", "medium"],
            "annotator": ["analyst", "analyst"],
            "date": ["", ""],
            "notes": ["", ""],
            "split": [0, 2],
            "sensitive": [False, False],
        },
        geometry=[Point(test_lon, test_lat), Point(train_lon, train_lat)],
        crs="EPSG:4326",
    )
    frame.to_file(labels, layer="features", driver="GPKG", engine="pyogrio")
    splits = labels.parent / "splits.json"
    splits.write_text(json.dumps({"test_centers": [[test_lat, test_lon]]}), encoding="utf-8")
    return cfg, labels, splits


def _read_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


@pytest.mark.asyncio
async def test_patches_keys_counts_and_isolation(tmp_path: Path) -> None:
    cfg, labels, splits = _fixture(tmp_path)
    patch_dir = tmp_path / "patches"
    stats = await build_patches(
        cfg,
        "az",
        resolution=1.0,
        size=PATCH_SIZE,
        positive_per_feature=2,
        negative_per_feature=3,
        out_dir=patch_dir,
        labels_gpkg=labels,
        splits_path=splits,
        derived_dir=tmp_path / "derived",
        chip_dir=tmp_path / "chips",
        seed=11,
    )

    assert stats.positive_patches == 4
    assert stats.negative_patches == 6
    index = pd.read_parquet(patch_dir / "index.parquet")
    assert int(cast("int", (index["y"] == 1).sum())) == 4
    assert int(cast("int", (index["y"] == 0).sum())) == 6
    assert set(index.loc[index["y"] == 1, "feature_id"]) == {
        "test-feature",
        "train-feature",
    }
    assert set(index["split"]) == {0, 2}
    assert dataset_stats(patch_dir=patch_dir, chip_dir=tmp_path / "chips") == stats

    test_lat, test_lon = _latlon(_transform(), *TEST_PIXEL)
    shard_positive = 0
    shard_negative = 0
    for path in sorted(index["path"].unique()):
        shard = _read_shard(patch_dir / path)
        assert set(shard) == {
            "x",
            "y",
            "feature_id",
            "aoi",
            "transform",
            "split",
            "valid_mask",
        }
        assert shard["x"].dtype == np.float16
        assert shard["x"].shape[1:] == (6, PATCH_SIZE, PATCH_SIZE)
        assert shard["valid_mask"].shape[1:] == (PATCH_SIZE, PATCH_SIZE)
        assert shard["transform"].shape[1:] == (6,)
        assert np.isfinite(shard["x"]).all()
        assert np.isfinite(shard["valid_mask"]).all()
        shard_positive += int((shard["y"] == 1).sum())
        shard_negative += int((shard["y"] == 0).sum())

    transform = _transform()
    for _, row in index.iterrows():
        if int(cast("int", row["split"])) == 0:
            continue
        lat, lon = _latlon(
            transform,
            float(cast("float", row["row"])) + PATCH_SIZE / 2,
            float(cast("float", row["col"])) + PATCH_SIZE / 2,
        )
        assert haversine_m(lat, lon, test_lat, test_lon) > 1000.0

    assert shard_positive == 4
    assert shard_negative == 6


@pytest.mark.asyncio
async def test_chips_keys_heatmaps_and_stats(tmp_path: Path) -> None:
    cfg, labels, splits = _fixture(tmp_path)
    patch_dir = tmp_path / "patches"
    await build_patches(
        cfg,
        "az",
        resolution=1.0,
        size=PATCH_SIZE,
        positive_per_feature=1,
        negative_per_feature=1,
        out_dir=patch_dir,
        labels_gpkg=labels,
        splits_path=splits,
        derived_dir=tmp_path / "derived",
        chip_dir=tmp_path / "chips",
        seed=5,
    )
    chip_dir = tmp_path / "chips"
    stats = await build_chips(
        cfg,
        "az",
        resolution=1.0,
        size=CHIP_SIZE,
        stride=CHIP_STRIDE,
        out_dir=chip_dir,
        labels_gpkg=labels,
        splits_path=splits,
        derived_dir=tmp_path / "derived",
        patch_dir=patch_dir,
        seed=5,
    )

    assert stats.positive_chips >= 2
    assert stats.negative_chips == 3 * stats.positive_chips
    assert stats.positive_patches == 2
    assert stats.negative_patches == 2
    index = pd.read_parquet(chip_dir / "index.parquet")
    assert int(cast("int", (index["positive"] == 1).sum())) == stats.positive_chips
    assert int(cast("int", (index["positive"] == 0).sum())) == stats.negative_chips
    assert dataset_stats(patch_dir=patch_dir, chip_dir=chip_dir) == stats

    seen_positive_ids: set[str] = set(index["aoi"].astype(str))
    for path_value, group in index.groupby("path", sort=True):
        shard = _read_shard(chip_dir / str(path_value))
        assert set(shard) == {"x", "y", "meta"}
        assert shard["x"].dtype == np.float16
        assert shard["x"].shape[1:] == (6, CHIP_SIZE, CHIP_SIZE)
        assert shard["y"].shape[1:] == (CHIP_SIZE, CHIP_SIZE)
        assert np.isfinite(shard["x"]).all()
        assert np.isfinite(shard["y"]).all()
        for meta in shard["meta"].tolist():
            parsed = json.loads(str(meta))
            assert parsed["aoi"] == "circlestone"
            assert parsed["split"] in {0, 2}
        for position, (_, row) in enumerate(group.iterrows()):
            if int(cast("int", row["positive"])) == 1:
                assert float(shard["y"][position].max()) > 0.9
            else:
                assert float(shard["y"][position].max()) == 0.0  # ruff: ignore[float-equality-comparison] -- exact mask value
    assert seen_positive_ids == {"circlestone"}


@pytest.mark.asyncio
async def test_positive_crops_reject_foreign_split_features(tmp_path: Path) -> None:
    """A training crop must not contain a feature assigned to another split."""
    transform = _transform()
    stack_path = tmp_path / "derived" / "circlestone" / "stack.tif"
    _write_stack(stack_path)
    corners = [
        _latlon(transform, row, col) for row in (0.0, STACK_SIZE) for col in (0.0, STACK_SIZE)
    ]
    bbox = (
        min(lon for _, lon in corners),
        min(lat for lat, _ in corners),
        max(lon for _, lon in corners),
        max(lat for lat, _ in corners),
    )
    cfg = RegionConfig(
        region="az",
        name="Arizona",
        state="ARIZONA",
        bounds=(-115.0, 31.0, -109.0, 37.5),
        aois={"circlestone": AoiConfig(bbox=bbox, role="train")},
    )
    train_lat, train_lon = _latlon(transform, 250.0, 200.0)
    val_lat, val_lon = _latlon(transform, 250.0, 225.0)  # 25 m east
    solo_lat, solo_lon = _latlon(transform, 800.0, 800.0)
    labels = tmp_path / "labels" / "az_labels.gpkg"
    labels.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame(
        {
            "feature_id": ["train-feature", "val-feature", "solo-feature"],
            "site_id": ["train-site", "val-site", "solo-site"],
            "type": ["platform_mound", "platform_mound", "platform_mound"],
            "confidence": ["high", "high", "high"],
            "annotator": ["analyst", "analyst", "analyst"],
            "date": ["", "", ""],
            "notes": ["", "", ""],
            "split": [2, 1, 2],
            "sensitive": [False, False, False],
        },
        geometry=[
            Point(train_lon, train_lat),
            Point(val_lon, val_lat),
            Point(solo_lon, solo_lat),
        ],
        crs="EPSG:4326",
    )
    frame.to_file(labels, layer="features", driver="GPKG", engine="pyogrio")
    splits = labels.parent / "splits.json"
    splits.write_text(json.dumps({}), encoding="utf-8")

    patch_dir = tmp_path / "patches"
    stats = await build_patches(
        cfg,
        "az",
        resolution=1.0,
        size=112,
        positive_per_feature=4,
        negative_per_feature=0,
        out_dir=patch_dir,
        labels_gpkg=labels,
        splits_path=splits,
        derived_dir=tmp_path / "derived",
        chip_dir=tmp_path / "chips",
        seed=3,
    )
    # Every 112 m crop around either member of the 25 m pair contains the
    # other split, so both are dropped and reported; the isolated feature keeps
    # its crops.
    assert stats.positive_patches == 4
    assert set(stats.dropped_feature_ids) == {"train-feature", "val-feature"}
    index = pd.read_parquet(patch_dir / "index.parquet")
    positives = index[index["y"] == 1]
    assert set(positives["feature_id"]) == {"solo-feature"}
    feature_pixels = {
        "train-feature": (250, 200),
        "val-feature": (250, 225),
        "solo-feature": (800, 800),
    }
    for _, row in positives.iterrows():
        window_rows = (int(cast("int", row["row"])), int(cast("int", row["row"])) + 112)
        window_cols = (int(cast("int", row["col"])), int(cast("int", row["col"])) + 112)
        for feature_id, (feature_row, feature_col) in feature_pixels.items():
            if feature_id == row["feature_id"]:
                continue
            inside = (
                window_rows[0] <= feature_row < window_rows[1]
                and window_cols[0] <= feature_col < window_cols[1]
            )
            assert not inside, f"{row['feature_id']} crop contains held-out {feature_id}"


def test_low_confidence_manual_labels_keep_manual_sigma(tmp_path: Path) -> None:
    from earthmark.chips import _read_labels  # ruff: ignore[import-private-name] -- testing the private reader

    labels = tmp_path / "labels.gpkg"
    frame = gpd.GeoDataFrame(
        {
            "feature_id": ["manual-low", "weak-high"],
            "site_id": ["a", "b"],
            "type": ["platform_mound", "platform_mound"],
            "confidence": ["low", "high"],
            "annotator": ["analyst", "weak"],
            "date": ["", ""],
            "notes": ["", ""],
            "split": [2, 2],
            "sensitive": [False, False],
        },
        geometry=[Point(-111.13, 33.47), Point(-111.14, 33.48)],
        crs="EPSG:4326",
    )
    frame.to_file(labels, layer="features", driver="GPKG", engine="pyogrio")
    loaded = {label.feature_id: label for label in _read_labels(labels)}
    assert loaded["manual-low"].weak is False
    assert loaded["weak-high"].weak is True
