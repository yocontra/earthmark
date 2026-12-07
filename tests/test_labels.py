"""Synthetic tests for label bootstrap, splits, rasterization, and validation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import Point

from earthmark.config import AoiConfig, RegionConfig

if TYPE_CHECKING:
    from pathlib import Path
from earthmark.labels import (
    assign_splits,
    bootstrap_labels,
    init_labels,
    rasterize_labels,
    validate_labels,
)
from earthmark.types import Feature

UTM = "EPSG:32612"


def _cfg() -> RegionConfig:
    return RegionConfig(
        region="az",
        name="Arizona",
        state="ARIZONA",
        bounds=(-114.82, 31.33, -109.04, 37.0),
        aois={
            "circlestone": AoiConfig(center=(33.4775, -111.1343), buffer_m=1500, role="test"),
            "cane_spring": AoiConfig(center=(33.546686, -111.049225), buffer_m=1500, role="test"),
            "perry_mesa": AoiConfig(bbox=(-112.10, 34.14, -111.95, 34.26), role="train"),
            "flagstaff": AoiConfig(bbox=(-111.65, 35.15, -111.45, 35.35), role="validation"),
        },
        test_sites=("circlestone", "cane_spring"),
        seed_coordinates={
            "circlestone": (33.4775, -111.1343),
            "cane_spring": (33.546686, -111.049225),
        },
    )


def _write_sites(path: Path) -> None:
    rows: list[dict[str, object]] = []
    types = [
        "circular_enclosure",
        "rectangular_compound",
        "platform_mound",
        "pueblo_room_block",
    ]
    rows.extend(
        {
            "site_id": f"circle-{index}",
            "name": f"Circlestone {index}",
            "region": "az",
            "lat": 33.4775 + index * 0.001,
            "lon": -111.1343 + index * 0.001,
            "type": types[index % len(types)],
            "source": "osm",
            "source_url": "",
            "sensitivity": "public",
            "verified": False,
            "notes": "",
            "aoi": "circlestone",
        }
        for index in range(5)
    )
    rows.extend(
        {
            "site_id": f"cane-{index}",
            "name": f"Cane Spring {index}",
            "region": "az",
            "lat": 33.546686 + index * 0.001,
            "lon": -111.049225 + index * 0.001,
            "type": types[index % len(types)],
            "source": "osm",
            "source_url": "",
            "sensitivity": "public",
            "verified": False,
            "notes": "",
            "aoi": "cane_spring",
        }
        for index in range(5)
    )
    rows.extend(
        {
            "site_id": f"perry-{index}",
            "name": f"Perry Mesa {index}",
            "region": "az",
            "lat": 34.17 + index * 0.003,
            "lon": -112.03 + index * 0.004,
            "type": types[index % len(types)],
            "source": "nrhp",
            "source_url": "",
            "sensitivity": "public",
            "verified": False,
            "notes": "",
            "aoi": "perry_mesa",
        }
        for index in range(14)
    )
    rows.append(
        {
            "site_id": "no-coordinate",
            "name": "No coordinate",
            "region": "az",
            "lat": float("nan"),
            "lon": float("nan"),
            "type": "unknown_structure",
            "source": "manual",
            "sensitivity": "public",
        }
    )
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_stack(path: Path, center_lon: float, center_lat: float, size: int = 256) -> None:
    projector = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    center_x, center_y = projector.transform(center_lon, center_lat)
    transform = Affine(1.0, 0.0, center_x - size / 2, 0.0, -1.0, center_y + size / 2)
    bands = np.ones((6, size, size), dtype=np.float32)
    bands[1] += np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=6,
        dtype="float32",
        crs=UTM,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(bands)


@pytest.mark.asyncio
async def test_bootstrap_splits_and_validation(tmp_path: Path) -> None:
    cfg = _cfg()
    sites = tmp_path / "sites.parquet"
    _write_sites(sites)
    gpkg = tmp_path / "labels" / "az_labels.gpkg"

    report = await bootstrap_labels(cfg, sites, gpkg)

    assert report.features == 24
    assert report.positives == 24
    assert report.negatives == 0
    assert report.folds[0] == 10
    assert report.gpkg == gpkg

    names = {str(name) for name in gpd.list_layers(gpkg)["name"]}
    assert {"features", "negatives", "review"} <= names

    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")
    assert len(frame) == 24
    assert set(frame["confidence"]) == {"low"}
    assert set(frame["annotator"]) == {"weak"}
    test_ids = set(frame.loc[frame["split"] == 0, "site_id"])
    assert {"circle-0", "cane-0"} <= test_ids

    splits_path = gpkg.parent / "splits.json"
    manifest = json.loads(splits_path.read_text(encoding="utf-8"))
    assert manifest["fold_roles"]["0"] == "sample"
    assert manifest["counts"]["0"] == 10
    assert len(manifest["test_centers"]) >= 3

    assert validate_labels(gpkg, cfg) == []


@pytest.mark.asyncio
async def test_init_labels_layers_and_rasterize(tmp_path: Path) -> None:
    cfg = _cfg()
    sites = tmp_path / "sites.parquet"
    _write_sites(sites)
    gpkg = tmp_path / "az_labels.gpkg"
    report = await bootstrap_labels(cfg, sites, gpkg)
    assert report.features > 0

    stack = tmp_path / "derived" / "circlestone" / "stack.tif"
    _write_stack(stack, -111.1343, 33.4775)

    empty = tmp_path / "manual.gpkg"
    await init_labels(stack, empty)
    assert {"features", "negatives", "review"} <= {
        str(name) for name in gpd.list_layers(empty)["name"]
    }
    assert gpd.read_file(empty, layer="features", engine="pyogrio").empty

    target = await rasterize_labels(gpkg, stack, tmp_path / "target.tif", sigma_m=6.0)
    with rasterio.open(target) as src:
        data = src.read(1)
        with rasterio.open(stack) as stack_src:
            assert src.shape == stack_src.shape
            assert src.transform == stack_src.transform
            assert src.crs == stack_src.crs
    assert data.dtype == np.float32
    assert np.isfinite(data).all()
    assert float(data.max()) > 0.9
    assert int((data > 0.5).sum()) >= 1


def test_assign_splits_is_deterministic_and_forces_test_fold() -> None:
    cfg = _cfg()
    features: list[Feature] = [
        Feature(
            feature_id=f"test-{index}",
            site_id=f"test-site-{index}",
            type="circular_enclosure",
            geometry_wkt=Point(-111.1343 + index * 0.0005, 33.4775).wkt,
        )
        for index in range(6)
    ]
    features.extend(
        Feature(
            feature_id=f"train-{index}",
            site_id=f"perry-{index // 2}",
            type="platform_mound",
            geometry_wkt=Point(-112.03 + index * 0.003, 34.17).wkt,
        )
        for index in range(12)
    )

    first = assign_splits(features, cfg, seed=7)
    second = assign_splits(features, cfg, seed=7)
    assert [feature.split for feature in first] == [feature.split for feature in second]
    assert all(first[index].split == 0 for index in range(6))
    assert len({feature.split for feature in first}) >= 3
    assert sum(feature.split == 0 for feature in first) >= 10


@pytest.mark.asyncio
async def test_validate_detects_duplicates_and_leakage(tmp_path: Path) -> None:
    cfg = _cfg()
    sites = tmp_path / "sites.parquet"
    _write_sites(sites)
    gpkg = tmp_path / "az_labels.gpkg"
    await bootstrap_labels(cfg, sites, gpkg)
    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")

    duplicated = gpkg.parent / "duplicates.gpkg"
    gpd.GeoDataFrame(
        pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
        geometry="geometry",
        crs=frame.crs,
    ).to_file(duplicated, layer="features", driver="GPKG", engine="pyogrio")
    errors = validate_labels(duplicated, cfg)
    assert any("duplicate feature ids" in error for error in errors)

    leaked = frame.copy()
    test_row = leaked[leaked["split"] == 0].index[0]
    leaked.loc[test_row, "split"] = 2
    leaked_path = gpkg.parent / "leaked.gpkg"
    leaked.to_file(leaked_path, layer="features", driver="GPKG", engine="pyogrio")
    errors = validate_labels(leaked_path, cfg)
    assert any("expected 0" in error for error in errors)


def test_assign_splits_groups_features_within_100m_across_site_ids() -> None:
    cfg = _cfg()
    base_lat, base_lon = 34.17, -112.03
    features: list[Feature] = [
        Feature(
            feature_id="osm-way",
            site_id="osm-123",
            type="circular_enclosure",
            geometry_wkt=Point(base_lon, base_lat).wkt,
        ),
        Feature(
            feature_id="nrhp-point",
            site_id="nrhp-456",
            type="circular_enclosure",
            # 50 m north of the OSM way but a different registry id.
            geometry_wkt=Point(base_lon, base_lat + 50.0 / 111_320.0).wkt,
        ),
    ]
    features.extend(
        Feature(
            feature_id=f"other-{index}",
            site_id=f"other-{index}",
            type="platform_mound",
            geometry_wkt=Point(base_lon + index * 0.01, base_lat).wkt,
        )
        for index in range(12)
    )

    assigned = assign_splits(features, cfg, seed=7)
    fold_by_id = {feature.feature_id: feature.split for feature in assigned}
    assert fold_by_id["osm-way"] == fold_by_id["nrhp-point"]
    assert fold_by_id["osm-way"] != 0
