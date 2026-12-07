"""Synthetic tests for terrain products and DEM fetch/clip helpers."""

from __future__ import annotations

import asyncio
import json
import shutil
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pytest
import rasterio
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import transform_bounds

import earthmark.fetch as fetch_mod
from earthmark.config import AoiConfig, RegionConfig
from earthmark.fetch import FetchError, clip_dem, fetch_aoi, select_dem_for_aoi
from earthmark.terrain import (
    TerrainError,
    _pdal_pipeline,  # ruff: ignore[import-private-name] -- testing the private pipeline builder
    build_terrain,
    synthetic_ramp_errors,
    terrain_stats,
    validate_terrain,
)
from earthmark.types import BBox, DemTile, LidarTile

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

UTM = "EPSG:32612"
ORIGIN = (500_000.0, 3_700_000.0)
NODATA = -999_999.0


def _write_dem(
    path: Path,
    *,
    size: int = 400,
    nodata_block: int = 20,
    nodata_rows: int = 0,
    origin: tuple[float, float] = ORIGIN,
) -> Path:
    xs = np.arange(size, dtype=np.float32)[None, :]
    ys = np.arange(size, dtype=np.float32)[:, None]
    dem = (100.0 + 0.10 * xs + 0.05 * ys).astype(np.float32)
    if nodata_block:
        dem[:nodata_block, :nodata_block] = NODATA
    if nodata_rows:
        dem[:nodata_rows, :] = NODATA
    transform = from_origin(origin[0], origin[1], 1.0, 1.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs=UTM,
        transform=transform,
        nodata=NODATA,
    ) as ds:
        ds.write(dem, 1)
    return path


def _bbox_4326(origin: tuple[float, float] = ORIGIN, size: int = 400, inset: int = 50) -> BBox:
    transform = from_origin(origin[0], origin[1], 1.0, 1.0)
    west, south = transform @ (inset, size - inset)
    east, north = transform @ (size - inset, inset)
    bounds = transform_bounds(UTM, "EPSG:4326", west, south, east, north, densify_pts=21)
    return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))


def _region(bbox: BBox, *, preferred: str = "GOOD") -> RegionConfig:
    return RegionConfig(
        region="test",
        name="Test region",
        state="ARIZONA",
        bounds=(-113.0, 32.0, -111.0, 34.0),
        aois={"demo": AoiConfig(bbox=bbox, role="test", project=preferred)},
    )


# --------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------


async def test_build_terrain_writes_all_products(tmp_path: Path) -> None:
    dem = _write_dem(tmp_path / "src.tif")
    result = await build_terrain(dem, tmp_path / "out", "demo")

    for name in (
        "dem_1m.tif",
        "hillshade_315.tif",
        "hillshade_45.tif",
        "hillshade_135.tif",
        "hillshade_225.tif",
        "slrm_5m.tif",
        "svf_5m.tif",
        "positive_openness_5m.tif",
        "lrm_5m.tif",
        "slope.tif",
        "stack.tif",
        "stack_az315.tif",
        "preview.png",
        "preview_0.25m.png",
        "preview.json",
        "terrain_qa.json",
        "manifest.json",
    ):
        assert (result.out_dir / name).exists(), name

    assert result.crs == UTM
    assert result.resolution_m == pytest.approx(1.0)
    assert result.valid_fraction == pytest.approx(1.0 - 400.0 / 160_000.0, abs=1e-6)
    assert result.stack == result.out_dir / "stack.tif"
    assert result.preview.stat().st_size > 0

    with rasterio.open(result.stack) as ds:
        stack = ds.read()
        assert stack.shape == (6, 400, 400)
        assert stack.dtype == np.float32
        assert ds.nodata == pytest.approx(-9999.0)
        assert ds.crs is not None
        assert ds.transform.a == pytest.approx(1.0)
    valid = stack[0] != -9999.0  # ruff: ignore[float-equality-comparison] -- nodata sentinel
    assert not np.isnan(stack).any()
    assert stack[:, valid].min() >= 0.0
    assert stack[:, valid].max() <= 1.0
    assert stack[:, valid].min() < stack[:, valid].max()

    lrm = terrain_stats(result.out_dir / "slrm_5m.tif")
    assert isinstance(lrm["mean"], float)
    assert abs(lrm["mean"]) < 0.05
    assert lrm["nodata"] == pytest.approx(-9999.0)

    manifest = json.loads((result.out_dir / "manifest.json").read_text())
    assert manifest["aoi"] == "demo"
    assert manifest["valid_fraction_gate"] is True
    assert manifest["stack_bands"] == [
        "dem",
        "slrm_5m",
        "svf_5m",
        "positive_openness_5m",
        "slope",
        "hillshade_315",
    ]

    preview = json.loads((result.out_dir / "preview.json").read_text())
    assert preview["crs"] == UTM
    assert len(preview["bbox"]) == 4


async def test_hillshade_illuminates_expected_side(tmp_path: Path) -> None:
    dem = _write_dem(tmp_path / "src.tif")
    result = await build_terrain(dem, tmp_path / "out", "demo")
    with rasterio.open(result.out_dir / "hillshade_315.tif") as ds:
        hs315 = ds.read(1)
    with rasterio.open(result.out_dir / "hillshade_45.tif") as ds:
        hs45 = ds.read(1)
    valid = (hs315 != -9999.0) & (hs45 != -9999.0)  # ruff: ignore[float-equality-comparison] -- nodata sentinel
    # Elevation rises east: the surface faces west and is lit from the north-west.
    assert hs315[valid].mean() > hs45[valid].mean()


async def test_validate_terrain_clean_output(tmp_path: Path) -> None:
    dem = _write_dem(tmp_path / "src.tif")
    await build_terrain(dem, tmp_path / "out", "demo")
    assert await validate_terrain(tmp_path / "out") == []


def test_synthetic_ramp_sanity() -> None:
    assert synthetic_ramp_errors() == []


async def test_valid_fraction_gate(tmp_path: Path) -> None:
    dem = _write_dem(tmp_path / "src.tif", nodata_rows=60)  # 15% nodata
    with pytest.raises(TerrainError, match="valid fraction"):
        await build_terrain(dem, tmp_path / "out", "demo")


def test_terrain_stats_reports_crs_and_coverage(tmp_path: Path) -> None:
    dem = _write_dem(tmp_path / "src.tif", nodata_block=0)
    stats = terrain_stats(dem)
    assert stats["crs"] == UTM
    assert stats["resolution_m"] == pytest.approx(1.0)
    assert stats["valid_fraction"] == pytest.approx(1.0)
    assert stats["bands"] == pytest.approx(1.0)


def test_pdal_pipeline_uses_ground_class_and_idw(tmp_path: Path) -> None:
    laz = tmp_path / "tile.laz"
    dest = tmp_path / "dem_0.5m.tif"
    stages = _pdal_pipeline([laz], dest, 0.5, use_smrf=False)
    assert stages[0] == {"type": "readers.las", "filename": str(laz)}
    expected_limits = "Classification[2:2],Classification[8:8],Classification[20:20]"
    assert {"type": "filters.range", "limits": expected_limits} in stages
    writer = stages[-1]
    assert writer["type"] == "writers.gdal"
    assert writer["output_type"] == "idw"
    assert writer["resolution"] == 0.5  # ruff: ignore[float-equality-comparison] -- exact pipeline setting
    assert writer["filename"] == str(dest)

    smrf = _pdal_pipeline([laz], dest, 0.5, use_smrf=True)
    assert {"type": "filters.smrf"} in smrf


# --------------------------------------------------------------------------
# Fetch and clip
# --------------------------------------------------------------------------


async def test_clip_dem_cuts_aoi_with_buffer(tmp_path: Path) -> None:
    src = _write_dem(tmp_path / "src.tif", size=1200, nodata_block=0)
    bbox = _bbox_4326(size=1200, inset=400)
    dest = await clip_dem(src, bbox, tmp_path / "clip" / "dem.tif")
    assert dest.exists()
    with rasterio.open(src) as original, rasterio.open(dest) as clipped:
        assert clipped.crs == original.crs
        assert clipped.count == original.count
        assert clipped.width < original.width
        assert clipped.height < original.height
        assert clipped.width >= 250  # 200 m AOI + 2 * 200 m buffer
        assert clipped.nodata == pytest.approx(NODATA)
        data = clipped.read(1)
        assert np.isfinite(data).all()
        bounds = transform_bounds(
            clipped.crs,
            "EPSG:4326",
            *array_bounds(clipped.height, clipped.width, clipped.transform),
            densify_pts=21,
        )
        assert bounds[0] <= bbox[0]
        assert bounds[1] <= bbox[1]
        assert bounds[2] >= bbox[2]
        assert bounds[3] >= bbox[3]


async def test_clip_dem_rejects_non_overlapping(tmp_path: Path) -> None:
    src = _write_dem(tmp_path / "src.tif", size=200, nodata_block=0)
    with pytest.raises(FetchError, match="does not overlap"):
        await clip_dem(src, (-40.0, 10.0, -39.0, 11.0), tmp_path / "out.tif")


class _FakeSource:
    def __init__(self, dem_tiles: Sequence[DemTile], lidar_tiles: Sequence[LidarTile]) -> None:
        self.dem_tiles = list(dem_tiles)
        self.lidar_tiles = list(lidar_tiles)
        self.downloaded: list[Path] = []

    async def aoi_tiles(
        self, cfg: RegionConfig, aoi: str, kind: Literal["dem", "lidar"]
    ) -> Sequence[DemTile] | Sequence[LidarTile]:
        return self.dem_tiles if kind == "dem" else self.lidar_tiles

    async def query_dem(self, bbox: Sequence[float], max_items: int = 1000) -> Sequence[DemTile]:
        return self.dem_tiles

    async def query_lidar(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> Sequence[LidarTile]:
        return self.lidar_tiles

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path:
        await asyncio.to_thread(shutil.copyfile, url, dest)
        self.downloaded.append(dest)
        return dest


def _install_source(monkeypatch: pytest.MonkeyPatch, source: _FakeSource) -> None:
    def fake_source() -> fetch_mod._TileSource:
        return cast("fetch_mod._TileSource", source)

    monkeypatch.setattr(fetch_mod, "_make_source", fake_source)


async def test_select_dem_prefers_highest_valid_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _write_dem(tmp_path / "good.tif", nodata_block=0)
    partial = _write_dem(tmp_path / "partial.tif", nodata_block=200)
    bbox = _bbox_4326(inset=50)
    tiles = [
        DemTile(
            tile_id="partial",
            name="partial",
            url=str(partial),
            bbox=bbox,
            size_bytes=partial.stat().st_size,
            project="OTHER",
        ),
        DemTile(
            tile_id="good",
            name="good",
            url=str(good),
            bbox=bbox,
            size_bytes=good.stat().st_size,
            project="GOOD",
        ),
    ]
    source = _FakeSource(tiles, [])
    _install_source(monkeypatch, source)
    out = tmp_path / "raw"
    chosen = await select_dem_for_aoi(_region(bbox), "demo", out)

    assert chosen.name == "good.tif"
    assert chosen.exists()
    assert source.downloaded == [chosen]
    manifest = json.loads((out / "selected_dem.json").read_text())
    assert manifest["chosen"]["tile_id"] == "good"
    assert len(manifest["candidates"]) == 2
    scores = {c["tile_id"]: c["valid_fraction"] for c in manifest["candidates"]}
    assert scores["good"] == pytest.approx(1.0)
    assert scores["partial"] < scores["good"]

    # A second call reuses the cached download.
    again = await select_dem_for_aoi(_region(bbox), "demo", out)
    assert again == chosen
    assert source.downloaded == [chosen]


async def test_fetch_aoi_dem_and_lidar_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _write_dem(tmp_path / "good.tif", nodata_block=0)
    bbox = _bbox_4326(inset=50)
    dem_tiles = [
        DemTile(
            tile_id="good",
            name="good",
            url=str(good),
            bbox=bbox,
            size_bytes=good.stat().st_size,
            project="GOOD",
        )
    ]
    laz_one = tmp_path / "one.laz"
    laz_two = tmp_path / "two.laz"
    laz_one.write_bytes(b"laz-one")
    laz_two.write_bytes(b"laz-two")
    lidar_tiles = [
        LidarTile(
            tile_id="one",
            name="one",
            url=str(laz_one),
            bbox=bbox,
            size_bytes=laz_one.stat().st_size,
            project="GOOD",
        ),
        LidarTile(
            tile_id="two",
            name="two",
            url=str(laz_two),
            bbox=bbox,
            size_bytes=laz_two.stat().st_size,
            project="GOOD",
        ),
    ]
    source = _FakeSource(dem_tiles, lidar_tiles)
    _install_source(monkeypatch, source)

    dem_paths = await fetch_aoi(_region(bbox), "demo", "dem", tmp_path / "raw")
    assert [p.name for p in dem_paths] == ["good.tif"]
    assert (tmp_path / "raw" / "manifest_dem.json").exists()

    lidar_paths = await fetch_aoi(_region(bbox), "demo", "lidar", tmp_path / "raw")
    assert sorted(p.name for p in lidar_paths) == ["one.laz", "two.laz"]
    manifest = json.loads((tmp_path / "raw" / "manifest_lidar.json").read_text())
    assert len(manifest["files"]) == 2
    assert {entry["status"] for entry in manifest["files"]} == {"downloaded"}
    assert manifest["failures"] == []


async def test_fetch_unknown_aoi_raises(tmp_path: Path) -> None:
    cfg = _region(_bbox_4326())
    with pytest.raises(FetchError, match="unknown AOI"):
        await fetch_aoi(cfg, "missing", "dem", tmp_path)
