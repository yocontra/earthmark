"""Download and clip DEM/LAZ tiles for a configured AOI.

`fetch_aoi` is the low-level downloader; `select_dem_for_aoi` chooses the DEM
project with the best valid-data coverage at the AOI before anything large is
pulled down; `clip_dem` cuts the AOI (plus a 200 m working buffer) out of a
source tile while preserving CRS, transform, and nodata.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast
from urllib.parse import urlparse

import anyio
import httpx
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioError, WindowError
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from earthmark.geo import bbox_around, bbox_intersects
from earthmark.types import BBox, DemTile, LidarTile

if TYPE_CHECKING:
    from collections.abc import Sequence

    from earthmark.config import AoiConfig, RegionConfig

logger = logging.getLogger(__name__)

MIN_FREE_BYTES = 10 * 1024**3
CLIP_BUFFER_M = 200.0
SCORE_SAMPLES = 512
SCORE_CONCURRENCY = 4
NODATA_FLOOR = -9999.0

type Tile = DemTile | LidarTile
type Kind = Literal["dem", "lidar"]


class FetchError(RuntimeError):
    """Raised when tiles cannot be listed, selected, downloaded, or clipped."""


class _TileSource(Protocol):
    async def aoi_tiles(
        self, cfg: RegionConfig, aoi: str, kind: Kind
    ) -> Sequence[DemTile] | Sequence[LidarTile]: ...

    async def query_dem(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> Sequence[DemTile]: ...

    async def query_lidar(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> Sequence[LidarTile]: ...

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path: ...


def _make_source() -> _TileSource:
    """Build the national 3DEP adapter (deferred import avoids cycles)."""
    from earthmark.regions.us_3dep import US3DEP

    return cast("_TileSource", US3DEP())


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _aoi_config(cfg: RegionConfig, aoi: str) -> AoiConfig:
    try:
        return cfg.aois[aoi]
    except KeyError as exc:
        msg = f"unknown AOI {aoi!r} in region {cfg.region}"
        raise FetchError(msg) from exc


def _aoi_bbox(cfg: RegionConfig, aoi: str) -> BBox:
    entry = _aoi_config(cfg, aoi)
    if entry.center is not None:
        lat, lon = entry.center
        minx, miny, maxx, maxy = bbox_around(lat, lon, float(entry.buffer_m))
        return (minx, miny, maxx, maxy)
    if entry.bbox is not None:
        return entry.bbox
    msg = f"AOI {aoi} defines neither center nor bbox"
    raise FetchError(msg)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tile_filename(tile: Tile, extension: str) -> str:
    raw = Path(urlparse(tile.url).path).name or tile.tile_id
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw)
    if not cleaned or cleaned.startswith("."):
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", tile.tile_id) or "tile"
    if not cleaned.lower().endswith(f".{extension}"):
        cleaned = f"{cleaned}.{extension}"
    return cleaned


def _is_complete(dest: Path, expected_size: int) -> bool:
    if not dest.exists():
        return False
    if expected_size <= 0:
        return dest.stat().st_size > 0
    return dest.stat().st_size == expected_size


def _check_disk(out_dir: Path, required_bytes: int) -> None:
    free = shutil.disk_usage(out_dir).free
    if required_bytes > 0 and free - required_bytes < MIN_FREE_BYTES:
        required_gb = required_bytes / 1024**3
        free_gb = free / 1024**3
        msg = (
            f"insufficient disk for {required_gb:.2f} GB download: "
            f"{free_gb:.2f} GB free, need 10 GB headroom"
        )
        raise FetchError(msg)


async def _dem_tiles(cfg: RegionConfig, aoi: str, source: _TileSource) -> list[DemTile]:
    try:
        result = await source.aoi_tiles(cfg, aoi, "dem")
        return [cast("DemTile", tile) for tile in result]
    except AttributeError, NotImplementedError:
        return list(await source.query_dem(_aoi_bbox(cfg, aoi)))


async def _lidar_tiles(cfg: RegionConfig, aoi: str, source: _TileSource) -> list[LidarTile]:
    try:
        result = await source.aoi_tiles(cfg, aoi, "lidar")
        return [cast("LidarTile", tile) for tile in result]
    except AttributeError, NotImplementedError:
        return list(await source.query_lidar(_aoi_bbox(cfg, aoi)))


def _openable(src: str) -> str:
    """Prefix remote URLs so GDAL always routes them through /vsicurl/."""
    if src.startswith(("http://", "https://")):
        return f"/vsicurl/{src}"
    return src


def _valid_fraction_window(src: str, bbox_4326: BBox, *, samples: int = SCORE_SAMPLES) -> float:
    """Fraction of valid cells in the AOI window of a (possibly remote) raster."""
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="60",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    )
    with env, rasterio.open(_openable(src)) as ds:
        if ds.crs is None:
            return 0.0
        bounds = transform_bounds("EPSG:4326", ds.crs, *bbox_4326, densify_pts=21)
        try:
            full = from_bounds(
                *array_bounds(ds.height, ds.width, ds.transform), transform=ds.transform
            )
            window = from_bounds(*bounds, transform=ds.transform).intersection(full)
        except WindowError:
            return 0.0
        if window.width <= 0.0 or window.height <= 0.0:
            return 0.0
        window = window.round_offsets().round_lengths()
        scale = samples / max(window.width, window.height)
        out_height = max(1, min(samples, round(window.height * scale)))
        out_width = max(1, min(samples, round(window.width * scale)))
        data = ds.read(
            1,
            window=window,
            out_shape=(out_height, out_width),
            resampling=Resampling.nearest,
        )
        nodata = ds.nodata
    invalid = ~np.isfinite(data) | (data <= NODATA_FLOOR)
    if nodata is not None:
        invalid |= data == nodata
    return float(1.0 - invalid.mean())


def _safe_fraction(src: str, bbox_4326: BBox) -> float:
    try:
        return _valid_fraction_window(src, bbox_4326)
    except (RasterioError, OSError, WindowError) as exc:
        logger.warning("cannot score DEM tile %s: %s", src, exc)
        return 0.0


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


async def clip_dem(
    src: Path, bbox_4326: BBox, dest: Path, *, buffer_m: float = CLIP_BUFFER_M
) -> Path:
    """Clip a source DEM to the AOI bbox plus a working buffer."""
    src = Path(src)
    dest = Path(dest)
    await anyio.Path(dest.parent).mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(_clip_dem_sync, src, bbox_4326, dest, buffer_m)
    return dest


def _clip_dem_sync(src: Path, bbox_4326: BBox, dest: Path, buffer_m: float) -> None:
    minx, miny, maxx, maxy = bbox_4326
    mid_lat = (miny + maxy) / 2.0
    dlat = buffer_m / 111_320.0
    dlon = buffer_m / (111_320.0 * max(math.cos(math.radians(mid_lat)), 1e-6))
    padded = (minx - dlon, miny - dlat, maxx + dlon, maxy + dlat)
    try:
        with rasterio.open(src) as ds:
            if ds.crs is None:
                msg = f"source DEM has no CRS: {src}"
                raise FetchError(msg)
            bounds = transform_bounds("EPSG:4326", ds.crs, *padded, densify_pts=21)
            try:
                full = from_bounds(
                    *array_bounds(ds.height, ds.width, ds.transform), transform=ds.transform
                )
                window = from_bounds(*bounds, transform=ds.transform).intersection(full)
            except WindowError:
                msg = f"AOI bbox does not overlap {src}"
                raise FetchError(msg) from None
            if window.width < 1.0 or window.height < 1.0:
                msg = f"AOI bbox does not overlap {src}"
                raise FetchError(msg)
            window = window.round_offsets().round_lengths()
            data = ds.read(window=window)
            profile: dict[str, object] = {
                "driver": "GTiff",
                "height": data.shape[1],
                "width": data.shape[2],
                "count": data.shape[0],
                "dtype": data.dtype,
                "crs": ds.crs,
                "transform": ds.window_transform(window),
                "nodata": ds.nodata,
                "compress": "deflate",
                "predictor": 3 if data.dtype == np.float32 else 2,
                "tiled": False,
            }
    except RasterioError as exc:
        msg = f"cannot clip {src}: {exc}"
        raise FetchError(msg) from exc
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(data)


async def select_dem_for_aoi(cfg: RegionConfig, aoi: str, out_dir: Path) -> Path:
    """Pick and download the DEM tile with the best valid coverage for an AOI."""
    out = Path(out_dir)
    await anyio.Path(out).mkdir(parents=True, exist_ok=True)
    bbox = _aoi_bbox(cfg, aoi)
    source = _make_source()
    tiles = [
        tile for tile in await _dem_tiles(cfg, aoi, source) if bbox_intersects(tile.bbox, bbox)
    ]
    if not tiles:
        msg = f"no 1 m DEM tiles intersect AOI {aoi} ({bbox})"
        raise FetchError(msg)

    semaphore = asyncio.Semaphore(SCORE_CONCURRENCY)

    async def score(tile: DemTile) -> tuple[DemTile, float]:
        async with semaphore:
            fraction = await asyncio.to_thread(_safe_fraction, tile.url, bbox)
        return tile, fraction

    scored = await asyncio.gather(*(score(tile) for tile in tiles))
    preferred = _aoi_config(cfg, aoi).project

    def rank(item: tuple[DemTile, float]) -> tuple[float, int, str]:
        tile, fraction = item
        return (
            round(fraction, 6),
            int(tile.project == preferred and bool(preferred)),
            tile.tile_id,
        )

    ordered = sorted(scored, key=rank, reverse=True)
    chosen, best_fraction = ordered[0]
    if best_fraction <= 0.0:
        msg = f"no DEM tile has valid data over AOI {aoi}"
        raise FetchError(msg)

    dest = out / _tile_filename(chosen, "tif")
    _check_disk(out, chosen.size_bytes)
    if not _is_complete(dest, chosen.size_bytes):
        await source.download(chosen.url, dest, chosen.size_bytes)

    manifest: dict[str, object] = {
        "region": cfg.region,
        "aoi": aoi,
        "aoi_bbox": list(bbox),
        "preferred_project": preferred,
        "chosen": {
            "tile_id": chosen.tile_id,
            "name": chosen.name,
            "project": chosen.project,
            "url": chosen.url,
            "path": dest.name,
            "valid_fraction": best_fraction,
        },
        "candidates": [
            {
                "tile_id": tile.tile_id,
                "name": tile.name,
                "project": tile.project,
                "url": tile.url,
                "size_bytes": tile.size_bytes,
                "valid_fraction": fraction,
            }
            for tile, fraction in ordered
        ],
    }
    await asyncio.to_thread(_write_json, out / "selected_dem.json", manifest)
    return dest


async def fetch_aoi(cfg: RegionConfig, aoi: str, kind: Kind, out_dir: Path) -> list[Path]:
    """Download the DEM selection or every LAZ tile intersecting an AOI."""
    out = Path(out_dir)
    await anyio.Path(out).mkdir(parents=True, exist_ok=True)
    if kind == "dem":
        dem = await select_dem_for_aoi(cfg, aoi, out)
        manifest: dict[str, object] = {
            "region": cfg.region,
            "aoi": aoi,
            "kind": "dem",
            "files": [
                {
                    "path": dem.name,
                    "size_bytes": dem.stat().st_size,
                    "project": _aoi_config(cfg, aoi).project,
                }
            ],
        }
        await asyncio.to_thread(_write_json, out / "manifest_dem.json", manifest)
        return [dem]

    bbox = _aoi_bbox(cfg, aoi)
    source = _make_source()
    tiles = [
        tile for tile in await _lidar_tiles(cfg, aoi, source) if bbox_intersects(tile.bbox, bbox)
    ]
    if not tiles:
        msg = f"no LiDAR tiles intersect AOI {aoi} ({bbox})"
        raise FetchError(msg)
    await anyio.Path(out).mkdir(parents=True, exist_ok=True)
    _check_disk(out, sum(max(tile.size_bytes, 0) for tile in tiles))

    manifest_lidar: dict[str, object] = {
        "region": cfg.region,
        "aoi": aoi,
        "kind": "lidar",
        "aoi_bbox": list(bbox),
        "requested_tiles": len(tiles),
        "files": [],
        "failures": [],
    }
    paths: list[Path] = []
    for tile in tiles:
        dest = out / _tile_filename(tile, "laz")
        if _is_complete(dest, tile.size_bytes):
            paths.append(dest)
            status = "cached"
        else:
            try:
                await source.download(tile.url, dest, tile.size_bytes)
            except (OSError, RuntimeError, httpx.HTTPError) as exc:
                logger.warning("skipping LiDAR tile %s: %s", tile.tile_id, exc)
                cast("list[dict[str, object]]", manifest_lidar["failures"]).append(
                    {"tile_id": tile.tile_id, "url": tile.url, "error": str(exc)}
                )
                continue
            paths.append(dest)
            status = "downloaded"
        cast("list[dict[str, object]]", manifest_lidar["files"]).append(
            {
                "tile_id": tile.tile_id,
                "name": tile.name,
                "project": tile.project,
                "url": tile.url,
                "path": dest.name,
                "size_bytes": dest.stat().st_size,
                "status": status,
            }
        )
        await asyncio.to_thread(_write_json, out / "manifest_lidar.json", manifest_lidar)

    await asyncio.to_thread(_write_json, out / "manifest_lidar.json", manifest_lidar)
    if not paths:
        msg = f"every LiDAR tile failed for AOI {aoi}"
        raise FetchError(msg)
    return paths


__all__ = [
    "FetchError",
    "clip_dem",
    "fetch_aoi",
    "select_dem_for_aoi",
]
