#!/usr/bin/env python
"""Fetch public terrain and NAIP for blind-spot Arizona AOIs.

Creates annotation metadata, a clipped 1 m DEM, a 0.3 m NAIP GeoTIFF, and a
display PNG for each AOI. Only public USGS 3DEP and AZGeo NAIP data are used.
Land ownership/access is *not* checked; field work requires permission.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

from earthmark.geo import bbox_intersects
from earthmark.net import gather_limited, get_bytes, make_client
from earthmark.regions.us_3dep import US3DEP

if TYPE_CHECKING:
    import httpx

ROOT = Path(__file__).resolve().parents[1]
CROP_DIR = ROOT / "data_hires" / "annotation_crops"
NAIP_DIR = ROOT / "data_hires" / "sat_hi" / "naip"
DERIVED_DIR = ROOT / "data_hires" / "derived"
MANIFEST = ROOT / "runs" / "discovery" / "blindspot_fetch.json"
TARGET_CRS = "EPSG:32612"
GEOGRAPHIC_CRS = "EPSG:4326"
USER_AGENT = "earthmark-blindspot/1.0 (public-data research)"
AZGEO_NAIP = "https://azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer"
USGS_NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"

# Ten coarse gaps from CoverageAudit. Names are sampling IDs, not site claims.
AOIS: tuple[dict[str, Any], ...] = (
    {"name": "blind_sw_32_6_m114_5", "lat": 32.6, "lon": -114.5},
    {"name": "blind_strip_36_2_m113_8", "lat": 36.2, "lon": -113.8},
    {"name": "blind_w_34_0_m114_0", "lat": 34.0, "lon": -114.0},
    {"name": "blind_ne_36_8_m109_3", "lat": 36.8, "lon": -109.3},
    {"name": "blind_nc_36_8_m110_8", "lat": 36.8, "lon": -110.8},
    {"name": "blind_sc_32_0_m111_9", "lat": 32.0, "lon": -111.9},
    {"name": "blind_c_34_3_m110_8", "lat": 34.3, "lon": -110.8},
    {"name": "blind_se_32_2_m109_8", "lat": 32.2, "lon": -109.8},
    {"name": "blind_e_33_6_m109_3", "lat": 33.6, "lon": -109.3},
    {"name": "blind_wc_33_3_m114_3", "lat": 33.3, "lon": -114.3},
)


async def _http(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    read_timeout: float = 120.0,
) -> bytes:
    body, _ = await get_bytes(client, url, params=params, read_timeout=read_timeout)
    return body


def _wgs_bounds(lat: float, lon: float, half_m: float) -> tuple[float, float, float, float]:
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _projected_bounds(
    west: float, south: float, east: float, north: float
) -> tuple[float, float, float, float]:
    transformer = Transformer.from_crs(GEOGRAPHIC_CRS, TARGET_CRS, always_xy=True)
    xs: list[float] = []
    ys: list[float] = []
    for lon, lat in (
        (west, south),
        (west, north),
        (east, south),
        (east, north),
        ((west + east) / 2, south),
        ((west + east) / 2, north),
        (west, (south + north) / 2),
        (east, (south + north) / 2),
    ):
        x, y = transformer.transform(lon, lat)
        xs.append(x)
        ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


def _write_crop_meta(
    name: str,
    lat: float,
    lon: float,
    half_m: float,
    west: float,
    south: float,
    east: float,
    north: float,
) -> None:
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "center_lat": lat,
        "center_lon": lon,
        "west": west,
        "south": south,
        "east": east,
        "north": north,
        "half_m": half_m,
        "size": [1024, 1024],
        "source": "USGS3DEP+AZGeo_NAIP2023",
        "note": "blind-spot sampling AOI; land status not checked",
    }
    (CROP_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


async def _fetch_dem(name: str, bounds_4326: tuple[float, float, float, float]) -> dict[str, Any]:
    tiles = await US3DEP().query_dem(bounds_4326)
    return await asyncio.to_thread(_compose_dem, name, bounds_4326, tiles)


def _compose_dem(
    name: str, bounds_4326: tuple[float, float, float, float], tiles: list[Any]
) -> dict[str, Any]:
    west, south, east, north = bounds_4326
    target = _projected_bounds(west, south, east, north)
    width = max(64, math.ceil((target[2] - target[0]) / 1.0))
    height = max(64, math.ceil((target[3] - target[1]) / 1.0))
    dst_transform = from_bounds(*target, width, height)
    dst = np.full((height, width), np.nan, dtype=np.float32)
    used: list[str] = []
    for tile in tiles:
        if not bbox_intersects(tile.bbox, bounds_4326):
            continue
        try:
            with (
                rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                ),
                rasterio.open(f"/vsicurl/{tile.url}") as source,
            ):
                source_bounds = transform_bounds(TARGET_CRS, source.crs, *target, densify_pts=21)
                window = window_from_bounds(*source_bounds, transform=source.transform)
                data = source.read(1, window=window, boundless=True, fill_value=np.nan).astype(
                    np.float32
                )
                if source.nodata is not None:
                    data[data == source.nodata] = np.nan
                src_transform = source.window_transform(window)
                layer = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=data,
                    destination=layer,
                    src_transform=src_transform,
                    src_crs=source.crs,
                    src_nodata=np.nan,
                    dst_transform=dst_transform,
                    dst_crs=TARGET_CRS,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                valid = np.isfinite(layer)
                dst[valid & ~np.isfinite(dst)] = layer[valid & ~np.isfinite(dst)]
                used.append(tile.url)
        except Exception as exc:  # ruff: ignore[blind-except] - try next tile
            print(f"[dem] {name}: tile failed: {type(exc).__name__}: {exc}")
    coverage = float(np.isfinite(dst).mean())
    if not used or coverage < 0.80:
        msg = f"DEM coverage too low for {name}: {coverage:.3f}"
        raise RuntimeError(msg)
    dst[~np.isfinite(dst)] = -9999.0
    out = DERIVED_DIR / name / "dem_1m.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=TARGET_CRS,
        transform=dst_transform,
        nodata=-9999.0,
        compress="deflate",
        predictor=2,
    ) as dataset:
        dataset.write(dst, 1)
    return {
        "dem": str(out),
        "dem_shape": [height, width],
        "dem_coverage": round(coverage, 4),
        "tiles": used,
    }


async def _fetch_naip(
    client: httpx.AsyncClient,
    name: str,
    bounds_4326: tuple[float, float, float, float],
) -> dict[str, Any]:
    west, south, east, north = _projected_bounds(*bounds_4326)
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "32612",
        "imageSR": "32612",
        "size": f"{math.ceil((east - west) / 0.3)},{math.ceil((north - south) / 0.3)}",
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_Nearest",
        "f": "image",
    }
    last_error: Exception | None = None
    raw: bytes | None = None
    service = ""
    for candidate in (AZGEO_NAIP, USGS_NAIP):
        try:
            raw = await _http(client, f"{candidate}/exportImage", params=params)
            if raw.startswith((b"II*\x00", b"MM\x00*")):
                service = candidate
                break
            last_error = RuntimeError(f"non-TIFF from {candidate}: {raw[:20]!r}")
        except Exception as exc:  # ruff: ignore[blind-except] - try fallback source
            last_error = exc
    if raw is None or not service:
        msg = f"NAIP export failed: {last_error}"
        raise RuntimeError(msg)
    return await asyncio.to_thread(_write_naip, name, raw, service)


def _write_naip(name: str, raw: bytes, service: str) -> dict[str, Any]:
    out = NAIP_DIR / name / "native_full_utm12.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    with rasterio.open(out) as dataset:
        rgb = np.transpose(dataset.read([1, 2, 3]), (1, 2, 0)).astype(np.float32)
        if rgb.max() > 1.5:
            rgb /= 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
        bgr = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_AREA)
        png = CROP_DIR / f"{name}.png"
        cv2.imwrite(str(png), bgr)
        count = dataset.count
        shape = [dataset.height, dataset.width]
    return {"naip": str(out), "naip_source": service, "naip_shape": shape, "bands": count}


async def fetch_one(
    client: httpx.AsyncClient, aoi: dict[str, Any], half_m: float, *, force: bool
) -> dict[str, Any]:
    name = str(aoi["name"])
    lat, lon = float(aoi["lat"]), float(aoi["lon"])
    west, south, east, north = _wgs_bounds(lat, lon, half_m)
    meta_path = CROP_DIR / f"{name}.json"
    if await asyncio.to_thread(meta_path.is_file) and not force:
        return {"name": name, "skipped": True}
    await asyncio.to_thread(_write_crop_meta, name, lat, lon, half_m, west, south, east, north)
    record: dict[str, Any] = {
        "name": name,
        "lat": lat,
        "lon": lon,
        "half_m": half_m,
        "bounds_4326": [west, south, east, north],
        "note": "blind-spot sampling AOI; land status not checked",
    }
    bounds = (west, south, east, north)
    dem, naip = await asyncio.gather(_fetch_dem(name, bounds), _fetch_naip(client, name, bounds))
    record.update(dem)
    record.update(naip)
    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-m", type=float, default=150.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--aois-file", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    aoi_list = (
        json.loads(await asyncio.to_thread(args.aois_file.read_text, encoding="utf-8"))
        if args.aois_file is not None
        else list(AOIS)
    )
    selected = [aoi for aoi in aoi_list if args.only is None or aoi["name"] in args.only]
    await asyncio.to_thread(args.manifest.parent.mkdir, parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:

        async def run(aoi: dict[str, Any]) -> None:
            name = str(aoi["name"])
            try:
                results[name] = await fetch_one(client, aoi, args.half_m, force=args.force)
                print(f"[ok] {name}: {results[name].get('dem', 'skipped')}")
            except Exception as exc:  # ruff: ignore[blind-except] - continue other AOIs
                results[name] = {"name": name, "error": f"{type(exc).__name__}: {exc}"}
                print(f"[error] {name}: {type(exc).__name__}: {exc}")

        await gather_limited(selected, run, limit=4)

    records = [results[str(aoi["name"])] for aoi in selected if str(aoi["name"]) in results]
    await asyncio.to_thread(
        args.manifest.write_text,
        json.dumps(records, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    asyncio.run(main())
