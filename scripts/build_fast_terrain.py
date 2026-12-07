#!/usr/bin/env python3
"""Build six-band 1 m terrain from a fast 3DEP DEM image export.

This avoids downloading full 1 km/10 km DEM tiles for every AOI. The elevation
ImageServer returns a 1 m UTM crop for the AOI bbox; the normal terrain builder
then writes the six-band stacks and manifests.
"""

from __future__ import annotations

import argparse
import asyncio
import math
from pathlib import Path
from typing import TYPE_CHECKING

import rasterio
from rasterio.transform import from_bounds

from earthmark.config import AoiConfig, load_region
from earthmark.net import gather_limited, get_bytes, make_client
from earthmark.terrain import build_terrain

if TYPE_CHECKING:
    import httpx

SERVICE = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
USER_AGENT = "earthmark/0.1"
MAX_PX = 4096


def _bbox(aoi: AoiConfig) -> tuple[float, float, float, float]:
    if aoi.bbox is not None:
        return aoi.bbox
    if aoi.center is None:
        msg = f"AOI has neither bbox nor center: {aoi.role}"
        raise ValueError(msg)
    lat, lon = aoi.center
    radius = float(aoi.buffer_m)
    dlat = radius / 111_320.0
    dlon = radius / (111_320.0 * max(math.cos(math.radians(float(lat))), 1e-6))
    return (float(lon) - dlon, float(lat) - dlat, float(lon) + dlon, float(lat) + dlat)


async def _fetch_dem(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], dest: Path
) -> Path:
    west, south, east, north = bbox
    width_m = (east - west) * 111_320.0 * max(math.cos(math.radians((south + north) / 2)), 1e-6)
    height_m = (north - south) * 111_320.0
    size = min(MAX_PX, max(64, round(max(width_m, height_m))))
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326",
        "imageSR": "26912",
        "size": f"{size},{size}",
        "format": "tiff",
        "pixelType": "F32",
        "f": "image",
    }
    data, _ = await get_bytes(client, SERVICE, params=params, retries=3, read_timeout=300.0)
    await asyncio.to_thread(_write_bytes, dest, data)
    return dest


def _write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _is_cached(out_dir: Path) -> bool:
    return (out_dir / "stack.tif").exists() and (out_dir / "terrain_qa.json").exists()


def _write_geotiff(source: Path, dest: Path, bbox: tuple[float, float, float, float]) -> Path:
    """Wrap the exported TIFF with the projected bounds when the service omits them."""
    with rasterio.open(source) as ds:
        data = ds.read(1)
        transform = ds.transform
        crs = ds.crs
        nodata = ds.nodata
    if crs is None:
        from pyproj import CRS
        from rasterio.warp import transform_bounds

        crs = CRS.from_epsg(26912)
        bounds = transform_bounds("EPSG:4326", crs, *bbox)
        transform = from_bounds(*bounds, width=data.shape[1], height=data.shape[0])
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata if nodata is not None else -999999.0,
        compress="deflate",
    ) as out:
        out.write(data.astype("float32"), 1)
    return dest


async def build_one(client: httpx.AsyncClient, name: str, aoi: AoiConfig, data_root: Path) -> str:
    out_dir = data_root / "derived" / name
    if await asyncio.to_thread(_is_cached, out_dir):
        return f"{name}: cached"
    bbox = _bbox(aoi)
    raw = data_root / "dem_fast" / f"{name}.tif"
    await _fetch_dem(client, bbox, raw)
    source = await asyncio.to_thread(
        _write_geotiff, raw, data_root / "dem_fast" / f"{name}_utm.tif", bbox
    )
    result = await build_terrain(source, out_dir, name, resolution_m=1.0)
    return f"{name}: {result.stack} valid={result.valid_fraction:.3f}"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="az_hires")
    parser.add_argument("--roles", default="train,validation,heldout,sample,city_test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--names", default="")
    args = parser.parse_args()
    cfg = await load_region(args.region)
    roles = {role.strip() for role in args.roles.split(",") if role.strip()}
    names = [name for name, aoi in cfg.aois.items() if aoi.role in roles]
    if args.names:
        wanted = {item.strip() for item in args.names.split(",") if item.strip()}
        names = [name for name in names if name in wanted]
    if args.limit:
        names = names[: args.limit]
    root = Path(cfg.data_root)

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:

        async def run(name: str) -> str:
            try:
                return await build_one(client, name, cfg.aois[name], root)
            except Exception as exc:  # ruff: ignore[blind-except] - batch continues
                return f"{name}: FAIL {exc}"

        for message in await gather_limited(names, run, limit=4):
            print(message, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
