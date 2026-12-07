#!/usr/bin/env python3
"""Fetch 1 m 3DEP DEM crops and render lidar local relief for annotation.

The elevation ImageServer is used instead of downloading full 1 km/10 km DEM
tiles: it returns a georeferenced 1 m UTM crop directly for the same extent as
each NAIP annotation crop.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import rasterio
from PIL import Image
from scipy import ndimage

from earthmark.net import gather_limited, get_bytes, make_client

if TYPE_CHECKING:
    import httpx

SERVICE = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
USER_AGENT = "earthmark/0.1"
LRM_SIGMA_M = 2.0
LRM_CLIP_M = 0.6
PERCENTILES = (2.0, 98.0)


def _decode_dem(data: bytes) -> tuple[np.ndarray, str]:
    with rasterio.open(io.BytesIO(data)) as ds:
        array = ds.read(1).astype(np.float32)
        crs = ds.crs.to_string() if ds.crs is not None else ""
        nodata = ds.nodata
    if nodata is not None:
        array = np.where(array == nodata, np.nan, array)
    return array, crs


async def _dem(
    client: httpx.AsyncClient, meta: dict[str, Any], size: int
) -> tuple[np.ndarray, str]:
    bbox = f"{meta['west']},{meta['south']},{meta['east']},{meta['north']}"
    params = {
        "bbox": bbox,
        "bboxSR": "4326",
        "imageSR": "26912",
        "size": f"{size},{size}",
        "format": "tiff",
        "pixelType": "F32",
        "f": "image",
    }
    data, _ = await get_bytes(client, SERVICE, params=params, retries=3, read_timeout=180.0)
    return await asyncio.to_thread(_decode_dem, data)


def _meters_per_pixel(meta: dict[str, Any], size: int) -> float:
    west, south, east, north = (float(str(meta[key])) for key in ("west", "south", "east", "north"))
    mid_lat = math.radians((south + north) / 2.0)
    width_m = (east - west) * 111_320.0 * math.cos(mid_lat)
    return width_m / size


def _render(dem: np.ndarray, crs: str, meta: dict[str, Any], size: int, out: Path) -> None:
    filled = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    mpp = _meters_per_pixel(meta, size)
    sigma_px = LRM_SIGMA_M / mpp
    lrm = np.clip(filled - ndimage.gaussian_filter(filled, sigma_px), -LRM_CLIP_M, LRM_CLIP_M)
    low, high = np.percentile(lrm, PERCENTILES)
    normalized = np.clip((lrm - low) / max(high - low, 1e-6), 0.0, 1.0)
    Image.fromarray((normalized * 255).astype(np.uint8)).resize(
        (1024, 1024), Image.Resampling.BILINEAR
    ).save(out)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                **meta,
                "lrm_sigma_m": LRM_SIGMA_M,
                "lrm_sigma_px": round(sigma_px, 3),
                "gsd_m": round(mpp, 4),
                "crs": crs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


async def render(client: httpx.AsyncClient, meta: dict[str, Any], size: int, out: Path) -> None:
    dem, crs = await _dem(client, meta, size)
    await asyncio.to_thread(_render, dem, crs, meta, size, out)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/lidar_crops"))
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    await asyncio.to_thread(args.out.mkdir, parents=True, exist_ok=True)
    meta_paths = sorted(args.crops.glob("*.json"))

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:

        async def build(meta_path: Path) -> str | None:
            out = args.out / f"{meta_path.stem}.png"
            if await asyncio.to_thread(out.exists):
                return None
            text = await asyncio.to_thread(meta_path.read_text, encoding="utf-8")
            meta = json.loads(text)
            try:
                await render(client, meta, args.size, out)
            except Exception as exc:  # ruff: ignore[blind-except] - batch continues on bad tiles
                return f"fail {meta_path.stem}: {exc}"
            return f"ok {out.name}"

        for message in await gather_limited(meta_paths, build, limit=4):
            if message is not None:
                print(message, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
