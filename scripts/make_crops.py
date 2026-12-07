#!/usr/bin/env python3
"""Fetch a metric-square NAIP crop and write its lon/lat bounds beside it."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from earthmark.net import get_bytes, make_client

if TYPE_CHECKING:
    import httpx

SERVICE = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
USER_AGENT = "earthmark/0.1"


def _meta_for(
    out: Path,
    lat: float,
    lon: float,
    bounds: tuple[float, float, float, float],
    half_m: float,
) -> dict[str, object]:
    west, south, east, north = bounds
    with Image.open(out) as image:
        return {
            "center_lat": lat,
            "center_lon": lon,
            "west": west,
            "south": south,
            "east": east,
            "north": north,
            "half_m": half_m,
            "size": image.size,
            "source": "USGSNAIPImagery",
            "aspect_preserved": True,
        }


async def crop(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    *,
    half_m: float,
    size: int,
    out: Path,
) -> dict[str, object]:
    hlat = half_m / 111_320.0
    hlon = half_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    west, south, east, north = lon - hlon, lat - hlat, lon + hlon, lat + hlat
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{size},{size}",
        "format": "png32",
        "adjustAspectRatio": "false",
        "f": "image",
    }
    data, _ = await get_bytes(client, SERVICE, params=params, retries=3, read_timeout=180.0)
    await asyncio.to_thread(out.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out.write_bytes, data)
    meta = await asyncio.to_thread(_meta_for, out, lat, lon, (west, south, east, north), half_m)
    await asyncio.to_thread(
        out.with_suffix(".json").write_text,
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--half-m", type=float, default=60.0)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    async with make_client(headers={"User-Agent": USER_AGENT}) as client:
        meta = await crop(
            client, args.lat, args.lon, half_m=args.half_m, size=args.size, out=args.out
        )
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
