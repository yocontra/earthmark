#!/usr/bin/env python3
"""Fetch a metric-square NAIP crop and write its lon/lat bounds beside it."""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

SERVICE = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
USER_AGENT = "earthmark/0.1"


def crop(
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
    query = urllib.parse.urlencode(
        {
            "bbox": f"{west},{south},{east},{north}",
            "bboxSR": "4326",
            "imageSR": "4326",
            "size": f"{size},{size}",
            "format": "png32",
            "adjustAspectRatio": "false",
            "f": "image",
        }
    )
    request = urllib.request.Request(  # ruff: ignore[suspicious-url-open-usage] - fixed https host
        f"{SERVICE}?{query}", headers={"User-Agent": USER_AGENT}
    )
    data = urllib.request.urlopen(request, timeout=180).read()  # ruff: ignore[suspicious-url-open-usage]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    with Image.open(out) as image:
        meta = {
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
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--half-m", type=float, default=60.0)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    meta = crop(args.lat, args.lon, half_m=args.half_m, size=args.size, out=args.out)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
