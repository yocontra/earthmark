#!/usr/bin/env python
# ruff: file-ignore[suspicious-url-open-usage]
"""Refetch the OSM archaeological positive crops used by the frontier models."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FETCH = ROOT / "runs/osm_sites/fetch_arch_ok.json"
DEM = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NAIP = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)


def _get(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(8):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "earthmark/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = bytes(response.read())
            if data.startswith((b"II*\x00", b"MM\x00*")):
                return data
            msg = f"not a TIFF ({len(data)} bytes): {data[:80]!r}"
            raise ValueError(msg)  # ruff: ignore[raise-within-try]
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last = exc
            time.sleep(min(20, 2 + attempt * 2))
    assert last is not None
    raise last


def _export(
    service: str, west: float, south: float, east: float, north: float, size: int, pixel: str
) -> bytes:
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326",
        "imageSR": "32612",
        "size": f"{size},{size}",
        "format": "tiff",
        "pixelType": pixel,
        "interpolation": "RSP_Nearest",
        "f": "image",
    }
    return _get(f"{service}?{urllib.parse.urlencode(params)}")


def _one(row: dict[str, Any], index: int, total: int) -> str:
    name = str(row["name"])
    dem_path = ROOT / "data_hires/derived" / name / "dem_1m.tif"
    naip_path = ROOT / "data_hires/sat_hi/naip" / name / "native_full_utm12.tif"
    meta_path = ROOT / "data_hires/annotation_crops" / f"{name}.json"
    if dem_path.is_file() and naip_path.is_file() and meta_path.is_file():
        return f"[skip] {name}"
    west, south, east, north = [float(v) for v in row["bounds_4326"]]
    lat, lon = float(row["lat"]), float(row["lon"])
    half_m = float(row.get("half_m", 150.0))
    meta = {
        "center_lat": lat,
        "center_lon": lon,
        "west": west,
        "south": south,
        "east": east,
        "north": north,
        "half_m": half_m,
        "size": [1000, 1000],
        "source": "osm_positive_refetch",
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    dem_path.parent.mkdir(parents=True, exist_ok=True)
    dem_path.write_bytes(_export(DEM, west, south, east, north, 320, "F32"))
    naip_path.parent.mkdir(parents=True, exist_ok=True)
    naip_path.write_bytes(_export(NAIP, west, south, east, north, 1000, "U8"))
    return f"[{index + 1}/{total}] {name}"


def main() -> None:
    rows = json.loads(FETCH.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(_one, row, index, len(rows)): row for index, row in enumerate(rows)}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:  # ruff: ignore[blind-except]
                print(f"failed {futures[future]['name']}: {exc}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
