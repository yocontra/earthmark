#!/usr/bin/env python
# ruff: file-ignore[suspicious-url-open-usage]
"""Build all-zero negative-control tiles for small-structure training.

Positive-only training explains the model's high fg on natural terrain and
modern roofs. These tiles carry real terrain/NAIP but empty targets, so the
foreground, center and boundary heads learn to stay quiet off-site.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[1]
DEM_DIR = ROOT / "data_hires" / "derived"
NAIP_DIR = ROOT / "data_hires" / "sat_hi" / "naip"
CROP_DIR = ROOT / "data_hires" / "annotation_crops"
OUT_DIR = ROOT / "data/frontier/raw/arizona/instance_negatives"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
AZGEO = "https://azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer"
USGS = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
TRAIN_CROPS = (
    "neg_ag_east",
    "neg_grassland",
    "neg_military",
    "neg_modern_earthworks",
    "flag_urban",
    "mesa_urban",
)
VAL_CROPS = (
    "neg_forest_east",
    "neg_golf_reservoir",
    "neg_lava_east",
    "neg_mining",
)


def _http(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "earthmark-negatives/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return bytes(response.read())


def _ensure_meta(crop: str) -> dict[str, Any]:
    path = CROP_DIR / f"{crop}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    with rasterio.open(DEM_DIR / crop / "dem_1m.tif") as dataset:
        bounds = transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds, densify_pts=21)
    west, south, east, north = bounds
    center_lon = (west + east) / 2
    center_lat = (south + north) / 2
    half_m = 150.0
    half_lat = half_m / 111_320.0
    half_lon = half_m / (111_320.0 * math.cos(math.radians(center_lat)))
    meta = {
        "center_lat": center_lat,
        "center_lon": center_lon,
        "west": center_lon - half_lon,
        "south": center_lat - half_lat,
        "east": center_lon + half_lon,
        "north": center_lat + half_lat,
        "half_m": half_m,
        "size": [1024, 1024],
        "source": "negative_control",
    }
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _ensure_naip(crop: str) -> str:
    out = NAIP_DIR / crop / "native_full_utm12.tif"
    if out.is_file():
        return str(out)
    meta = _ensure_meta(crop)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    xs: list[float] = []
    ys: list[float] = []
    for lon, lat in (
        (meta["west"], meta["south"]),
        (meta["west"], meta["north"]),
        (meta["east"], meta["south"]),
        (meta["east"], meta["north"]),
    ):
        x, y = transformer.transform(lon, lat)
        xs.append(x)
        ys.append(y)
    west, east, south, north = min(xs), max(xs), min(ys), max(ys)
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": 32612,
        "imageSR": 32612,
        "size": f"{math.ceil((east - west) / 0.3)},{math.ceil((north - south) / 0.3)}",
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_Nearest",
        "f": "image",
    }
    raw: bytes | None = None
    last: Exception | None = None
    for service in (AZGEO, USGS):
        try:
            raw = _http(f"{service}/exportImage?{urllib.parse.urlencode(params)}")
            if raw.startswith((b"II*\x00", b"MM\x00*")):
                break
        except Exception as exc:  # ruff: ignore[blind-except]
            last = exc
    if raw is None or not raw.startswith((b"II*\x00", b"MM\x00*")):
        msg = f"NAIP export failed for {crop}: {last}"
        raise RuntimeError(msg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    with rasterio.open(out) as dataset:
        rgb = np.transpose(dataset.read([1, 2, 3]), (1, 2, 0)).astype(np.float32)
        if rgb.max() > 1.5:
            rgb /= 255.0
        bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(CROP_DIR / f"{crop}.png"), bgr)
    return str(out)


def _build(crop: str, out_dir: Path, stats: dict[str, Any]) -> dict[str, Any]:
    from earthmark.frontier.crops import (
        build_crop_views,
        build_naip_bands,
        crop_meta,
        projected_bounds,
    )
    from earthmark.frontier.instance_data import INSTANCE_GSD_M, apply_instance_stats

    _ensure_meta(crop)
    _ensure_naip(crop)
    meta = crop_meta(ROOT, crop)
    if meta is None:
        msg = f"missing meta for {crop}"
        raise FileNotFoundError(msg)
    bounds = projected_bounds(meta)
    width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    size = max(256, min(1024, round(width / INSTANCE_GSD_M)))
    terrain, view_meta = build_crop_views(ROOT, crop, out_px=size, fast=False)
    naip = build_naip_bands(ROOT, crop, bounds, size=size)
    views = np.concatenate([terrain[:6], naip], axis=0)
    views = apply_instance_stats(views, stats)
    zeros = np.zeros((size, size), dtype=np.float32)
    out = out_dir / f"{crop}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        views=views.astype(np.float32),
        fg=zeros,
        dist=np.ones_like(zeros),
        center=zeros,
        boundary=zeros,
        instance_ids=zeros.astype(np.int32),
    )
    return {
        "crop": crop,
        "path": str(out),
        "shape": [size, size],
        "source": view_meta.get("source", ""),
        "valid_pixels": int(np.isfinite(views).all(axis=0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    groups = {
        "train": TRAIN_CROPS if args.split in {"train", "all"} else (),
        "val": VAL_CROPS if args.split in {"val", "all"} else (),
    }
    manifest: list[dict[str, Any]] = []
    for split, crops in groups.items():
        for crop in crops:
            try:
                record = _build(crop, args.out / split, stats)
                record["split"] = split
                manifest.append(record)
                print(f"[ok] {split}/{crop}: {record['shape']} {record['source']}")
            except Exception as exc:  # ruff: ignore[blind-except]
                manifest.append(
                    {"crop": crop, "split": split, "error": f"{type(exc).__name__}: {exc}"}
                )
                print(f"[error] {split}/{crop}: {type(exc).__name__}: {exc}")
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
