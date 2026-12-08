#!/usr/bin/env python
"""Build site-presence crops for OSM archaeological sites and negatives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
from shapely.geometry import shape  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    build_bounds_views,
    build_naip_bands,
    crop_meta,
    projected_bounds,
)
from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]

LABELS = ROOT / "runs/osm_sites/labels_arch.geojson"
FETCH = ROOT / "runs/osm_sites/fetch_arch.json"
CLUSTER_FETCH = ROOT / "runs/discovery/cluster_fetch_100.json"
BLIND_FETCH = ROOT / "runs/discovery/blindspot_fetch.json"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
OUT = ROOT / "runs/osm_sites/presence"
SIZE = 256
HALF_M = 64.0


def _crop_views(crop: str, stats: dict[str, Any]) -> np.ndarray:
    meta = crop_meta(ROOT, crop)
    west, south, east, north = projected_bounds(meta)
    cx, cy = (west + east) / 2, (south + north) / 2
    bounds = (cx - HALF_M, cy - HALF_M, cx + HALF_M, cy + HALF_M)
    terrain, _ = build_bounds_views(ROOT, crop, bounds, out_px=SIZE, fast=False)
    naip = build_naip_bands(ROOT, crop, bounds, size=SIZE)
    return apply_instance_stats(np.concatenate([terrain[:6], naip], axis=0), stats)


def _negatives() -> list[str]:
    names: list[str] = []
    for path in (CLUSTER_FETCH, BLIND_FETCH):
        if path.is_file():
            names += [
                row["name"]
                for row in json.loads(path.read_text(encoding="utf-8"))
                if row.get("dem")
            ]
    return names


def _bbox(crop: str, geometry: Any) -> np.ndarray:
    from pyproj import Transformer
    from shapely.ops import transform

    meta = crop_meta(ROOT, crop)
    west, south, east, north = projected_bounds(meta)
    cx, cy = (west + east) / 2, (south + north) / 2
    left, top = cx - HALF_M, cy + HALF_M
    projected = transform(
        Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True).transform,
        shape(geometry),
    )
    minx, miny, maxx, maxy = projected.bounds
    x0 = (minx - left) / (2 * HALF_M) * SIZE
    x1 = (maxx - left) / (2 * HALF_M) * SIZE
    y0 = (top - maxy) / (2 * HALF_M) * SIZE
    y1 = (top - miny) / (2 * HALF_M) * SIZE
    return np.clip(np.array([x0, y0, x1, y1], dtype=np.float32) / SIZE, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    global SIZE  # ruff: ignore[global-statement]
    SIZE = args.size
    out_root = args.out
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    fetch = {row["name"] for row in json.loads(FETCH.read_text(encoding="utf-8")) if row.get("dem")}
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["features"]
    records: list[dict[str, Any]] = []
    out_root.mkdir(parents=True, exist_ok=True)
    for feature in labels:
        crop = str(feature["properties"]["crop"])
        if crop not in fetch:
            continue
        try:
            views = _crop_views(crop, stats)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        out = out_root / "positive" / f"{crop}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        bbox = _bbox(crop, feature["geometry"])
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            label=np.array([1], dtype=np.int64),
            bbox=bbox,
        )
        records.append({"crop": crop, "label": 1, "path": str(out)})
        print(f"[pos] {crop}")
    for crop in _negatives():
        try:
            views = _crop_views(crop, stats)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        out = out_root / "negative" / f"{crop}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            label=np.array([0], dtype=np.int64),
            bbox=np.zeros((4,), dtype=np.float32),
        )
        records.append({"crop": crop, "label": 0, "path": str(out)})
        print(f"[neg] {crop}")
    (out_root.parent / "presence_manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("wrote", len(records))


if __name__ == "__main__":
    main()
