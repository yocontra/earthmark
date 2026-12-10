#!/usr/bin/env python
"""Harvest native-scan windows as hard negatives in the scanner's own domain."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import rasterio  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.enums import Resampling  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.windows import Window  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.views import derive_views, resize_views  # ruff: ignore[module-import-not-at-top-of-file]

CACHE = Path(os.environ.get("EARTHMARK_TILE_CACHE", ROOT / "runs/statewide/cache"))
NAME = "az_tile_naip_test2"
CANDIDATES = ROOT / "runs/statewide" / f"{NAME}.json"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
OUT = ROOT / "runs/osm_sites/detector_dataset/negative"


def main() -> None:
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    rows = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    rows.sort(key=lambda row: -float(row["probability"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with (
        rasterio.open(CACHE / f"{NAME}.tif") as dem_ds,
        rasterio.open(CACHE / f"{NAME}_naip.tif") as naip_ds,
    ):
        for index, row in enumerate(rows[:30]):
            x, y = [int(v) for v in row["window"]]
            dem = dem_ds.read(1, window=Window(x, y, 300, 300)).astype(np.float32)  # ty: ignore[too-many-positional-arguments]
            dem[~np.isfinite(dem)] = float(np.nanmedian(dem))
            terrain = derive_views(dem, 1.0, fast=False)
            nx = round(x / dem_ds.width * naip_ds.width)
            ny = round(y / dem_ds.height * naip_ds.height)
            nw = max(2, round(300 / dem_ds.width * naip_ds.width))
            naip = naip_ds.read(
                out_shape=(4, 384, 384),
                window=Window(nx, ny, nw, nw),  # ty: ignore[too-many-positional-arguments]
                resampling=Resampling.bilinear,
            ).astype(np.float32)
            naip = np.clip(naip[:4] / 255.0, 0, 1)
            views = apply_instance_stats(
                np.concatenate([resize_views(terrain[:6], 384), naip], axis=0), stats
            )
            out = OUT / f"native_neg_{index:04d}.npz"
            np.savez_compressed(
                out,
                views=views.astype(np.float32),
                label=np.array([0], dtype=np.int64),
                bbox=np.zeros(4, dtype=np.float32),
            )
            print(f"[native-neg] {index} {x},{y}")
    (OUT.parent / "native_hard_negative_manifest.json").write_text(
        json.dumps({"source": NAME, "count": min(30, len(rows))}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
