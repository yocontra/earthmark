#!/usr/bin/env python
"""Ingest candidate audit labels as positive/negative detector tiles."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
from pyproj import Transformer  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.views import derive_views, resize_views  # ruff: ignore[module-import-not-at-top-of-file]
from triage_candidates import DEM, NAIP, _bbox_around, _fetch_tiff  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]

AUDIT = ROOT / "runs/statewide/candidate_audit.csv"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
DATA = ROOT / "runs/osm_sites/detector_dataset"
FALSE_LABELS = {"false_positive", "fp", "negative", "no"}
SITE_LABELS = {"site", "positive", "ruins", "yes"}


def _views(bbox: tuple[float, float, float, float], stats: dict[str, object]) -> np.ndarray:
    dem = _fetch_tiff(DEM, bbox, pixel="F32")[0]
    dem[~np.isfinite(dem)] = float(np.nanmedian(dem))
    terrain = derive_views(dem, 300.0 / 512.0, fast=False)
    naip = _fetch_tiff(NAIP, bbox, pixel="U8")
    if naip.shape[0] == 3:
        naip = np.concatenate([naip, naip.mean(axis=0, keepdims=True)], axis=0)
    return apply_instance_stats(
        np.concatenate(
            [
                resize_views(terrain[:6], 384),
                resize_views(np.clip(naip[:4] / 255.0, 0, 1), 384),
            ],
            axis=0,
        ),
        stats,
    )


def _site_box(row: dict[str, str], bbox: tuple[float, float, float, float]) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    west, south, east, north = bbox
    left, top = transformer.transform(west, north)
    right, bottom = transformer.transform(east, south)
    x0, y0 = transformer.transform(float(row["bbox_west"]), float(row["bbox_north"]))
    x1, y1 = transformer.transform(float(row["bbox_east"]), float(row["bbox_south"]))
    span = max(right - left, top - bottom, 1e-6)
    return np.clip(
        np.array(
            [(x0 - left) / span, (top - y0) / span, (x1 - left) / span, (top - y1) / span],
            dtype=np.float32,
        ),
        0.0,
        1.0,
    )


def main() -> None:
    if not AUDIT.is_file():
        msg = f"audit file missing: {AUDIT}"
        raise FileNotFoundError(msg)
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(AUDIT.open(encoding="utf-8")))
    counts = {"false_positive": 0, "site": 0, "skipped": 0}
    for row in rows:
        label = row.get("label", "").strip().lower()
        if label in FALSE_LABELS:
            target = DATA / "negative"
            prefix = "candidate_fp"
            label_value = 0
            counts["false_positive"] += 1
        elif label in SITE_LABELS:
            target = DATA / "positive"
            prefix = "candidate_site"
            label_value = 1
            counts["site"] += 1
        else:
            counts["skipped"] += 1
            continue
        target.mkdir(parents=True, exist_ok=True)
        center = (float(row["center_lon"]), float(row["center_lat"]))
        bbox = _bbox_around(center[0], center[1], 150.0)
        out = target / f"{prefix}_{row['candidate_id']}.npz"
        views = _views(bbox, stats)
        box = _site_box(row, bbox) if label_value else np.zeros(4, dtype=np.float32)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            label=np.array([label_value], dtype=np.int64),
            bbox=box,
        )
        print(f"{prefix} {row['candidate_id']}", flush=True)
    print(counts)


if __name__ == "__main__":
    main()
