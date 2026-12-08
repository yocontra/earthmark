#!/usr/bin/env python
"""Turn high-scoring native-tile candidates into hard-negative detector tiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.views import derive_views, resize_views  # ruff: ignore[module-import-not-at-top-of-file]
from triage_candidates import DEM, NAIP, _bbox_around, _fetch_tiff  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]

STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
TRIAGE = ROOT / "runs/statewide/triage.json"
OUT = ROOT / "runs/osm_sites/detector_dataset/negative"


def _views(bbox: tuple[float, float, float, float], stats: dict[str, object]) -> np.ndarray:
    dem = _fetch_tiff(DEM, bbox, pixel="F32")[0]
    dem[~np.isfinite(dem)] = float(np.nanmedian(dem))
    terrain = derive_views(dem, 300.0 / 512.0, fast=False)
    naip = _fetch_tiff(NAIP, bbox, pixel="U8")
    if naip.shape[0] == 3:
        naip = np.concatenate([naip, naip.mean(axis=0, keepdims=True)], axis=0)
    naip = naip[:4] / 255.0
    return apply_instance_stats(
        np.concatenate([resize_views(terrain[:6], 384), resize_views(naip, 384)], axis=0), stats
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--triage", type=Path, default=TRIAGE)
    args = parser.parse_args()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    candidates = json.loads(args.triage.read_text(encoding="utf-8"))[: args.top]
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for index, candidate in enumerate(candidates):
        lon, lat = float(candidate["center_lon"]), float(candidate["center_lat"])
        name = f"scan_neg_{index:04d}"
        out = OUT / f"{name}.npz"
        try:
            views = _views(_bbox_around(lon, lat, 150.0), stats)
        except Exception as exc:  # ruff: ignore[blind-except]
            print(f"failed {name}: {exc}")
            continue
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            label=np.array([0], dtype=np.int64),
            bbox=np.zeros(4, dtype=np.float32),
        )
        records.append({"name": name, "lon": lon, "lat": lat, "path": str(out)})
        print(f"[neg] {name} {lon:.5f},{lat:.5f}")
    (OUT.parent / "hard_negative_manifest.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
