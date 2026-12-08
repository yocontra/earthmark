#!/usr/bin/env python
"""Build full-300 m positive/negative tiles for the site detector."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    build_crop_views,
    build_naip_bands,
    crop_meta,
    geometry_mask,
    projected_bounds,
)
from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]

SIZE = 384
LABELS = ROOT / "runs/osm_sites/labels_arch.geojson"
FETCH = ROOT / "runs/osm_sites/fetch_arch_ok.json"
NEG = ROOT / "runs/discovery/cluster_fetch_100.json"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
OUT = ROOT / "runs/osm_sites/detector_dataset"


def _views(crop: str, stats: dict[str, Any]) -> np.ndarray:
    meta = crop_meta(ROOT, crop)
    bounds = projected_bounds(meta)
    terrain, _ = build_crop_views(ROOT, crop, out_px=SIZE, fast=False)
    naip = build_naip_bands(ROOT, crop, bounds, size=SIZE)
    return apply_instance_stats(np.concatenate([terrain[:6], naip], axis=0), stats)


def _bbox(feature: dict[str, Any], crop: str) -> np.ndarray:
    meta = crop_meta(ROOT, crop)
    from shapely.geometry import shape

    mask = geometry_mask(shape(feature["geometry"]), meta, size=SIZE) > 0
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros(4, dtype=np.float32)
    return np.array(
        [xs.min() / SIZE, ys.min() / SIZE, (xs.max() + 1) / SIZE, (ys.max() + 1) / SIZE],
        dtype=np.float32,
    )


def main() -> None:
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    fetch = {r["name"] for r in json.loads(FETCH.read_text(encoding="utf-8")) if r.get("dem")}
    labels = {
        f["properties"]["crop"]: f
        for f in json.loads(LABELS.read_text(encoding="utf-8"))["features"]
    }
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for crop in sorted(fetch):
        feature = labels.get(crop)
        if feature is None:
            continue
        try:
            views = _views(crop, stats)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        bbox = _bbox(feature, crop)
        out = OUT / "positive" / f"{crop}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, views=views.astype(np.float32), label=np.array([1], dtype=np.int64), bbox=bbox
        )
        records.append({"crop": crop, "label": 1, "bbox": bbox.tolist(), "path": str(out)})
        print(f"[pos] {crop}")
    for row in json.loads(NEG.read_text(encoding="utf-8")):
        crop = row["name"]
        if not row.get("dem"):
            continue
        try:
            views = _views(crop, stats)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        out = OUT / "negative" / f"{crop}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            label=np.array([0], dtype=np.int64),
            bbox=np.zeros(4, dtype=np.float32),
        )
        records.append({"crop": crop, "label": 0, "path": str(out)})
        print(f"[neg] {crop}")
    (OUT.parent / "detector_manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("wrote", len(records))


if __name__ == "__main__":
    main()
