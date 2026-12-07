#!/usr/bin/env python
"""Build fixed-GSD tiles from OSM archaeological/ruin polygons."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # ruff: ignore[module-import-not-at-top-of-file]
import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    build_crop_views,
    build_naip_bands,
    crop_meta,
    geometry_mask,
    projected_bounds,
)
from earthmark.frontier.instance_data import (  # ruff: ignore[module-import-not-at-top-of-file]
    INSTANCE_GSD_M,
    _targets,  # ruff: ignore[import-private-name]
    apply_instance_stats,
)

LABELS = ROOT / "runs/osm_sites/labels.geojson"
FETCH = ROOT / "runs/osm_sites/fetch.json"
OUT = ROOT / "data/frontier/raw/arizona/osm_site_tiles"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"


def main() -> None:
    labels = gpd.read_file(LABELS).to_crs(4326)
    fetch = json.loads(FETCH.read_text(encoding="utf-8"))
    ok = {row["name"] for row in fetch if row.get("dem")}
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in labels.itertuples():
        crop = str(row.crop)
        if crop not in ok:
            continue
        meta = crop_meta(ROOT, crop)
        bounds = projected_bounds(meta)
        width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
        size = max(256, min(1200, round(width / INSTANCE_GSD_M)))
        try:
            terrain, view_meta = build_crop_views(ROOT, crop, out_px=size, fast=False)
            naip = build_naip_bands(ROOT, crop, bounds, size=size)
        except (FileNotFoundError, ValueError) as exc:
            records.append({"crop": crop, "error": str(exc)})
            continue
        views = apply_instance_stats(np.concatenate([terrain[:6], naip], axis=0), stats)
        frame = gpd.GeoDataFrame({"crop": [crop]}, geometry=[row.geometry], crs="EPSG:4326")
        targets = _targets(
            frame,
            size=size,
            mask_for=lambda geometry, m=meta, n=size: geometry_mask(geometry, m, size=n),
        )
        if int(targets["fg"].sum()) == 0:
            records.append({"crop": crop, "skipped": "empty mask"})
            continue
        out = OUT / f"{crop}.npz"
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        records.append(
            {
                "crop": crop,
                "path": str(out),
                "shape": [size, size],
                "area_m2": float(row.area_m2),
                "positive_px": int(targets["fg"].sum()),
                "source": view_meta.get("source", ""),
            }
        )
        print(f"[ok] {crop}: {size}px fg={int(targets['fg'].sum())}")
    (OUT.parent / "osm_site_manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(records)} records to {OUT.parent / 'osm_site_manifest.json'}")


if __name__ == "__main__":
    main()
