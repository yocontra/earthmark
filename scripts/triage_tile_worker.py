#!/usr/bin/env python
# ruff: file-ignore[import-private-name]
"""Automated per-tile candidate triage with the NAIP field gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # ruff: ignore[module-import-not-at-top-of-file]

from train_site_detector import _model  # ruff: ignore[module-import-not-at-top-of-file]
from triage_candidates import (  # ruff: ignore[module-import-not-at-top-of-file]
    STATS,
    _bbox_around,
    _view,
)

TILES = ROOT / "runs/statewide"
MODEL = ROOT / "runs/osm_sites/site_detector.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=TILES / "triage")
    parser.add_argument("--min-probability", type=float, default=0.9)
    parser.add_argument("--max-orientation", type=float, default=1.8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    device = torch.device("cpu")
    model = _model().to(device)
    checkpoint = torch.load(MODEL, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    paths = sorted(TILES.glob("az_tile_*.json"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths):
        if index % args.shards != args.shard:
            continue
        out = args.out_dir / path.name
        if out.is_file() and not args.force:
            try:
                existing = json.loads(out.read_text(encoding="utf-8"))
            except OSError, json.JSONDecodeError:
                existing = None
            if isinstance(existing, list) and not any(
                isinstance(row, dict) and "error" in row for row in existing
            ):
                continue
        candidates = json.loads(path.read_text(encoding="utf-8"))
        candidates.sort(key=lambda row: -float(row["probability"]))
        records: list[dict[str, object]] = []
        seen: set[tuple[int, int]] = set()
        for candidate in candidates[: args.top]:
            lon0, lat0, lon1, lat1 = [float(v) for v in candidate["bbox_lonlat"]]
            lon, lat = (lon0 + lon1) / 2, (lat0 + lat1) / 2
            key = (round(lat * 2000), round(lon * 2000))
            if key in seen:
                continue
            seen.add(key)
            try:
                probability, box, orientation, ndvi = _view(
                    _bbox_around(lon, lat, 150.0),
                    device=device,
                    model=model,
                    stats=stats,
                )
            except Exception as exc:  # ruff: ignore[blind-except]
                records.append(
                    {
                        "tile": path.stem,
                        "error": type(exc).__name__,
                        "center_lon": lon,
                        "center_lat": lat,
                    }
                )
                continue
            rejected = probability < args.min_probability or orientation > args.max_orientation
            records.append(
                {
                    "tile": path.stem,
                    "source_probability": float(candidate["probability"]),
                    "naip_probability": round(probability, 6),
                    "naip_bbox": box,
                    "orientation_contrast": round(orientation, 4),
                    "ndvi": round(ndvi, 4),
                    "center_lon": lon,
                    "center_lat": lat,
                    "bbox_lonlat": candidate["bbox_lonlat"],
                    "field_rejected": bool(rejected),
                }
            )
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(f"{path.stem} {len(records)} candidates", flush=True)


if __name__ == "__main__":
    main()
