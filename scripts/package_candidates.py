#!/usr/bin/env python
"""Merge per-tile triage into a field-ready candidate package."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIAGE = ROOT / "runs/statewide/triage"
OUT = ROOT / "runs/statewide"


def main() -> None:
    records = []
    for path in sorted(TRIAGE.glob("az_tile_*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    kept = [row for row in records if not row.get("field_rejected", True)]
    (OUT / "triage_all.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (OUT / "triage_keep.json").write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    features = [
        {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [row["center_lon"], row["center_lat"]],
            },
            "properties": {
                "tile": row["tile"],
                "naip_probability": row["naip_probability"],
                "orientation_contrast": row["orientation_contrast"],
                "ndvi": row["ndvi"],
            },
        }
        for row in kept
        if "center_lon" in row
    ]
    (OUT / "candidates_keep.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"all={len(records)} kept={len(kept)} geojson={len(features)}")


if __name__ == "__main__":
    main()
