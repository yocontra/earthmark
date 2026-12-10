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
    for row in kept:
        if "center_lon" in row:
            row["candidate_id"] = (
                f"{row['tile']}_{round(float(row['center_lon']) * 100000)}_"
                f"{round(float(row['center_lat']) * 100000)}"
            )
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
                "candidate_id": row["candidate_id"],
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
    import csv

    labels: dict[str, str] = {}
    audit_path = OUT / "candidate_audit.csv"
    if audit_path.is_file():
        with audit_path.open(encoding="utf-8") as handle:
            labels = {row["candidate_id"]: row["label"] for row in csv.DictReader(handle)}

    with audit_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "candidate_id",
                "tile",
                "center_lon",
                "center_lat",
                "naip_probability",
                "orientation_contrast",
                "ndvi",
                "bbox_west",
                "bbox_south",
                "bbox_east",
                "bbox_north",
                "label",
            ],
        )
        writer.writeheader()
        for row in kept:
            if "candidate_id" not in row:
                continue
            writer.writerow(
                {
                    "candidate_id": row["candidate_id"],
                    "tile": row["tile"],
                    "center_lon": row["center_lon"],
                    "center_lat": row["center_lat"],
                    "naip_probability": row["naip_probability"],
                    "orientation_contrast": row["orientation_contrast"],
                    "ndvi": row["ndvi"],
                    "bbox_west": float(row["bbox_lonlat"][0]),
                    "bbox_south": float(row["bbox_lonlat"][1]),
                    "bbox_east": float(row["bbox_lonlat"][2]),
                    "bbox_north": float(row["bbox_lonlat"][3]),
                    "label": labels.get(row["candidate_id"], ""),
                }
            )
    print(f"all={len(records)} kept={len(kept)} geojson={len(features)}")


if __name__ == "__main__":
    main()
