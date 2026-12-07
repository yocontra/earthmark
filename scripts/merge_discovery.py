#!/usr/bin/env python
"""Merge Arizona site candidates, flag known sites, and write a review packet.

Inputs are the screening parts from ``scripts/discover_sites.py`` and the
known-site index from the discovery swarm. Outputs are candidates only; no
record here is a confirmed site.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EARTH_M = 6_371_000.0


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_M * math.asin(min(1.0, math.sqrt(a)))


def _nearest(
    lat: float,
    lon: float,
    known: list[dict[str, Any]],
    *,
    max_m: float,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for site in known:
        try:
            distance = _haversine_m(lat, lon, float(site["lat"]), float(site["lon"]))
        except KeyError, TypeError, ValueError:
            continue
        if distance <= max_m and (best is None or distance < best["distance_m"]):
            best = {**site, "distance_m": round(distance, 1)}
    return best


def _dedupe(candidates: list[dict[str, Any]], *, radius_m: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda row: -float(row.get("score", 0.0))):
        duplicate = None
        for existing in kept:
            if (
                _haversine_m(
                    float(candidate["center_lat"]),
                    float(candidate["center_lon"]),
                    float(existing["center_lat"]),
                    float(existing["center_lon"]),
                )
                <= radius_m
            ):
                duplicate = existing
                break
        if duplicate is None:
            candidate["crops"] = [candidate["crop"]]
            kept.append(candidate)
        else:
            duplicate.setdefault("crops", [duplicate["crop"]])
            if candidate["crop"] not in duplicate["crops"]:
                duplicate["crops"].append(candidate["crop"])
            duplicate["merged_duplicates"] = int(duplicate.get("merged_duplicates", 0)) + 1
    return kept


def _geojson(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    features = []
    for row in candidates:
        lon0, lat0, lon1, lat1 = row["bbox_lonlat"]
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [lon0, lat0],
                            [lon1, lat0],
                            [lon1, lat1],
                            [lon0, lat1],
                            [lon0, lat0],
                        ]
                    ],
                },
                "properties": {
                    "candidate_id": row["candidate_id"],
                    "crop": row["crop"],
                    "score": row["score"],
                    "mean_fg": row["mean_fg"],
                    "area_px": row["area_px"],
                    "known": row.get("known_name", ""),
                    "known_source": row.get("known_source", ""),
                    "known_distance_m": row.get("known_distance_m"),
                    "status": "candidate_for_field_review",
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--known", type=Path, default=ROOT / "runs/discovery/known_sites.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "runs/discovery/az_candidates.md")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs/discovery/az_candidates.json")
    parser.add_argument(
        "--out-geojson", type=Path, default=ROOT / "runs/discovery/az_candidates.geojson"
    )
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--min-plausibility", type=float, default=0.0)
    parser.add_argument("--known-radius-m", type=float, default=250.0)
    parser.add_argument("--dedupe-m", type=float, default=120.0)
    parser.add_argument("--top", type=int, default=100)
    args = parser.parse_args()

    candidates: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for part in args.parts:
        for row in _read_json(Path(part)):
            if "error" in row:
                errors.append(row)
            else:
                candidates.append(row)
    known = _read_json(args.known) if args.known.is_file() else []
    feature_records = (
        _read_json(args.features) if args.features is not None and args.features.is_file() else []
    )
    plausibility = {
        str(row["crop"]): float(row.get("plausibility", 0.0))
        for row in feature_records
        if isinstance(row, dict) and "crop" in row
    }
    for row in candidates:
        match = _nearest(
            float(row["center_lat"]),
            float(row["center_lon"]),
            known,
            max_m=args.known_radius_m,
        )
        if match is not None:
            row["known_name"] = str(match.get("name", ""))
            row["known_source"] = str(match.get("source", ""))
            row["known_type"] = str(match.get("type", ""))
            row["known_distance_m"] = match["distance_m"]
        else:
            row["known_name"] = ""
            row["known_source"] = ""
            row["known_type"] = ""
            row["known_distance_m"] = None
        source = str(row.get("source", ""))
        row["input_quality"] = (
            "annotation_png_fallback" if "annotation_crops" in source else "terrain_dem"
        )
        row["plausibility"] = plausibility.get(str(row.get("crop", "")), 0.0)
        known_source = str(row.get("known_source", ""))
        if not row["known_name"]:
            row["novelty"] = "unmatched_known_index"
            row["known_kind"] = ""
        elif known_source == "provisional":
            row["novelty"] = "provisional_label_only"
            row["known_kind"] = "provisional_label"
        elif known_source in {"sample", "heldout"}:
            row["novelty"] = "test_or_heldout_label"
            row["known_kind"] = "test_or_heldout_label"
        else:
            row["novelty"] = "known_site"
            row["known_kind"] = "registry_hit"
    deduped = _dedupe(candidates, radius_m=args.dedupe_m)
    novelty_order = {
        "unmatched_known_index": 0,
        "provisional_label_only": 1,
        "test_or_heldout_label": 2,
        "known_site": 3,
    }
    deduped.sort(
        key=lambda row: (
            novelty_order.get(str(row["novelty"]), 9),
            1 if row.get("input_quality") == "annotation_png_fallback" else 0,
            -float(row.get("plausibility", 0.0)),
            -float(row.get("score", 0.0)),
        )
    )
    for index, row in enumerate(deduped, start=1):
        row["candidate_id"] = f"az-cand-{index:04d}"
        row["rank"] = index
    top = deduped[: args.top]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(
            {
                "status": "candidates_for_field_review",
                "note": (
                    "Not confirmed discoveries. Known-site index is incomplete; "
                    "absence from it is not evidence of a new site. Verify on the "
                    "ground and clear publication with the appropriate tribe/SHPO."
                ),
                "candidates": top,
                "all_candidate_count": len(deduped),
                "processed_record_count": len(candidates),
                "errors": errors,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    args.out_geojson.write_text(
        json.dumps(_geojson(top), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Arizona ruin-site candidates for field verification",
        "",
        (
            "**Candidates, not confirmed sites.** The known-site index is incomplete; "
            "absence from it is not evidence of a new site. Verify each location in "
            "person and clear publication with the appropriate tribe/SHPO before release."
        ),
        "",
        f"- Screening records: {len(candidates)}",
        f"- Deduplicated candidates: {len(deduped)}",
        f"- Showing: {len(top)}",
        f"- Known-site radius: {args.known_radius_m:.0f} m",
        "",
        "## Unmatched candidates",
        "",
        (
            "These do not match the current known-site index. That is **not** proof of "
            "a new site; the index is incomplete and many archaeological records are "
            "restricted."
        ),
        "",
        (
            "| rank | crop | center lat, lon | bbox deg | plaus | score | mean fg | area px | "
            "components | input | image |"
        ),
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    table_rows = [
        row
        for row in top
        if row["novelty"] == "unmatched_known_index"
        and float(row.get("plausibility", 0.0)) >= args.min_plausibility
    ]
    if not table_rows:
        lines.append("| - | - | no unmatched candidates | - | - | - | - | - | - | - |")
    for row in table_rows:
        bbox = ", ".join(f"{value:.5f}" for value in row["bbox_lonlat"])
        image = row.get("image") or ""
        image_link = f"[png]({Path(image).name})" if image else ""
        lines.append(
            f"| {row['rank']} | {', '.join(row.get('crops', [row['crop']]))} | "
            f"{row['center_lat']:.5f}, {row['center_lon']:.5f} | {bbox} | "
            f"{float(row.get('plausibility', 0.0)):.3f} | {row['score']:.2f} | "
            f"{row['mean_fg']:.3f} | {row['area_px']} | "
            f"{row['components']} | {row['input_quality']} | {image_link} |"
        )
    lines += [
        "",
        "## Known-site controls and provisional/test labels",
        "",
        (
            "A hit here means the candidate overlaps an existing public record, a test "
            "or held-out label, or an AI provisional label. These are controls, not new "
            "sites."
        ),
        "",
        "| rank | crop | center lat, lon | plaus | score | known match | kind | input | image |",
        "|---:|---|---|---:|---:|---|---|---|---|",
    ]
    for row in top:
        if row["novelty"] == "unmatched_known_index":
            continue
        known_text = (
            f"{row['known_name']} ({row['known_source']}, {row['known_distance_m']} m)"
            if row["known_name"]
            else "none in index"
        )
        image = row.get("image") or ""
        image_link = f"[png]({Path(image).name})" if image else ""
        lines.append(
            f"| {row['rank']} | {', '.join(row.get('crops', [row['crop']]))} | "
            f"{row['center_lat']:.5f}, {row['center_lon']:.5f} | "
            f"{float(row.get('plausibility', 0.0)):.3f} | {row['score']:.2f} | "
            f"{known_text} | {row['known_kind']} | {row['input_quality']} | {image_link} |"
        )
    lines += [
        "",
        "## Files",
        "",
        "- `runs/discovery/az_candidates.geojson`: bbox polygons for GIS review.",
        "- `runs/discovery/az_candidates.json`: full scores and provenance.",
        "- `runs/discovery/images/`: annotated crop images.",
        "",
        "## Method and limits",
        "",
        (
            "A candidate with `known match = none in index` is unregistered in the "
            "current index only. It is not a discovery claim."
        ),
        "",
    ]
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(top)} ranked candidates to {args.out_md}")
    print(f"geojson: {args.out_geojson}")
    print(f"errors: {len(errors)}")


if __name__ == "__main__":
    main()
