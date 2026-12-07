#!/usr/bin/env python
"""Select sampling AOIs near clusters of public ruin-like site records.

The prior is simple: archaeological sites cluster. Offsets 300-600 m from
clusters of public pueblo/fort/enclosure records are more likely to contain
unrecorded satellite sites than empty desert. This only proposes sampling
locations; it makes no site claim.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[1]
OSM_PATH = ROOT / "data/reference/osm_arch_sites.json"
PUBLIC_PATH = ROOT / "data/sites/sites_public.geojson"
CROP_DIR = ROOT / "data_hires/annotation_crops"
OUT = ROOT / "runs/discovery/cluster_aois.json"
R_EARTH_M = 6_371_000.0
RUIN_TYPES = {
    "settlement",
    "ruins",
    "city",
    "fortification",
    "building",
    "cliff_dwelling",
    "pueblo_room_block",
    "hilltop_fort_or_wall",
    "circular_enclosure",
}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH_M * math.asin(min(1.0, math.sqrt(a)))


def _points() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in json.loads(OSM_PATH.read_text(encoding="utf-8")):
        tags = item.get("tags", {})
        if tags.get("archaeological_site") in RUIN_TYPES:
            records.append(
                {
                    "lat": float(item["lat"]),
                    "lon": float(item["lon"]),
                    "name": str(item.get("name") or "OSM archaeological site"),
                    "source": "osm",
                    "type": tags.get("archaeological_site"),
                }
            )
    frame = gpd.read_file(PUBLIC_PATH, engine="pyogrio").to_crs(4326)
    for _, row in frame.iterrows():
        if str(row.get("type")) not in RUIN_TYPES:
            continue
        point = row.geometry.centroid
        records.append(
            {
                "lat": float(point.y),
                "lon": float(point.x),
                "name": str(row.get("name") or row.get("site_id") or "public site"),
                "source": str(row.get("source", "public")),
                "type": str(row.get("type")),
            }
        )
    return records


def _crop_centers() -> list[tuple[float, float]]:
    centers = []
    for path in CROP_DIR.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            centers.append((float(meta["center_lat"]), float(meta["center_lon"])))
        except KeyError, TypeError, ValueError:
            continue
    return centers


def _offset(lat: float, lon: float, distance_m: float, bearing_deg: float) -> tuple[float, float]:
    bearing = math.radians(bearing_deg)
    dlat = distance_m * math.cos(bearing) / 111_320.0
    dlon = distance_m * math.sin(bearing) / (111_320.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-aois", type=int, default=30)
    parser.add_argument("--eps-m", type=float, default=3000.0)
    parser.add_argument("--min-points", type=int, default=2)
    parser.add_argument("--offsets-m", default="350,550,750")
    parser.add_argument("--per-cluster", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    points = _points()
    crops = _crop_centers()
    if not points:
        msg = "no ruin-like public points found"
        raise SystemExit(msg)
    coords = np.radians(np.array([[point["lat"], point["lon"]] for point in points]))
    labels = DBSCAN(
        eps=args.eps_m / R_EARTH_M, min_samples=args.min_points, metric="haversine"
    ).fit_predict(coords)
    clusters: list[dict[str, Any]] = []
    for label in sorted(label for label in set(labels) if label >= 0):
        members = [point for point, value in zip(points, labels, strict=True) if value == label]
        lat = float(np.mean([member["lat"] for member in members]))
        lon = float(np.mean([member["lon"] for member in members]))
        clusters.append({"lat": lat, "lon": lon, "members": members, "count": len(members)})
    clusters.sort(key=lambda item: (-item["count"], item["lat"]))
    selected: list[dict[str, Any]] = []
    offsets = [float(item) for item in args.offsets_m.split(",") if item.strip()]
    for cluster_index, cluster in enumerate(clusters):
        if len(selected) >= args.max_aois:
            break
        selected_here = 0
        for offset_m in offsets:
            for bearing in (0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0):
                lat, lon = _offset(cluster["lat"], cluster["lon"], offset_m, bearing)
                if not (31.2 <= lat <= 37.1 and -114.9 <= lon <= -109.0):
                    continue
                if any(_haversine_m(lat, lon, c[0], c[1]) < 300.0 for c in crops):
                    continue
                if any(_haversine_m(lat, lon, p["lat"], p["lon"]) < 180.0 for p in points):
                    continue
                if any(_haversine_m(lat, lon, row["lat"], row["lon"]) < 800.0 for row in selected):
                    continue
                name = f"cluster_{cluster_index:02d}_{lat:.3f}_m{abs(lon):.3f}".replace(".", "_")
                selected.append(
                    {
                        "name": name,
                        "lat": round(lat, 6),
                        "lon": round(lon, 6),
                        "bearing_deg": bearing,
                        "offset_m": offset_m,
                        "cluster_size": cluster["count"],
                        "nearest_known_m": round(
                            min(_haversine_m(lat, lon, p["lat"], p["lon"]) for p in points), 1
                        ),
                        "note": (
                            "sampling AOI near public ruin-like records; land status not checked"
                        ),
                    }
                )
                selected_here += 1
                break
            if selected_here >= args.per_cluster or len(selected) >= args.max_aois:
                break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ruin-like points={len(points)} clusters={len(clusters)} selected={len(selected)}")
    for row in selected:
        print(f"{row['name']} {row['lat']:.5f},{row['lon']:.5f} cluster={row['cluster_size']}")


if __name__ == "__main__":
    main()
