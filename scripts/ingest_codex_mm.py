#!/usr/bin/env python3
"""Ingest reviewed multimodal Codex proposals into a georeferenced GeoPackage."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import yaml
from shapely.geometry import MultiPolygon, Polygon

MIN_RING_POINTS = 3
MIN_AREA_M2 = 1.5
MAX_AREA_M2 = 3000.0
CIRCULARITY_MIN = 0.35
WALL_ASPECT_MIN = 3.0
SIMPLIFY_M = 0.25


def _ring(ring: list[list[float]], meta: dict[str, Any]) -> list[tuple[float, float]]:
    size = int(meta["size"][0])
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    return [
        (
            west + (float(x) / size) * (east - west),
            north - (float(y) / size) * (north - south),
        )
        for x, y in ring
    ]


def _geometry(feature: dict[str, Any], meta: dict[str, Any]) -> Polygon | MultiPolygon | None:
    geom = feature.get("geometry")
    if not isinstance(geom, dict):
        return None
    coords = geom.get("coordinates")
    kind = geom.get("type")
    if kind == "Polygon" and isinstance(coords, list):
        rings = [_ring(ring, meta) for ring in coords if len(ring) >= MIN_RING_POINTS]
        return Polygon(rings[0], rings[1:]) if rings else None
    if kind == "MultiPolygon" and isinstance(coords, list):
        polygons = []
        for poly in coords:
            rings = [_ring(ring, meta) for ring in poly if len(ring) >= MIN_RING_POINTS]
            if rings:
                polygons.append(Polygon(rings[0], rings[1:]))
        return MultiPolygon(polygons) if polygons else None
    return None


def _role(aois: dict[str, Any], stem: str) -> str:
    """Resolve a crop stem to an AOI role, mapping sub-crops to their parent AOI."""
    entry = aois.get(stem) or aois.get(re.sub(r"_s\d+$", "", stem)) or {}
    return str(entry.get("role", ""))


def _classify(geometry: Polygon | MultiPolygon) -> str:
    projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs("EPSG:26912").iloc[0]
    area = float(projected.area)
    perimeter = float(projected.length)
    if perimeter <= 0.0:
        return "unknown"
    circularity = 4.0 * math.pi * area / (perimeter * perimeter)
    minx, miny, maxx, maxy = projected.bounds
    aspect = max(maxx - minx, maxy - miny) / max(min(maxx - minx, maxy - miny), 0.1)
    if circularity >= CIRCULARITY_MIN:
        return "circular"
    if aspect >= WALL_ASPECT_MIN:
        return "wall"
    return "rectangular"


def ingest(
    labels_root: Path,
    crops_root: Path,
    config: Path,
    out_gpkg: Path,
) -> int:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for stem_dir in sorted(labels_root.iterdir()):
        if not stem_dir.is_dir():
            continue
        stem = stem_dir.name
        role = _role(cfg["aois"], stem)
        if role not in {"sample", "train", "validation", "heldout"}:
            continue
        proposal_path = stem_dir / "proposal.json"
        review_path = stem_dir / "review.json"
        meta_path = crops_root / f"{stem}.json"
        if not proposal_path.exists() or not meta_path.exists():
            continue
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        review = (
            json.loads(review_path.read_text(encoding="utf-8"))
            if review_path.exists()
            else {"labels": []}
        )
        classes = {
            str(item.get("id")): str(item.get("class", "uncertain"))
            for item in review.get("labels", [])
            if isinstance(item, dict)
        }
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split = 1 if role == "validation" else 2 if role in {"train", "sample"} else 0
        for index, feature in enumerate(proposal.get("features", [])):
            fid = str(feature.get("id", index))
            verdict = classes.get(fid, "uncertain")
            if verdict in {"natural_feature", "modern_feature"}:
                continue
            geometry = _geometry(feature, meta)
            if geometry is None or geometry.is_empty:
                continue
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
            if geometry.is_empty:
                continue
            projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs("EPSG:26912").iloc[0]
            area = float(projected.area)
            if area < MIN_AREA_M2 or area > MAX_AREA_M2:
                continue
            rows.append(
                {
                    "feature_id": f"{stem}-{fid}",
                    "site_id": stem,
                    "type": _classify(geometry),
                    "confidence": "low",
                    "annotator": "chatgpt-codex-multimodal",
                    "date": "2026-11-24",
                    "notes": (
                        f"{feature.get('name', '')}: {feature.get('reason', '')} "
                        f"| review={verdict}"
                    ),
                    "split": split,
                    "sensitive": False,
                    "crop": stem,
                    "area_m2": area,
                    "geometry": geometry.simplify(SIMPLIFY_M, preserve_topology=True),
                }
            )
    if not rows:
        msg = f"no reviewed polygons in {labels_root}"
        raise SystemExit(msg)
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if out_gpkg.exists():
        out_gpkg.unlink()
    frame.to_file(out_gpkg, layer="features", driver="GPKG", engine="pyogrio")
    print(f"{out_gpkg}: {len(frame)} polygons")
    return len(frame)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data_hires/codex_mm"))
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--config", type=Path, default=Path("configs/regions/az_hires.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/labels/codex_mm.gpkg"))
    args = parser.parse_args()
    ingest(args.labels, args.crops, args.config, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
