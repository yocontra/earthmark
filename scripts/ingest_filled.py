#!/usr/bin/env python3
"""Convert codex filled-mask GeoJSON to a georeferenced training GeoPackage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import yaml
from shapely.geometry import MultiPolygon, Polygon

MIN_RING_POINTS = 3
MIN_AREA_M2 = 1.5
MAX_AREA_M2 = 5000.0
SIMPLIFY_M = 0.15


def _role(stem: str, aois: dict[str, Any]) -> str:
    if stem in aois:
        return str(aois[stem].get("role", ""))
    parent = stem.rsplit("_s", 1)[0]
    if parent in aois:
        return str(aois[parent].get("role", ""))
    return ""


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data_hires/codex_fill"))
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--config", type=Path, default=Path("configs/regions/az_hires.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/labels/filled.gpkg"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for directory in sorted(args.labels.iterdir()):
        if not directory.is_dir():
            continue
        stem = directory.name
        role = _role(stem, cfg["aois"])
        if role not in {"sample", "train", "validation", "heldout"}:
            continue
        meta_path = args.crops / f"{stem}.json"
        geo_path = directory / "structures.geojson"
        if not meta_path.exists() or not geo_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        payload = json.loads(geo_path.read_text(encoding="utf-8"))
        split = 1 if role == "validation" else 2 if role in {"train", "sample"} else 0
        for index, feature in enumerate(payload.get("features", [])):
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
            props = feature.get("properties", {})
            rows.append(
                {
                    "feature_id": f"{stem}-F{index:02d}",
                    "site_id": stem,
                    "type": "structure",
                    "confidence": "medium",
                    "annotator": "chatgpt-codex-filled",
                    "date": "2026-11-25",
                    "notes": str(props.get("description", ""))[:500],
                    "split": split,
                    "sensitive": False,
                    "crop": stem,
                    "area_m2": area,
                    "geometry": geometry.simplify(SIMPLIFY_M, preserve_topology=True),
                }
            )
    if not rows:
        msg = "no filled polygons ingested"
        raise SystemExit(msg)
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()
    frame.to_file(args.out, layer="features", driver="GPKG", engine="pyogrio")
    print(f"{args.out}: {len(frame)} polygons")
    print(frame.groupby(["split", "type"]).size())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
