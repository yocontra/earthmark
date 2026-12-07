#!/usr/bin/env python3
"""Convert Codex pixel-space outlines into a georeferenced training GeoPackage.

Only crops for training/validation/held-out AOIs are ingested. Sample AOIs keep
their operator-reviewed reference polygons. Every row is tagged with the model,
crop, description, area, and a low confidence flag.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import yaml
from shapely.geometry import MultiPolygon, Polygon

MIN_AREA_M2 = 1.5
MAX_AREA_M2 = 3000.0
MAX_VERTICES = 400
MIN_RING_POINTS = 3
CIRCULARITY_MIN = 0.35
WALL_ASPECT_MIN = 3.0
RING_SIMPLIFY_M = 0.25


def _convert_ring(ring: list[list[float]], meta: dict[str, Any]) -> list[tuple[float, float]]:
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
    kind = geom.get("type")
    coords = geom.get("coordinates")
    if kind == "Polygon" and isinstance(coords, list):
        rings = [_convert_ring(ring, meta) for ring in coords if len(ring) >= MIN_RING_POINTS]
        if not rings:
            return None
        return Polygon(rings[0], rings[1:])
    if kind == "MultiPolygon" and isinstance(coords, list):
        polygons = []
        for poly in coords:
            rings = [_convert_ring(ring, meta) for ring in poly if len(ring) >= MIN_RING_POINTS]
            if rings:
                polygons.append(Polygon(rings[0], rings[1:]))
        return MultiPolygon(polygons) if polygons else None
    return None


def _classify(geometry: Polygon | MultiPolygon) -> str:
    # Area in local UTM is accurate enough for a shape class.
    projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs("EPSG:26912").iloc[0]
    area = projected.area
    perimeter = projected.length
    if perimeter <= 0:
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
    cfg_path: Path,
    out_gpkg: Path,
) -> int:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    roles = {name: aoi.get("role", "") for name, aoi in cfg["aois"].items()}
    rows: list[dict[str, object]] = []
    for crop_dir in sorted(labels_root.iterdir()):
        if not crop_dir.is_dir():
            continue
        stem = crop_dir.name
        role = roles.get(stem, "")
        if role not in {"train", "validation", "heldout", "sample"}:
            continue
        meta_path = crops_root / f"{stem}.json"
        geo_path = crop_dir / "structures.geojson"
        if not meta_path.exists() or not geo_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        payload = json.loads(geo_path.read_text(encoding="utf-8"))
        features = payload.get("features", [])
        if not isinstance(features, list):
            continue
        split = 1 if role == "validation" else 2 if role in {"train", "sample"} else 0
        for index, feature in enumerate(features):
            if not isinstance(feature, dict):
                continue
            # JSON objects always have string keys; the narrowing loses that.
            geometry = _geometry(cast("dict[str, Any]", feature), meta)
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
            vertex_count = (
                sum(len(part.exterior.coords) for part in geometry.geoms)
                if geometry.geom_type == "MultiPolygon"
                else len(geometry.exterior.coords)
            )
            if vertex_count > MAX_VERTICES:
                continue
            raw_props = feature.get("properties", {})
            props = raw_props if isinstance(raw_props, dict) else {}
            rows.append(
                {
                    "feature_id": f"{stem}-{feature.get('id', index)}",
                    "site_id": stem,
                    "type": _classify(geometry),
                    "confidence": "low",
                    "annotator": "chatgpt-codex-vision",
                    "date": "2026-11-24",
                    "notes": str(props.get("name", "")) + ": " + str(props.get("description", "")),
                    "split": split,
                    "sensitive": False,
                    "crop": stem,
                    "area_m2": area,
                    "geometry": geometry.simplify(RING_SIMPLIFY_M, preserve_topology=True),
                }
            )
    if not rows:
        msg = f"no Codex polygons ingested from {labels_root}"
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
    parser.add_argument("--labels", type=Path, default=Path("data_hires/codex_labels"))
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--config", type=Path, default=Path("configs/regions/az_hires.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/labels/codex_training.gpkg"))
    args = parser.parse_args()
    ingest(args.labels, args.crops, args.config, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
