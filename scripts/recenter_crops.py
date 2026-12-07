#!/usr/bin/env python3
"""Recenter annotation crops on the centroid of their AI proposals.

Regenerates satellite + lidar images, remaps AI polygons to the new pixel frame,
and rewrites human labels into the new frame. Existing files are backed up.
"""

from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from shapely.geometry import MultiPoint, Point

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_crops import crop  # ruff: ignore[module-import-not-at-top-of-file]
from scripts.make_lidar_crops import render  # ruff: ignore[module-import-not-at-top-of-file]

CROPS = ROOT / "data_hires/annotation_crops"
LIDAR = ROOT / "data_hires/lidar_crops"
AI_DIRS = [
    ROOT / "data_hires/codex_fill",
    ROOT / "data_hires/codex_mm2_a",
    ROOT / "data_hires/codex_mm2_b",
    ROOT / "data_hires/codex_mm",
]
HUMAN = ROOT / "data_hires/human_labels"
RECENTERED = ROOT / "data_hires/ai_recentered"
BACKUP = ROOT / "data_hires/annotation_backup_before_recenter"
MIN_SHIFT_M = 8.0
MIN_POINTS = 3
BLEND = 0.75


class CropMeta(TypedDict):
    size: list[int]
    west: float
    south: float
    east: float
    north: float
    center_lat: float
    center_lon: float
    half_m: float


def _ai_points(crop_name: str, meta: CropMeta) -> list[tuple[float, float]]:
    size = int(meta["size"][0])
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    points: list[tuple[float, float]] = []
    for directory in AI_DIRS:
        base = directory / crop_name
        for path in (base / "structures.geojson", base / "proposal.json"):
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for feature in payload.get("features", []):
                geom = feature.get("geometry")
                if not isinstance(geom, dict):
                    continue
                coords = geom.get("coordinates")
                polygons = []
                if geom.get("type") == "Polygon" and coords:
                    polygons = [coords[0]]
                elif geom.get("type") == "MultiPolygon" and coords:
                    polygons = [poly[0] for poly in coords if poly]
                for ring in polygons:
                    for x, y in ring:
                        lon = west + (float(x) / size) * (east - west)
                        lat = north - (float(y) / size) * (north - south)
                        points.append((lon, lat))
    return points


def _remap(points: list[list[float]], old: CropMeta, new: CropMeta) -> list[list[float]]:
    size = int(old["size"][0])
    old_w, old_s = float(old["west"]), float(old["south"])
    old_e, old_n = float(old["east"]), float(old["north"])
    new_w, new_s = float(new["west"]), float(new["south"])
    new_e, new_n = float(new["east"]), float(new["north"])
    out = []
    for x, y in points:
        lon = old_w + (float(x) / size) * (old_e - old_w)
        lat = old_n - (float(y) / size) * (old_n - old_s)
        out.append(
            [
                (lon - new_w) / (new_e - new_w) * size,
                (new_n - lat) / (new_n - new_s) * size,
            ]
        )
    return out


def recenter_one(meta_path: Path) -> str | None:
    crop_name = meta_path.stem
    if (RECENTERED / f"{crop_name}.json").exists():
        return None
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    points = _ai_points(crop_name, old)
    if len(points) < MIN_POINTS:
        return None
    centroid = MultiPoint(points).centroid
    old_lat, old_lon = float(old["center_lat"]), float(old["center_lon"])
    if centroid.distance(Point(old_lon, old_lat)) * 111_320 < MIN_SHIFT_M:
        return None
    new_lat = old_lat * (1 - BLEND) + centroid.y * BLEND
    new_lon = old_lon * (1 - BLEND) + centroid.x * BLEND
    half = float(old["half_m"])
    size = int(old["size"][0])
    crop(new_lat, new_lon, half_m=half, size=size, out=CROPS / f"{crop_name}.png")
    render(
        json.loads((CROPS / f"{crop_name}.json").read_text()),
        size,
        LIDAR / f"{crop_name}.png",
    )
    new = json.loads((CROPS / f"{crop_name}.json").read_text())
    ai_polys = []
    for directory in AI_DIRS:
        base = directory / crop_name
        for path in (base / "structures.geojson", base / "proposal.json"):
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for feature in payload.get("features", []):
                geom = feature.get("geometry")
                if not isinstance(geom, dict):
                    continue
                coords = geom.get("coordinates")
                polygons = []
                if geom.get("type") == "Polygon" and coords:
                    polygons = [coords[0]]
                elif geom.get("type") == "MultiPolygon" and coords:
                    polygons = [poly[0] for poly in coords if poly]
                ai_polys.extend({"points": _remap(ring, old, new)} for ring in polygons)
    (RECENTERED / f"{crop_name}.json").write_text(
        json.dumps({"polygons": ai_polys}, indent=2) + "\n", encoding="utf-8"
    )
    human_path = HUMAN / f"{crop_name}.json"
    if human_path.exists():
        human = json.loads(human_path.read_text(encoding="utf-8"))
        if human.get("polygons"):
            human["polygons"] = [
                _remap(poly, old, new) for poly in human["polygons"] if len(poly) >= MIN_POINTS
            ]
            human_path.write_text(json.dumps(human, indent=2) + "\n", encoding="utf-8")
    return crop_name


def main() -> int:
    if not BACKUP.exists():
        BACKUP.mkdir(parents=True)
        shutil.copytree(CROPS, BACKUP / "annotation_crops")
        shutil.copytree(LIDAR, BACKUP / "lidar_crops")
        if HUMAN.exists():
            shutil.copytree(HUMAN, BACKUP / "human_labels")
    RECENTERED.mkdir(parents=True, exist_ok=True)
    paths = sorted(CROPS.glob("*.json"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(recenter_one, paths):
            if name is not None:
                print(f"recentered {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
