#!/usr/bin/env python3
"""Recenter annotation crops on the centroid of their AI proposals.

Regenerates satellite + lidar images, remaps AI polygons to the new pixel frame,
and rewrites human labels into the new frame. Existing files are backed up.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from shapely.geometry import MultiPoint, Point

from earthmark.net import gather_limited, make_client

if TYPE_CHECKING:
    import httpx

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


async def recenter_one(client: httpx.AsyncClient, meta_path: Path) -> str | None:
    crop_name = meta_path.stem
    if await asyncio.to_thread((RECENTERED / f"{crop_name}.json").is_file):
        return None
    old = json.loads(await asyncio.to_thread(meta_path.read_text, encoding="utf-8"))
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
    await crop(client, new_lat, new_lon, half_m=half, size=size, out=CROPS / f"{crop_name}.png")
    new = json.loads(
        await asyncio.to_thread((CROPS / f"{crop_name}.json").read_text, encoding="utf-8")
    )
    await render(client, new, size, LIDAR / f"{crop_name}.png")
    ai_polys = []
    for directory in AI_DIRS:
        base = directory / crop_name
        for path in (base / "structures.geojson", base / "proposal.json"):
            if not await asyncio.to_thread(path.is_file):
                continue
            payload = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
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
    await asyncio.to_thread(
        (RECENTERED / f"{crop_name}.json").write_text,
        json.dumps({"polygons": ai_polys}, indent=2) + "\n",
        encoding="utf-8",
    )
    human_path = HUMAN / f"{crop_name}.json"
    if await asyncio.to_thread(human_path.is_file):
        human = json.loads(await asyncio.to_thread(human_path.read_text, encoding="utf-8"))
        if human.get("polygons"):
            human["polygons"] = [
                _remap(poly, old, new) for poly in human["polygons"] if len(poly) >= MIN_POINTS
            ]
            await asyncio.to_thread(
                human_path.write_text, json.dumps(human, indent=2) + "\n", encoding="utf-8"
            )
    return crop_name


def _crop_paths() -> list[Path]:
    return sorted(CROPS.glob("*.json"))


async def main() -> int:
    if not await asyncio.to_thread(BACKUP.exists):
        await asyncio.to_thread(BACKUP.mkdir, parents=True)
        await asyncio.to_thread(shutil.copytree, CROPS, BACKUP / "annotation_crops")
        await asyncio.to_thread(shutil.copytree, LIDAR, BACKUP / "lidar_crops")
        if await asyncio.to_thread(HUMAN.exists):
            await asyncio.to_thread(shutil.copytree, HUMAN, BACKUP / "human_labels")
    await asyncio.to_thread(RECENTERED.mkdir, parents=True, exist_ok=True)
    paths = await asyncio.to_thread(_crop_paths)
    async with make_client() as client:
        names = await gather_limited(paths, lambda path: recenter_one(client, path), limit=4)
    for name in names:
        if name is not None:
            print(f"recentered {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
