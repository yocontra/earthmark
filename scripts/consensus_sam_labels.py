#!/usr/bin/env python3
"""Consensus + SAM refinement for AI-provisional labels.

1. Cluster polygons from three independent codex annotation runs by crop and
   centroid/IoU. Keep clusters supported by at least two runs.
2. Prompt SAM with each surviving box on the NAIP crop, choose the best mask,
   and replace the codex outline with the SAM footprint.
3. Write a refined GeoPackage plus per-crop overlays for review.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import geopandas as gpd
import numpy as np
import torch
from PIL import Image, ImageDraw
from pyproj import Transformer
from segment_anything import SamPredictor, sam_model_registry
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import transform as shapely_transform

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

MIN_SUPPORT = 2
MATCH_DISTANCE_M = 15.0
MATCH_IOU = 0.10
BOX_PAD_PX = 8
MIN_AREA_M2 = 1.5
MAX_AREA_M2 = 3000.0
SIMPLIFY_M = 0.2
MIN_POINTS = 3


def _load_sets(paths: list[Path]) -> dict[str, list[tuple[str, Polygon, int, str]]]:
    by_crop: dict[str, list[tuple[str, Polygon, int, str]]] = defaultdict(list)
    for source, path in enumerate(paths):
        frame = gpd.read_file(path, layer="features")
        for _, row in frame.iterrows():
            geometry = row.geometry
            if geometry is None or geometry.is_empty:
                continue
            # pandas stubs type element access as Series|ndarray; iterrows yields scalars.
            split = cast("int", row["split"])
            by_crop[str(row["crop"])].append((str(row["feature_id"]), geometry, split, str(source)))
    return by_crop


def _project(geometry: BaseGeometry, transformer: Transformer) -> BaseGeometry:
    return cast("BaseGeometry", shapely_transform(transformer.transform, geometry))


def _cluster(
    items: list[tuple[str, Polygon, int, str]],
) -> list[list[tuple[str, Polygon, int, str]]]:
    transform = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    projected = [
        (_project(geom, transform), name, split, source) for name, geom, split, source in items
    ]
    used = [False] * len(projected)
    clusters: list[list[tuple[str, Polygon, int, str]]] = []
    order = sorted(range(len(projected)), key=lambda index: projected[index][0].area, reverse=True)
    for index in order:
        if used[index]:
            continue
        geom, name, split, source = projected[index]
        cluster = [(name, geom, split, source)]
        used[index] = True
        for other in order:
            if used[other]:
                continue
            other_geom, other_name, other_split, other_source = projected[other]
            if other_source == source or other_split != split:
                continue
            distance = geom.centroid.distance(other_geom.centroid)
            inter = geom.intersection(other_geom).area
            union = geom.union(other_geom).area
            iou = inter / union if union > 0 else 0.0
            if distance <= MATCH_DISTANCE_M or iou >= MATCH_IOU:
                cluster.append((other_name, other_geom, other_split, other_source))
                used[other] = True
        clusters.append(cluster)
    return clusters


def _box_pixels(geometry: Polygon, meta: dict[str, Any], size: int) -> np.ndarray:
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    minx, miny, maxx, maxy = geometry.bounds
    x0 = (minx - west) / (east - west) * size
    x1 = (maxx - west) / (east - west) * size
    y0 = (north - maxy) / (north - south) * size
    y1 = (north - miny) / (north - south) * size
    return np.array(
        [
            max(0, x0 - BOX_PAD_PX),
            max(0, y0 - BOX_PAD_PX),
            min(size - 1, x1 + BOX_PAD_PX),
            min(size - 1, y1 + BOX_PAD_PX),
        ]
    )


def _mask_polygon(mask: np.ndarray, meta: dict[str, Any], size: int) -> BaseGeometry | None:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1:
        return None
    approx = cv2.approxPolyDP(contour, 2.0, closed=True).reshape(-1, 2)
    if len(approx) < MIN_POINTS:
        return None
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    coords = [
        (
            west + (float(x) / size) * (east - west),
            north - (float(y) / size) * (north - south),
        )
        for x, y in approx
    ]
    polygon: BaseGeometry = Polygon(coords)
    if not polygon.is_valid:
        polygon = cast("BaseGeometry", polygon.buffer(0))
    if polygon.is_empty:
        return None
    return polygon


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", type=Path, required=True)
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--sam", type=Path, default=Path("data_hires/models/sam_vit_b_01ec64.pth"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/labels/consensus_sam.gpkg"))
    parser.add_argument("--overlays", type=Path, default=Path("data_hires/consensus_overlays"))
    parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam)).to(device)
    predictor = SamPredictor(sam)
    by_crop = _load_sets(args.labels)
    rows: list[dict[str, object]] = []
    overlays = 0
    for crop, items in sorted(by_crop.items()):
        meta_path = args.crops / f"{crop}.json"
        image_path = args.crops / f"{crop}.png"
        if not meta_path.exists() or not image_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        image = np.asarray(Image.open(image_path).convert("RGB"))
        size = image.shape[0]
        predictor.set_image(image)
        clusters = _cluster(items)
        kept = 0
        overlay = Image.fromarray(image)
        draw = ImageDraw.Draw(overlay)
        for cluster in clusters:
            sources = {source for _, _, _, source in cluster}
            if len(sources) < args.min_support:
                continue
            best = max(cluster, key=lambda item: item[1].area)
            name, geometry, split, _ = best
            box_px = _box_pixels(geometry, meta, size)
            masks, scores, _ = predictor.predict(box=box_px, multimask_output=True)
            chosen: tuple[BaseGeometry, float] | None = None
            chosen_area = 0.0
            for mask, score in zip(masks, scores, strict=True):
                polygon = _mask_polygon(mask, meta, size)
                if polygon is None:
                    continue
                metric_polygon = _project(
                    polygon, Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
                )
                area = metric_polygon.area
                if area < MIN_AREA_M2 or area > MAX_AREA_M2:
                    continue
                if chosen is None or float(score) > chosen[1]:
                    chosen = (polygon, float(score))
                    chosen_area = area
            if chosen is None:
                continue
            polygon, score = chosen
            rows.append(
                {
                    "feature_id": f"{crop}-{name}",
                    "site_id": crop,
                    "type": "structure",
                    "confidence": "medium",
                    "annotator": "codex-consensus-sam",
                    "date": "2026-11-25",
                    "notes": (
                        f"support={len(sources)} sam_iou={score:.3f} area_m2={chosen_area:.1f}"
                    ),
                    "split": split,
                    "sensitive": False,
                    "crop": crop,
                    "area_m2": chosen_area,
                    "geometry": polygon.simplify(SIMPLIFY_M, preserve_topology=True),
                }
            )
            north, south = float(meta["north"]), float(meta["south"])
            west, east = float(meta["west"]), float(meta["east"])
            if isinstance(polygon, Polygon):
                parts: list[BaseGeometry] = [polygon]
            elif isinstance(polygon, MultiPolygon):
                parts = list(polygon.geoms)
            else:
                parts = []
            for part in parts:
                if not isinstance(part, Polygon):
                    continue
                pixels = [
                    (
                        (lon - west) / (east - west) * size,
                        (north - lat) / (north - south) * size,
                    )
                    for lon, lat in part.exterior.coords
                ]
                draw.line([*pixels, pixels[0]], fill=(255, 0, 0), width=2)
            kept += 1
        if kept:
            args.overlays.mkdir(parents=True, exist_ok=True)
            overlay.save(args.overlays / f"{crop}.png")
            overlays += 1
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()
    frame.to_file(args.out, layer="features", driver="GPKG", engine="pyogrio")
    print(f"{args.out}: {len(frame)} labels across {overlays} crops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
