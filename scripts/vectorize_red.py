#!/usr/bin/env python3
"""Vectorize red outlines drawn by an image annotator into lon/lat polygons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, mapping

RED_MIN = 130
RED_RATIO = 1.25
MIN_AREA_PX = 25.0
MIN_POINTS = 3
WALL_BUFFER_PX = 2


def red_mask(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    red = (
        (image[..., 0] >= RED_MIN)
        & (image[..., 0] >= image[..., 1] * RED_RATIO)
        & (image[..., 0] >= image[..., 2] * RED_RATIO)
    )
    mask = (red.astype(np.uint8) * 255)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)


def polygons(mask: np.ndarray, meta: dict[str, object]) -> list[dict[str, object]]:
    height, width = mask.shape
    west, south = float(meta["west"]), float(meta["south"])  # type: ignore[arg-type]
    east, north = float(meta["east"]), float(meta["north"])  # type: ignore[arg-type]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features: list[dict[str, object]] = []
    for index, contour in enumerate(contours):
        if float(cv2.contourArea(contour)) < MIN_AREA_PX:
            continue
        epsilon = 0.01 * cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(approx) < MIN_POINTS:
            continue
        coords = [
            (
                west + (float(x) / width) * (east - west),
                north - (float(y) / height) * (north - south),
            )
            for x, y in approx
        ]
        polygon = Polygon(coords)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "id": f"ai-{index:03d}",
                "properties": {
                    "area_px": float(cv2.contourArea(contour)),
                    "source": "image-model-red-outline",
                },
                "geometry": mapping(polygon),
            }
        )
    return features


def draw(
    image_path: Path,
    features: list[dict[str, object]],
    meta: dict[str, object],
    out: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw_obj = ImageDraw.Draw(image)
    width, height = image.size
    west, south = float(meta["west"]), float(meta["south"])  # type: ignore[arg-type]
    east, north = float(meta["east"]), float(meta["north"])  # type: ignore[arg-type]
    for feature in features:
        coords = feature["geometry"]["coordinates"][0]  # type: ignore[index]
        points = [
            (
                (lon - west) / (east - west) * width,
                (north - lat) / (north - south) * height,
            )
            for lon, lat in coords
        ]
        draw_obj.line([*points, points[0]], fill=(0, 255, 0), width=2)
    image.save(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    mask = red_mask(args.annotated)
    features = polygons(mask, meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "features.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    Image.fromarray(mask).save(args.out_dir / "red_mask.png")
    draw(args.annotated, features, meta, args.out_dir / "overlay.png")
    print(f"{args.annotated.stem}: {len(features)} polygons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
