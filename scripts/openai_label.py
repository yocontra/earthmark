#!/usr/bin/env python3
"""Ask an OpenAI image model to outline structures, then vectorize its red lines.

The image model is used as an annotator, not as truth: the caller reviews the
overlay and the extracted polygons before they enter a frozen label file.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, mapping

from earthmark.net import make_client

if TYPE_CHECKING:
    import httpx

DEFAULT_PROMPT = (
    "This is a 120 m x 120 m aerial image of Arizona desert. Draw a thin solid "
    "bright-red outline around every prehistoric stone structure: circular stone "
    "enclosures, room blocks, and low stone walls. Exclude bushes, shrubs, "
    "individual rocks, tracks, shadows, modern roads, fences, vehicles, parking "
    "lots, buildings, and other modern infrastructure; we are looking for ancient "
    "structures. Preserve every other pixel unchanged. Return the edited image at "
    "the same framing."
)
MODEL = "gpt-image-1"
IMAGE_SIZE = "1024x1024"
RED_MIN = 140
RED_RATIO = 1.35
HTTP_OK = 200
MIN_POLYGON_POINTS = 3


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        msg = "OPENAI_API_KEY is not set"
        raise SystemExit(msg)
    return key


async def edit_image(
    client: httpx.AsyncClient, image_path: Path, prompt: str, out_path: Path
) -> Path:
    """Call the image edit endpoint and save the returned PNG."""
    image = await asyncio.to_thread(image_path.read_bytes)
    response = await client.post(
        "https://api.openai.com/v1/images/edits",
        headers={"Authorization": f"Bearer {_api_key()}"},
        files={
            "image": (image_path.name, image, "image/png"),
            "prompt": (None, prompt),
            "model": (None, MODEL),
            "size": (None, IMAGE_SIZE),
        },
        timeout=300.0,
    )
    if response.status_code != HTTP_OK:
        msg = f"image edit failed {response.status_code}: {response.text[:500]}"
        raise SystemExit(msg)
    payload = response.json()
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        msg = f"unexpected image response: {payload}"
        raise SystemExit(msg)
    b64 = data[0].get("b64_json")
    if not isinstance(b64, str):
        msg = "image response has no b64_json"
        raise SystemExit(msg)
    await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out_path.write_bytes, base64.b64decode(b64))
    return out_path


def red_mask(image_path: Path) -> np.ndarray:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    red = (
        (image[..., 0] >= RED_MIN)
        & (image[..., 0] >= image[..., 1] * RED_RATIO)
        & (image[..., 0] >= image[..., 2] * RED_RATIO)
    )
    mask = red.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def polygons_from_mask(
    mask: np.ndarray,
    *,
    bounds: tuple[float, float, float, float],
    min_area_px: float = 20.0,
    max_area_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Convert red contours to lon/lat polygons."""
    height, width = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    west, south, east, north = bounds
    features: list[dict[str, Any]] = []
    for index, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area < min_area_px or area > width * height * max_area_frac:
            continue
        epsilon = 0.01 * cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(approx) < MIN_POLYGON_POINTS:
            continue
        coords = [
            (
                west + (float(x) / width) * (east - west),
                north - (float(y) / height) * (north - south),
            )
            for x, y in approx
        ]
        polygon = Polygon(coords)
        if polygon.is_empty or not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "id": f"ai-{index:03d}",
                "properties": {
                    "area_px": area,
                    "area_m2": None,
                    "source": "openai-image-edit",
                },
                "geometry": mapping(polygon),
            }
        )
    return features


def overlay(image_path: Path, features: list[dict[str, Any]], out: Path) -> Path:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for feature in features:
        coords = feature["geometry"]["coordinates"][0]
        pixels = []
        for lon, lat in coords:
            x = (lon - BOUNDS[0]) / (BOUNDS[2] - BOUNDS[0]) * image.width
            y = (BOUNDS[3] - lat) / (BOUNDS[3] - BOUNDS[1]) * image.height
            pixels.append((x, y))
        draw.line([*pixels, pixels[0]], fill=(0, 255, 0), width=3)
    image.save(out)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--west", type=float, required=True)
    parser.add_argument("--south", type=float, required=True)
    parser.add_argument("--east", type=float, required=True)
    parser.add_argument("--north", type=float, required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


async def main(argv: list[str] | None = None) -> int:
    global BOUNDS  # ruff: ignore[global-statement] - tiny CLI
    args = parse_args(argv)
    BOUNDS = (float(args.west), float(args.south), float(args.east), float(args.north))
    await asyncio.to_thread(args.out_dir.mkdir, parents=True, exist_ok=True)
    async with make_client() as client:
        labeled = await edit_image(client, args.image, args.prompt, args.out_dir / "labeled.png")
    mask = red_mask(labeled)
    await asyncio.to_thread(Image.fromarray(mask).save, args.out_dir / "red_mask.png")
    features = polygons_from_mask(mask, bounds=BOUNDS)
    await asyncio.to_thread(
        (args.out_dir / "polygons.geojson").write_text,
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    await asyncio.to_thread(overlay, args.image, features, args.out_dir / "overlay.png")
    print(f"labeled={labeled} polygons={len(features)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
