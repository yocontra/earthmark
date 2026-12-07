#!/usr/bin/env python
"""Geometric ring/line candidate detector for LiDAR terrain.

This is a deliberately simple baseline: Hough-circle proposals scored by radial
gradient support/coherence, plus a Canny line-density score. It is a candidate
generator for visual review, not a site classifier.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # ruff: ignore[module-import-not-at-top-of-file]
import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
from pyproj import Transformer  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    TARGET_CRS,
    build_crop_views,
    crop_meta,
    projected_bounds,
)

SIZE = 600


def _norm(band: np.ndarray) -> np.ndarray:
    band = np.nan_to_num(np.asarray(band, dtype=np.float32))
    low, high = np.percentile(band, [2, 98])
    return np.clip((band - low) / max(float(high - low), 1e-6), 0.0, 1.0)


def _ring_score(
    gx: np.ndarray, gy: np.ndarray, cx: float, cy: float, radius: float
) -> tuple[float, float, float]:
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    xs = (cx + radius * np.cos(angles)).astype(np.float32).reshape(1, -1)
    ys = (cy + radius * np.sin(angles)).astype(np.float32).reshape(1, -1)
    dx = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).ravel()
    dy = cv2.remap(gy, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).ravel()
    radial = dx * np.cos(angles) + dy * np.sin(angles)
    support = float(np.mean(np.abs(radial) > 0.08))
    signed = float(abs(radial.mean()) / (np.abs(radial).mean() + 1e-4))
    score = support * signed
    return score, support, signed


def detect(crop: str) -> dict[str, Any] | None:
    meta = crop_meta(ROOT, crop)
    bounds = projected_bounds(meta)
    fov = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    resolution = fov / SIZE
    terrain, _ = build_crop_views(ROOT, crop, out_px=SIZE, fast=False)
    best: dict[str, Any] | None = None
    for index, name in ((1, "lrm"), (5, "hillshade")):
        band = _norm(terrain[index])
        gray = (band * 255).astype(np.uint8)
        blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
        min_radius = max(8, round(8.0 / resolution))
        max_radius = min(200, round(60.0 / resolution))
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=max(20, min_radius),
            param1=60,
            param2=14,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        band = np.ascontiguousarray(band, dtype=np.float32)
        gx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
        if circles is None:
            continue
        for cx, cy, radius in circles[0][:80]:
            score, support, signed = _ring_score(gx, gy, float(cx), float(cy), float(radius))
            if best is None or score > best["score"]:
                best = {
                    "crop": crop,
                    "source": name,
                    "score": round(score, 5),
                    "support": round(support, 4),
                    "signed_coherence": round(signed, 4),
                    "center_px": [round(float(cx)), round(float(cy))],
                    "radius_px": round(float(radius)),
                    "radius_m": round(float(radius) * resolution, 2),
                    "image_size": SIZE,
                    "resolution_m": round(float(resolution), 4),
                }
    if best is None:
        return None
    transformer = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    west, south, east, north = bounds
    cx, cy = best["center_px"]
    radius = best["radius_px"]
    lon, lat = transformer.transform(
        west + cx / SIZE * (east - west), north - cy / SIZE * (north - south)
    )
    rlon = radius / SIZE * (east - west)
    rlat = radius / SIZE * (north - south)
    best.update(
        {
            "center_lat": round(float(lat), 6),
            "center_lon": round(float(lon), 6),
            "bbox_lonlat": [
                round(float(lon - rlon), 6),
                round(float(lat - rlat), 6),
                round(float(lon + rlon), 6),
                round(float(lat + rlat), 6),
            ],
        }
    )
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", default="", help="comma-separated crop names")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    crops = [item.strip() for item in args.crops.split(",") if item.strip()]
    if not crops:
        all_crops = sorted(
            path.stem for path in (ROOT / "data_hires/annotation_crops").glob("*.json")
        )
        crops = all_crops[args.start : args.end] if args.end else all_crops[args.start :]
    records = []
    for index, crop in enumerate(crops, start=1):
        try:
            record = detect(crop)
        except (FileNotFoundError, ValueError) as exc:
            record = {"crop": crop, "error": str(exc)}
        if record is not None:
            records.append(record)
            print(
                f"[{index}/{len(crops)}] {crop}: {record.get('score', record.get('error', ''))}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records")


if __name__ == "__main__":
    main()
