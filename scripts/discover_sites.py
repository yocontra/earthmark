#!/usr/bin/env python
"""Generate ranked ruin-site bbox candidates for Arizona annotation crops.

Every output is a candidate for field review, never a confirmed discovery.
The detector is the small-structure localizer; the site bbox is the largest
``fg`` component at the pre-registered threshold.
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
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from pyproj import Transformer  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    TARGET_CRS,
    build_crop_views,
    build_naip_bands,
    crop_meta,
    projected_bounds,
)
from earthmark.frontier.instance_data import (  # ruff: ignore[module-import-not-at-top-of-file]
    INSTANCE_GSD_M,
    apply_instance_stats,
)
from earthmark.frontier.instance_eval import (  # ruff: ignore[module-import-not-at-top-of-file]
    propose_site_bbox,
)
from earthmark.frontier.instance_model import load_instance_localizer  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.small_structure import load_small_structure_localizer  # ruff: ignore[module-import-not-at-top-of-file]

MODEL = ROOT / "runs/omni/clean_all/localizer_arizona_instance_fold0/best.pt"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
CROPS_DIR = ROOT / "data_hires/annotation_crops"


def _load_model(path: Path, device: str | None) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    arch = str(checkpoint.get("config", {}).get("arch", ""))
    if arch == "small_structure_unet_v1":
        return load_small_structure_localizer(path, device=device)
    return load_instance_localizer(path, device=device)


def fast_fg_map(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    patch: int = 256,
    rotations: int = 2,
    stride: int = 128,
) -> np.ndarray:
    """Sliding-window fg map with a small rotation ensemble for screening."""
    height, width = views.shape[1:]
    pad_h = max(patch, ((height + stride - 1) // stride) * stride)
    pad_w = max(patch, ((width + stride - 1) // stride) * stride)
    canvas = np.zeros((views.shape[0], pad_h, pad_w), dtype=np.float32)
    canvas[:, :height, :width] = views
    accum = np.zeros((pad_h, pad_w), dtype=np.float32)
    counts = np.zeros((pad_h, pad_w), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for y in range(0, pad_h - patch + 1, stride):
            for x in range(0, pad_w - patch + 1, stride):
                tensor = torch.from_numpy(canvas[:10, y : y + patch, x : x + patch][None])
                tensor = tensor.to(next(model.parameters()).device).float()
                maps = []
                for turns in range(rotations):
                    rotated = torch.rot90(tensor[0], turns, dims=(1, 2))[None] if turns else tensor
                    output = model(rotated)
                    fg = torch.sigmoid(output["fg"][0, 0]).cpu().numpy()
                    maps.append(np.rot90(fg, -turns) if turns else fg)
                accum[y : y + patch, x : x + patch] += np.mean(maps, axis=0)
                counts[y : y + patch, x : x + patch] += 1.0
    accum /= np.maximum(counts, 1.0)
    return accum[:height, :width]


def _bbox_geo(
    bbox: tuple[int, int, int, int],
    *,
    bounds: tuple[float, float, float, float],
    size: int,
) -> tuple[float, float, float, float]:
    west, south, east, north = bounds
    x0, y0, x1, y1 = bbox
    transformer = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    lon0, lat1 = transformer.transform(
        west + (x0 / size) * (east - west), north - (y0 / size) * (north - south)
    )
    lon1, lat0 = transformer.transform(
        west + (x1 / size) * (east - west), north - (y1 / size) * (north - south)
    )
    return (min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1))


def _draw(
    crop: str,
    bbox: tuple[int, int, int, int],
    *,
    size: int,
    score: float,
    out: Path,
) -> str | None:
    image_path = CROPS_DIR / f"{crop}.png"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    if image is None:
        return None
    scale_x = image.shape[1] / size
    scale_y = image.shape[0] / size
    x0, y0, x1, y1 = bbox
    cv2.rectangle(
        image,
        (round(x0 * scale_x), round(y0 * scale_y)),
        (round(x1 * scale_x), round(y1 * scale_y)),
        (0, 255, 255),
        3,
    )
    cv2.putText(
        image,
        f"{crop}  score {score:.3f}",
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image)
    return str(out)


def infer_crop(
    model: torch.nn.Module,
    crop: str,
    *,
    threshold: float,
    min_area: int,
    images_dir: Path | None,
    fast_views: bool,
    patch: int,
    rotations: int,
) -> dict[str, Any] | None:
    meta = crop_meta(ROOT, crop)
    if not meta:
        return None
    bounds = projected_bounds(meta)
    width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    size = max(64, round(width / INSTANCE_GSD_M))
    try:
        terrain, view_meta = build_crop_views(ROOT, crop, out_px=size, fast=fast_views)
        naip = build_naip_bands(ROOT, crop, bounds, size=size)
        views = np.concatenate([terrain[:6], naip], axis=0)
        views = apply_instance_stats(views, json.loads(STATS.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError) as exc:
        return {"crop": crop, "error": str(exc)}
    fg = fast_fg_map(model, views, patch=patch, rotations=rotations)
    bbox = propose_site_bbox(fg, threshold=threshold, min_area=min_area)
    if bbox is None:
        return None
    counts, labels, stats, _ = cv2.connectedComponentsWithStats(
        (fg >= threshold).astype(np.uint8), connectivity=8
    )
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == component
    area_px = int(mask.sum())
    mean_fg = float(fg[mask].mean())
    max_fg = float(fg[mask].max())
    mass = float(fg[mask].sum())
    components = int(
        sum(1 for index in range(1, counts) if stats[index, cv2.CC_STAT_AREA] >= min_area)
    )
    score = float(mean_fg * np.sqrt(area_px))
    lonlat = _bbox_geo(bbox, bounds=bounds, size=size)
    image = None
    if images_dir is not None:
        image = _draw(
            crop,
            bbox,
            size=size,
            score=score,
            out=images_dir / f"{crop}.png",
        )
    return {
        "crop": crop,
        "center_lat": round((lonlat[1] + lonlat[3]) / 2, 6),
        "center_lon": round((lonlat[0] + lonlat[2]) / 2, 6),
        "bbox_px": list(bbox),
        "bbox_lonlat": [round(value, 6) for value in lonlat],
        "score": round(score, 5),
        "mean_fg": round(mean_fg, 5),
        "max_fg": round(max_fg, 5),
        "mass": round(mass, 1),
        "area_px": area_px,
        "area_fraction": round(area_px / (size * size), 5),
        "components": components,
        "image_size": size,
        "source": view_meta.get("source", ""),
        "image": image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", default="", help="comma-separated crop names")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=ROOT / "runs/discovery/images")
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--min-area", type=int, default=25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--patch", type=int, default=256)
    parser.add_argument("--rotations", type=int, default=2)
    parser.add_argument(
        "--fast-views",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="downsample expensive SVF/relief for screening (default: true)",
    )
    args = parser.parse_args()
    crops = [crop.strip() for crop in args.crops.split(",") if crop.strip()]
    if not crops:
        all_crops = sorted(path.stem for path in CROPS_DIR.glob("*.json"))
        crops = all_crops[args.start : args.end] if args.end else all_crops[args.start :]
    model = _load_model(args.model, args.device)
    records = []
    for index, crop in enumerate(crops, start=1):
        record = infer_crop(
            model,
            crop,
            threshold=args.threshold,
            min_area=args.min_area,
            images_dir=args.images_dir,
            fast_views=args.fast_views,
            patch=args.patch,
            rotations=args.rotations,
        )
        if record is not None:
            records.append(record)
            print(
                f"[{index}/{len(crops)}] {crop}: {record.get('score', record.get('error', ''))}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records to {args.out}")


if __name__ == "__main__":
    main()
