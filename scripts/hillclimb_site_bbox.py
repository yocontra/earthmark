#!/usr/bin/env python
"""Hill-climb site-bbox postprocessing on cached foreground maps.

The baseline returns the largest fg component. Multi-room complexes often
split into several components, so closing/joining nearby components can recover
the complex bbox. Grid search is evaluated on all labeled crops; no training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # ruff: ignore[module-import-not-at-top-of-file]
import geopandas as gpd  # ruff: ignore[module-import-not-at-top-of-file]
import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import pandas as pd  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    crop_meta,
    geometry_mask,
)
from earthmark.frontier.evaluate_instance import box_iou  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.instance_eval import (  # ruff: ignore[module-import-not-at-top-of-file]
    _predict_scale_maps,  # ruff: ignore[import-private-name]
    load_instance_tile,
)
from earthmark.frontier.instance_model import load_instance_localizer  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.small_structure import load_small_structure_localizer  # ruff: ignore[module-import-not-at-top-of-file]

TILES = Path("data/frontier/raw/arizona/instance_tiles")
HUMAN = Path("data_hires/labels/human.gpkg")
REVIEWED = Path("data_hires/labels/reviewed_labels.gpkg")
MIN_AREA_M2 = 5.0


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _labels(root: Path) -> gpd.GeoDataFrame:
    frames = [
        gpd.read_file(root / path, layer="features", engine="pyogrio") for path in (HUMAN, REVIEWED)
    ]
    labels = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    labels = labels.loc[labels.to_crs(26912).area >= MIN_AREA_M2].copy()
    labels = labels.drop_duplicates(subset=["feature_id"])
    return cast("gpd.GeoDataFrame", labels.drop_duplicates(subset=["geometry"]))


def _reference(group: gpd.GeoDataFrame, meta: dict[str, Any], size: int) -> np.ndarray:
    union = np.zeros((size, size), dtype=bool)
    for _, row in group.iterrows():
        union |= geometry_mask(row.geometry, meta, size=size) > 0
    return union


def _propose(
    fg: np.ndarray,
    *,
    threshold: float,
    min_area: int,
    close_px: int,
    join_px: int,
) -> tuple[int, int, int, int] | None:
    binary = (fg >= threshold).astype(np.uint8)
    if close_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = [
        index for index in range(1, count) if int(stats[index, cv2.CC_STAT_AREA]) >= min_area
    ]
    if not components:
        return None
    primary = max(components, key=lambda index: int(stats[index, cv2.CC_STAT_AREA]))
    px, py, pw, ph, _ = stats[primary]
    keep = [primary]
    if join_px > 0:
        for index in components:
            x, y, w, h, _ = stats[index]
            gap_x = max(0, px - (x + w), x - (px + pw))
            gap_y = max(0, py - (y + h), y - (py + ph))
            if max(gap_x, gap_y) <= join_px:
                keep.append(index)
    mask = np.isin(labels, keep)
    return _bbox(mask)


def _arch(path: Path) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return str(checkpoint.get("config", {}).get("arch", ""))


def _load_model(path: Path, device: str | None) -> torch.nn.Module:
    if _arch(path) == "small_structure_unet_v1":
        return load_small_structure_localizer(path, device=device)
    return load_instance_localizer(path, device=device)


def _maps(
    root: Path, checkpoint: Path, run_id: str, device: str | None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    cache_dir = root / "runs" / "omni" / run_id / "site_fg_maps"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = _load_model(checkpoint, device)
    runtime = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    maps: dict[str, np.ndarray] = {}
    refs: dict[str, np.ndarray] = {}
    labels = _labels(root)
    for tile_path in sorted((root / TILES).glob("*.npz")):
        crop = tile_path.stem
        group = gpd.GeoDataFrame(labels[labels["crop"].astype(str) == crop])
        if group.empty:
            continue
        tile = load_instance_tile(tile_path)
        views = np.asarray(tile["views"], dtype=np.float32)
        meta = crop_meta(root, crop)
        size = views.shape[-1]
        cache = cache_dir / f"{crop}.npy"
        if cache.is_file():
            fg = np.load(cache)
        else:
            fine, _ = _predict_scale_maps(model, views, device=runtime, patch_size=256)
            fg = np.asarray(fine[0], dtype=np.float32)
            np.save(cache, fg)
        maps[crop] = fg
        refs[crop] = _reference(group, meta, size)
    return maps, refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="clean_all")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    checkpoint = args.checkpoint or (
        ROOT / "runs/omni" / args.run_id / "localizer_arizona_instance_fold0/best.pt"
    )
    maps, refs = _maps(ROOT, checkpoint, args.run_id, args.device)
    baseline = {}
    for crop, fg in maps.items():
        bbox = _propose(fg, threshold=0.20, min_area=25, close_px=0, join_px=0)
        reference = _bbox(refs[crop])
        baseline[crop] = box_iou(bbox, reference) if bbox and reference else 0.0
    baseline_mean = float(np.mean(list(baseline.values())))
    print(f"baseline mean IoU {baseline_mean:.4f} crops={len(maps)}")

    results = []
    for threshold in (0.15, 0.20, 0.25):
        for close_px in (0, 2, 4, 6):
            for join_px in (0, 32, 64, 96, 128, 160, 200):
                scores = {}
                for crop, fg in maps.items():
                    bbox = _propose(
                        fg,
                        threshold=threshold,
                        min_area=25,
                        close_px=close_px,
                        join_px=join_px,
                    )
                    reference = _bbox(refs[crop])
                    scores[crop] = box_iou(bbox, reference) if bbox and reference else 0.0
                results.append(
                    {
                        "threshold": threshold,
                        "close_px": close_px,
                        "join_px": join_px,
                        "mean": float(np.mean(list(scores.values()))),
                        "iou30": int(sum(value >= 0.30 for value in scores.values())),
                        "iou50": int(sum(value >= 0.50 for value in scores.values())),
                        "scores": scores,
                    }
                )
    results.sort(
        key=lambda row: (
            -cast("float", row["mean"]),
            -cast("int", row["iou50"]),
            cast("int", row["close_px"]),
            cast("int", row["join_px"]),
        )
    )
    payload = {
        "run_id": args.run_id,
        "checkpoint": str(checkpoint),
        "baseline_mean": baseline_mean,
        "baseline": baseline,
        "results": results[:50],
    }
    out = ROOT / "runs" / "omni" / args.run_id / "site_bbox_hillclimb.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for row in results[:10]:
        print(
            f"t={row['threshold']:.2f} close={row['close_px']:2d} join={row['join_px']:2d} "
            f"mean={row['mean']:.4f} iou30={row['iou30']} iou50={row['iou50']}"
        )
    best = results[0]
    print("best per-crop:")
    for crop in maps:
        best_scores = cast("dict[str, float]", best["scores"])
        print(f"  {crop:20s} {baseline[crop]:.3f} -> {best_scores[crop]:.3f}")


if __name__ == "__main__":
    main()
