#!/usr/bin/env python
"""Evaluate site-level bboxes on every labeled Arizona instance crop.

Unlike the fold-0-only evaluator, this scores all human/reviewed crops with a
tile, so a negative-training change is judged on its net effect rather than one
holdout site.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
    load_instance_tile,
    predict_site_bbox,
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


def _arch(path: Path) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return str(checkpoint.get("config", {}).get("arch", ""))


def _load_model(path: Path, device: str | None) -> torch.nn.Module:
    if _arch(path) == "small_structure_unet_v1":
        return load_small_structure_localizer(path, device=device)
    return load_instance_localizer(path, device=device)


def _labels(root: Path) -> gpd.GeoDataFrame:
    frames = []
    for path in (HUMAN, REVIEWED):
        frame = gpd.read_file(root / path, layer="features", engine="pyogrio")
        frames.append(frame)
    labels = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    labels = labels.loc[labels.to_crs(26912).area >= MIN_AREA_M2].copy()
    labels = labels.drop_duplicates(subset=["feature_id"])
    return cast("gpd.GeoDataFrame", labels.drop_duplicates(subset=["geometry"]))


def _reference_bbox(
    group: gpd.GeoDataFrame, meta: dict[str, Any], size: int
) -> tuple[int, int, int, int] | None:
    union = np.zeros((size, size), dtype=bool)
    for _, row in group.iterrows():
        union |= geometry_mask(row.geometry, meta, size=size) > 0
    return _bbox(union)


def run(
    *,
    root: Path,
    checkpoint: Path,
    device: str | None,
    threshold: float,
    crops: set[str] | None = None,
) -> dict[str, Any]:
    labels = _labels(root)
    model = _load_model(checkpoint, device)
    runtime_device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    records: list[dict[str, Any]] = []
    for tile_path in sorted((root / TILES).glob("*.npz")):
        crop = tile_path.stem
        if crops is not None and crop not in crops:
            continue
        group = gpd.GeoDataFrame(labels[labels["crop"].astype(str) == crop])
        tile = load_instance_tile(tile_path)
        views = np.asarray(tile["views"], dtype=np.float32)
        meta = crop_meta(root, crop)
        size = views.shape[-1]
        reference = _reference_bbox(group, meta, size)
        predicted = predict_site_bbox(model, views, device=runtime_device, threshold=threshold)
        iou = (
            box_iou(predicted, reference)
            if predicted is not None and reference is not None
            else 0.0
        )
        overlap_hit = False
        if predicted is not None and reference is not None:
            overlap_hit = not (
                predicted[2] <= reference[0]
                or reference[2] <= predicted[0]
                or predicted[3] <= reference[1]
                or reference[3] <= predicted[1]
            )
        records.append(
            {
                "crop": crop,
                "predicted_bbox": list(predicted) if predicted is not None else None,
                "reference_bbox": list(reference) if reference is not None else None,
                "iou": float(iou),
                "overlap_hit": overlap_hit,
                "labels": len(group),
                "tile_px": int(size),
                "has_reference": reference is not None,
            }
        )
    scored = [record for record in records if record["has_reference"]]
    return {
        "suite": "arizona_site_bbox_all_labeled",
        "checkpoint": str(checkpoint),
        "threshold": threshold,
        "crops": len(records),
        "crops_labeled": len(scored),
        "iou_mean": float(np.mean([row["iou"] for row in scored])) if scored else 0.0,
        "iou_median": float(np.median([row["iou"] for row in scored])) if scored else 0.0,
        "matched_iou30": int(sum(row["iou"] >= 0.30 for row in scored)),
        "matched_iou50": int(sum(row["iou"] >= 0.50 for row in scored)),
        "overlap_hits": int(sum(row["overlap_hit"] for row in scored)),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-id", default="site_all")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--crops", default="", help="comma-separated crop stems")
    args = parser.parse_args()
    crops = {item.strip() for item in args.crops.split(",") if item.strip()}
    report = run(
        root=args.root.resolve(),
        checkpoint=args.checkpoint.resolve(),
        device=args.device,
        threshold=args.threshold,
        crops=crops or None,
    )
    out = args.root.resolve() / "runs" / "omni" / args.run_id / "site_boxes_all.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"site bbox all: mean IoU {report['iou_mean']:.3f}, "
        f"IoU30 {report['matched_iou30']}/{report['crops_labeled']}, "
        f"IoU50 {report['matched_iou50']}/{report['crops_labeled']}, "
        f"overlap {report['overlap_hits']}/{report['crops_labeled']}"
    )
    for row in report["records"]:
        if row["has_reference"]:
            print(f"  {row['crop']:20s} IoU {row['iou']:.3f}")


if __name__ == "__main__":
    main()
