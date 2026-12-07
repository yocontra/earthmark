#!/usr/bin/env python
"""Evaluate one ruin-site bounding box per Arizona fold-0 crop.

The site-level question is not pixel-perfect room segmentation: it is whether
the detector puts a bbox around the building complex. This script runs the
localizer, takes the largest foreground component at the pre-registered
``fg`` threshold, and compares its bbox with the union bbox of the human
references in that crop.

Example:
    python scripts/eval_site_boxes.py --run-id clean_all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd  # ruff: ignore[module-import-not-at-top-of-file]
import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import (  # ruff: ignore[module-import-not-at-top-of-file]
    crop_meta,
    geometry_mask,
    projected_bounds,
)
from earthmark.frontier.evaluate_instance import box_iou  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.instance_eval import (  # ruff: ignore[module-import-not-at-top-of-file]
    load_instance_tile,
    predict_site_bbox,
)
from earthmark.frontier.instance_model import load_instance_localizer  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.small_structure import load_small_structure_localizer  # ruff: ignore[module-import-not-at-top-of-file]

HUMAN = Path("data_hires/labels/human.gpkg")
SPLIT = Path("data/frontier/raw/arizona/split_site.json")
MIN_AREA_M2 = 5.0


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _checkpoint_arch(path: Path) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return str(checkpoint.get("config", {}).get("arch", ""))


def _load_model(path: Path, device: str | None) -> torch.nn.Module:
    if _checkpoint_arch(path) == "small_structure_unet_v1":
        return load_small_structure_localizer(path, device=device)
    return load_instance_localizer(path, device=device)


def _fold0_crops(root: Path) -> list[str]:
    split = json.loads((root / SPLIT).read_text(encoding="utf-8"))
    fold0 = next(fold for fold in split["folds"] if int(fold["fold"]) == 0)
    return [str(crop) for crop in fold0["holdout"]]


def _reference_bbox(
    group: gpd.GeoDataFrame,
    meta: dict[str, Any],
    size: int,
) -> tuple[int, int, int, int] | None:
    union = np.zeros((size, size), dtype=bool)
    for _, row in group.iterrows():
        union |= geometry_mask(row.geometry, meta, size=size) > 0
    return _bbox(union)


def run(
    *,
    root: Path,
    run_id: str,
    checkpoint: Path,
    device: str | None,
    threshold: float,
    min_iou: float,
) -> dict[str, Any]:
    human = gpd.read_file(root / HUMAN, layer="features", engine="pyogrio")
    human = human.loc[human.to_crs(26912).area >= MIN_AREA_M2].copy()
    model = _load_model(checkpoint, device)
    runtime_device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    records: list[dict[str, Any]] = []
    for crop in _fold0_crops(root):
        tile = load_instance_tile(
            root / "data" / "frontier" / "raw" / "arizona" / "instance_tiles" / f"{crop}.npz"
        )
        views = np.asarray(tile["views"], dtype=np.float32)
        meta = crop_meta(root, crop)
        size = views.shape[-1]
        predicted = predict_site_bbox(
            model,
            views,
            device=runtime_device,
            threshold=threshold,
        )
        group = human[human["crop"].astype(str) == crop]
        reference = _reference_bbox(group, meta, size)
        west, south, east, north = projected_bounds(meta)
        iou = (
            box_iou(predicted, reference)
            if predicted is not None and reference is not None
            else 0.0
        )
        records.append(
            {
                "crop": crop,
                "predicted_bbox": list(predicted) if predicted is not None else None,
                "reference_bbox": list(reference) if reference is not None else None,
                "iou": float(iou),
                "passed": bool(iou >= min_iou),
                "reference_count": len(group),
                "mpp": round(max(east - west, north - south) / size, 5),
            }
        )
    passed = sum(record["passed"] for record in records)
    report = {
        "suite": "arizona_site_bbox",
        "run_id": run_id,
        "checkpoint": str(checkpoint),
        "threshold": threshold,
        "min_iou": min_iou,
        "sites_total": len(records),
        "sites_passed": passed,
        "mean_iou": float(np.mean([record["iou"] for record in records])) if records else 0.0,
        "passed": passed == len(records) and bool(records),
        "records": records,
    }
    out = root / "runs" / "omni" / run_id / "site_boxes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="clean_all")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--min-iou", type=float, default=0.50)
    args = parser.parse_args()
    root = args.root.resolve()
    checkpoint = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else root / "runs" / "omni" / args.run_id / "localizer_arizona_instance_fold0" / "best.pt"
    )
    report = run(
        root=root,
        run_id=args.run_id,
        checkpoint=checkpoint,
        device=args.device,
        threshold=args.threshold,
        min_iou=args.min_iou,
    )
    print(
        f"site bbox: {report['sites_passed']}/{report['sites_total']} "
        f"(mean IoU {report['mean_iou']:.3f}, gate {report['min_iou']:.2f})"
    )
    for record in report["records"]:
        print(
            f"  {record['crop']}: IoU {record['iou']:.3f} "
            f"{'PASS' if record['passed'] else 'FAIL'} "
            f"pred={record['predicted_bbox']} ref={record['reference_bbox']}"
        )
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
