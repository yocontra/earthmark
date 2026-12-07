"""Arizona instance-model handoff to the annotation UI."""

from __future__ import annotations

import json
from pathlib import Path  # ruff: ignore[typing-only-standard-library-import]
from typing import Any

import cv2
import numpy as np

from earthmark.frontier.crops import build_crop_views, build_naip_bands, crop_meta, projected_bounds
from earthmark.frontier.infer import write_predictions
from earthmark.frontier.instance_data import (
    INSTANCE_GSD_M,
    INSTANCE_STATS_NAME,
    apply_instance_stats,
)
from earthmark.frontier.instance_eval import _predict_maps, decode_instances
from earthmark.frontier.instance_model import DEFAULT_THRESHOLDS, load_instance_localizer


def infer_instance_aoi(
    *,
    root: Path,
    crop: str,
    model_path: Path,
    device: str | None = None,
) -> dict[str, Any]:
    """Run the 10-channel instance localizer on one crop and write UI proposals."""
    meta = crop_meta(root, crop)
    if not meta:
        msg = f"annotation metadata missing for {crop!r}"
        raise FileNotFoundError(msg)
    bounds = projected_bounds(meta)
    width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    size = max(64, round(width / INSTANCE_GSD_M))
    terrain, _ = build_crop_views(root, crop, out_px=size, fast=False)
    naip = build_naip_bands(root, crop, bounds, size=size)
    views = np.concatenate([terrain[:6], naip], axis=0)
    stats_path = root / "data" / "frontier" / "raw" / "arizona" / INSTANCE_STATS_NAME
    if not stats_path.is_file():
        msg = f"fixed instance stats missing: {stats_path}"
        raise FileNotFoundError(msg)
    views = apply_instance_stats(views, json.loads(stats_path.read_text(encoding="utf-8")))
    thresholds = dict(DEFAULT_THRESHOLDS)
    sibling = model_path.parent / "instance_thresholds.json"
    if sibling.is_file():
        thresholds.update(json.loads(sibling.read_text(encoding="utf-8")))
    model = load_instance_localizer(model_path, device=device)
    fg, dist, center, boundary = _predict_maps(model, views, device=device)
    masks = decode_instances(
        fg,
        dist,
        center,
        boundary,
        fg_threshold=float(thresholds["fg"]),
        peak_threshold=float(thresholds["peak"]),
        min_distance=round(float(thresholds["min_distance"])),
    )
    out_size = float(meta.get("size", [1024, 1024])[0])
    scale = out_size / float(size)
    proposals: list[dict[str, Any]] = []
    for index, mask in enumerate(masks):
        prob = float(fg[mask].mean()) if mask.any() else 0.0
        score = round(prob, 4)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if len(contour) < 3:
                continue
            points = [
                [float(x) * scale, float(y) * scale]
                for x, y, *_ in contour.reshape(-1, contour.shape[-1])
            ]
            area = float(cv2.contourArea(contour)) * scale * scale
            if area < 4:
                continue
            proposals.append(
                {
                    "id": f"frontier-{crop}-{index:04d}-{len(proposals):02d}",
                    "source": "frontier",
                    "name": f"{crop} frontier {len(proposals) + 1}",
                    "points": points,
                    "score": score,
                    "area_px": round(area, 2),
                    "score_source": "instance_localizer",
                    "jev": {},
                }
            )
    proposals.sort(key=lambda item: (-item["score"], -item["area_px"]))
    proposals = proposals[:50]
    path = write_predictions(
        root=root,
        crop=crop,
        proposals=proposals,
        extra={
            "model": str(model_path),
            "detector": "instance_localizer",
            "thresholds": thresholds,
            "sam_used": False,
        },
    )
    return {
        "crop": crop,
        "proposals": len(proposals),
        "path": str(path),
        "detector": "instance_localizer",
    }
