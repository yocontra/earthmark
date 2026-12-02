"""Arizona instance-model handoff to the annotation UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .crops import build_crop_views, build_naip_bands, crop_meta, projected_bounds
from .infer import write_predictions
from .instance_eval import predict_instances
from .instance_model import DEFAULT_THRESHOLDS, load_instance_localizer


def infer_instance_aoi(
    *,
    root: Path,
    crop: str,
    model_path: Path,
    device: str | None = None,
) -> dict[str, Any]:
    meta = crop_meta(root, crop)
    if not meta:
        msg = f"annotation metadata missing for {crop!r}"
        raise FileNotFoundError(msg)
    bounds = projected_bounds(meta)
    width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    size = max(64, round(width / 0.25))
    terrain, _ = build_crop_views(root, crop, out_px=size, fast=False)
    naip = build_naip_bands(root, crop, bounds, size=size)
    views = np.concatenate([terrain[:6], naip], axis=0)
    model = load_instance_localizer(model_path, device=device)
    masks = predict_instances(
        model,
        views,
        device=device,
        fg_threshold=DEFAULT_THRESHOLDS["fg"],
        peak_threshold=DEFAULT_THRESHOLDS["peak"],
        min_distance=int(DEFAULT_THRESHOLDS["min_distance"]),
    )
    scale = 1024.0 / size
    proposals: list[dict[str, Any]] = []
    for index, mask in enumerate(masks):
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
                    "score": round(min(0.99, 0.5 + area / 20000.0), 4),
                    "area_px": round(area, 2),
                    "score_source": "instance_localizer",
                    "jev": {},
                }
            )
    proposals.sort(key=lambda item: (-item["score"], -item["area_px"]))
    proposals = proposals[:50]
    path = write_predictions(root=root, crop=crop, proposals=proposals)
    return {"crop": crop, "proposals": len(proposals), "path": str(path)}
