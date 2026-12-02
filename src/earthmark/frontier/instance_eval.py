"""Sliding-window instance decoding and matching for fixed-GSD Arizona tiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .instance_data import INSTANCE_PATCH
from .instance_model import load_instance_localizer

STRIDE: Final[int] = 128
MIN_INSTANCE_PX: Final[int] = 36


def _predict_maps_single_scale(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    runtime_device = torch.device(device) if device else next(model.parameters()).device
    height, width = views.shape[1:]
    pad_h = max(INSTANCE_PATCH, ((height + STRIDE - 1) // STRIDE) * STRIDE)
    pad_w = max(INSTANCE_PATCH, ((width + STRIDE - 1) // STRIDE) * STRIDE)
    canvas = np.zeros((views.shape[0], pad_h, pad_w), dtype=np.float32)
    canvas[:, :height, :width] = views
    accum = np.zeros((4, pad_h, pad_w), dtype=np.float32)
    counts = np.zeros((pad_h, pad_w), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for y in range(0, pad_h - INSTANCE_PATCH + 1, STRIDE):
            for x in range(0, pad_w - INSTANCE_PATCH + 1, STRIDE):
                patch = canvas[:10, y : y + INSTANCE_PATCH, x : x + INSTANCE_PATCH]
                tensor = torch.from_numpy(patch[None]).to(runtime_device)
                rotated = torch.stack(
                    [torch.rot90(tensor[0], turns, dims=(1, 2)) for turns in range(4)]
                )
                output = model(rotated)
                maps = []
                for turns in range(4):
                    fg = torch.sigmoid(output["fg"][turns, 0]).cpu().numpy()
                    dist = torch.sigmoid(output["dist"][turns, 0]).cpu().numpy()
                    center = torch.sigmoid(output["center"][turns, 0]).cpu().numpy()
                    boundary = torch.sigmoid(output["boundary"][turns, 0]).cpu().numpy()
                    maps.append(
                        np.stack(
                            [
                                np.rot90(fg, -turns),
                                np.rot90(dist, -turns),
                                np.rot90(center, -turns),
                                np.rot90(boundary, -turns),
                            ]
                        )
                    )
                accum[:, y : y + INSTANCE_PATCH, x : x + INSTANCE_PATCH] += np.mean(maps, axis=0)
                counts[y : y + INSTANCE_PATCH, x : x + INSTANCE_PATCH] += 1.0
    counts = np.maximum(counts, 1.0)
    accum /= counts[None]
    return (
        accum[0, :height, :width],
        accum[1, :height, :width],
        accum[2, :height, :width],
        accum[3, :height, :width],
    )


def _predict_maps(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fine = _predict_maps_single_scale(model, views, device=device)
    height, width = views.shape[1:]
    if min(height, width) < 256:
        return fine
    half_h = max(64, round(height * 0.5))
    half_w = max(64, round(width * 0.5))
    coarse_views = np.stack(
        [
            cv2.resize(views[c], (half_w, half_h), interpolation=cv2.INTER_AREA)
            for c in range(views.shape[0])
        ],
        axis=0,
    )
    coarse = _predict_maps_single_scale(model, coarse_views, device=device)
    return tuple(
        0.5 * f_map + 0.5 * cv2.resize(c_map, (width, height), interpolation=cv2.INTER_LINEAR)
        for f_map, c_map in zip(fine, coarse, strict=True)
    )  # type: ignore[return-value]


def decode_instances(
    fg: np.ndarray,
    dist: np.ndarray,
    center: np.ndarray,
    boundary: np.ndarray,
    *,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
) -> list[np.ndarray]:
    fg_mask = fg >= fg_threshold
    seed = center * (0.5 + 0.5 * fg)
    coordinates = peak_local_max(
        seed,
        min_distance=max(2, min_distance),
        threshold_abs=peak_threshold,
        labels=fg_mask.astype(np.int32),
        exclude_border=False,
    )
    markers = np.zeros(fg.shape, dtype=np.int32)
    for index, (row, column) in enumerate(coordinates, start=1):
        markers[row, column] = index
    components, count = ndi.label(fg_mask, structure=np.ones((3, 3), dtype=np.uint8))
    next_id = len(coordinates) + 1
    for component in range(1, count + 1):
        region = components == component
        if int(region.sum()) >= 25 and int(markers[region].max()) == 0:
            ys, xs = np.where(region)
            best = int(np.argmax(dist[ys, xs]))
            markers[ys[best], xs[best]] = next_id
            next_id += 1
    if next_id == 1:
        return []
    labels = watershed(-(dist - 0.5 * boundary), markers=markers, mask=fg_mask)
    instances: list[np.ndarray] = []
    for label in range(1, int(labels.max()) + 1):
        mask = labels == label
        if int(mask.sum()) < MIN_INSTANCE_PX:
            continue
        instances.append(mask)
    return instances


def predict_instances(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None = None,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
) -> list[np.ndarray]:
    fg, dist, center, boundary = _predict_maps(model, views, device=device)
    return decode_instances(
        fg,
        dist,
        center,
        boundary,
        fg_threshold=fg_threshold,
        peak_threshold=peak_threshold,
        min_distance=min_distance,
    )


def load_instance_tile(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def load_model(path: Path, *, device: str | None) -> torch.nn.Module:
    return load_instance_localizer(path, device=device)


def mask_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    intersection = np.logical_and(reference, candidate).sum()
    union = np.logical_or(reference, candidate).sum()
    return float(intersection / union) if union else 0.0


def best_instance(
    reference: np.ndarray,
    instances: list[np.ndarray],
) -> tuple[float, np.ndarray | None]:
    best_iou = 0.0
    best_mask = None
    for instance in instances:
        iou = mask_iou(reference, instance)
        if iou > best_iou:
            best_iou = iou
            best_mask = instance
    return best_iou, best_mask


def center_distance_m(
    reference: np.ndarray,
    instance: np.ndarray | None,
    *,
    mpp: float,
) -> float:
    if instance is None:
        return float("inf")
    ref_y, ref_x = np.where(reference)
    pred_y, pred_x = np.where(instance)
    if len(ref_x) == 0 or len(pred_x) == 0:
        return float("inf")
    return float(np.hypot(ref_x.mean() - pred_x.mean(), ref_y.mean() - pred_y.mean()) * mpp)
