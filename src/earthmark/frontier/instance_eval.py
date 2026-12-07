"""Sliding-window instance decoding and matching for fixed-GSD Arizona tiles."""

from __future__ import annotations

from pathlib import Path  # ruff: ignore[typing-only-standard-library-import]
from typing import Any, Final, cast

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from earthmark.frontier.instance_data import INSTANCE_PATCH
from earthmark.frontier.instance_model import load_instance_localizer

STRIDE: Final[int] = 128
MIN_INSTANCE_PX: Final[int] = 36


def _predict_maps_single_scale(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None,
    patch_size: int = INSTANCE_PATCH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    runtime_device = (
        torch.device(device) if device not in {None, ""} else next(model.parameters()).device
    )
    height, width = views.shape[1:]
    pad_h = max(patch_size, ((height + STRIDE - 1) // STRIDE) * STRIDE)
    pad_w = max(patch_size, ((width + STRIDE - 1) // STRIDE) * STRIDE)
    canvas = np.zeros((views.shape[0], pad_h, pad_w), dtype=np.float32)
    canvas[:, :height, :width] = views
    accum = np.zeros((4, pad_h, pad_w), dtype=np.float32)
    counts = np.zeros((pad_h, pad_w), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for y in range(0, pad_h - patch_size + 1, STRIDE):
            for x in range(0, pad_w - patch_size + 1, STRIDE):
                patch = canvas[:10, y : y + patch_size, x : x + patch_size]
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
                accum[:, y : y + patch_size, x : x + patch_size] += np.mean(maps, axis=0)
                counts[y : y + patch_size, x : x + patch_size] += 1.0
    counts = np.maximum(counts, 1.0)
    accum /= counts[None]
    return (
        accum[0, :height, :width],
        accum[1, :height, :width],
        accum[2, :height, :width],
        accum[3, :height, :width],
    )


def _predict_scale_maps(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None,
    patch_size: int = INSTANCE_PATCH,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, ...]]:
    """Return full-resolution fine maps and the resized half-resolution maps."""
    fine = _predict_maps_single_scale(model, views, device=device, patch_size=patch_size)
    height, width = views.shape[1:]
    if min(height, width) < 256:
        return fine, fine
    half_h = max(64, round(height * 0.5))
    half_w = max(64, round(width * 0.5))
    coarse_views = np.stack(
        [
            cv2.resize(views[c], (half_w, half_h), interpolation=cv2.INTER_AREA)
            for c in range(views.shape[0])
        ],
        axis=0,
    )
    coarse = _predict_maps_single_scale(model, coarse_views, device=device, patch_size=patch_size)
    resized = tuple(cv2.resize(m, (width, height), interpolation=cv2.INTER_LINEAR) for m in coarse)
    return fine, resized  # type: ignore[return-value]


def _predict_maps(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None,
    patch_size: int = INSTANCE_PATCH,
    coarse_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fine, coarse = _predict_scale_maps(model, views, device=device, patch_size=patch_size)
    if coarse_weight <= 0.0:
        return fine
    if coarse_weight >= 1.0:
        return cast("tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]", coarse)
    fine_weight = 1.0 - coarse_weight
    return cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]",
        tuple(
            fine_weight * f_map + coarse_weight * c_map
            for f_map, c_map in zip(fine, coarse, strict=True)
        ),
    )


def _seed_map(
    seed_mode: str,
    fg: np.ndarray,
    dist: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    if seed_mode == "center":
        return center * (0.5 + 0.5 * fg)
    if seed_mode == "center_dist":
        return center * (0.5 + 0.5 * fg) * dist
    if seed_mode == "dist":
        return dist
    if seed_mode == "fg":
        return fg
    msg = f"unknown instance seed mode {seed_mode!r}"
    raise ValueError(msg)


def decode_instances(
    fg: np.ndarray,
    dist: np.ndarray,
    center: np.ndarray,
    boundary: np.ndarray,
    *,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
    seed_mode: str = "center",
    min_area_px: int = MIN_INSTANCE_PX,
) -> list[np.ndarray]:
    fg_mask = fg >= fg_threshold
    seed = _seed_map(seed_mode, fg, dist, center)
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
    components, count = cast(
        "tuple[np.ndarray, int]",
        ndi.label(fg_mask, structure=np.ones((3, 3), dtype=np.uint8)),
    )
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
        if int(mask.sum()) < min_area_px:
            continue
        instances.append(mask)
    return instances


def suppress_duplicate_instances(
    instances: list[np.ndarray],
    *,
    scores: list[float] | None = None,
    iou_threshold: float | None = 0.5,
    max_area_px: int | None = None,
    min_score: float | None = None,
) -> list[np.ndarray]:
    """Filter by area/score, then greedily suppress near-duplicate masks by IoU."""
    if scores is None:
        scores = [1.0] * len(instances)
    candidates = [
        (float(score), mask)
        for score, mask in zip(scores, instances, strict=True)
        if (max_area_px is None or int(mask.sum()) <= max_area_px)
        and (min_score is None or float(score) >= min_score)
    ]
    candidates.sort(key=lambda item: -item[0])
    kept: list[np.ndarray] = []
    for _, mask in candidates:
        if iou_threshold is None or all(
            mask_iou(mask, previous) < iou_threshold for previous in kept
        ):
            kept.append(mask)
    return kept


def decode_ensemble(
    fine: tuple[np.ndarray, ...],
    coarse: tuple[np.ndarray, ...],
    *,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
    min_area_px: int = MIN_INSTANCE_PX,
    max_area_px: int | None = None,
    min_score: float | None = None,
    nms_iou: float | None = 0.5,
) -> list[np.ndarray]:
    """Union of fine-resolution center seeds and blended distance seeds.

    The small-structure arm is trained on sub-5 m rooms: its fine maps preserve
    room-scale structure, while the half-resolution pass supplies context that
    splits large enclosures.  Decoding both and suppressing duplicate masks
    keeps both scales without spending predictions on near-identical masks.
    """
    blended = tuple(0.5 * f + 0.5 * c for f, c in zip(fine, coarse, strict=True))
    instances: list[np.ndarray] = []
    scores: list[float] = []
    for maps, seed_mode in ((fine, "center"), (blended, "dist")):
        masks = decode_instances(
            *maps,
            fg_threshold=fg_threshold,
            peak_threshold=peak_threshold,
            min_distance=min_distance,
            seed_mode=seed_mode,
            min_area_px=min_area_px,
        )
        instances.extend(masks)
        scores.extend(float(maps[0][mask].mean()) for mask in masks)
    return suppress_duplicate_instances(
        instances,
        scores=scores,
        iou_threshold=nms_iou,
        max_area_px=max_area_px,
        min_score=min_score,
    )


def predict_instances(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None = None,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
    patch_size: int = INSTANCE_PATCH,
    seed_mode: str = "center",
    coarse_weight: float = 0.5,
    min_area_px: int = MIN_INSTANCE_PX,
    max_area_px: int | None = None,
    min_score: float | None = None,
    nms_iou: float | None = None,
) -> list[np.ndarray]:
    fg, dist, center, boundary = _predict_maps(
        model,
        views,
        device=device,
        patch_size=patch_size,
        coarse_weight=coarse_weight,
    )
    instances = decode_instances(
        fg,
        dist,
        center,
        boundary,
        fg_threshold=fg_threshold,
        peak_threshold=peak_threshold,
        min_distance=min_distance,
        seed_mode=seed_mode,
        min_area_px=min_area_px,
    )
    if nms_iou is None and max_area_px is None and min_score is None:
        return instances
    return suppress_duplicate_instances(
        instances,
        scores=[float(fg[mask].mean()) for mask in instances],
        iou_threshold=nms_iou,
        max_area_px=max_area_px,
        min_score=min_score,
    )


def propose_site_bbox(
    fg: np.ndarray,
    *,
    threshold: float = 0.20,
    min_area: int = 25,
) -> tuple[int, int, int, int] | None:
    """Return the bbox of the largest foreground component (ruin complex)."""
    mask = (fg >= threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = stats[best]
    if int(area) < min_area:
        return None
    return (int(x), int(y), int(x + width), int(y + height))


def predict_site_bbox(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None = None,
    patch_size: int = INSTANCE_PATCH,
    threshold: float = 0.20,
    min_area: int = 25,
) -> tuple[int, int, int, int] | None:
    """Run the localizer and return one site/complex bbox."""
    fine, _ = _predict_scale_maps(model, views, device=device, patch_size=patch_size)
    return propose_site_bbox(fine[0], threshold=threshold, min_area=min_area)


def predict_instances_ensemble(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    device: str | None = None,
    fg_threshold: float = 0.50,
    peak_threshold: float = 0.30,
    min_distance: int = 2,
    patch_size: int = INSTANCE_PATCH,
    min_area_px: int = MIN_INSTANCE_PX,
    max_area_px: int | None = None,
    min_score: float | None = None,
    nms_iou: float | None = 0.5,
) -> list[np.ndarray]:
    fine, coarse = _predict_scale_maps(model, views, device=device, patch_size=patch_size)
    return decode_ensemble(
        fine,
        coarse,
        fg_threshold=fg_threshold,
        peak_threshold=peak_threshold,
        min_distance=min_distance,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        min_score=min_score,
        nms_iou=nms_iou,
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
