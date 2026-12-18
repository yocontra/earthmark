"""Shared bbox and model-loading helpers for the site-level evaluators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from earthmark.frontier.crops import geometry_mask
from earthmark.frontier.instance_model import load_instance_localizer
from earthmark.frontier.small_structure import load_small_structure_localizer

if TYPE_CHECKING:
    from pathlib import Path

    import geopandas as gpd


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the pixel-space bounding box of a foreground mask."""
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def checkpoint_arch(path: Path) -> str:
    """Read the architecture name recorded in a checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return str(checkpoint.get("config", {}).get("arch", ""))


def load_eval_model(path: Path, device: str | None) -> torch.nn.Module:
    """Load the localizer architecture matching the checkpoint."""
    if checkpoint_arch(path) == "small_structure_unet_v1":
        return load_small_structure_localizer(path, device=device)
    return load_instance_localizer(path, device=device)


def reference_bbox(
    group: gpd.GeoDataFrame,
    meta: dict[str, Any],
    size: int,
) -> tuple[int, int, int, int] | None:
    """Rasterize a crop's reference polygons and return their union bbox."""
    union = np.zeros((size, size), dtype=bool)
    for _, row in group.iterrows():
        union |= geometry_mask(row.geometry, meta, size=size) > 0
    return bbox(union)
