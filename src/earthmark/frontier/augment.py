"""Deterministic, metric-safe augmentation for localizer tiles."""

from __future__ import annotations

import cv2
import numpy as np


def augment(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply identical photometric/geometric transforms to image and mask.

    Rotations and flips are degree-free and preserve the metric resolution.
    Gamma/contrast/noise are applied only to the image; masks stay binary.
    """
    if image.ndim != 3 or mask.ndim != 3 or image.shape[1:] != mask.shape[1:]:
        msg = f"expected image/mask (C,H,W) with equal spatial shape, got {image.shape}/{mask.shape}"
        raise ValueError(msg)
    rng = np.random.default_rng(int(seed))
    out_image = np.asarray(image, dtype=np.float32).copy()
    out_mask = np.asarray(mask, dtype=np.float32).copy()
    turns = int(rng.integers(0, 4))
    if turns:
        out_image = np.rot90(out_image, turns, axes=(1, 2)).copy()
        out_mask = np.rot90(out_mask, turns, axes=(1, 2)).copy()
    if rng.random() < 0.5:
        out_image = out_image[:, :, ::-1].copy()
        out_mask = out_mask[:, :, ::-1].copy()
    if rng.random() < 0.5:
        out_image = out_image[:, ::-1, :].copy()
        out_mask = out_mask[:, ::-1, :].copy()
    gamma = float(rng.uniform(0.75, 1.35))
    contrast = float(rng.uniform(0.8, 1.2))
    out_image = np.clip(((np.clip(out_image, 0.0, 1.0) ** gamma) - 0.5) * contrast + 0.5, 0.0, 1.0)
    if rng.random() < 0.5:
        noise = rng.normal(0.0, 0.015, size=out_image.shape).astype(np.float32)
        out_image = np.clip(out_image + noise, 0.0, 1.0)
    out_mask = (out_mask > 0.5).astype(np.float32)
    return out_image.astype(np.float32), out_mask


def resize_pair(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize a square tile pair with area/nearest interpolation."""
    if image.shape[1:] == (size, size):
        return image, mask
    image_out = np.stack(
        [
            cv2.resize(band, (size, size), interpolation=cv2.INTER_AREA)
            for band in np.asarray(image, dtype=np.float32)
        ]
    )
    mask_out = cv2.resize(
        np.asarray(mask, dtype=np.float32)[0],
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )[None]
    return image_out, mask_out
