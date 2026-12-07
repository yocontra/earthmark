"""Real-background synthetic instance tiles for Arizona domain randomization."""

from __future__ import annotations

import json
from pathlib import Path  # ruff: ignore[typing-only-standard-library-import]
from typing import Any, Final

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi

from earthmark.frontier.instance_data import (
    INSTANCE_GSD_M,
    INSTANCE_STATS_NAME,
    apply_instance_stats,
)
from earthmark.frontier.views import NODATA_FLOOR, VIEW_NAMES, derive_views, resize_views

SYNTHETIC_SIZE: Final[int] = 800
SYNTHETIC_SOURCE_M: Final[int] = 200
COUNT: Final[int] = 32
LABELED: Final[frozenset[str]] = frozenset(
    {
        "heldout_03",
        "kinishba",
        "perry_mesa",
        "perry_mesa_s1",
        "perry_mesa_s2",
        "perry_mesa_s3",
        "perry_mesa_s4",
        "pueblo_grande_s1",
        "tuzigoot",
        "wupatki_s4",
        "circlestone",
        "cane_spring",
        "queen_valley",
    }
)


def _backgrounds(root: Path) -> list[Path]:
    base = root / "data_hires" / "derived"
    if not base.is_dir():
        return []
    paths: list[Path] = []
    for directory in sorted(base.iterdir()):
        if not directory.is_dir() or directory.name in LABELED:
            continue
        dem = directory / "dem_1m.tif"
        if dem.is_file():
            paths.append(dem)
    return paths


def _window(path: Path, rng: np.random.Generator) -> tuple[np.ndarray, float] | None:
    with rasterio.open(path) as dataset:
        resolution = float(abs(dataset.transform.a))
        if not np.isfinite(resolution) or resolution <= 0.0:
            return None
        size = max(64, round(SYNTHETIC_SOURCE_M / resolution))
        if dataset.width <= size or dataset.height <= size:
            return None
        x0 = int(rng.integers(0, dataset.width - size))
        y0 = int(rng.integers(0, dataset.height - size))
        dem = dataset.read(
            1,
            window=Window(x0, y0, size, size),  # ty: ignore[too-many-positional-arguments] -- attrs-generated positional signature
        ).astype(np.float32)
        nodata = dataset.nodata
    if nodata is not None and np.isfinite(nodata):
        dem[dem == nodata] = np.nan
    dem[(dem <= NODATA_FLOOR) | ~np.isfinite(dem)] = np.nan
    if not np.isfinite(dem).mean() >= 0.8:
        return None
    return dem, resolution


def _fill_nodata(dem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaN cells from their nearest valid neighbour and keep the valid mask."""
    valid = np.isfinite(dem)
    if valid.all():
        return dem, valid
    if not valid.any():
        return np.zeros_like(dem), valid
    indices = np.asarray(
        ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    )
    return dem[tuple(indices)], valid


def _rooms(rng: np.random.Generator, size: int) -> list[np.ndarray]:
    count = int(rng.integers(2, 6))
    masks: list[np.ndarray] = []
    base_x = int(rng.integers(size // 4, size // 2))
    base_y = int(rng.integers(size // 4, size // 2))
    for index in range(count):
        width = int(rng.integers(16, 72))
        height = int(rng.integers(20, 80))
        x = base_x + int(rng.integers(-20, 100)) + index * int(rng.integers(20, 70))
        y = base_y + int(rng.integers(-40, 70))
        x = int(np.clip(x, 8, size - width - 8))
        y = int(np.clip(y, 8, size - height - 8))
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.rectangle(mask, (x, y), (x + width, y + height), 1, cv2.FILLED)
        masks.append(mask)
    if rng.random() < 0.35:
        mask = np.zeros((size, size), dtype=np.uint8)
        radius = int(rng.integers(10, 45))
        center = (
            int(rng.integers(radius, size - radius)),
            int(rng.integers(radius, size - radius)),
        )
        cv2.circle(mask, center, radius, 1, cv2.FILLED)
        masks.append(mask)
    return masks


def _targets(masks: list[np.ndarray]) -> dict[str, np.ndarray]:
    size = masks[0].shape[0]
    foreground = np.zeros((size, size), dtype=np.uint8)
    distance = np.zeros((size, size), dtype=np.float32)
    center = np.zeros((size, size), dtype=np.float32)
    boundary = np.zeros((size, size), dtype=np.uint8)
    ids = np.zeros((size, size), dtype=np.int32)
    grid_y, grid_x = np.ogrid[:size, :size]
    for index, mask in enumerate(masks, start=1):
        foreground |= mask
        ids[mask > 0] = index
        edt = np.asarray(ndi.distance_transform_edt(mask > 0), dtype=np.float32)
        peak = float(edt.max())
        if peak > 0:
            distance = np.maximum(distance, edt / peak)
        center_y, center_x = ndi.center_of_mass(mask > 0)
        gaussian = np.exp(
            -((grid_y - center_y) ** 2 + (grid_x - center_x) ** 2) / (2.0 * 2.0**2)
        ).astype(np.float32)
        center = np.maximum(center, gaussian * (mask > 0))
        boundary[(mask > 0) & ~ndi.binary_erosion(mask > 0)] = 1
    return {
        "fg": foreground.astype(np.float32),
        "dist": distance,
        "center": center,
        "boundary": boundary.astype(np.float32),
        "instance_ids": ids,
    }


def build_synthetic_instance_tiles(
    *,
    root: Path,
    out_dir: Path,
    count: int = COUNT,
) -> dict[str, Any]:
    rng = np.random.default_rng(20261201)
    backgrounds = _backgrounds(root)
    if not backgrounds:
        msg = "no unlabeled derived Arizona backgrounds"
        raise FileNotFoundError(msg)
    stats_path = out_dir.parent / INSTANCE_STATS_NAME
    if not stats_path.is_file():
        msg = f"fixed instance stats missing: {stats_path}"
        raise FileNotFoundError(msg)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    index = 0
    while index < count:
        source = backgrounds[int(rng.integers(len(backgrounds)))]
        result = _window(source, rng)
        if result is None:
            continue
        dem, resolution = result
        target_size = round(SYNTHETIC_SOURCE_M / INSTANCE_GSD_M)
        dem = cv2.resize(dem, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        naip = np.zeros((4, target_size, target_size), dtype=np.float32)
        masks = _rooms(rng, target_size)
        # Draw walls into a copy used for views, then rebuild views from the
        # modified DEM so the synthetic structure appears in every channel.
        walled = dem.copy()
        for mask in masks:
            edge = (mask > 0) & ~ndi.binary_erosion(mask > 0)
            walled[edge] += float(rng.uniform(0.35, 0.9))
        view = derive_views(walled, INSTANCE_GSD_M, fast=False)
        view = np.concatenate([view[:6], naip], axis=0)
        view = apply_instance_stats(resize_views(view, target_size), stats)
        targets = _targets(masks)
        out = out_dir / f"synthetic_{index:03d}.npz"
        np.savez_compressed(
            out,
            views=view.astype(np.float32),
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        records.append(
            {
                "tile": out.name,
                "source": str(source),
                "resolution_m": resolution,
                "instances": len(masks),
                "positive_px": int(targets["fg"].sum()),
            }
        )
        index += 1
    summary = {
        "count": len(records),
        "gsd_m": INSTANCE_GSD_M,
        "views": list(VIEW_NAMES),
        "records": records,
    }
    (out_dir.parent / "instance_synthetic_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
