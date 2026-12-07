"""Datasets for localizer supervision and unlabeled world-model training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, override

import cv2
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from earthmark.frontier.config import LOCALIZER_BANDS
from earthmark.frontier.synthetic import generate
from earthmark.frontier.views import derive_chactun_views, derive_views, resize_views

MAX_TRAIN_MASKS: int = 5000


class SyntheticDataset(Dataset[dict[str, Any]]):
    """Infinite deterministic TerrainForge tiles indexed by seed."""

    def __init__(self, *, size: int = 512, seed: int = 1, length: int = 100_000) -> None:
        self.size = size
        self.seed = seed
        self.length = length

    def __len__(self) -> int:
        return self.length

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        tile = generate(self.seed + index, size=self.size)
        return {
            "image": torch.from_numpy(tile.views[: len(LOCALIZER_BANDS)]),
            "mask": torch.from_numpy(tile.mask[None]),
            "label": torch.tensor(tile.label, dtype=torch.float32),
            "source": "synthetic",
            "tile_id": f"synthetic_{self.seed + index}",
            "category": tile.category,
        }


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with rasterio.open(path) as ds:
        mask = ds.read(1)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    # Chactún masks use 0 for structures, 255 for background.
    return (mask == 0).astype(np.float32)


def _chactun_label(row: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    label = np.zeros(shape, dtype=np.float32)
    for key in ("label_path", "label_platform", "label_aguada"):
        value = str(row.get(key, ""))
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            label = np.maximum(label, _read_mask(path, shape))
    return label


class ChactunDataset(Dataset[dict[str, Any]]):
    """Public Chactún visualisations plus exact building/platform/aguada masks."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        size: int = 512,
        view_mode: Literal["terrain", "chactun"] = "terrain",
    ) -> None:
        self.rows = [
            row
            for row in rows
            if row.get("source") == "chactun" and Path(str(row["dem_path"])).is_file()
        ][:MAX_TRAIN_MASKS]
        self.size = size
        if view_mode not in {"terrain", "chactun"}:
            msg = f"unknown view_mode {view_mode!r}"
            raise ValueError(msg)
        self.view_mode = view_mode
        if not self.rows:
            msg = "no usable Chactún rows"
            raise ValueError(msg)

    def __len__(self) -> int:
        return len(self.rows)

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        with rasterio.open(row["dem_path"]) as ds:
            data = ds.read().astype(np.float32)
            nodata = ds.nodata
            res = 0.5
        if nodata is not None:
            data[data == nodata] = np.nan
        if self.view_mode == "chactun":
            panels = np.nan_to_num(data[:3], nan=0.0)
            views = resize_views(
                derive_chactun_views(panels, max(res, 0.05))[: len(LOCALIZER_BANDS)],
                self.size,
            )
        elif data.shape[0] >= 6:
            views = resize_views(np.nan_to_num(data[:6], nan=0.0), self.size)
        elif data.shape[0] >= 3:
            # The Chactún lidar release is a three-panel visualisation
            # (elevation/hillshade/openness), not a georeferenced DEM. The
            # terrain model keeps the legacy luminance-derived channels; the
            # Chactún specialist uses derive_chactun_views instead.
            panels = np.nan_to_num(data[:3], nan=0.0)
            gray = panels.mean(axis=0)
            views = resize_views(
                derive_views(gray, max(res, 0.05), fast=True)[: len(LOCALIZER_BANDS)],
                self.size,
            )
        else:
            dem = data[0]
            if not np.isfinite(dem).any():
                dem = np.zeros((self.size, self.size), dtype=np.float32)
            views = resize_views(derive_views(dem, max(res, 0.05), fast=True), self.size)
        mask = _chactun_label(row, views.shape[1:])
        return {
            "image": torch.from_numpy(views[: len(LOCALIZER_BANDS)]),
            "mask": torch.from_numpy(mask[None]),
            "label": torch.tensor(float(mask.any()), dtype=torch.float32),
            "source": "chactun",
            "tile_id": str(row["tile_id"]),
            "category": "positive" if mask.any() else "empty",
        }


class ChactunLocalizerDataset(ChactunDataset):
    """Chactún train rows with the specialist panel channel contract."""

    def __init__(self, rows: list[dict[str, Any]], *, size: int = 512) -> None:
        super().__init__(rows, size=size, view_mode="chactun")


class NpzLocalizerDataset(Dataset[dict[str, Any]]):
    """Weak external tiles stored as ``views``/``mask`` NPZ files."""

    def __init__(
        self,
        paths: list[Path],
        *,
        limit: int | None = None,
        size: int | None = None,
        exclude: set[str] | None = None,
        patch_size: int | None = None,
        positive_center: float = 0.0,
    ) -> None:
        blocked = exclude or set()
        available = [path for path in sorted(paths) if path.is_file() and path.stem not in blocked]
        self.paths = available[:limit] if limit is not None and limit != 0 else available
        self.size = size
        self.patch_size = patch_size
        self.positive_center = positive_center
        if not self.paths:
            msg = "no weak external NPZ tiles"
            raise ValueError(msg)

    def __len__(self) -> int:
        return len(self.paths)

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        with np.load(self.paths[index]) as data:
            views = data["views"].astype(np.float32)
            mask = data["mask"].astype(np.float32)
        if self.patch_size is not None and views.shape[-1] > self.patch_size:
            side = self.patch_size
            fg = np.argwhere(mask > 0.5)
            if fg.size and np.random.rand() < self.positive_center:  # ruff: ignore[numpy-legacy-random] - global seed
                y, x = fg[int(np.random.randint(len(fg)))]  # ruff: ignore[numpy-legacy-random] - global seed
                jitter = side // 4
                y += int(np.random.randint(-jitter, jitter + 1))  # ruff: ignore[numpy-legacy-random] - global seed
                x += int(np.random.randint(-jitter, jitter + 1))  # ruff: ignore[numpy-legacy-random] - global seed
            else:
                y = int(np.random.randint(0, views.shape[-2] - side + 1))  # ruff: ignore[numpy-legacy-random] - global seed
                x = int(np.random.randint(0, views.shape[-1] - side + 1))  # ruff: ignore[numpy-legacy-random] - global seed
            y = int(np.clip(y - side // 2, 0, views.shape[-2] - side))
            x = int(np.clip(x - side // 2, 0, views.shape[-1] - side))
            views = views[:, y : y + side, x : x + side]
            mask = mask[y : y + side, x : x + side]
        if views.shape[0] < len(LOCALIZER_BANDS):
            views = np.concatenate(
                [
                    views,
                    np.zeros(
                        (len(LOCALIZER_BANDS) - views.shape[0], *views.shape[1:]), dtype=np.float32
                    ),
                ]
            )
        if self.size is not None and views.shape[-1] != self.size:
            interpolation = cv2.INTER_AREA if views.shape[-1] >= self.size else cv2.INTER_LINEAR
            views = np.stack(
                [
                    cv2.resize(band, (self.size, self.size), interpolation=interpolation)
                    for band in views
                ]
            )
            mask = cv2.resize(
                mask,
                (self.size, self.size),
                interpolation=cv2.INTER_NEAREST,
            )
        return {
            "image": torch.from_numpy(views[: len(LOCALIZER_BANDS)]),
            "mask": torch.from_numpy(mask[None]),
            "label": torch.tensor(float((mask > 0.5).any()), dtype=torch.float32),
            "source": "external_weak",
            "tile_id": self.paths[index].stem,
            "category": "positive" if (mask > 0.5).any() else "empty",
        }


class MixedWeakDataset(Dataset[dict[str, Any]]):
    """Synthetic + weak external masks with a deterministic mix."""

    def __init__(
        self,
        *,
        synthetic: SyntheticDataset,
        real: NpzLocalizerDataset,
        synthetic_fraction: float = 0.5,
        length: int = 4096,
    ) -> None:
        self.synthetic = synthetic
        self.real = real
        self.synthetic_fraction = synthetic_fraction
        self.length = length

    def __len__(self) -> int:
        return self.length

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        # Interleave sources without the old 500-synthetic/500-real blocks.
        mixed = ((index * 2_654_435_761) % 1000) / 1000.0
        if mixed < self.synthetic_fraction:
            return self.synthetic[index]
        return self.real[index % len(self.real)]


class MixedLocalizerDataset(Dataset[dict[str, Any]]):
    """Synthetic + Chactún with a deterministic source mix."""

    def __init__(
        self,
        *,
        synthetic: SyntheticDataset,
        real: ChactunDataset | None,
        synthetic_fraction: float = 0.7,
        length: int = 100_000,
    ) -> None:
        if not 0.0 <= synthetic_fraction <= 1.0:
            msg = "synthetic_fraction must be in [0,1]"
            raise ValueError(msg)
        self.synthetic = synthetic
        self.real = real
        self.synthetic_fraction = synthetic_fraction
        self.length = length

    def __len__(self) -> int:
        return self.length

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        choose_synthetic = self.real is None or ((index % 1000) / 1000.0 < self.synthetic_fraction)
        if choose_synthetic:
            return self.synthetic[index]
        assert self.real is not None
        return self.real[index % len(self.real)]
