"""Patch crops and context chips for label-efficient training.

Patches are 112 px crops around annotated features plus ring/AOI negatives.
Chips are overlapping 512 px context windows with Gaussian heatmap targets.
Both are written as ``.npz`` shards with a Parquet index and enforce that no
training sample lies within 1 km of a test site.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from numpy.typing import NDArray
from pyproj import Transformer

from .config import AoiConfig, RegionConfig, project_path
from .geo import haversine_m
from .labels import TEST_ROLES, aoi_bbox, read_splits

LOGGER = logging.getLogger(__name__)

MAX_NODATA_FRACTION = 0.05
TEST_EXCLUSION_M = 1_000.0
SIGMA_MANUAL = 6.0
SIGMA_WEAK = 20.0
SHARD_SIZE = 256
COORD_PAIR_LEN = 2
EXPECTED_STACK_BANDS = 3
PATCH_INDEX_COLUMNS: tuple[str, ...] = (
    "path",
    "kind",
    "y",
    "feature_id",
    "aoi",
    "split",
    "row",
    "col",
    "shard",
)
CHIP_INDEX_COLUMNS: tuple[str, ...] = (
    "path",
    "kind",
    "positive",
    "aoi",
    "row",
    "col",
    "split",
    "transform",
    "shard",
)


@dataclass(frozen=True, slots=True)
class DatasetStats:
    positive_patches: int
    negative_patches: int
    positive_chips: int
    negative_chips: int
    patch_dir: Path
    chip_dir: Path
    dropped_feature_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _LabelPoint:
    feature_id: str
    site_id: str
    type: str
    split: int
    lat: float
    lon: float
    weak: bool


@dataclass(slots=True)
class _Stack:
    name: str
    path: Path
    data: NDArray[np.float32]
    valid: NDArray[np.bool_]
    transform: Affine
    crs: str
    _epsg: int | None
    to_native: Transformer
    to_wgs84: Transformer

    @property
    def height(self) -> int:
        return int(self.data.shape[1])

    @property
    def width(self) -> int:
        return int(self.data.shape[2])

    def crs_epsg(self) -> int | None:
        return self._epsg


@dataclass(frozen=True, slots=True)
class _PatchSample:
    x: NDArray[np.float16]
    y: int
    feature_id: str
    aoi: str
    transform: NDArray[np.float64]
    split: int
    valid_mask: NDArray[np.float16]
    row: int
    col: int


@dataclass(frozen=True, slots=True)
class _ChipSample:
    x: NDArray[np.float16]
    y: NDArray[np.float16]
    meta: str
    positive: bool
    aoi: str
    row: int
    col: int
    split: int
    transform: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _ChipCandidate:
    stack: _Stack
    meta: str
    aoi: str
    row: int
    col: int
    split: int
    transform: NDArray[np.float64]


def _default_patch_dir() -> Path:
    return project_path("data", "patches")


def _default_chip_dir() -> Path:
    return project_path("data", "chips")


def _default_labels(region: str) -> Path:
    return project_path("data", "labels", f"{region}_labels.gpkg")


def _default_splits() -> Path:
    return project_path("data", "labels", "splits.json")


def _default_derived() -> Path:
    return project_path("data", "derived")


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _is_weak_label(annotator: str) -> bool:
    """Weak sigma applies only to weak/bootstrapped annotations, not low confidence."""
    return "weak" in annotator.strip().lower()


def _read_labels(path: Path) -> list[_LabelPoint]:
    if not path.exists():
        msg = f"labels GeoPackage not found: {path}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(path, layer="features", engine="pyogrio")
    if len(frame) == 0:
        return []
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    representatives = frame.geometry.representative_point()
    labels: list[_LabelPoint] = []
    for (_, row), point in zip(frame.iterrows(), representatives, strict=True):
        if point is None or point.is_empty:
            continue
        try:
            split = int(row["split"])
        except (TypeError, ValueError) as exc:
            msg = f"feature {row.get('feature_id')!r} has no integer split"
            raise ValueError(msg) from exc
        if split < 0:
            msg = f"feature {row.get('feature_id')!r} has unassigned split {split}"
            raise ValueError(msg)
        annotator = _text(row.get("annotator"))
        labels.append(
            _LabelPoint(
                feature_id=_text(row.get("feature_id")),
                site_id=_text(row.get("site_id")),
                type=_text(row.get("type")),
                split=split,
                lat=float(point.y),
                lon=float(point.x),
                weak=_is_weak_label(annotator),
            )
        )
    return labels


def _load_test_centers(
    cfg: RegionConfig,
    labels: Sequence[_LabelPoint],
    splits_path: Path,
) -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    manifest = read_splits(splits_path)
    raw_centers = manifest.get("test_centers")
    if isinstance(raw_centers, list):
        centers.extend(
            (float(pair[0]), float(pair[1]))
            for pair in raw_centers
            if isinstance(pair, (list, tuple)) and len(pair) == COORD_PAIR_LEN
        )
    for name in cfg.test_sites:
        coordinate = cfg.seed_coordinates.get(name)
        if coordinate is not None:
            centers.append((float(coordinate[0]), float(coordinate[1])))
    centers.extend((label.lat, label.lon) for label in labels if label.split == 0)
    return centers


def _near_test(lat: float, lon: float, centers: Sequence[tuple[float, float]]) -> bool:
    return any(
        haversine_m(lat, lon, center_lat, center_lon) <= TEST_EXCLUSION_M
        for center_lat, center_lon in centers
    )


def _available_stacks(cfg: RegionConfig, derived_dir: Path) -> dict[str, Path]:
    stacks: dict[str, Path] = {}
    for name in cfg.aois:
        path = derived_dir / name / "stack.tif"
        if path.exists():
            stacks[name] = path
    return stacks


def _assign_aois(
    labels: Sequence[_LabelPoint],
    cfg: RegionConfig,
    stacks: dict[str, Path],
) -> dict[str, list[_LabelPoint]]:
    grouped: dict[str, list[_LabelPoint]] = {}
    for label in labels:
        best: str | None = None
        best_area = math.inf
        for name in stacks:
            bbox = aoi_bbox(cfg.aois[name])
            if not (bbox[0] <= label.lon <= bbox[2] and bbox[1] <= label.lat <= bbox[3]):
                continue
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < best_area:
                best, best_area = name, area
        if best is not None:
            grouped.setdefault(best, []).append(label)
    return grouped


def _open_stack(name: str, path: Path) -> _Stack:
    with rasterio.open(path) as src:
        if src.crs is None:
            msg = f"stack has no CRS: {path}"
            raise ValueError(msg)
        data = src.read().astype(np.float32)
        transform = src.transform
        nodata = src.nodata
        crs = src.crs
        epsg = src.crs.to_epsg() if hasattr(src.crs, "to_epsg") else None
    if data.shape[0] < EXPECTED_STACK_BANDS:
        msg = f"stack has {data.shape[0]} bands, expected {EXPECTED_STACK_BANDS}: {path}"
        raise ValueError(msg)
    data = data[:EXPECTED_STACK_BANDS]
    valid = np.isfinite(data).all(axis=0)
    if nodata is not None:
        valid &= (data != np.float32(nodata)).all(axis=0)
    return _Stack(
        name=name,
        path=path,
        data=data,
        valid=valid,
        transform=transform,
        crs=str(crs),
        _epsg=epsg,
        to_native=Transformer.from_crs("EPSG:4326", crs, always_xy=True),
        to_wgs84=Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
    )


def _feature_pixel(label: _LabelPoint, stack: _Stack) -> tuple[float, float] | None:
    x, y = stack.to_native.transform(label.lon, label.lat)
    col, row = ~stack.transform @ (x, y)
    if not (0.0 <= col < stack.width and 0.0 <= row < stack.height):
        return None
    return row, col


def _pixel_lonlat(stack: _Stack, row: float, col: float) -> tuple[float, float]:
    x, y = stack.transform @ (col, row)
    lon, lat = stack.to_wgs84.transform(x, y)
    return float(lat), float(lon)


def _crop_ok(stack: _Stack, row: int, col: int, size: int) -> bool:
    if row < 0 or col < 0 or row + size > stack.height or col + size > stack.width:
        return False
    window = stack.valid[row : row + size, col : col + size]
    return float((~window).mean()) <= MAX_NODATA_FRACTION


def _crop(stack: _Stack, row: int, col: int, size: int) -> NDArray[np.float16]:
    window = stack.data[:, row : row + size, col : col + size]
    return np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def _valid_mask(stack: _Stack, row: int, col: int, size: int) -> NDArray[np.float16]:
    return stack.valid[row : row + size, col : col + size].astype(np.float16)


def _window_transform(transform: Affine, row: int, col: int) -> NDArray[np.float64]:
    offset = transform @ Affine.translation(col, row)
    return np.asarray(tuple(offset)[:6], dtype=np.float64)


def _contains_feature(centers: NDArray[np.float64], row: int, col: int, size: int) -> bool:
    if centers.size == 0:
        return False
    inside = (
        (centers[:, 0] >= row)
        & (centers[:, 0] < row + size)
        & (centers[:, 1] >= col)
        & (centers[:, 1] < col + size)
    )
    return bool(inside.any())


def _contains_foreign_split(
    features: NDArray[np.float64] | None, split: int, row: int, col: int, size: int
) -> bool:
    """Return True when a crop contains a feature assigned to another split.

    ``features`` rows are ``(row, col, split)`` in stack pixel coordinates.
    Positive crops containing a test/validation feature are rejected so a
    training crop cannot learn the held-out site even when the target feature
    itself belongs to a training fold.
    """
    if features is None or features.size == 0:
        return False
    inside = (
        (features[:, 0] >= row)
        & (features[:, 0] < row + size)
        & (features[:, 1] >= col)
        & (features[:, 1] < col + size)
        & (features[:, 2] != float(split))
    )
    return bool(inside.any())


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def _ring_center(label: _LabelPoint, distance_m: float, angle: float) -> tuple[float, float]:
    dlat = distance_m * math.cos(angle) / 111_320.0
    scale = max(math.cos(math.radians(label.lat)), 1e-6)
    dlon = distance_m * math.sin(angle) / (111_320.0 * scale)
    return label.lat + dlat, label.lon + dlon


def _role_fold(aoi: AoiConfig) -> int:
    if aoi.role in TEST_ROLES:
        return 0
    if aoi.role == "validation":
        return 1
    if aoi.role == "train":
        return 2
    return 1


def _split_dir(split: int) -> str:
    if split == 0:
        return "test"
    if split == 1:
        return "val"
    return "train"


def _prepare_out(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("test", "val", "train"):
        target = out_dir / sub
        if target.is_dir():
            shutil.rmtree(target)
    index = out_dir / "index.parquet"
    if index.exists():
        index.unlink()


def _write_index(rows: Sequence[dict[str, object]], out_dir: Path, columns: Sequence[str]) -> None:
    frame = pd.DataFrame(list(rows), columns=list(columns))
    frame.to_parquet(out_dir / "index.parquet", index=False)


def _write_patch_shards(samples: Sequence[_PatchSample], out_dir: Path) -> int:
    grouped: dict[str, list[_PatchSample]] = {}
    for sample in samples:
        grouped.setdefault(_split_dir(sample.split), []).append(sample)
    rows: list[dict[str, object]] = []
    for split_name in sorted(grouped):
        folder = out_dir / split_name
        folder.mkdir(parents=True, exist_ok=True)
        items = grouped[split_name]
        for start in range(0, len(items), SHARD_SIZE):
            chunk = items[start : start + SHARD_SIZE]
            shard = f"shard_{start // SHARD_SIZE:05d}.npz"
            path = folder / shard
            np.savez_compressed(
                path,
                x=np.stack([sample.x for sample in chunk]).astype(np.float16),
                y=np.asarray([sample.y for sample in chunk], dtype=np.int8),
                feature_id=np.asarray([sample.feature_id for sample in chunk], dtype=str),
                aoi=np.asarray([sample.aoi for sample in chunk], dtype=str),
                transform=np.stack([sample.transform for sample in chunk]),
                split=np.asarray([sample.split for sample in chunk], dtype=np.int16),
                valid_mask=np.stack([sample.valid_mask for sample in chunk]).astype(np.float16),
            )
            rows.extend(
                {
                    "path": str(path.relative_to(out_dir)),
                    "kind": "patch",
                    "y": int(sample.y),
                    "feature_id": sample.feature_id,
                    "aoi": sample.aoi,
                    "split": int(sample.split),
                    "row": int(sample.row),
                    "col": int(sample.col),
                    "shard": shard,
                }
                for sample in chunk
            )
    return len(rows)


def _write_chip_shards(samples: Sequence[_ChipSample], out_dir: Path) -> int:
    grouped: dict[str, list[_ChipSample]] = {}
    for sample in samples:
        grouped.setdefault(_split_dir(sample.split), []).append(sample)
    rows: list[dict[str, object]] = []
    for split_name in sorted(grouped):
        folder = out_dir / split_name
        folder.mkdir(parents=True, exist_ok=True)
        items = grouped[split_name]
        for start in range(0, len(items), SHARD_SIZE):
            chunk = items[start : start + SHARD_SIZE]
            shard = f"shard_{start // SHARD_SIZE:05d}.npz"
            path = folder / shard
            np.savez_compressed(
                path,
                x=np.stack([sample.x for sample in chunk]).astype(np.float16),
                y=np.stack([sample.y for sample in chunk]).astype(np.float16),
                meta=np.asarray([sample.meta for sample in chunk], dtype=str),
            )
            rows.extend(
                {
                    "path": str(path.relative_to(out_dir)),
                    "kind": "chip",
                    "positive": int(sample.positive),
                    "aoi": sample.aoi,
                    "row": int(sample.row),
                    "col": int(sample.col),
                    "split": int(sample.split),
                    "transform": json.dumps(sample.transform.tolist()),
                    "shard": shard,
                }
                for sample in chunk
            )
    return len(rows)


def _positive_patches(
    stack: _Stack,
    aoi: str,
    label: _LabelPoint,
    row_f: float,
    col_f: float,
    *,
    size: int,
    target: int,
    rng: np.random.Generator,
    test_centers: Sequence[tuple[float, float]],
    features: NDArray[np.float64] | None = None,
) -> list[_PatchSample]:
    samples: list[_PatchSample] = []
    attempts = 0
    limit = max(target * 25, 50)
    split_rejected = 0
    while len(samples) < target and attempts < limit:
        attempts += 1
        row = round(row_f - size / 2 + rng.uniform(-size / 4, size / 4))
        col = round(col_f - size / 2 + rng.uniform(-size / 4, size / 4))
        row = _clamp(row, 0, max(0, stack.height - size))
        col = _clamp(col, 0, max(0, stack.width - size))
        if not _crop_ok(stack, row, col, size):
            continue
        if _contains_foreign_split(features, label.split, row, col, size):
            split_rejected += 1
            continue
        if label.split != 0 and test_centers:
            lat, lon = _pixel_lonlat(stack, row + size / 2, col + size / 2)
            if _near_test(lat, lon, test_centers):
                continue
        samples.append(
            _PatchSample(
                x=_crop(stack, row, col, size),
                y=1,
                feature_id=label.feature_id,
                aoi=aoi,
                transform=_window_transform(stack.transform, row, col),
                split=label.split,
                valid_mask=_valid_mask(stack, row, col, size),
                row=row,
                col=col,
            )
        )
    if split_rejected:
        LOGGER.warning(
            "rejected %d positive crop(s) for %s: crop contained a feature from another split",
            split_rejected,
            label.feature_id,
        )
    return samples


def _negative_patches(
    stack: _Stack,
    aoi: str,
    label: _LabelPoint,
    centers: NDArray[np.float64],
    *,
    size: int,
    target: int,
    rng: np.random.Generator,
    test_centers: Sequence[tuple[float, float]],
) -> list[_PatchSample]:
    samples: list[_PatchSample] = []
    attempts = 0
    limit = max(target * 40, 80)
    ring_attempts = max(target * 4, 20)
    while len(samples) < target and attempts < limit:
        attempts += 1
        if attempts <= ring_attempts:
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            distance = float(rng.uniform(50.0, 300.0))
            lat, lon = _ring_center(label, distance, angle)
            x, y = stack.to_native.transform(lon, lat)
            col_d, row_d = ~stack.transform @ (x, y)
        else:
            row_d = float(rng.uniform(0, max(1, stack.height - size)))
            col_d = float(rng.uniform(0, max(1, stack.width - size)))
        row = _clamp(round(row_d - size / 2), 0, max(0, stack.height - size))
        col = _clamp(round(col_d - size / 2), 0, max(0, stack.width - size))
        if not _crop_ok(stack, row, col, size):
            continue
        if _contains_feature(centers, row, col, size):
            continue
        if label.split != 0 and test_centers:
            center_lat, center_lon = _pixel_lonlat(stack, row + size / 2, col + size / 2)
            if _near_test(center_lat, center_lon, test_centers):
                continue
        samples.append(
            _PatchSample(
                x=_crop(stack, row, col, size),
                y=0,
                feature_id="",
                aoi=aoi,
                transform=_window_transform(stack.transform, row, col),
                split=label.split,
                valid_mask=_valid_mask(stack, row, col, size),
                row=row,
                col=col,
            )
        )
    return samples


def _random_negative_patches(
    stack: _Stack,
    aoi: str,
    centers: NDArray[np.float64],
    *,
    size: int,
    target: int,
    split: int,
    rng: np.random.Generator,
    test_centers: Sequence[tuple[float, float]],
) -> list[_PatchSample]:
    samples: list[_PatchSample] = []
    attempts = 0
    limit = max(target * 30, 60)
    while len(samples) < target and attempts < limit:
        attempts += 1
        row = int(rng.integers(0, max(1, stack.height - size + 1)))
        col = int(rng.integers(0, max(1, stack.width - size + 1)))
        if not _crop_ok(stack, row, col, size):
            continue
        if _contains_feature(centers, row, col, size):
            continue
        if split != 0 and test_centers:
            lat, lon = _pixel_lonlat(stack, row + size / 2, col + size / 2)
            if _near_test(lat, lon, test_centers):
                continue
        samples.append(
            _PatchSample(
                x=_crop(stack, row, col, size),
                y=0,
                feature_id="",
                aoi=aoi,
                transform=_window_transform(stack.transform, row, col),
                split=split,
                valid_mask=_valid_mask(stack, row, col, size),
                row=row,
                col=col,
            )
        )
    return samples


def _build_patches_sync(
    cfg: RegionConfig,
    labels_gpkg: Path,
    splits_path: Path,
    derived_dir: Path,
    out_dir: Path,
    *,
    size: int,
    positive_per_feature: int,
    negative_per_feature: int,
    seed: int,
) -> None:
    labels = _read_labels(labels_gpkg)
    test_centers = _load_test_centers(cfg, labels, splits_path)
    stacks = _available_stacks(cfg, derived_dir)
    grouped = _assign_aois(labels, cfg, stacks)
    rng = np.random.default_rng(seed)
    samples: list[_PatchSample] = []

    for aoi_name in sorted(stacks):
        stack = _open_stack(aoi_name, stacks[aoi_name])
        features = sorted(grouped.get(aoi_name, []), key=lambda item: item.feature_id)
        located: list[tuple[_LabelPoint, float, float]] = []
        for label in features:
            pixel = _feature_pixel(label, stack)
            if pixel is not None:
                located.append((label, pixel[0], pixel[1]))
        centers = (
            np.asarray([(row, col) for _, row, col in located], dtype=np.float64)
            if located
            else np.empty((0, 2), dtype=np.float64)
        )
        feature_splits = (
            np.asarray(
                [(row, col, float(label.split)) for label, row, col in located],
                dtype=np.float64,
            )
            if located
            else None
        )
        for label, row_f, col_f in located:
            samples.extend(
                _positive_patches(
                    stack,
                    aoi_name,
                    label,
                    row_f,
                    col_f,
                    size=size,
                    target=positive_per_feature,
                    rng=rng,
                    test_centers=test_centers,
                    features=feature_splits,
                )
            )
            samples.extend(
                _negative_patches(
                    stack,
                    aoi_name,
                    label,
                    centers,
                    size=size,
                    target=negative_per_feature,
                    rng=rng,
                    test_centers=test_centers,
                )
            )
        if cfg.aois[aoi_name].role == "negative" and not located:
            samples.extend(
                _random_negative_patches(
                    stack,
                    aoi_name,
                    centers,
                    size=size,
                    target=32,
                    split=_role_fold(cfg.aois[aoi_name]),
                    rng=rng,
                    test_centers=test_centers,
                )
            )

    _prepare_out(out_dir)
    written = _write_patch_shards(samples, out_dir)
    if written == 0:
        _write_index([], out_dir, PATCH_INDEX_COLUMNS)
        return
    rows: list[dict[str, object]] = [
        {
            "path": "",
            "kind": "patch",
            "y": int(sample.y),
            "feature_id": sample.feature_id,
            "aoi": sample.aoi,
            "split": int(sample.split),
            "row": int(sample.row),
            "col": int(sample.col),
            "shard": "",
        }
        for sample in samples
    ]
    by_split: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        by_split.setdefault(_split_dir(sample.split), []).append(index)
    for split_name, indices in by_split.items():
        for position, index in enumerate(indices):
            shard = f"shard_{position // SHARD_SIZE:05d}.npz"
            rows[index]["path"] = f"{split_name}/{shard}"
            rows[index]["shard"] = shard
    _write_index(rows, out_dir, PATCH_INDEX_COLUMNS)


def _heatmap(
    features: Sequence[_LabelPoint],
    row_off: int,
    col_off: int,
    *,
    size: int,
    pixels: dict[str, tuple[float, float]],
) -> tuple[NDArray[np.float32], list[_LabelPoint]]:
    heat = np.zeros((size, size), dtype=np.float32)
    present: list[_LabelPoint] = []
    for label in features:
        pixel = pixels.get(label.feature_id)
        if pixel is None:
            continue
        row_f, col_f = pixel
        if not (row_off <= row_f < row_off + size and col_off <= col_f < col_off + size):
            continue
        present.append(label)
        sigma = SIGMA_WEAK if label.weak else SIGMA_MANUAL
        radius = max(1, round(3.0 * sigma))
        center_row = round(row_f) - row_off
        center_col = round(col_f) - col_off
        r0, r1 = max(0, center_row - radius), min(size, center_row + radius + 1)
        c0, c1 = max(0, center_col - radius), min(size, center_col + radius + 1)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        stamp = np.exp(
            -((yy - center_row) ** 2 + (xx - center_col) ** 2) / (2.0 * sigma**2)
        ).astype(np.float32)
        np.maximum(heat[r0:r1, c0:c1], stamp, out=heat[r0:r1, c0:c1])
    return heat, present


def _window_starts(extent: int, size: int, stride: int) -> list[int]:
    if extent < size:
        return []
    starts = list(range(0, extent - size + 1, stride))
    if starts[-1] != extent - size:
        starts.append(extent - size)
    return starts


def _build_chips_sync(  # noqa: PLR0912 - window sweep and sampling policy are explicit
    cfg: RegionConfig,
    labels_gpkg: Path,
    splits_path: Path,
    derived_dir: Path,
    out_dir: Path,
    *,
    size: int,
    stride: int,
    seed: int,
    negative_multiplier: int,
) -> tuple[int, int]:
    labels = _read_labels(labels_gpkg)
    test_centers = _load_test_centers(cfg, labels, splits_path)
    stacks = _available_stacks(cfg, derived_dir)
    grouped = _assign_aois(labels, cfg, stacks)
    rng = np.random.default_rng(seed)
    positives: list[_ChipSample] = []
    negatives: list[_ChipCandidate] = []

    for aoi_name in sorted(stacks):
        stack = _open_stack(aoi_name, stacks[aoi_name])
        features = grouped.get(aoi_name, [])
        pixels: dict[str, tuple[float, float]] = {}
        for label in features:
            pixel = _feature_pixel(label, stack)
            if pixel is not None:
                pixels[label.feature_id] = pixel
        fallback_split = _role_fold(cfg.aois[aoi_name])
        rows = _window_starts(stack.height, size, stride)
        cols = _window_starts(stack.width, size, stride)
        for row in rows:
            for col in cols:
                if not _crop_ok(stack, row, col, size):
                    continue
                heat, present = _heatmap(features, row, col, size=size, pixels=pixels)
                split = min((label.split for label in present), default=fallback_split)
                center_lat, center_lon = _pixel_lonlat(stack, row + size / 2, col + size / 2)
                if split != 0 and _near_test(center_lat, center_lon, test_centers):
                    continue
                transform = _window_transform(stack.transform, row, col)
                meta = json.dumps(
                    {
                        "aoi": aoi_name,
                        "row": row,
                        "col": col,
                        "split": split,
                        "transform": transform.tolist(),
                        "crs": stack.crs,
                        "epsg": stack.crs_epsg(),
                        "size": size,
                    },
                    sort_keys=True,
                )
                if present:
                    positives.append(
                        _ChipSample(
                            x=_crop(stack, row, col, size),
                            y=heat.astype(np.float16),
                            meta=meta,
                            positive=True,
                            aoi=aoi_name,
                            row=row,
                            col=col,
                            split=split,
                            transform=transform,
                        )
                    )
                else:
                    negatives.append(
                        _ChipCandidate(
                            stack=stack,
                            meta=meta,
                            aoi=aoi_name,
                            row=row,
                            col=col,
                            split=split,
                            transform=transform,
                        )
                    )

    target = negative_multiplier * len(positives) if positives else min(len(negatives), 256)
    if len(negatives) > target:
        chosen = np.sort(rng.choice(len(negatives), size=target, replace=False))
        negatives = [negatives[int(index)] for index in chosen]
    negative_samples = [
        _ChipSample(
            x=_crop(candidate.stack, candidate.row, candidate.col, size),
            y=np.zeros((size, size), dtype=np.float16),
            meta=candidate.meta,
            positive=False,
            aoi=candidate.aoi,
            row=candidate.row,
            col=candidate.col,
            split=candidate.split,
            transform=candidate.transform,
        )
        for candidate in negatives
    ]

    samples = positives + negative_samples
    _prepare_out(out_dir)
    written = _write_chip_shards(samples, out_dir)
    if written == 0:
        _write_index([], out_dir, CHIP_INDEX_COLUMNS)
        return 0, 0
    rows: list[dict[str, object]] = [
        {
            "path": "",
            "kind": "chip",
            "positive": int(sample.positive),
            "aoi": sample.aoi,
            "row": int(sample.row),
            "col": int(sample.col),
            "split": int(sample.split),
            "transform": json.dumps(sample.transform.tolist()),
            "shard": "",
        }
        for sample in samples
    ]
    by_split: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        by_split.setdefault(_split_dir(sample.split), []).append(index)
    for split_name, indices in by_split.items():
        for position, index in enumerate(indices):
            shard = f"shard_{position // SHARD_SIZE:05d}.npz"
            rows[index]["path"] = f"{split_name}/{shard}"
            rows[index]["shard"] = shard
    _write_index(rows, out_dir, CHIP_INDEX_COLUMNS)
    return len(positives), len(negatives)


def _dropped_feature_ids(labels_gpkg: Path, patch_dir: Path, target: int) -> tuple[str, ...]:
    """Feature ids that produced fewer than ``target`` positive crops."""
    if target <= 0:
        return ()
    labels = _read_labels(labels_gpkg)
    index = patch_dir / "index.parquet"
    counts: dict[str, int] = {}
    if index.exists():
        frame = pd.read_parquet(index, columns=["y", "feature_id"])
        positives = frame[frame["y"].astype(int) == 1]
        for feature_id, group in positives.groupby("feature_id"):
            counts[str(feature_id)] = len(group)
    dropped = tuple(
        sorted(label.feature_id for label in labels if counts.get(label.feature_id, 0) < target)
    )
    if dropped:
        LOGGER.warning(
            "%d/%d features produced fewer than %d positive crops: %s",
            len(dropped),
            len(labels),
            target,
            ", ".join(dropped[:20]),
        )
    return dropped


def _count_index(path: Path, column: str) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    frame = pd.read_parquet(path, columns=[column])
    values = frame[column].astype(int)
    return int((values == 1).sum()), int((values == 0).sum())


def dataset_stats(
    patch_dir: Path | str | None = None,
    chip_dir: Path | None = None,
) -> DatasetStats:
    """Count patches and chips from their Parquet indexes.

    A string first argument is treated as a region name and ignored, since the
    plan stores datasets under the global ``data/patches`` and ``data/chips``.
    """
    if isinstance(patch_dir, str):
        patch_dir = None
    patch_root = patch_dir if patch_dir is not None else _default_patch_dir()
    chip_root = chip_dir if chip_dir is not None else _default_chip_dir()
    positive_patches, negative_patches = _count_index(patch_root / "index.parquet", "y")
    positive_chips, negative_chips = _count_index(chip_root / "index.parquet", "positive")
    return DatasetStats(
        positive_patches=positive_patches,
        negative_patches=negative_patches,
        positive_chips=positive_chips,
        negative_chips=negative_chips,
        patch_dir=patch_root,
        chip_dir=chip_root,
    )


async def build_patches(
    cfg: RegionConfig,
    region: str,
    *,
    resolution: float,
    size: int,
    positive_per_feature: int,
    negative_per_feature: int,
    out_dir: Path,
    labels_gpkg: Path | None = None,
    splits_path: Path | None = None,
    derived_dir: Path | None = None,
    chip_dir: Path | None = None,
    seed: int = 42,
) -> DatasetStats:
    """Build per-feature patch crops and local/AOI negatives."""
    if resolution <= 0:
        msg = "resolution must be positive"
        raise ValueError(msg)
    if size <= 0:
        msg = "size must be positive"
        raise ValueError(msg)
    if positive_per_feature < 0 or negative_per_feature < 0:
        msg = "crop counts must be non-negative"
        raise ValueError(msg)
    labels = labels_gpkg if labels_gpkg is not None else _default_labels(region)
    splits = splits_path if splits_path is not None else _default_splits()
    derived = derived_dir if derived_dir is not None else _default_derived()
    await asyncio.to_thread(
        _build_patches_sync,
        cfg,
        labels,
        splits,
        derived,
        out_dir,
        size=size,
        positive_per_feature=positive_per_feature,
        negative_per_feature=negative_per_feature,
        seed=seed,
    )
    chip_root = chip_dir if chip_dir is not None else _default_chip_dir()
    positive_chips, negative_chips = _count_index(chip_root / "index.parquet", "positive")
    frame = pd.read_parquet(out_dir / "index.parquet", columns=["y"])
    values = frame["y"].astype(int)
    return DatasetStats(
        positive_patches=int((values == 1).sum()),
        negative_patches=int((values == 0).sum()),
        positive_chips=positive_chips,
        negative_chips=negative_chips,
        patch_dir=out_dir,
        chip_dir=chip_root,
        dropped_feature_ids=_dropped_feature_ids(labels, out_dir, positive_per_feature),
    )


async def build_chips(
    cfg: RegionConfig,
    region: str,
    *,
    resolution: float,
    size: int,
    stride: int,
    out_dir: Path,
    labels_gpkg: Path | None = None,
    splits_path: Path | None = None,
    derived_dir: Path | None = None,
    patch_dir: Path | None = None,
    seed: int = 42,
    negative_multiplier: int = 3,
) -> DatasetStats:
    """Build overlapping context chips with Gaussian heatmap targets."""
    if resolution <= 0:
        msg = "resolution must be positive"
        raise ValueError(msg)
    if size <= 0 or stride <= 0:
        msg = "size and stride must be positive"
        raise ValueError(msg)
    if negative_multiplier < 0:
        msg = "negative_multiplier must be non-negative"
        raise ValueError(msg)
    labels = labels_gpkg if labels_gpkg is not None else _default_labels(region)
    splits = splits_path if splits_path is not None else _default_splits()
    derived = derived_dir if derived_dir is not None else _default_derived()
    positive, negative = await asyncio.to_thread(
        _build_chips_sync,
        cfg,
        labels,
        splits,
        derived,
        out_dir,
        size=size,
        stride=stride,
        seed=seed,
        negative_multiplier=negative_multiplier,
    )
    patch_root = patch_dir if patch_dir is not None else _default_patch_dir()
    positive_patches, negative_patches = _count_index(patch_root / "index.parquet", "y")
    return DatasetStats(
        positive_patches=positive_patches,
        negative_patches=negative_patches,
        positive_chips=positive,
        negative_chips=negative,
        patch_dir=patch_root,
        chip_dir=out_dir,
    )


def read_chip_meta(path: Path) -> list[dict[str, object]]:
    """Read a chip shard's JSON metadata records (helper for consumers/tests)."""
    with np.load(path) as archive:
        meta = archive["meta"]
    records: list[dict[str, object]] = []
    for item in meta.tolist():
        parsed = json.loads(str(item))
        if not isinstance(parsed, dict):
            msg = f"invalid chip meta in {path}"
            raise TypeError(msg)
        records.append(parsed)
    return records
