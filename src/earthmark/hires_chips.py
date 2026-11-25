"""Hi-res patch/chip builders for filled structure polygons.

This is the 0.5 m structure-boundary path. It differs from the pilot
point-label path in ``chips.py``:

* labels are polygons, and U-Net targets are binary rasterized masks;
* crop sizes are defined in metres and resized to a fixed network input, so
  0.5 m and 1 m stacks see the same 112 m / 512 m field of view;
* every sample records the hillshade azimuth it came from;
* positive chips are rejected when their mask intersects a feature from a
  different fold, and negatives are rejected within 520 m of an eval fold.

Shards store float16 arrays; the index is Parquet.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Final

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from numpy.typing import NDArray
from pyproj import Transformer
from rasterio.features import rasterize
from shapely import transform as shapely_transform_coords
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from .chips import (
    _crop,
    _open_stack,
    _Stack,
    _valid_mask,
)
from .config import RegionConfig
from .geo import bbox_around
from .hires import (
    AZIMUTHS,
    CHIP_FOLD_BUFFER_M,
    PATCH_FOV_M,
    PATCH_INPUT_PX,
    UNET_FOV_M,
    UNET_INPUT_PX,
)

LOGGER = logging.getLogger(__name__)

PATCH_INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "path",
    "kind",
    "y",
    "feature_id",
    "site_id",
    "aoi",
    "split",
    "row",
    "col",
    "azimuth",
    "fov_m",
    "shard",
)
CHIP_INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "path",
    "kind",
    "positive",
    "aoi",
    "row",
    "col",
    "split",
    "azimuth",
    "fov_m",
    "transform",
    "shard",
)
HARD_NEGATIVE_COLUMNS: Final[tuple[str, ...]] = (
    "lon",
    "lat",
    "size_px",
    "source_aoi",
    "split",
    "kind",
    "azimuth",
)
NEGATIVE_FEATURE_BUFFER_M: Final[float] = 20.0
MAX_NODATA_FRACTION: Final[float] = 0.05
POSITIVE_JITTER_M: Final[float] = 2.0
SHARD_SIZE: Final[int] = 256
MIN_PATCHES_PER_FEATURE: Final[int] = 4
MASK_DIMS: Final[int] = 2
MIN_CROP_PIXELS: Final[int] = 2
NEGATIVE_SAMPLE_ATTEMPTS: Final[int] = 40
NEGATIVE_DENSITY: Final[float] = 0.25
HARD_NEGATIVE_LOG_EVERY: Final[int] = 100


@dataclass(frozen=True, slots=True)
class HiResLabel:
    feature_id: str
    site_id: str
    split: int
    geometry: BaseGeometry
    weak: bool
    sensitive: bool = False


@dataclass(frozen=True, slots=True)
class HiResDatasetStats:
    positive_patches: int
    negative_patches: int
    positive_chips: int
    negative_chips: int
    patch_dir: Path
    chip_dir: Path
    dropped_features: tuple[str, ...] = ()


def read_polygon_labels(path: Path) -> list[HiResLabel]:
    """Read the features layer, keeping full polygon geometry."""
    if not path.exists():
        msg = f"labels GeoPackage not found: {path}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(path, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    labels: list[HiResLabel] = []
    for _, row in frame.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        try:
            split = int(row["split"])
        except (TypeError, ValueError) as exc:
            msg = f"feature {row.get('feature_id')!r} has no integer split"
            raise ValueError(msg) from exc
        labels.append(
            HiResLabel(
                feature_id=str(row.get("feature_id", "")),
                site_id=str(row.get("site_id", "")),
                split=split,
                geometry=geometry,
                weak="weak" in str(row.get("annotator", "")).lower(),
                sensitive=bool(row.get("sensitive", False)),
            )
        )
    return labels


def _stack_path(derived_dir: Path, aoi: str, azimuth: int) -> Path:
    direct = derived_dir / aoi / f"stack_az{azimuth}.tif"
    if direct.exists():
        return direct
    return derived_dir / aoi / "stack.tif"


def _project(geometry: BaseGeometry, crs: str) -> BaseGeometry:
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def _fn(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely_transform_coords(geometry, _fn)


def _contains(geometry: BaseGeometry, lon: float, lat: float) -> bool:
    return bool(geometry.covers(Point(lon, lat)))


def _polygon_mask(
    stack: _Stack,
    geometries: list[BaseGeometry],
    row: int,
    col: int,
    size: int,
) -> NDArray[np.float32]:
    """Rasterize filled polygons into a chip window; 1 inside, 0 outside."""
    if not geometries:
        return np.zeros((size, size), dtype=np.float32)
    window_transform = stack.transform @ Affine.translation(col, row)
    shapes = [(geometry, 1) for geometry in geometries]
    mask = rasterize(
        shapes,
        out_shape=(size, size),
        transform=window_transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    )
    return mask.astype(np.float32)


def _window_polygon(stack: _Stack, row: int, col: int, size: int) -> BaseGeometry:
    transform = stack.transform @ Affine.translation(col, row)
    minx, maxy = transform @ (0, 0)
    maxx, miny = transform @ (size, size)
    return box(minx, miny, maxx, maxy)


def _sample_points_in_polygon(
    geometry: BaseGeometry,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """Rejection-sample points inside a polygon's bounds."""
    if count <= 0:
        return []
    minx, miny, maxx, maxy = geometry.bounds
    points: list[tuple[float, float]] = []
    attempts = 0
    max_attempts = max(100 * count, 1_000)
    while len(points) < count and attempts < max_attempts:
        attempts += 1
        lon = float(rng.uniform(minx, maxx))
        lat = float(rng.uniform(miny, maxy))
        if _contains(geometry, lon, lat):
            points.append((lon, lat))
    if not points and geometry.representative_point() is not None:
        point = geometry.representative_point()
        points.append((float(point.x), float(point.y)))
    return points


def _crop_resized(
    stack: _Stack,
    lon: float,
    lat: float,
    *,
    fov_m: float,
    size: int,
) -> tuple[NDArray[np.float16], NDArray[np.float16], Affine] | None:
    x, y = stack.to_native.transform(lon, lat)
    col_f, row_f = ~stack.transform @ (x, y)
    pixels = max(MIN_CROP_PIXELS, round(fov_m / abs(stack.transform.a)))
    col = round(col_f - pixels / 2)
    row = round(row_f - pixels / 2)
    if row < 0 or col < 0 or row + pixels > stack.height or col + pixels > stack.width:
        return None
    window = stack.valid[row : row + pixels, col : col + pixels]
    if float((~window).mean()) > MAX_NODATA_FRACTION:
        return None
    crop = _crop(stack, row, col, pixels)
    valid = _valid_mask(stack, row, col, pixels)
    if pixels != size:
        crop = _resize_float(crop, size)
        valid = _resize_float(valid, size)
    return crop, valid, stack.transform @ Affine.translation(col, row)


def _resize_float(array: NDArray[np.float16], size: int) -> NDArray[np.float16]:
    from PIL import Image  # noqa: PLC0415 - only used for the 1 m branch

    if array.ndim == MASK_DIMS:
        image = Image.fromarray(array.astype(np.float32), mode="F")
        resized = image.resize((size, size), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float16)
    channels = [
        np.asarray(
            Image.fromarray(channel.astype(np.float32), mode="F").resize(
                (size, size), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float16,
        )
        for channel in array
    ]
    return np.stack(channels, axis=0)


def _shard_writer(out_dir: Path) -> tuple[Path, Path]:
    for sub in ("train", "val", "test"):
        target = out_dir / sub
        target.mkdir(parents=True, exist_ok=True)
    return out_dir, out_dir / "index.parquet"


def _write_shard(path: Path, payload: dict[str, NDArray[np.generic]]) -> None:
    np.savez_compressed(path, allow_pickle=True, **payload)


def _index_rows(
    rows: list[dict[str, object]], out_dir: Path, columns: tuple[str, ...]
) -> Path:
    frame = pd.DataFrame(rows, columns=list(columns))
    path = out_dir / "index.parquet"
    frame.to_parquet(path, index=False)
    return path


def _split_dir(split: int) -> str:
    if split == 0:
        return "test"
    if split == 1:
        return "val"
    return "train"


def _foreign_mask_hit(
    mask: NDArray[np.float32],
    *,
    stack: _Stack,
    labels: list[HiResLabel],
    split: int,
    row: int,
    col: int,
    size: int,
) -> bool:
    """True when a positive mask touches a polygon from another fold."""
    if mask.max() <= 0.0:
        return False
    window = _window_polygon(stack, row, col, size)
    for label in labels:
        if label.split == split or label.split < 0:
            continue
        projected = _project(label.geometry, stack.crs)
        if window.intersects(projected):
            return True
    return False


def _near_eval_fold(
    window: BaseGeometry,
    labels: list[HiResLabel],
    stack: _Stack,
    *,
    buffer_m: float = CHIP_FOLD_BUFFER_M,
) -> bool:
    for label in labels:
        if label.split not in (0, 1):
            continue
        projected = _project(label.geometry, stack.crs)
        if window.distance(projected) < buffer_m:
            return True
    return False


def _build_patches_sync(  # noqa: PLR0912 - flat builder checklist
    cfg: RegionConfig,
    labels_path: Path,
    *,
    derived_dir: Path,
    out_dir: Path,
    size: int,
    positive_per_feature: int,
    negative_per_feature: int,
    seed: int,
    hard_negatives: Path | None,
    allowed_roles: set[str] | None,
) -> HiResDatasetStats:
    labels = read_polygon_labels(labels_path)
    by_aoi: dict[str, list[HiResLabel]] = {}
    for label in labels:
        if label.split < 0:
            continue
        point = label.geometry.representative_point()
        for name, aoi in cfg.aois.items():
            center = aoi.center
            bbox = (
                aoi.bbox
                if aoi.bbox is not None
                else bbox_around(center[0], center[1], aoi.buffer_m)
                if center is not None
                else None
            )
            if bbox is None:
                continue
            if bbox[0] <= point.x <= bbox[2] and bbox[1] <= point.y <= bbox[3]:
                by_aoi.setdefault(name, []).append(label)
                break
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    dropped: list[str] = []
    positive_count = 0
    negative_count = 0
    shard_counter = count()
    for aoi_name, aoi_labels in by_aoi.items():
        if allowed_roles is not None and cfg.aois[aoi_name].role not in allowed_roles:
            continue
        azimuth = int(rng.choice(np.asarray(AZIMUTHS)))
        stack_file = _stack_path(derived_dir, aoi_name, azimuth)
        if not stack_file.exists():
            dropped.extend(label.feature_id for label in aoi_labels)
            continue
        stack = _open_stack(aoi_name, stack_file)
        projected_labels = [(_project(label.geometry, stack.crs), label.split) for label in labels]
        eval_geometries = [
            geometry for geometry, split in projected_labels if split in (0, 1)
        ]
        fov = min(PATCH_FOV_M, PATCH_INPUT_PX * abs(stack.transform.a))
        for label in aoi_labels:
            points = _sample_points_in_polygon(
                _project(label.geometry, stack.crs), positive_per_feature, rng
            )
            made = 0
            for lon_native, lat_native in points:
                lon, lat = stack.to_wgs84.transform(lon_native, lat_native)
                result = _crop_resized(stack, lon, lat, fov_m=fov, size=size)
                if result is None:
                    continue
                crop, valid, transform = result
                # A positive crop must contain its own polygon, not only a point.
                col_f, row_f = ~stack.transform @ (lon_native, lat_native)
                row = round(row_f - fov / (2 * abs(stack.transform.a)))
                col = round(col_f - fov / (2 * abs(stack.transform.a)))
                mask = _polygon_mask(
                    stack,
                    [_project(label.geometry, stack.crs)],
                    row,
                    col,
                    round(fov / abs(stack.transform.a)),
                )
                if mask.max() <= 0.0:
                    continue
                if _foreign_mask_hit(
                    mask,
                    stack=stack,
                    labels=labels,
                    split=label.split,
                    row=row,
                    col=col,
                    size=round(fov / abs(stack.transform.a)),
                ):
                    continue
                shard_name = f"shard_{next(shard_counter):05d}.npz"
                rows.append(
                    {
                        "path": f"{_split_dir(label.split)}/{shard_name}",
                        "kind": "patch",
                        "y": 1,
                        "feature_id": label.feature_id,
                        "site_id": label.site_id,
                        "aoi": aoi_name,
                        "split": label.split,
                        "row": row,
                        "col": col,
                        "azimuth": azimuth,
                        "fov_m": fov,
                        "shard": shard_name,
                    }
                )
                payload_path = out_dir / _split_dir(label.split) / shard_name
                _append_shard(
                    payload_path,
                    crop,
                    1,
                    label.feature_id,
                    label.site_id,
                    aoi_name,
                    transform,
                    label.split,
                    valid,
                    azimuth,
                    fov,
                )
                positive_count += 1
                made += 1
                if made >= positive_per_feature:
                    break
            if made == 0:
                dropped.append(label.feature_id)
            for _ in range(negative_per_feature):
                found = _negative_crop(
                    stack,
                    labels,
                    rng,
                    fov_m=fov,
                    size=size,
                    projected=projected_labels,
                    eval_geometries=eval_geometries,
                )
                if found is None:
                    continue
                crop, valid, transform, row, col = found
                shard_name = f"shard_{next(shard_counter):05d}.npz"
                rows.append(
                    {
                        "path": f"{_split_dir(label.split)}/{shard_name}",
                        "kind": "patch",
                        "y": 0,
                        "feature_id": "",
                        "site_id": "",
                        "aoi": aoi_name,
                        "split": label.split,
                        "row": row,
                        "col": col,
                        "azimuth": azimuth,
                        "fov_m": fov,
                        "shard": shard_name,
                    }
                )
                _append_shard(
                    out_dir / _split_dir(label.split) / shard_name,
                    crop,
                    0,
                    "",
                    "",
                    aoi_name,
                    transform,
                    label.split,
                    valid,
                    azimuth,
                    fov,
                )
                negative_count += 1
    if hard_negatives is not None and hard_negatives.exists():
        added = _append_hard_negatives(
            hard_negatives, cfg, derived_dir, out_dir, size=size
        )
        rows.extend(added)
        negative_count += len(added)
    _index_rows(rows, out_dir, PATCH_INDEX_COLUMNS)
    return HiResDatasetStats(
        positive_patches=positive_count,
        negative_patches=negative_count,
        positive_chips=0,
        negative_chips=0,
        patch_dir=out_dir,
        chip_dir=out_dir,
        dropped_features=tuple(sorted(set(dropped))),
    )


def _append_shard(  # noqa: PLR0917 - shard payload is a flat array of columns
    path: Path,
    crop: NDArray[np.float16],
    target: int,
    feature_id: str,
    site_id: str,
    aoi: str,
    transform: Affine,
    split: int,
    valid: NDArray[np.float16],
    azimuth: int,
    fov_m: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "x": np.asarray([crop], dtype=np.float16),
        "y": np.asarray([target], dtype=np.int64),
        "feature_id": np.asarray([feature_id], dtype="U64"),
        "site_id": np.asarray([site_id], dtype="U64"),
        "aoi": np.asarray([aoi], dtype="U32"),
        "transform": np.asarray([tuple(transform)[:6]], dtype=np.float64),
        "split": np.asarray([split], dtype=np.int64),
        "valid_mask": np.asarray([valid], dtype=np.float16),
        "azimuth": np.asarray([azimuth], dtype=np.int64),
        "fov_m": np.asarray([fov_m], dtype=np.float32),
    }
    _write_shard(path, arrays)


def _negative_crop(
    stack: _Stack,
    labels: list[HiResLabel],
    rng: np.random.Generator,
    *,
    fov_m: float,
    size: int,
    projected: list[tuple[BaseGeometry, int]] | None = None,
    eval_geometries: list[BaseGeometry] | None = None,
) -> tuple[NDArray[np.float16], NDArray[np.float16], Affine, int, int] | None:
    pixels = max(MIN_CROP_PIXELS, round(fov_m / abs(stack.transform.a)))
    if pixels >= stack.width or pixels >= stack.height:
        return None
    projected = projected or [
        (_project(label.geometry, stack.crs), label.split) for label in labels
    ]
    eval_geometries = eval_geometries or [
        geometry for geometry, split in projected if split in (0, 1)
    ]
    for _ in range(NEGATIVE_SAMPLE_ATTEMPTS):
        col = int(rng.integers(0, stack.width - pixels))
        row = int(rng.integers(0, stack.height - pixels))
        window = _window_polygon(stack, row, col, pixels)
        if any(
            window.intersects(geometry.buffer(NEGATIVE_FEATURE_BUFFER_M))
            for geometry, _ in projected
        ):
            continue
        if any(window.distance(geometry) < CHIP_FOLD_BUFFER_M for geometry in eval_geometries):
            continue
        valid = stack.valid[row : row + pixels, col : col + pixels]
        if float((~valid).mean()) > MAX_NODATA_FRACTION:
            continue
        crop = _crop(stack, row, col, pixels)
        valid_mask = _valid_mask(stack, row, col, pixels)
        if pixels != size:
            crop = _resize_float(crop, size)
            valid_mask = _resize_float(valid_mask, size)
        return crop, valid_mask, stack.transform @ Affine.translation(col, row), row, col
    return None


def _append_hard_negatives(
    path: Path,
    cfg: RegionConfig,
    derived_dir: Path,
    out_dir: Path,
    *,
    size: int,
) -> list[dict[str, object]]:
    frame = pd.read_parquet(path)
    rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        aoi = str(row.get("source_aoi", ""))
        if aoi not in cfg.aois:
            continue
        azimuth = int(row.get("azimuth", AZIMUTHS[-1]))
        stack_path = _stack_path(derived_dir, aoi, azimuth)
        if not stack_path.exists():
            continue
        stack = _open_stack(aoi, stack_path)
        lon, lat = float(row["lon"]), float(row["lat"])
        fov = float(row.get("fov_m", PATCH_FOV_M))
        result = _crop_resized(stack, lon, lat, fov_m=fov, size=size)
        if result is None:
            continue
        crop, valid, transform = result
        shard_index = len(rows) // SHARD_SIZE
        shard = f"shard_{shard_index:05d}.npz"
        target_path = out_dir / "train" / shard
        _append_shard(
            target_path,
            crop,
            0,
            "",
            "",
            aoi,
            transform,
            2,
            valid,
            azimuth,
            fov,
        )
        x, y = stack.to_native.transform(lon, lat)
        col_f, row_f = ~stack.transform @ (x, y)
        rows.append(
            {
                "path": f"train/{shard}",
                "kind": "hard_negative",
                "y": 0,
                "feature_id": "",
                "site_id": "",
                "aoi": aoi,
                "split": 2,
                "row": round(row_f),
                "col": round(col_f),
                "azimuth": azimuth,
                "fov_m": fov,
                "shard": shard,
            }
        )
    return rows


def _build_chips_sync(  # noqa: PLR0912 - flat window loop
    cfg: RegionConfig,
    labels_path: Path,
    *,
    derived_dir: Path,
    out_dir: Path,
    size: int,
    stride: int,
    seed: int,
    allowed_roles: set[str] | None,
) -> HiResDatasetStats:
    labels = read_polygon_labels(labels_path)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    positives = 0
    negatives = 0
    shard_counter = count()
    for aoi_name, aoi in cfg.aois.items():
        if aoi.role in {"city_test", "negative_control"}:
            continue
        if allowed_roles is not None and aoi.role not in allowed_roles:
            continue
        stack_path = _stack_path(derived_dir, aoi_name, AZIMUTHS[-1])
        if not stack_path.exists():
            continue
        stack = _open_stack(aoi_name, stack_path)
        aoi_labels = []
        center = aoi.center
        bbox = (
            aoi.bbox
            if aoi.bbox is not None
            else bbox_around(center[0], center[1], aoi.buffer_m)
            if center is not None
            else None
        )
        if bbox is None:
            continue
        for label in labels:
            point = label.geometry.representative_point()
            if bbox[0] <= point.x <= bbox[2] and bbox[1] <= point.y <= bbox[3]:
                aoi_labels.append(label)
        if not aoi_labels:
            continue
        geometry_by_fold: dict[int, list[BaseGeometry]] = {}
        for label in aoi_labels:
            projected = _project(label.geometry, stack.crs)
            geometry_by_fold.setdefault(label.split, []).append(projected)
        pixel = round(UNET_FOV_M / abs(stack.transform.a))
        step = max(1, stride)
        for row in range(0, max(1, stack.height - pixel + 1), step):
            for col in range(0, max(1, stack.width - pixel + 1), step):
                window = _window_polygon(stack, row, col, pixel)
                masks = {}
                for split, geometries in geometry_by_fold.items():
                    mask = _polygon_mask(stack, geometries, row, col, pixel)
                    if mask.max() > 0.0:
                        masks[split] = mask
                if masks:
                    split = min(masks)
                    mask = masks[split]
                    if any(other != split for other in masks):
                        continue
                    positive = True
                    target = mask
                    positives += 1
                    kind = "chip"
                else:
                    if _near_eval_fold(window, labels, stack):
                        continue
                    # Skip empty windows far from any label for balance.
                    if rng.random() > NEGATIVE_DENSITY:
                        continue
                    split = 2
                    target = np.zeros((pixel, pixel), dtype=np.float32)
                    positive = False
                    negatives += 1
                    kind = "chip_negative"
                crop = _crop(stack, row, col, pixel)
                valid = _valid_mask(stack, row, col, pixel)
                if pixel != size:
                    crop = _resize_float(crop, size)
                    target = _resize_mask(target, size)
                    valid = _resize_float(valid, size)
                shard = f"shard_{next(shard_counter):05d}.npz"
                target_dir = _split_dir(split)
                created = out_dir / target_dir / shard
                _append_chip(
                    created,
                    crop,
                    target,
                    {
                        "aoi": aoi_name,
                        "row": row,
                        "col": col,
                        "split": split,
                        "positive": positive,
                        "transform": tuple(
                            (stack.transform @ Affine.translation(col, row))[:6]
                        ),
                        "crs": stack.crs,
                        "size": size,
                        "azimuth": AZIMUTHS[-1],
                        "fov_m": UNET_FOV_M,
                    },
                )
                rows.append(
                    {
                        "path": f"{target_dir}/{shard}",
                        "kind": kind,
                        "positive": int(positive),
                        "aoi": aoi_name,
                        "row": row,
                        "col": col,
                        "split": split,
                        "azimuth": AZIMUTHS[-1],
                        "fov_m": UNET_FOV_M,
                        "transform": json.dumps(
                            list((stack.transform @ Affine.translation(col, row))[:6])
                        ),
                        "shard": shard,
                    }
                )
    _index_rows(rows, out_dir, CHIP_INDEX_COLUMNS)
    return HiResDatasetStats(
        positive_patches=0,
        negative_patches=0,
        positive_chips=positives,
        negative_chips=negatives,
        patch_dir=out_dir,
        chip_dir=out_dir,
    )


def _resize_mask(mask: NDArray[np.float32], size: int) -> NDArray[np.float32]:
    from PIL import Image  # noqa: PLC0415

    image = Image.fromarray(mask.astype(np.float32), mode="F")
    resized = image.resize((size, size), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.float32)


def _append_chip(
    path: Path,
    crop: NDArray[np.float16],
    target: NDArray[np.float32],
    meta: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "x": np.asarray([crop], dtype=np.float16),
        "y": np.asarray([target], dtype=np.float16),
        "meta": np.asarray([json.dumps(meta, sort_keys=True)], dtype="U1024"),
    }
    _write_shard(path, arrays)


async def build_hires_patches(
    cfg: RegionConfig,
    labels_path: Path,
    *,
    derived_dir: Path,
    out_dir: Path,
    size: int = PATCH_INPUT_PX,
    positive_per_feature: int = 20,
    negative_per_feature: int = 40,
    seed: int = 42,
    hard_negatives: Path | None = None,
    roles: tuple[str, ...] = (),
) -> HiResDatasetStats:
    """Build azimuth-aware 112 m patch crops from filled polygons."""
    return await asyncio.to_thread(
        _build_patches_sync,
        cfg,
        labels_path,
        derived_dir=derived_dir,
        out_dir=out_dir,
        size=size,
        positive_per_feature=positive_per_feature,
        negative_per_feature=negative_per_feature,
        seed=seed,
        hard_negatives=hard_negatives,
        allowed_roles=set(roles) if roles else None,
    )


async def build_hires_chips(
    cfg: RegionConfig,
    labels_path: Path,
    *,
    derived_dir: Path,
    out_dir: Path,
    size: int = UNET_INPUT_PX,
    stride: int = 256,
    seed: int = 42,
    roles: tuple[str, ...] = (),
) -> HiResDatasetStats:
    """Build 512 m chips with binary polygon masks and fold isolation."""
    return await asyncio.to_thread(
        _build_chips_sync,
        cfg,
        labels_path,
        derived_dir=derived_dir,
        out_dir=out_dir,
        size=size,
        stride=stride,
        seed=seed,
        allowed_roles=set(roles) if roles else None,
    )


def write_hard_negatives(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write the hard-negative Parquet with the canonical schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(HARD_NEGATIVE_COLUMNS)).to_parquet(path, index=False)
    return path
