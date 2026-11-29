"""Eight-view, metric terrain representation shared by every frontier model.

The six legacy terrain bands stay first so the localizer can consume the same
stack as the rest of Earthmark. Two additional views (a 45 degree hillshade and
a 10 m local-relief surface) give the world model and VLM a lighting-independent
view of walls and platforms. Everything here is metric-first; no degree-space
resampling is allowed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import rasterio
from scipy import ndimage

from ..terrain import (
    NODATA,
    _hillshade,
    _local_relief,
    _percentile_normalize,
    sky_view_factor,
)
from .config import VIEW_NAMES

OUT_PX: Final[int] = 512
FOV_M: Final[float] = 512.0
FAST_SVF_PX: Final[int] = 128
NODATA_FLOOR: Final[float] = -9998.0
VIEW_COUNT: Final[int] = len(VIEW_NAMES)
CHACTUN_VIEW_NAMES: Final[tuple[str, ...]] = (
    "panel_0",
    "panel_1",
    "panel_2",
    "gradient",
    "relief",
    "hillshade",
)


def _fill(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all():
        return dem.astype(np.float32, copy=True)
    if not valid.any():
        return np.zeros_like(dem, dtype=np.float32)
    indices = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return np.where(valid, dem, dem[tuple(indices)]).astype(np.float32)


def _norm(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(band, dtype=np.float32)
    mask = valid & np.isfinite(arr) & (arr > NODATA_FLOOR)
    if mask.sum() < 4:
        return np.zeros_like(arr, dtype=np.float32)
    out = _percentile_normalize(np.where(mask, arr, 0.0), mask)
    out[~mask] = 0.0
    return np.clip(out, 0.0, 1.0)


def derive_views(
    dem: np.ndarray,
    resolution_m: float,
    *,
    valid: np.ndarray | None = None,
    fast: bool = False,
) -> np.ndarray:
    """Derive ``(8, H, W)`` float32 views from a metric DEM.

    Args:
        dem: elevation array in metres, shape ``(H, W)``. Nodata may be NaN,
            ``-9999``, or described by ``valid``.
        resolution_m: pixel size in metres.
        valid: optional validity mask. Derived from finite/non-sentinel values
            when omitted.
        fast: downsample the expensive sky-view/relief computations. Used by
            the synthetic on-the-fly engine; real AOIs use exact products.

    Returns:
        Finite, approximately [0, 1] views in :data:`VIEW_NAMES` order.
    """
    if dem.ndim != 2:
        msg = f"dem must be 2-D, got {dem.shape}"
        raise ValueError(msg)
    if resolution_m <= 0:
        msg = "resolution_m must be positive"
        raise ValueError(msg)
    arr = np.asarray(dem, dtype=np.float32)
    mask = np.isfinite(arr) & (arr > NODATA_FLOOR) if valid is None else valid.copy()
    mask &= np.isfinite(arr)
    if mask.sum() < 4:
        return np.zeros((VIEW_COUNT, *arr.shape), dtype=np.float32)

    filled = _fill(arr, mask)
    work = filled
    work_mask = mask
    factor = 1
    if fast and max(arr.shape) > FAST_SVF_PX:
        factor = max(1, math.ceil(max(arr.shape) / FAST_SVF_PX))
        work = cv2.resize(filled, (max(2, arr.shape[1] // factor), max(2, arr.shape[0] // factor)))
        work_mask = cv2.resize(mask.astype(np.uint8), (work.shape[1], work.shape[0])) > 0

    svf, openness = sky_view_factor(work, resolution_m * factor)
    if work.shape != arr.shape:
        svf = cv2.resize(svf, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_LINEAR)
        openness = cv2.resize(
            openness, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    slrm = _local_relief(filled, mask, resolution_m)
    lrm = _local_relief(filled, mask, resolution_m, sigma_m=10.0, clip_m=6.0)
    slope = np.degrees(
        np.arctan(
            np.hypot(
                ndimage.sobel(filled, axis=1) / (8.0 * resolution_m),
                ndimage.sobel(filled, axis=0) / (8.0 * resolution_m),
            )
        )
    ).astype(np.float32)
    hs315 = _hillshade(filled, resolution_m, resolution_m, azimuth_deg=315.0)
    hs45 = _hillshade(filled, resolution_m, resolution_m, azimuth_deg=45.0)

    bands = (
        _norm(filled, mask),
        _norm(slrm, mask),
        _norm(svf, mask),
        _norm(openness, mask),
        _norm(slope, mask),
        _norm(hs315, mask),
        _norm(hs45, mask),
        _norm(lrm, mask),
    )
    views = np.stack(bands).astype(np.float32)
    views[:, ~mask] = 0.0
    return np.nan_to_num(views, nan=0.0, posinf=1.0, neginf=0.0)


def _panel_norm(panel: np.ndarray) -> np.ndarray:
    values = panel[np.isfinite(panel)]
    if values.size == 0:
        return np.zeros_like(panel, dtype=np.float32)
    low, high = np.percentile(values, [2.0, 98.0])
    span = max(float(high - low), 1e-6)
    return np.clip((panel - low) / span, 0.0, 1.0).astype(np.float32)


def derive_chactun_views(
    panels: np.ndarray,
    resolution_m: float = 0.5,
) -> np.ndarray:
    """Map three Chactún visualisation panels to six localizer channels.

    The first three channels preserve the public panels instead of collapsing
    them to luminance. The remaining channels are deterministic derivatives of
    their mean: Sobel magnitude, a 10 px local-relief residual, and a horn
    hillshade. Panel values are visualisation intensities, not elevation, so
    the derivatives are visual proxies; the channel ordering is nevertheless
    identical for training and inference.
    """
    array = np.asarray(panels, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] < 3:
        msg = f"panels must be (C>=3,H,W), got {array.shape}"
        raise ValueError(msg)
    if not np.isfinite(resolution_m) or resolution_m <= 0:
        msg = "resolution_m must be positive"
        raise ValueError(msg)
    first_three = array[:3]
    normalized = np.stack([_panel_norm(band) for band in first_three]).astype(np.float32)
    luma = normalized.mean(axis=0)
    gx = ndimage.sobel(luma, axis=1) / 8.0
    gy = ndimage.sobel(luma, axis=0) / 8.0
    gradient = _panel_norm(np.hypot(gx, gy))
    sigma_px = max(10.0 / max(float(resolution_m), 0.05), 0.5)
    relief = _panel_norm(luma - ndimage.gaussian_filter(luma, sigma=sigma_px, mode="nearest"))
    hillshade = np.clip(
        _hillshade(luma, max(float(resolution_m), 0.05), max(float(resolution_m), 0.05), azimuth_deg=315.0)
        / 255.0,
        0.0,
        1.0,
    ).astype(np.float32)
    views = np.concatenate([normalized, gradient[None], relief[None], hillshade[None]], axis=0)
    return np.nan_to_num(views, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def resize_views(views: np.ndarray, out_px: int = OUT_PX) -> np.ndarray:
    """Resize ``(V, H, W)`` to square ``(V, out_px, out_px)`` without blending nodata."""
    if views.ndim != 3:
        msg = f"views must be (V,H,W), got {views.shape}"
        raise ValueError(msg)
    if views.shape[1:] == (out_px, out_px):
        return views.astype(np.float32, copy=False)
    out = np.empty((views.shape[0], out_px, out_px), dtype=np.float32)
    for index, band in enumerate(views):
        out[index] = cv2.resize(
            np.asarray(band, dtype=np.float32),
            (out_px, out_px),
            interpolation=cv2.INTER_AREA if band.shape[0] >= out_px else cv2.INTER_LINEAR,
        )
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def _read_band(path: Path, index: int = 1) -> tuple[np.ndarray, float]:
    with rasterio.open(path) as ds:
        arr = ds.read(index).astype(np.float32)
        res = float(abs(ds.transform.a))
        nodata = ds.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr, max(res, 1e-6)



def _fallback_views(root: Path, aoi: str, *, out_px: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Use hi-res LiDAR, native NAIP, or the annotation crop when no stack exists.

    The source is explicit in metadata so an inference run never pretends a
    satellite fallback is a terrain stack.
    """
    lidar_dir = root / "data_hires" / "lidar_hi" / aoi
    dem_path = lidar_dir / "dem_0p5m.tif"
    if dem_path.is_file():
        dem, res = _read_band(dem_path)
        valid = np.isfinite(dem)
        views = resize_views(derive_views(dem, res, valid=valid, fast=False), out_px)
        return views, {
            "aoi": aoi,
            "source": str(dem_path),
            "source_kind": "hires_lidar_dem",
            "resolution_m": res,
            "fov_m": res * out_px,
            "views": list(VIEW_NAMES),
        }
    native = root / "data_hires" / "sat_hi" / "naip" / aoi / "native.tif"
    if native.is_file():
        with rasterio.open(native) as ds:
            data = ds.read().astype(np.float32)
            res = float(abs(ds.transform.a))
            crs = ds.crs.to_string() if ds.crs is not None else ""
        panels = np.stack([_canvas_band(data[index]) for index in range(min(3, data.shape[0]))])
        gray = panels.mean(axis=0)
        derived = derive_views(gray, max(res, 0.05), fast=True)
        stacked = np.concatenate([panels, derived[[1, 2, 5]]], axis=0)
        return resize_views(stacked, out_px), {
            "aoi": aoi,
            "source": str(native),
            "source_kind": "native_naip_rgb",
            "resolution_m": res,
            "crs": crs,
            "fov_m": res * out_px,
            "views": list(VIEW_NAMES),
        }
    image_path = root / "data_hires" / "annotation_crops" / f"{aoi}.png"
    if image_path.is_file():
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            gray = cv2.resize(image.astype(np.float32) / 255.0, (out_px, out_px))
            derived = derive_views(gray, 0.5, fast=True)
            return derived, {
                "aoi": aoi,
                "source": str(image_path),
                "source_kind": "annotation_crop_gray",
                "resolution_m": 0.5,
                "fov_m": 0.5 * out_px,
                "views": list(VIEW_NAMES),
            }
    msg = f"no terrain stack or fallback assets for {aoi!r}"
    raise FileNotFoundError(msg)


def _canvas_band(band: np.ndarray) -> np.ndarray:
    arr = np.asarray(band, dtype=np.float32)
    values = arr[np.isfinite(arr)]
    if values.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    low, high = np.percentile(values, [2.0, 98.0])
    return np.clip((arr - low) / max(float(high - low), 1e-6), 0.0, 1.0).astype(np.float32)

def build_views_from_aoi(root: Path, aoi: str, *, out_px: int = OUT_PX) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an existing Earthmark terrain stack and return eight views.

    Supports both ``data_hires/derived/<aoi>`` and ``data/derived/<aoi>``.
    Missing 45 degree / LRM files are derived from the DEM band in the stack.
    """
    candidates = (root / "data_hires" / "derived" / aoi, root / "data" / "derived" / aoi)
    aoi_dir = next((path for path in candidates if path.is_dir()), None)
    if aoi_dir is None:
        return _fallback_views(root, aoi, out_px=out_px)
    stack_path = aoi_dir / "stack.tif"
    if not stack_path.is_file():
        stack_path = aoi_dir / "stack_az315.tif"
    if not stack_path.is_file():
        msg = f"no stack.tif in {aoi_dir}"
        raise FileNotFoundError(msg)

    with rasterio.open(stack_path) as ds:
        raw = ds.read().astype(np.float32)
        nodata = ds.nodata
        crs = ds.crs.to_string() if ds.crs is not None else ""
        res = float(abs(ds.transform.a))
        bounds = tuple(float(value) for value in ds.bounds)
        transform = tuple(float(value) for value in ds.transform[:6])
    if nodata is not None:
        raw[raw == nodata] = np.nan
    if raw.shape[0] < 6:
        raw = np.pad(raw, ((0, 6 - raw.shape[0]), (0, 0), (0, 0)), constant_values=0.0)

    dem_band = raw[0].copy()
    if np.nanmax(dem_band) <= 1.0001:
        # The persisted stack stores normalized DEM, not metres. Recover a
        # relative surface suitable for derivatives from the DEM source.
        dem_path = aoi_dir / "dem_1m.tif"
        if dem_path.is_file():
            dem_band, res = _read_band(dem_path)
        else:
            dem_band = dem_band * 100.0
    valid = np.isfinite(dem_band) & (dem_band > NODATA_FLOOR)
    derived = derive_views(dem_band, res, valid=valid, fast=False)

    extra_45 = aoi_dir / "hillshade_45.tif"
    extra_lrm = aoi_dir / "lrm_5m.tif"
    if extra_45.is_file():
        arr45, _ = _read_band(extra_45)
        derived[6] = _norm(arr45, np.isfinite(arr45))
    if extra_lrm.is_file():
        arr_lrm, _ = _read_band(extra_lrm)
        derived[7] = _norm(arr_lrm, np.isfinite(arr_lrm))

    views = resize_views(derived, out_px)
    meta: dict[str, Any] = {
        "aoi": aoi,
        "crs": crs,
        "resolution_m": res,
        "bounds": bounds,
        "transform": transform,
        "fov_m": res * out_px,
        "views": list(VIEW_NAMES),
        "source": str(stack_path),
    }
    return views, meta


def montage(views: np.ndarray, *, panels: tuple[int, ...] = (3, 4, 5, 6)) -> np.ndarray:
    """Create an RGB-ish 2x2 montage from selected scalar views."""
    panels = tuple(index for index in panels if 0 <= index < views.shape[0]) or (0,)
    while len(panels) < 4:
        panels = panels + (panels[-1],)
    rows = []
    for start in range(0, len(panels), 2):
        row = []
        for idx in panels[start : start + 2]:
            band = np.clip(views[idx], 0.0, 1.0)
            rgb = np.repeat((band * 255).astype(np.uint8)[..., None], 3, axis=2)
            row.append(cv2.resize(rgb, (256, 256)))
        while len(row) < 2:
            row.append(np.zeros((256, 256, 3), dtype=np.uint8))
        rows.append(np.concatenate(row, axis=1))
    while len(rows) < 2:
        rows.append(np.zeros((256, 512, 3), dtype=np.uint8))
    return np.concatenate(rows, axis=0)


def save_montage(views: np.ndarray, path: Path) -> Path:
    """Write a deterministic PNG montage for teacher inspection/debugging."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(montage(views), cv2.COLOR_RGB2BGR))
    return path


def sentinel_mask(views: np.ndarray) -> np.ndarray:
    """Cells that carry any valid view signal."""
    return np.any(np.abs(views) > 1e-6, axis=0)
