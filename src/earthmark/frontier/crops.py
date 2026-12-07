"""Annotation-crop geometry shared by Arizona training, evaluation, and UI.

The annotation crops are stored in WGS84 bounds while the LiDAR products are
metric UTM rasters.  Resizing a whole terrain stack to 1024 pixels changes the
field of view and silently misaligns every label.  These helpers crop every
source to the annotation bounds first, then derive the metric views.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy import ndimage as ndi
from shapely.ops import transform as transform_geometry

from earthmark.frontier.views import NODATA_FLOOR, VIEW_NAMES, derive_views, resize_views

if TYPE_CHECKING:
    from pathlib import Path

CROP_SIZE: Final[int] = 1024
TARGET_CRS: Final[str] = "EPSG:26912"
GEOGRAPHIC_CRS: Final[str] = "EPSG:4326"


def crop_meta(root: Path, crop: str) -> dict[str, Any]:
    """Read one annotation crop's WGS84 bounds and display size."""
    path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def projected_bounds(meta: dict[str, Any]) -> tuple[float, float, float, float]:
    """Project the annotation WGS84 bounds to the metre grid used by LiDAR."""
    transformer = Transformer.from_crs(GEOGRAPHIC_CRS, TARGET_CRS, always_xy=True)
    west, east = float(meta["west"]), float(meta["east"])
    south, north = float(meta["south"]), float(meta["north"])
    corners = [
        transformer.transform(west, south),
        transformer.transform(west, north),
        transformer.transform(east, south),
        transformer.transform(east, north),
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def crop_mpp(meta: dict[str, Any], *, size: int = CROP_SIZE) -> float:
    """Metres per annotation-crop pixel from the projected bounds."""
    west, south, east, north = projected_bounds(meta)
    return float(((east - west) + (north - south)) / (2.0 * size))


def geometry_mask(
    geometry: Any,
    meta: dict[str, Any],
    *,
    size: int = CROP_SIZE,
) -> np.ndarray:
    """Rasterize a WGS84 polygon into the annotation crop's metre grid."""
    if not meta:
        return np.zeros((size, size), dtype=np.uint8)
    transformer = Transformer.from_crs(GEOGRAPHIC_CRS, TARGET_CRS, always_xy=True)
    projected = transform_geometry(transformer.transform, geometry)
    west, south, east, north = projected_bounds(meta)
    transform = rasterio.transform.from_bounds(west, south, east, north, size, size)
    return rasterize(
        [(projected, 1)],
        out_shape=(size, size),
        transform=transform,
        fill=0,
        dtype="uint8",
    )


def _read_window(path: Path, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, float]:
    with rasterio.open(path) as ds:
        window = from_bounds(*bounds, transform=ds.transform)
        data = ds.read(
            1,
            window=window,
            boundless=True,
            fill_value=np.nan,
        ).astype(np.float32)
        resolution = float(abs(ds.transform.a))
        nodata = ds.nodata
    if nodata is not None:
        data[data == nodata] = np.nan
    data[~np.isfinite(data) | (data <= NODATA_FLOOR)] = np.nan
    return data, max(resolution, 1e-6)


def _from_dem(
    root: Path,
    path: Path,
    crop: str,
    out_px: int,
    *,
    fast: bool,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    meta = crop_meta(root, crop)
    if not meta:
        msg = f"annotation metadata missing for {crop!r}"
        raise FileNotFoundError(msg)
    crop_bounds = projected_bounds(meta) if bounds is None else bounds
    dem, resolution = _read_window(path, crop_bounds)
    if not np.isfinite(dem).any():
        msg = f"annotation crop {crop!r} has no valid pixels in {path}"
        raise ValueError(msg)
    views = resize_views(derive_views(dem, resolution, fast=fast), out_px)
    return views, {
        "aoi": crop,
        "source": str(path),
        "source_kind": "annotation_lidar_dem",
        "resolution_m": resolution,
        "bounds_projected": list(crop_bounds),
        "fov_m": float(max(crop_bounds[2] - crop_bounds[0], crop_bounds[3] - crop_bounds[1])),
        "views": list(VIEW_NAMES),
    }


def build_bounds_views(
    root: Path,
    crop: str,
    bounds: tuple[float, float, float, float],
    *,
    out_px: int,
    fast: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build views from an explicit projected window, e.g. frozen sample bounds."""
    for path in (
        root / "data_hires" / "lidar_hi" / crop / "dem_0p5m.tif",
        root / "data_hires" / "derived" / crop / "dem_1m.tif",
    ):
        if not path.is_file():
            continue
        probe, _ = _read_window(path, bounds)
        if not np.isfinite(probe).any() or np.isfinite(probe).mean() < 0.8:
            continue
        try:
            return _from_dem(root, path, crop, out_px, fast=fast, bounds=bounds)
        except ValueError:
            continue
    msg = f"no terrain source covers explicit bounds for {crop!r}"
    raise FileNotFoundError(msg)


def geometry_mask_bounds(
    geometry: Any,
    bounds: tuple[float, float, float, float],
    *,
    size: int,
) -> np.ndarray:
    """Rasterize a WGS84 polygon into an explicit projected window."""
    transformer = Transformer.from_crs(GEOGRAPHIC_CRS, TARGET_CRS, always_xy=True)
    projected = transform_geometry(transformer.transform, geometry)
    transform = rasterio.transform.from_bounds(*bounds, size, size)
    return rasterize(
        [(projected, 1)],
        out_shape=(size, size),
        transform=transform,
        fill=0,
        dtype="uint8",
    )


def _from_image(
    root: Path,
    path: Path,
    crop: str,
    out_px: int,
    *,
    fast: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        msg = f"cannot read annotation image {path}"
        raise FileNotFoundError(msg)
    meta = crop_meta(root, crop)
    resolution = crop_mpp(meta, size=image.shape[1]) if meta else 0.5
    gray = cv2.resize(image.astype(np.float32) / 255.0, (out_px, out_px))
    views = derive_views(gray, max(resolution, 0.05), fast=fast)
    return views, {
        "aoi": crop,
        "source": str(path),
        "source_kind": "annotation_crop_gray",
        "resolution_m": resolution,
        "fov_m": resolution * out_px,
        "views": list(VIEW_NAMES),
    }


def build_crop_views(
    root: Path,
    crop: str,
    *,
    out_px: int = CROP_SIZE,
    fast: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build views from the source clipped to the annotation bounds.

    Preference is a 0.5 m LiDAR DEM, then the 1 m derived DEM, then the
    annotation hillshade.  No source is stretched across a larger terrain
    stack, so labels and views share the same field of view.
    """
    meta = crop_meta(root, crop)
    if not meta:
        msg = f"annotation metadata missing for {crop!r}"
        raise FileNotFoundError(msg)
    lidar = root / "data_hires" / "lidar_hi" / crop / "dem_0p5m.tif"
    if lidar.is_file():
        return _from_dem(root, lidar, crop, out_px, fast=fast)
    derived = root / "data_hires" / "derived" / crop / "dem_1m.tif"
    if derived.is_file():
        return _from_dem(root, derived, crop, out_px, fast=fast)
    image = root / "data_hires" / "annotation_crops" / f"{crop}.png"
    if image.is_file():
        return _from_image(root, image, crop, out_px, fast=fast)
    msg = f"no annotation-aligned terrain for {crop!r}"
    raise FileNotFoundError(msg)


def build_naip_bands(
    root: Path,
    crop: str,
    bounds: tuple[float, float, float, float],
    *,
    size: int,
) -> np.ndarray:
    """Warp the public 4-band NAIP crop onto the metric terrain grid."""
    base = root / "data_hires" / "sat_hi" / "naip" / crop
    path = next(
        (
            candidate
            for candidate in (
                base / "native_full_utm12.tif",
                base / "native_utm12.tif",
                base / "native.tif",
            )
            if candidate.is_file()
        ),
        None,
    )
    output = np.zeros((4, size, size), dtype=np.float32)
    if path is None:
        png_path = root / "data_hires" / "annotation_crops" / f"{crop}.png"
        if not png_path.is_file():
            return output
        bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return output
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        if rgb.shape[:2] != (size, size):
            interp = cv2.INTER_AREA if rgb.shape[0] >= size else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (size, size), interpolation=interp)
        output[0] = rgb[:, :, 0]
        output[1] = rgb[:, :, 1]
        output[2] = rgb[:, :, 2]
        output[3] = 0.299 * output[0] + 0.587 * output[1] + 0.114 * output[2]
        valid = np.isfinite(output[0])
    else:
        transform = rasterio.transform.from_bounds(*bounds, size, size)
        with rasterio.open(path) as dataset:
            for index in range(1, min(4, dataset.count) + 1):
                reproject(
                    source=rasterio.band(dataset, index),
                    destination=output[index - 1],
                    dst_transform=transform,
                    dst_crs=TARGET_CRS,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                )
        valid = np.isfinite(output[0]) & (output[0] > 0)
        if float(valid.mean()) < 0.95:
            msg = f"NAIP coverage for {crop!r} is only {valid.mean():.3f} valid"
            raise ValueError(msg)
        if not valid.all():
            nearest = ndi.distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
            assert isinstance(nearest, tuple)  # scipy returns per-axis index arrays
            output = output[:, nearest[0], nearest[1]]
    for index in range(4):
        band = output[index]
        finite = band[np.isfinite(band)]
        if finite.size and float(np.nanmax(finite)) > 1.5:
            output[index] = np.clip(band / 255.0, 0.0, 1.0)
        elif finite.size:
            output[index] = np.clip(band, 0.0, 1.0)
        else:
            output[index] = 0.0
    return np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
