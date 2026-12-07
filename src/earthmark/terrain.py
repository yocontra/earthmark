"""Bare-earth terrain derivatives from 0.5 m QL1 lidar or 1 m 3DEP DEM.

The hi-res stack has six bands: elevation, 5 m smoothed local relief (SLRM),
sky-view factor (SVF) at 5 m, positive openness at 5 m, slope, and hillshade.
Four azimuth stacks are written (45/135/225/315); ``stack.tif`` aliases the
315 degree stack for legacy consumers.

All raster work runs in worker threads so callers stay async. A DEM whose
projected product memory would exceed 8 GB is rejected with ``TerrainError``;
the caller must clip the AOI to smaller blocks first.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] - fixed argv, no shell
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import anyio
import numpy as np
import rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.fill import fillnodata
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

NODATA: Final[float] = -9999.0
SRC_NODATA_FLOOR: Final[float] = -9999.0
LRM_SIGMA_M: Final[float] = 5.0
LRM_CLIP_M: Final[float] = 3.0
SVF_RADIUS_M: Final[float] = 5.0
SVF_DIRECTIONS: Final[int] = 16
PERCENTILE_LOW: Final[float] = 2.0
PERCENTILE_HIGH: Final[float] = 98.0
HILLSHADE_ALTITUDE_DEG: Final[float] = 45.0
HILLSHADE_Z_FACTOR: Final[float] = 2.0
HILLSHADE_AZIMUTHS: Final[tuple[int, ...]] = (45, 135, 225, 315)
STACK_BANDS: Final[tuple[str, ...]] = (
    "dem",
    "slrm_5m",
    "svf_5m",
    "positive_openness_5m",
    "slope",
    "hillshade_315",
)
STACK_BAND_COUNT: Final[int] = len(STACK_BANDS)
STACK_NDIM: Final[int] = 3
MIN_VALID_FRACTION: Final[float] = 0.95
PREVIEW_MAX_PX: Final[int] = 1600
PREVIEW_RESOLUTION_M: Final[float] = 0.25
NATIVE_CROP_M: Final[float] = 800.0
MIN_CROP_SIDE: Final[int] = 2
PDAL_TIMEOUT_S: Final[int] = 3600
LRM_MEAN_TOLERANCE: Final[float] = 0.05
NORMALIZED_SLACK: Final[float] = 1e-6
MAX_PRODUCT_MEMORY_GB: Final[float] = 8.0
OCCLUSION_BUFFER_M: Final[float] = 10.0
GROUND_CLASSES: Final[tuple[int, ...]] = (2, 8, 20)


class _CrsLike(Protocol):
    def to_string(self) -> str: ...


class TerrainError(RuntimeError):
    """Raised when a DEM cannot be turned into a terrain stack."""


@dataclass(frozen=True, slots=True)
class GroundReport:
    """Ground-classification provenance for a LAZ-derived DEM."""

    ground_method: str
    class_counts: dict[str, int]
    class2_fraction: float
    point_count: int
    resolution_m: float
    slope_filter: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "ground_method": self.ground_method,
            "class_counts": self.class_counts,
            "class2_fraction": self.class2_fraction,
            "point_count": self.point_count,
            "resolution_m": self.resolution_m,
            "slope_filter": self.slope_filter,
        }


@dataclass(frozen=True, slots=True)
class TerrainResult:
    out_dir: Path
    stack: Path
    dem: Path
    preview: Path
    crs: str
    resolution_m: float
    valid_fraction: float
    azimuths: tuple[int, ...] = HILLSHADE_AZIMUTHS
    stacks: tuple[Path, ...] = ()
    qa: Path | None = None


@dataclass(frozen=True, slots=True)
class _DemRaster:
    array: np.ndarray
    valid: np.ndarray
    transform: Affine
    crs: _CrsLike
    nodata: float | None
    width: int
    height: int
    xres: float
    yres: float


@dataclass(frozen=True, slots=True, eq=False)
class _Products:
    dem: np.ndarray
    slrm: np.ndarray
    svf: np.ndarray
    openness: np.ndarray
    slope: np.ndarray
    hillshades: dict[int, np.ndarray]
    stacks: dict[int, np.ndarray]
    preview: Image.Image


# --------------------------------------------------------------------------
# Pure numeric helpers
# --------------------------------------------------------------------------


def _fill_nodata(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Nearest-neighbour fill so edge-aware filters never see nodata walls."""
    if valid.all():
        return dem
    mask = valid.astype(np.uint8)
    filled = fillnodata(dem.astype(np.float64), mask=mask, max_search_distance=1000.0)
    holes = ~np.isfinite(filled) | (filled <= SRC_NODATA_FLOOR)
    if holes.any():
        # cast: the return type widens to ``None`` only for return_distances.
        indices = cast(
            "np.ndarray",
            ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True),
        )
        filled = np.where(holes, dem[tuple(indices)], filled)
    return filled.astype(np.float32)


def _horn_gradients(dem: np.ndarray, xres: float, yres: float) -> tuple[np.ndarray, np.ndarray]:
    """Horn 3x3 gradients; returns (dz/dx east, dz/dy north) at every cell."""
    padded = np.pad(dem, 1, mode="edge")
    top, mid, bottom = padded[:-2], padded[1:-1], padded[2:]
    dzdx = (
        (top[:, 2:] + 2.0 * mid[:, 2:] + bottom[:, 2:])
        - (top[:, :-2] + 2.0 * mid[:, :-2] + bottom[:, :-2])
    ) / (8.0 * xres)
    dzdy = (
        (top[:, :-2] + 2.0 * top[:, 1:-1] + top[:, 2:])
        - (bottom[:, :-2] + 2.0 * bottom[:, 1:-1] + bottom[:, 2:])
    ) / (8.0 * yres)
    return dzdx, dzdy


def _hillshade(
    dem: np.ndarray,
    xres: float,
    yres: float,
    *,
    azimuth_deg: float,
    altitude_deg: float = HILLSHADE_ALTITUDE_DEG,
    z_factor: float = HILLSHADE_Z_FACTOR,
) -> np.ndarray:
    """Horn hillshade (0-255) with edges computed by edge padding."""
    dzdx, dzdy = _horn_gradients(dem, xres, yres)
    dzdx *= z_factor
    dzdy *= z_factor
    normal = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    azimuth = math.radians(azimuth_deg)
    altitude = math.radians(altitude_deg)
    light = np.array(
        [
            math.sin(azimuth) * math.cos(altitude),
            math.cos(azimuth) * math.cos(altitude),
            math.sin(altitude),
        ],
        dtype=np.float32,
    )
    illumination = np.clip(normal @ light, 0.0, 1.0)
    return (illumination * 255.0).astype(np.float32)


def _slope_degrees(dem: np.ndarray, xres: float, yres: float) -> np.ndarray:
    dzdx, dzdy = _horn_gradients(dem, xres, yres)
    radians = np.arctan(np.hypot(dzdx, dzdy))
    return np.degrees(radians).astype(np.float32)


def _local_relief_filled(
    filled: np.ndarray,
    valid: np.ndarray,
    resolution_m: float,
    *,
    sigma_m: float = LRM_SIGMA_M,
    clip_m: float = LRM_CLIP_M,
) -> np.ndarray:
    sigma_px = max(sigma_m / resolution_m, 0.5)
    smooth = ndimage.gaussian_filter(filled, sigma=sigma_px, mode="nearest")
    lrm = np.clip(filled - smooth, -clip_m, clip_m).astype(np.float32)
    lrm[~valid] = NODATA
    return lrm


def _local_relief(
    dem: np.ndarray,
    valid: np.ndarray,
    resolution_m: float,
    *,
    sigma_m: float = LRM_SIGMA_M,
    clip_m: float = LRM_CLIP_M,
) -> np.ndarray:
    return _local_relief_filled(
        _fill_nodata(dem, valid), valid, resolution_m, sigma_m=sigma_m, clip_m=clip_m
    )


def sky_view_factor(
    dem: np.ndarray,
    resolution_m: float,
    *,
    radius_m: float = SVF_RADIUS_M,
    directions: int = SVF_DIRECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (SVF, positive openness) normalised to 1 on flat ground.

    The horizon is the maximum elevation angle over rays in each direction up
    to ``radius_m``. SVF is ``1 - mean(sin(horizon))``; positive openness is
    ``1 - mean(horizon / (pi/2))``. Both are local (no 10 m smoothing).
    """
    if resolution_m <= 0.0:
        msg = "resolution_m must be positive"
        raise ValueError(msg)
    radius_px = max(1, round(radius_m / resolution_m))
    rows, cols = dem.shape
    padded = np.pad(dem, radius_px, mode="edge")
    horizon = np.zeros(dem.shape, dtype=np.float32)
    angles = np.linspace(0.0, math.pi, directions, endpoint=False, dtype=np.float32)
    for angle in angles:
        dx = math.cos(float(angle))
        dy = math.sin(float(angle))
        direction = np.zeros_like(horizon)
        for step in range(1, radius_px + 1):
            row_offset = round(dy * step)
            col_offset = round(dx * step)
            if row_offset == 0 and col_offset == 0:
                continue
            row_start = radius_px + row_offset
            col_start = radius_px + col_offset
            neighbour = padded[row_start : row_start + rows, col_start : col_start + cols]
            rise = (neighbour - dem) / (step * resolution_m)
            direction = np.maximum(direction, rise)
        angle_grid = np.arctan(direction)
        horizon += angle_grid
    mean_horizon = horizon / float(directions)
    svf = np.clip(1.0 - np.sin(mean_horizon), 0.0, 1.0)
    openness = np.clip(1.0 - (mean_horizon / (math.pi / 2.0)), 0.0, 1.0)
    return svf.astype(np.float32), openness.astype(np.float32)


def _percentile_normalize(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = band[valid]
    if values.size == 0:
        msg = "cannot normalize an empty band"
        raise TerrainError(msg)
    low, high = np.percentile(values, [PERCENTILE_LOW, PERCENTILE_HIGH])
    span = float(high - low)
    if span <= 0.0:
        return np.zeros_like(band, dtype=np.float32)
    scaled = np.clip((band - float(low)) / span, 0.0, 1.0)
    return scaled.astype(np.float32)


def _mask(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = array.astype(np.float32, copy=True)
    out[~valid] = NODATA
    return out


def _stack_for_products(
    products: _Products,
    azimuth: int,
    valid: np.ndarray,
) -> np.ndarray:
    """Assemble one six-band stack from the shared products and an azimuth."""
    hillshade = products.hillshades[azimuth]
    dem_norm = _percentile_normalize(np.where(valid, products.dem, 0.0), valid)
    slrm_values = np.where(np.isfinite(products.slrm), products.slrm, 0.0)
    slrm_norm = _percentile_normalize(slrm_values, valid)
    slope_norm = _percentile_normalize(products.slope, valid)
    hs_norm = _percentile_normalize(hillshade, valid)
    stack = np.stack(
        [
            dem_norm,
            slrm_norm,
            products.svf,
            products.openness,
            slope_norm,
            hs_norm,
        ]
    ).astype(np.float32)
    stack[:, ~valid] = NODATA
    return stack


def _derive_products(raster: _DemRaster) -> _Products:
    dem = raster.array
    valid = raster.valid
    xres, yres = raster.xres, raster.yres
    filled = _fill_nodata(dem, valid)
    hillshades = {
        azimuth: _hillshade(filled, xres, yres, azimuth_deg=azimuth)
        for azimuth in HILLSHADE_AZIMUTHS
    }
    slope = _slope_degrees(filled, xres, yres)
    slrm = _local_relief_filled(filled, valid, raster.xres)
    svf, openness = sky_view_factor(filled, raster.xres)
    svf[~valid] = NODATA
    openness[~valid] = NODATA
    base = _Products(
        dem=_mask(dem, valid),
        slrm=slrm,
        svf=svf,
        openness=openness,
        slope=_mask(slope, valid),
        hillshades={azimuth: _mask(band, valid) for azimuth, band in hillshades.items()},
        stacks={},
        preview=_preview_rgb(hillshades[HILLSHADE_AZIMUTHS[-1]], slrm, valid),
    )
    stacks = {azimuth: _stack_for_products(base, azimuth, valid) for azimuth in HILLSHADE_AZIMUTHS}
    return _Products(
        dem=base.dem,
        slrm=base.slrm,
        svf=base.svf,
        openness=base.openness,
        slope=base.slope,
        hillshades=base.hillshades,
        stacks=stacks,
        preview=base.preview,
    )


# --------------------------------------------------------------------------
# Raster I/O
# --------------------------------------------------------------------------


def _read_dem(path: Path) -> _DemRaster:
    try:
        with rasterio.open(path) as ds:
            if ds.crs is None:
                msg = f"DEM has no CRS: {path}"
                raise TerrainError(msg)
            array = ds.read(1).astype(np.float32, copy=False)
            nodata = float(ds.nodata) if ds.nodata is not None else None
            transform = ds.transform
            width, height = ds.width, ds.height
            crs = ds.crs
    except rasterio.errors.RasterioError as exc:
        msg = f"cannot read DEM {path}: {exc}"
        raise TerrainError(msg) from exc

    valid = np.isfinite(array)
    if nodata is not None:
        valid &= array != nodata
    valid &= array > SRC_NODATA_FLOOR
    if not valid.any():
        msg = f"DEM contains no valid elevation cells: {path}"
        raise TerrainError(msg)

    xres = float(abs(transform.a))
    yres = float(abs(transform.e))
    if xres <= 0.0 or yres <= 0.0:
        msg = f"DEM has a degenerate pixel size: {path}"
        raise TerrainError(msg)
    return _DemRaster(
        array=array,
        valid=valid,
        transform=transform,
        crs=crs,
        nodata=nodata,
        width=width,
        height=height,
        xres=xres,
        yres=yres,
    )


def _write_raster(
    dest: Path,
    data: np.ndarray,
    transform: Affine,
    crs: _CrsLike,
    *,
    count: int,
    nodata: float,
) -> None:
    profile: dict[str, object] = {
        "driver": "GTiff",
        "height": data.shape[-2],
        "width": data.shape[-1],
        "count": count,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
        "predictor": 3,
    }
    with rasterio.open(dest, "w", **profile) as dst:
        if count == 1:
            dst.write(data.astype(np.float32), 1)
        else:
            dst.write(data.astype(np.float32))


def _bbox_4326(raster: _DemRaster) -> tuple[float, float, float, float]:
    bounds = array_bounds(raster.height, raster.width, raster.transform)
    west, south, east, north = transform_bounds(raster.crs, "EPSG:4326", *bounds, densify_pts=21)
    return (float(west), float(south), float(east), float(north))


def _preview_rgb(hillshade: np.ndarray, slrm: np.ndarray, valid: np.ndarray) -> Image.Image:
    step = max(1, math.ceil(max(hillshade.shape) / PREVIEW_MAX_PX))
    shade = hillshade[::step, ::step]
    relief = slrm[::step, ::step]
    keep = valid[::step, ::step]
    shade = np.where(keep, shade, 0.0)
    relief = np.where(keep, relief, 0.0)
    shade8 = np.clip(shade, 0.0, 255.0).astype(np.uint8)
    norm = np.clip((relief + LRM_CLIP_M) / (2.0 * LRM_CLIP_M), 0.0, 1.0)
    color = colormaps["RdYlBu_r"](norm)[..., :3] * 255.0
    modulation = 0.35 + 0.65 * (shade8.astype(np.float32) / 255.0)
    relief_rgb = np.clip(color * modulation[..., None], 0.0, 255.0).astype(np.uint8)
    gray = np.repeat(shade8[..., None], 3, axis=2)
    separator = np.full((gray.shape[0], 4, 3), 255, dtype=np.uint8)
    composite = np.concatenate([gray, separator, relief_rgb], axis=1)
    return Image.fromarray(composite, mode="RGB")


def _write_preview(path: Path, image: Image.Image) -> None:
    image.save(path, optimize=True)


def _write_native_preview(out_dir: Path, products: _Products) -> Path:
    """Write a 2x nearest-neighbour QA preview at 0.25 m (not a measurement)."""
    image = products.preview
    upsampled = image.resize((image.width * 2, image.height * 2), resample=Image.Resampling.NEAREST)
    path = out_dir / "preview_0.25m.png"
    upsampled.save(path, optimize=True)
    return path


def _native_crop(
    out_dir: Path,
    raster: _DemRaster,
    products: _Products,
) -> Path | None:
    """Crop an 800 m native-resolution stack window around the DEM centre."""
    if raster.xres <= 0.0:
        return None
    half_px = round(NATIVE_CROP_M / (2.0 * raster.xres))
    centre_row = raster.height // 2
    centre_col = raster.width // 2
    row0 = max(0, centre_row - half_px)
    row1 = min(raster.height, centre_row + half_px)
    col0 = max(0, centre_col - half_px)
    col1 = min(raster.width, centre_col + half_px)
    if row1 - row0 < MIN_CROP_SIDE or col1 - col0 < MIN_CROP_SIDE:
        return None
    stack = list(products.stacks.values())[-1]
    crop = stack[:, row0:row1, col0:col1]
    transform = raster.transform @ Affine.translation(col0, row0)
    path = out_dir / f"native_{int(NATIVE_CROP_M)}m.tif"
    _write_raster(
        path,
        crop,
        transform,
        raster.crs,
        count=STACK_BAND_COUNT,
        nodata=NODATA,
    )
    return path


def _persist_products(out_dir: Path, raster: _DemRaster, products: _Products) -> dict[str, object]:
    """Write every raster plus preview files; returns serialisable metadata."""
    transform = raster.transform
    entries = {
        "dem_normalized.tif": products.dem,
        "slrm_5m.tif": products.slrm,
        "lrm_5m.tif": products.slrm,
        "svf_5m.tif": products.svf,
        "positive_openness_5m.tif": products.openness,
        "slope.tif": products.slope,
    }
    for azimuth, band in products.hillshades.items():
        entries[f"hillshade_{azimuth}.tif"] = band
    for name, band in entries.items():
        _write_raster(out_dir / name, band, transform, raster.crs, count=1, nodata=NODATA)
    for azimuth, stack in products.stacks.items():
        _write_raster(
            out_dir / f"stack_az{azimuth}.tif",
            stack,
            transform,
            raster.crs,
            count=STACK_BAND_COUNT,
            nodata=NODATA,
        )
    shutil.copy2(
        out_dir / f"stack_az{HILLSHADE_AZIMUTHS[-1]}.tif",
        out_dir / "stack.tif",
    )
    _write_preview(out_dir / "preview.png", products.preview)
    native_preview = _write_native_preview(out_dir, products)
    native_crop = _native_crop(out_dir, raster, products)

    bbox = _bbox_4326(raster)
    preview_meta: dict[str, object] = {
        "panels": [f"hillshade_{HILLSHADE_AZIMUTHS[-1]}", "slrm_5m"],
        "bbox": list(bbox),
        "crs": raster.crs.to_string(),
        "resolution_m": raster.xres,
        "preview_resolution_m": PREVIEW_RESOLUTION_M,
        "measurement_resolution_m": raster.xres,
        "width": raster.width,
        "height": raster.height,
        "preview_width": products.preview.width,
        "preview_height": products.preview.height,
        "native_preview": native_preview.name,
        "native_crop": native_crop.name if native_crop is not None else "",
    }
    (out_dir / "preview.json").write_text(
        json.dumps(preview_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return preview_meta


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def product_memory_gb(width: int, height: int) -> float:
    """Estimate peak product memory for a six-band stack plus working copies."""
    pixels = float(width) * float(height)
    bytes_per = float(STACK_BAND_COUNT) * 4.0
    return pixels * bytes_per * 4.0 / 1e9


async def build_terrain(
    dem_path: Path,
    out_dir: Path,
    aoi: str,
    *,
    resolution_m: float = 1.0,
    lidar_paths: Sequence[Path] = (),
    min_valid_fraction: float = MIN_VALID_FRACTION,
    sample_polygon_wgs84: str | None = None,
    max_memory_gb: float = MAX_PRODUCT_MEMORY_GB,
) -> TerrainResult:
    """Build the six-band terrain stack; raises if valid coverage is too low."""
    if resolution_m <= 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise TerrainError(msg)
    dem_path = Path(dem_path)
    out_dir = Path(out_dir)
    await anyio.Path(out_dir).mkdir(parents=True, exist_ok=True)

    token = f"{resolution_m:g}"
    dem_out = out_dir / f"dem_{token}m.tif"
    laz_inputs = [Path(p) for p in lidar_paths]
    ground_report = None
    if laz_inputs:
        ground_report = await build_dem_from_laz_with_report(laz_inputs, dem_out, resolution_m)
        ground_report.to_dict()
        (out_dir / "ground_qa.json").write_text(
            json.dumps(ground_report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    elif dem_path.resolve() != dem_out.resolve():
        await asyncio.to_thread(shutil.copy2, dem_path, dem_out)
    if not dem_out.exists():
        msg = f"DEM was not produced: {dem_out}"
        raise TerrainError(msg)

    raster = await asyncio.to_thread(_read_dem, dem_out)
    valid_fraction = float(raster.valid.mean())
    estimate = product_memory_gb(raster.width, raster.height)
    if estimate > max_memory_gb:
        msg = (
            f"AOI {aoi} needs {estimate:.1f} GB for six-band products, above "
            f"{max_memory_gb:.1f} GB; clip to <=1 km blocks before building"
        )
        raise TerrainError(msg)
    products = await asyncio.to_thread(_derive_products, raster)
    preview_meta = await asyncio.to_thread(_persist_products, out_dir, raster, products)

    qa = {
        "aoi": aoi,
        "bounds_wgs84": list(_bbox_4326(raster)),
        "crs": raster.crs.to_string(),
        "resolution_m": raster.xres,
        "preview_resolution_m": PREVIEW_RESOLUTION_M,
        "measurement_resolution_m": raster.xres,
        "width": raster.width,
        "height": raster.height,
        "valid_fraction": valid_fraction,
        "memory_estimate_gb": estimate,
        "ground": ground_report.to_dict() if ground_report is not None else {},
        "sample_polygon": sample_polygon_wgs84 or "",
        "nodata_in_sample_buffer": _nodata_in_buffer(
            out_dir / "stack.tif", sample_polygon_wgs84, raster
        ),
    }
    (out_dir / "terrain_qa.json").write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest: dict[str, object] = {
        "aoi": aoi,
        "created_utc": datetime.now(UTC).isoformat(),
        "source_dem": str(dem_path),
        "dem": dem_out.name,
        "crs": raster.crs.to_string(),
        "resolution_m": raster.xres,
        "width": raster.width,
        "height": raster.height,
        "nodata": NODATA,
        "source_nodata": raster.nodata,
        "valid_fraction": valid_fraction,
        "min_valid_fraction": min_valid_fraction,
        "valid_fraction_gate": valid_fraction >= min_valid_fraction,
        "lidar_inputs": [str(p) for p in laz_inputs],
        "stack_bands": list(STACK_BANDS),
        "azimuths": list(HILLSHADE_AZIMUTHS),
        "ground": ground_report.to_dict() if ground_report is not None else {},
        "parameters": {
            "hillshade_azimuths": list(HILLSHADE_AZIMUTHS),
            "hillshade_altitude_deg": HILLSHADE_ALTITUDE_DEG,
            "hillshade_z_factor": HILLSHADE_Z_FACTOR,
            "lrm_sigma_m": LRM_SIGMA_M,
            "lrm_clip_m": LRM_CLIP_M,
            "svf_radius_m": SVF_RADIUS_M,
            "svf_directions": SVF_DIRECTIONS,
            "percentiles": [PERCENTILE_LOW, PERCENTILE_HIGH],
            "preview_resolution_m": PREVIEW_RESOLUTION_M,
            "measurement_resolution_m": raster.xres,
            "native_crop_m": NATIVE_CROP_M,
        },
        "outputs": {
            "dem": dem_out.name,
            "lrm_5m": "lrm_5m.tif",
            "slrm_5m": "slrm_5m.tif",
            "svf_5m": "svf_5m.tif",
            "positive_openness_5m": "positive_openness_5m.tif",
            "slope": "slope.tif",
            "stacks": {str(azimuth): f"stack_az{azimuth}.tif" for azimuth in HILLSHADE_AZIMUTHS},
            "stack": "stack.tif",
            "preview": "preview.png",
            "preview_meta": "preview.json",
            "terrain_qa": "terrain_qa.json",
        },
        "preview": preview_meta,
    }
    await asyncio.to_thread(
        (out_dir / "manifest.json").write_text,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        "utf-8",
    )

    if valid_fraction < min_valid_fraction:
        msg = (
            f"AOI {aoi} has valid fraction {valid_fraction:.4f}, "
            f"below gate {min_valid_fraction:.2f}"
        )
        raise TerrainError(msg)

    stacks = tuple(out_dir / f"stack_az{azimuth}.tif" for azimuth in HILLSHADE_AZIMUTHS)
    return TerrainResult(
        out_dir=out_dir,
        stack=out_dir / "stack.tif",
        dem=dem_out,
        preview=out_dir / "preview.png",
        crs=raster.crs.to_string(),
        resolution_m=raster.xres,
        valid_fraction=valid_fraction,
        azimuths=HILLSHADE_AZIMUTHS,
        stacks=stacks,
        qa=out_dir / "terrain_qa.json",
    )


def _nodata_in_buffer(
    stack_path: Path,
    sample_polygon_wgs84: str | None,
    raster: _DemRaster,
) -> dict[str, object]:
    """Count nodata cells inside an 800 m sample buffer, if a polygon is given."""
    with rasterio.open(stack_path) as ds:
        band = ds.read(1)
        nodata = ds.nodata if ds.nodata is not None else NODATA
        transform = ds.transform
        valid = np.isfinite(band) & (band != nodata) & (band > SRC_NODATA_FLOOR)
    if sample_polygon_wgs84 is not None and bool(sample_polygon_wgs84):
        from shapely import wkt

        from earthmark.hires import project_geometry

        geometry = wkt.loads(sample_polygon_wgs84)
        metric = project_geometry(geometry, raster.crs.to_string())
        buffered = metric.buffer(OCCLUSION_BUFFER_M)
        minx, miny, maxx, maxy = buffered.bounds
        window = from_bounds(minx, miny, maxx, maxy, transform=transform)
        row0 = max(0, int(window.row_off))
        col0 = max(0, int(window.col_off))
        row1 = min(valid.shape[0], row0 + int(window.height))
        col1 = min(valid.shape[1], col0 + int(window.width))
        subset = valid[row0:row1, col0:col1]
        return {
            "buffer_m": OCCLUSION_BUFFER_M,
            "nodata_cells": int((~subset).sum()),
            "valid_cells": int(subset.sum()),
        }
    return {"buffer_m": OCCLUSION_BUFFER_M, "nodata_cells": 0, "valid_cells": int(valid.sum())}


def terrain_stats(path: Path) -> dict[str, float | str]:
    """Describe a raster's valid-data statistics (band 1 for multi-band files)."""
    with rasterio.open(path) as ds:
        band = ds.read(1)
        nodata = ds.nodata
        valid = np.isfinite(band)
        if nodata is not None:
            valid &= band != nodata
        valid &= band > SRC_NODATA_FLOOR
        values = band[valid]
        total = float(band.size)
        stats: dict[str, float | str] = {
            "path": str(path),
            "crs": ds.crs.to_string() if ds.crs is not None else "",
            "nodata": float(nodata) if nodata is not None else math.nan,
            "resolution_m": float(abs(ds.transform.a)),
            "width": float(ds.width),
            "height": float(ds.height),
            "bands": float(ds.count),
            "valid_fraction": (float(values.size) / total) if total else 0.0,
        }
        if values.size:
            stats["min"] = float(values.min())
            stats["max"] = float(values.max())
            stats["mean"] = float(values.mean())
            stats["std"] = float(values.std())
        else:
            stats["min"] = math.nan
            stats["max"] = math.nan
            stats["mean"] = math.nan
            stats["std"] = math.nan
    return stats


def synthetic_ramp_errors() -> list[str]:
    """Check hillshade orientation, SLRM centring, SVF, and finiteness on a ramp."""
    errors: list[str] = []
    rows, cols = 256, 256
    xs = np.arange(cols, dtype=np.float32)[None, :]
    ys = np.arange(rows, dtype=np.float32)[:, None]
    dem = 100.0 + 0.10 * xs + 0.05 * ys
    valid = np.ones(dem.shape, dtype=bool)
    hs315 = _hillshade(dem, 1.0, 1.0, azimuth_deg=315.0)
    hs45 = _hillshade(dem, 1.0, 1.0, azimuth_deg=45.0)
    slrm = _local_relief(dem, valid, 1.0)
    svf, openness = sky_view_factor(dem, 1.0)
    if not np.isfinite(hs315).all() or not np.isfinite(hs45).all():
        errors.append("hillshade contains non-finite values on a synthetic ramp")
    if not np.isfinite(slrm).all():
        errors.append("SLRM contains non-finite values on a synthetic ramp")
    if not np.isfinite(svf).all() or not np.isfinite(openness).all():
        errors.append("SVF/openness contain non-finite values on a synthetic ramp")
    if float(hs315.mean()) <= float(hs45.mean()):
        errors.append("hillshade 315 is not brighter than 45 on a west-facing ramp")
    slrm_mean = float(slrm.mean())
    if abs(slrm_mean) > LRM_MEAN_TOLERANCE:
        errors.append(f"SLRM mean is {slrm_mean:.3f}, expected ~0 on a ramp")
    if float(svf.mean()) > 1.0 + NORMALIZED_SLACK or float(svf.min()) < -NORMALIZED_SLACK:
        errors.append("SVF is outside [0, 1]")
    if float(openness.mean()) > 1.0 + NORMALIZED_SLACK or float(openness.min()) < -NORMALIZED_SLACK:
        errors.append("positive openness is outside [0, 1]")
    return errors


async def validate_terrain(out_dir: Path) -> list[str]:
    """Run `terrain validate` checks; an empty list means everything passed."""
    return await asyncio.to_thread(_validate_terrain_sync, Path(out_dir))


def _validate_terrain_sync(out_dir: Path) -> list[str]:
    errors: list[str] = list(synthetic_ramp_errors())
    required = [
        "stack.tif",
        "stack_az45.tif",
        "stack_az135.tif",
        "stack_az225.tif",
        "stack_az315.tif",
        "hillshade_45.tif",
        "hillshade_135.tif",
        "hillshade_225.tif",
        "hillshade_315.tif",
        "slrm_5m.tif",
        "svf_5m.tif",
        "positive_openness_5m.tif",
        "slope.tif",
        "preview.png",
        "preview.json",
        "terrain_qa.json",
        "manifest.json",
    ]
    missing = [name for name in required if not (out_dir / name).exists()]
    if missing:
        errors.append(f"missing terrain outputs: {', '.join(missing)}")
        return errors
    dems = sorted(out_dir.glob("dem_*m.tif"))
    if not dems:
        errors.append("missing clipped DEM (dem_*m.tif)")

    with rasterio.open(out_dir / "stack.tif") as ds:
        stack = ds.read()
        if stack.ndim != STACK_NDIM or stack.shape[0] != STACK_BAND_COUNT:
            errors.append(f"stack shape is {stack.shape}, expected ({STACK_BAND_COUNT}, H, W)")
        elif stack.dtype != np.float32:
            errors.append(f"stack dtype is {stack.dtype}, expected float32")
        else:
            valid = stack[0] != NODATA
            if not np.isfinite(stack).all():
                errors.append("stack contains NaN or infinite values")
            values = stack[:, valid]
            if values.size and (
                values.min() < -NORMALIZED_SLACK or values.max() > 1.0 + NORMALIZED_SLACK
            ):
                errors.append("stack valid cells fall outside [0, 1]")
            valid_fraction = float(valid.mean())
            if valid_fraction < MIN_VALID_FRACTION:
                errors.append(
                    f"stack valid fraction {valid_fraction:.4f} below {MIN_VALID_FRACTION:.2f}"
                )

    slrm_stats = terrain_stats(out_dir / "slrm_5m.tif")
    slrm_mean = slrm_stats["mean"]
    if (
        isinstance(slrm_mean, float)
        and math.isfinite(slrm_mean)
        and abs(slrm_mean) > LRM_MEAN_TOLERANCE
    ):
        errors.append(f"SLRM mean is {slrm_mean:.3f}, expected ~0")

    manifest_path = out_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"manifest.json is not valid JSON: {exc}")
        manifest = None
    if isinstance(manifest, dict):
        recorded = manifest.get("valid_fraction")
        if isinstance(recorded, float) and recorded < MIN_VALID_FRACTION:
            errors.append(f"manifest valid fraction {recorded:.4f} below {MIN_VALID_FRACTION:.2f}")
        bands = manifest.get("stack_bands")
        if bands != list(STACK_BANDS):
            errors.append(f"manifest stack_bands {bands} != {list(STACK_BANDS)}")
    return errors


# --------------------------------------------------------------------------
# LAZ -> DEM via PDAL
# --------------------------------------------------------------------------


def _classification_stats(paths: Sequence[Path]) -> dict[str, int]:
    """Return per-class point counts via PDAL's stats enumerate filter."""
    executable = shutil.which("pdal")
    if executable is None:
        return {}
    pipeline = [{"type": "readers.las", "filename": str(path)} for path in paths]
    pipeline.extend(
        (
            {
                "type": "filters.stats",
                "dimensions": "Classification",
                "enumerate": "Classification",
            },
            {"type": "writers.null"},
        )
    )
    with tempfile.TemporaryDirectory(prefix="earthmark-class-stats-") as tmp:
        metadata = Path(tmp) / "class_stats.json"
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - executable resolved above
            [executable, "pipeline", "--stdin", "--metadata", str(metadata)],
            input=json.dumps(pipeline),
            text=True,
            capture_output=True,
            check=False,
            timeout=PDAL_TIMEOUT_S,
        )
        if result.returncode != 0:
            return {}
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            return {}
    counts: dict[str, int] = {}
    try:
        stats = payload["stages"]["filters.stats"]["statistic"][0]
        for entry in stats.get("counts", []):
            counts[str(entry["value"])] = int(entry["count"])
    except KeyError, IndexError, TypeError, ValueError:
        return {}
    return counts


def _pdal_pipeline(
    laz_paths: Sequence[Path],
    dest: Path,
    resolution_m: float,
    *,
    use_smrf: bool,
    classes: Sequence[int] = GROUND_CLASSES,
) -> list[dict[str, object]]:
    stages: list[dict[str, object]] = [
        {"type": "readers.las", "filename": str(path)} for path in laz_paths
    ]
    if use_smrf:
        stages.append({"type": "filters.smrf"})
    limits = ",".join(f"Classification[{value}:{value}]" for value in classes)
    tail: list[dict[str, object]] = [
        {"type": "filters.range", "limits": limits},
        {
            "type": "writers.gdal",
            "filename": str(dest),
            "resolution": resolution_m,
            "output_type": "idw",
            "gdaldriver": "GTiff",
            "window_size": 3,
            "nodata": NODATA,
            "data_type": "float32",
        },
    ]
    stages.extend(tail)
    return stages


def _run_pdal(pipeline: Sequence[dict[str, object]]) -> None:
    executable = shutil.which("pdal")
    if executable is None:
        msg = "pdal executable not found on PATH"
        raise TerrainError(msg)
    payload = json.dumps(list(pipeline))
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - executable resolved above
        [executable, "pipeline", "--stdin"],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
        timeout=PDAL_TIMEOUT_S,
    )
    if result.returncode != 0:
        msg = f"pdal pipeline failed ({result.returncode}): {result.stderr.strip()}"
        raise TerrainError(msg)


def _raster_has_data(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with rasterio.open(path) as ds:
            band = ds.read(1)
            nodata = ds.nodata
    except rasterio.errors.RasterioError:
        return False
    valid = np.isfinite(band) & (band > SRC_NODATA_FLOOR)
    if nodata is not None:
        valid &= band != nodata
    return bool(valid.any())


def _fill_raster_holes(path: Path, max_distance_px: float = 5.0) -> None:
    with rasterio.open(path) as ds:
        band = ds.read(1)
        nodata = ds.nodata if ds.nodata is not None else NODATA
        profile = ds.profile
    valid = np.isfinite(band) & (band != nodata) & (band > SRC_NODATA_FLOOR)
    if valid.all() or not valid.any():
        return
    filled = fillnodata(
        band.astype(np.float64),
        mask=valid.astype(np.uint8),
        max_search_distance=max_distance_px,
    )
    filled = np.where(np.isfinite(filled), filled, nodata).astype(np.float32)
    profile.update({"dtype": "float32", "nodata": nodata})
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(filled, 1)


async def build_dem_from_laz_with_report(
    laz_paths: Sequence[Path], dest: Path, resolution_m: float
) -> GroundReport:
    """Interpolate a bare-earth DEM from classified LAZ and record provenance."""
    paths = [Path(p) for p in laz_paths]
    if not paths:
        msg = "build_dem_from_laz requires at least one LAZ path"
        raise TerrainError(msg)
    dest = Path(dest)
    await anyio.Path(dest.parent).mkdir(parents=True, exist_ok=True)
    counts = await asyncio.to_thread(_classification_stats, paths)
    point_count = sum(counts.values())
    class2 = counts.get("2", 0)
    class8 = counts.get("8", 0)
    class20 = counts.get("20", 0)
    method = "class2"
    if class8 or class20:
        method = "class2+8+20"
    pipeline = _pdal_pipeline(paths, dest, resolution_m, use_smrf=False)
    try:
        await asyncio.to_thread(_run_pdal, pipeline)
    except TerrainError as exc:
        logger.warning("classified-ground PDAL pipeline failed, retrying with SMRF: %s", exc)
    if not await asyncio.to_thread(_raster_has_data, dest):
        logger.warning("no classified ground points in %s; running filters.smrf", paths)
        smrf = _pdal_pipeline(
            paths,
            dest,
            resolution_m,
            use_smrf=True,
            classes=(2,),
        )
        await asyncio.to_thread(_run_pdal, smrf)
        method = "smrf"
    if not dest.exists():
        msg = f"PDAL did not produce {dest}"
        raise TerrainError(msg)
    await asyncio.to_thread(_fill_raster_holes, dest)
    return GroundReport(
        ground_method=method,
        class_counts=counts,
        class2_fraction=(class2 / point_count) if point_count else 0.0,
        point_count=point_count,
        resolution_m=resolution_m,
        slope_filter="",
    )


async def build_dem_from_laz(laz_paths: Sequence[Path], dest: Path, resolution_m: float) -> Path:
    """Interpolate a bare-earth DEM from classified LAZ tiles with PDAL."""
    await build_dem_from_laz_with_report(laz_paths, dest, resolution_m)
    return Path(dest)


__all__ = [
    "GROUND_CLASSES",
    "HILLSHADE_AZIMUTHS",
    "MIN_VALID_FRACTION",
    "NODATA",
    "STACK_BANDS",
    "STACK_BAND_COUNT",
    "GroundReport",
    "TerrainError",
    "TerrainResult",
    "build_dem_from_laz",
    "build_dem_from_laz_with_report",
    "build_terrain",
    "product_memory_gb",
    "sky_view_factor",
    "synthetic_ramp_errors",
    "terrain_stats",
    "validate_terrain",
]
