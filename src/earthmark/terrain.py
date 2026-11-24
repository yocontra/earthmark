"""Bare-earth terrain derivatives from a 1 m (or 0.5 m) 3DEP DEM.

The module turns a clipped DEM into the three-band stack consumed by the
detectors: local relief model (LRM), hillshade, and slope. It also offers a
PDAL path that builds a fine DEM from classified LAZ tiles for verification.
All blocking raster work runs in worker threads so callers stay async.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Protocol

import anyio
import numpy as np
import rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.fill import fillnodata
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform_bounds
from scipy import ndimage

logger = logging.getLogger(__name__)

NODATA: Final[float] = -9999.0
"""Output nodata sentinel for every derivative raster."""

SRC_NODATA_FLOOR: Final[float] = -9999.0
"""Source values at or below this are treated as nodata (3DEP uses -999999)."""

LRM_SIGMA_M: Final[float] = 10.0
LRM_CLIP_M: Final[float] = 3.0
PERCENTILE_LOW: Final[float] = 2.0
PERCENTILE_HIGH: Final[float] = 98.0
HILLSHADE_ALTITUDE_DEG: Final[float] = 45.0
HILLSHADE_Z_FACTOR: Final[float] = 2.0
HILLSHADE_AZIMUTHS: Final[tuple[int, ...]] = (315, 45)
MIN_VALID_FRACTION: Final[float] = 0.95
PREVIEW_MAX_PX: Final[int] = 1600
PDAL_TIMEOUT_S: Final[int] = 3600
STACK_BANDS: Final[int] = 3
LRM_MEAN_TOLERANCE: Final[float] = 0.05
NORMALIZED_SLACK: Final[float] = 1e-6


class _CrsLike(Protocol):
    def to_string(self) -> str: ...


class TerrainError(RuntimeError):
    """Raised when a DEM cannot be turned into a terrain stack."""


@dataclass(frozen=True, slots=True)
class TerrainResult:
    out_dir: Path
    stack: Path
    dem: Path
    preview: Path
    crs: str
    resolution_m: float
    valid_fraction: float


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
    lrm: np.ndarray
    hillshade_315: np.ndarray
    hillshade_45: np.ndarray
    slope: np.ndarray
    stack: np.ndarray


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
        indices = ndimage.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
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
    dzdx = dzdx * z_factor
    dzdy = dzdy * z_factor
    # Surface normal in (east, north, up); light points toward the sun.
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


def _derive_products(raster: _DemRaster) -> _Products:
    dem = raster.array
    valid = raster.valid
    xres, yres = raster.xres, raster.yres
    filled = _fill_nodata(dem, valid)
    hillshade_315 = _hillshade(filled, xres, yres, azimuth_deg=HILLSHADE_AZIMUTHS[0])
    hillshade_45 = _hillshade(filled, xres, yres, azimuth_deg=HILLSHADE_AZIMUTHS[1])
    slope = _slope_degrees(filled, xres, yres)
    lrm = _local_relief_filled(filled, valid, raster.xres)

    stack = np.zeros((3, dem.shape[0], dem.shape[1]), dtype=np.float32)
    stack[0] = _percentile_normalize(np.where(np.isfinite(lrm), lrm, 0.0), valid)
    stack[1] = _percentile_normalize(hillshade_315, valid)
    stack[2] = _percentile_normalize(slope, valid)
    stack[:, ~valid] = NODATA

    return _Products(
        lrm=_mask(lrm, valid),
        hillshade_315=_mask(hillshade_315, valid),
        hillshade_45=_mask(hillshade_45, valid),
        slope=_mask(slope, valid),
        stack=stack,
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


def _preview_rgb(hillshade: np.ndarray, lrm: np.ndarray, valid: np.ndarray) -> Image.Image:
    step = max(1, math.ceil(max(hillshade.shape) / PREVIEW_MAX_PX))
    shade = hillshade[::step, ::step]
    relief = lrm[::step, ::step]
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


def _persist_products(out_dir: Path, raster: _DemRaster, products: _Products) -> dict[str, object]:
    """Write every raster plus preview files; returns serialisable metadata."""
    transform = raster.transform
    entries = {
        "hillshade_315.tif": products.hillshade_315,
        "hillshade_45.tif": products.hillshade_45,
        "lrm_10m.tif": products.lrm,
        "slope.tif": products.slope,
    }
    for name, band in entries.items():
        _write_raster(out_dir / name, band, transform, raster.crs, count=1, nodata=NODATA)
    _write_raster(
        out_dir / "stack.tif", products.stack, transform, raster.crs, count=3, nodata=NODATA
    )

    image = _preview_rgb(products.hillshade_315, products.lrm, raster.valid)
    preview_path = out_dir / "preview.png"
    image.save(preview_path, optimize=True)

    bbox = _bbox_4326(raster)
    preview_meta: dict[str, object] = {
        "panels": ["hillshade_315", "lrm_10m"],
        "bbox": list(bbox),
        "crs": raster.crs.to_string(),
        "resolution_m": raster.xres,
        "width": raster.width,
        "height": raster.height,
        "preview_width": image.width,
        "preview_height": image.height,
    }
    (out_dir / "preview.json").write_text(
        json.dumps(preview_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return preview_meta


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


async def build_terrain(
    dem_path: Path,
    out_dir: Path,
    aoi: str,
    *,
    resolution_m: float = 1.0,
    lidar_paths: Sequence[Path] = (),
    min_valid_fraction: float = MIN_VALID_FRACTION,
) -> TerrainResult:
    """Build the terrain stack for one AOI; raises if valid coverage is too low."""
    if resolution_m <= 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise TerrainError(msg)
    dem_path = Path(dem_path)
    out_dir = Path(out_dir)
    await anyio.Path(out_dir).mkdir(parents=True, exist_ok=True)

    token = f"{resolution_m:g}"
    dem_out = out_dir / f"dem_{token}m.tif"
    laz_inputs = [Path(p) for p in lidar_paths]
    use_laz = bool(laz_inputs) and resolution_m < 1.0
    if use_laz:
        await build_dem_from_laz(laz_inputs, dem_out, resolution_m)
    elif dem_path.resolve() != dem_out.resolve():
        await asyncio.to_thread(shutil.copy2, dem_path, dem_out)
    if not dem_out.exists():
        msg = f"DEM was not produced: {dem_out}"
        raise TerrainError(msg)

    raster = await asyncio.to_thread(_read_dem, dem_out)
    valid_fraction = float(raster.valid.mean())
    products = await asyncio.to_thread(_derive_products, raster)
    preview_meta = await asyncio.to_thread(_persist_products, out_dir, raster, products)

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
        "stack_bands": ["lrm_10m", "hillshade_315", "slope"],
        "parameters": {
            "hillshade_azimuths": list(HILLSHADE_AZIMUTHS),
            "hillshade_altitude_deg": HILLSHADE_ALTITUDE_DEG,
            "hillshade_z_factor": HILLSHADE_Z_FACTOR,
            "lrm_sigma_m": LRM_SIGMA_M,
            "lrm_clip_m": LRM_CLIP_M,
            "percentiles": [PERCENTILE_LOW, PERCENTILE_HIGH],
        },
        "outputs": {
            "dem": dem_out.name,
            "hillshade_315": "hillshade_315.tif",
            "hillshade_45": "hillshade_45.tif",
            "lrm_10m": "lrm_10m.tif",
            "slope": "slope.tif",
            "stack": "stack.tif",
            "preview": "preview.png",
            "preview_meta": "preview.json",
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

    return TerrainResult(
        out_dir=out_dir,
        stack=out_dir / "stack.tif",
        dem=dem_out,
        preview=out_dir / "preview.png",
        crs=raster.crs.to_string(),
        resolution_m=raster.xres,
        valid_fraction=valid_fraction,
    )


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
    """Check hillshade orientation, LRM centring, and finiteness on a ramp."""
    errors: list[str] = []
    rows, cols = 256, 256
    xs = np.arange(cols, dtype=np.float32)[None, :]
    ys = np.arange(rows, dtype=np.float32)[:, None]
    dem = 100.0 + 0.10 * xs + 0.05 * ys
    valid = np.ones(dem.shape, dtype=bool)
    hs315 = _hillshade(dem, 1.0, 1.0, azimuth_deg=315.0)
    hs45 = _hillshade(dem, 1.0, 1.0, azimuth_deg=45.0)
    lrm = _local_relief(dem, valid, 1.0)
    if not np.isfinite(hs315).all() or not np.isfinite(hs45).all():
        errors.append("hillshade contains non-finite values on a synthetic ramp")
    if not np.isfinite(lrm).all():
        errors.append("LRM contains non-finite values on a synthetic ramp")
    if float(hs315.mean()) <= float(hs45.mean()):
        errors.append("hillshade 315 is not brighter than 45 on a west-facing ramp")
    lrm_mean = float(lrm.mean())
    if abs(lrm_mean) > LRM_MEAN_TOLERANCE:
        errors.append(f"LRM mean is {lrm_mean:.3f}, expected ~0 on a ramp")
    return errors


async def validate_terrain(out_dir: Path) -> list[str]:
    """Run `terrain validate` checks; an empty list means everything passed."""
    return await asyncio.to_thread(_validate_terrain_sync, Path(out_dir))


def _validate_terrain_sync(out_dir: Path) -> list[str]:
    errors: list[str] = list(synthetic_ramp_errors())
    required = [
        "hillshade_315.tif",
        "hillshade_45.tif",
        "lrm_10m.tif",
        "slope.tif",
        "stack.tif",
        "preview.png",
        "preview.json",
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
        if stack.ndim != STACK_BANDS or stack.shape[0] != STACK_BANDS:
            errors.append(f"stack shape is {stack.shape}, expected (3, H, W)")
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

    lrm_stats = terrain_stats(out_dir / "lrm_10m.tif")
    lrm_mean = lrm_stats["mean"]
    if (
        isinstance(lrm_mean, float)
        and math.isfinite(lrm_mean)
        and abs(lrm_mean) > LRM_MEAN_TOLERANCE
    ):
        errors.append(f"LRM mean is {lrm_mean:.3f}, expected ~0")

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
    return errors


# --------------------------------------------------------------------------
# LAZ -> DEM via PDAL
# --------------------------------------------------------------------------


def _pdal_pipeline(
    laz_paths: Sequence[Path],
    dest: Path,
    resolution_m: float,
    *,
    use_smrf: bool,
) -> list[dict[str, object]]:
    stages: list[dict[str, object]] = [
        {"type": "readers.las", "filename": str(path)} for path in laz_paths
    ]
    if use_smrf:
        stages.append({"type": "filters.smrf"})
    stages.append({"type": "filters.range", "limits": "Classification[2:2]"})
    stages.append(
        {
            "type": "writers.gdal",
            "filename": str(dest),
            "resolution": resolution_m,
            "output_type": "idw",
            "gdaldriver": "GTiff",
            "window_size": 3,
            "nodata": NODATA,
            "data_type": "float32",
        }
    )
    return stages


def _run_pdal(pipeline: Sequence[dict[str, object]]) -> None:
    executable = shutil.which("pdal")
    if executable is None:
        msg = "pdal executable not found on PATH"
        raise TerrainError(msg)
    payload = json.dumps(list(pipeline))
    result = subprocess.run(  # noqa: S603 - executable resolved above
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


async def build_dem_from_laz(laz_paths: Sequence[Path], dest: Path, resolution_m: float) -> Path:
    """Interpolate a bare-earth DEM from classified LAZ tiles with PDAL."""
    paths = [Path(p) for p in laz_paths]
    if not paths:
        msg = "build_dem_from_laz requires at least one LAZ path"
        raise TerrainError(msg)
    dest = Path(dest)
    await anyio.Path(dest.parent).mkdir(parents=True, exist_ok=True)

    ground = _pdal_pipeline(paths, dest, resolution_m, use_smrf=False)
    try:
        await asyncio.to_thread(_run_pdal, ground)
    except TerrainError as exc:
        logger.warning("class-2 PDAL pipeline failed, retrying with SMRF: %s", exc)

    if not await asyncio.to_thread(_raster_has_data, dest):
        logger.warning("no classified ground points in %s; running filters.smrf", paths)
        smrf = _pdal_pipeline(paths, dest, resolution_m, use_smrf=True)
        await asyncio.to_thread(_run_pdal, smrf)

    if not dest.exists():
        msg = f"PDAL did not produce {dest}"
        raise TerrainError(msg)
    await asyncio.to_thread(_fill_raster_holes, dest)
    return dest


__all__ = [
    "MIN_VALID_FRACTION",
    "NODATA",
    "TerrainError",
    "TerrainResult",
    "build_dem_from_laz",
    "build_terrain",
    "synthetic_ramp_errors",
    "terrain_stats",
    "validate_terrain",
]
