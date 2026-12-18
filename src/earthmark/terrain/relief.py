"""Fixed-metric relief derivatives that never rescale per tile or per crop.

Every band is encoded with absolute physical reference values, so the same
0.5 m wall maps to the same numeric value on a flat plain and beside a 30 m
cliff. No percentile, z-score, or min-max stretch is ever computed from the
tile being processed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type Float32Array = NDArray[np.float32]
type BoolArray = NDArray[np.bool_]
type Uint8Array = NDArray[np.uint8]

METRIC_BAND_NAMES: tuple[str, ...] = (
    "lrm_2m",
    "lrm_6m",
    "lrm_15m",
    "pos_openness",
    "neg_openness",
    "svf",
    "slope_deg",
    "support_log",
)

_OPENNESS_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


@dataclass(frozen=True)
class FixedMetricConfig:
    """Absolute metric encoding constants for the eight-band relief stack."""

    scales_m: tuple[float, float, float] = (2.0, 6.0, 15.0)
    clips_m: tuple[float, float, float] = (1.5, 3.0, 6.0)
    openness_bounds_deg: tuple[float, float] = (45.0, 115.0)
    slope_max_deg: float = 45.0
    support_max_pts_m2: float = 25.0
    openness_radius_m: float = 15.0
    openness_radii_steps: int = 8

    def __post_init__(self) -> None:
        """Reject non-physical metric encoding constants early."""
        if len(self.scales_m) != 3 or len(self.clips_m) != 3:
            msg = "scales_m and clips_m must each hold exactly three entries"
            raise ValueError(msg)
        if any(scale <= 0.0 for scale in self.scales_m):
            msg = f"scales_m must be positive, got {self.scales_m}"
            raise ValueError(msg)
        if any(clip <= 0.0 for clip in self.clips_m):
            msg = f"clips_m must be positive, got {self.clips_m}"
            raise ValueError(msg)
        low, high = self.openness_bounds_deg
        if not low < high:
            msg = f"openness_bounds_deg must be increasing, got {self.openness_bounds_deg}"
            raise ValueError(msg)
        if self.slope_max_deg <= 0.0:
            msg = f"slope_max_deg must be positive, got {self.slope_max_deg}"
            raise ValueError(msg)
        if self.support_max_pts_m2 <= 0.0:
            msg = f"support_max_pts_m2 must be positive, got {self.support_max_pts_m2}"
            raise ValueError(msg)
        if self.openness_radius_m <= 0.0:
            msg = f"openness_radius_m must be positive, got {self.openness_radius_m}"
            raise ValueError(msg)
        if self.openness_radii_steps < 2:
            msg = f"openness_radii_steps must be at least 2, got {self.openness_radii_steps}"
            raise ValueError(msg)


def _validate_resolution(resolution_m: float) -> float:
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be a positive finite number, got {resolution_m}"
        raise ValueError(msg)
    return float(resolution_m)


def _fill_missing(values: FloatArray, valid: BoolArray) -> FloatArray:
    """Nearest-neighbour fill so local filters never see nodata walls."""
    if valid.all():
        return values.copy()
    if not valid.any():
        msg = "DEM has no valid cells"
        raise ValueError(msg)
    # scipy is untyped here; the overload with return_indices=True yields (2, H, W).
    indices: Any = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    row_index = np.asarray(indices[0], dtype=np.intp)
    col_index = np.asarray(indices[1], dtype=np.intp)
    filled: FloatArray = np.asarray(values[row_index, col_index], dtype=np.float64)
    return filled


def _gaussian_lowpass(filled: FloatArray, resolution_m: float, scale_m: float) -> FloatArray:
    """Gaussian low-pass with sigma ``scale/2`` truncated at ``+-scale``.

    The kernel has finite support bounded by ``scale_m`` metres, so anything
    farther than ``scale_m`` away cannot influence a cell.
    """
    sigma_px = max(scale_m / (2.0 * resolution_m), 0.5)
    smooth: FloatArray = np.asarray(
        ndimage.gaussian_filter(filled, sigma=sigma_px, mode="nearest", truncate=2.0),
        dtype=np.float64,
    )
    return smooth


def _lrm_band(
    filled: FloatArray,
    resolution_m: float,
    scale_m: float,
    clip_m: float,
) -> FloatArray:
    """Encode signed local relief model in ``[0, 1]`` with 0.5 at zero relief."""
    smooth = _gaussian_lowpass(filled, resolution_m, scale_m)
    lrm = filled - smooth
    encoded = 0.5 + 0.5 * np.clip(lrm / clip_m, -1.0, 1.0)
    return np.asarray(np.clip(encoded, 0.0, 1.0), dtype=np.float64)


def _horn_gradients(dem: FloatArray, resolution_m: float) -> tuple[FloatArray, FloatArray]:
    """Horn 3x3 gradients; returns ``(dz/dx east, dz/dy north)`` per cell."""
    padded = np.pad(dem, 1, mode="edge")
    top, mid, bottom = padded[:-2], padded[1:-1], padded[2:]
    dzdx = (
        (top[:, 2:] + 2.0 * mid[:, 2:] + bottom[:, 2:])
        - (top[:, :-2] + 2.0 * mid[:, :-2] + bottom[:, :-2])
    ) / (8.0 * resolution_m)
    dzdy = (
        (top[:, :-2] + 2.0 * top[:, 1:-1] + top[:, 2:])
        - (bottom[:, :-2] + 2.0 * bottom[:, 1:-1] + bottom[:, 2:])
    ) / (8.0 * resolution_m)
    return np.asarray(dzdx, dtype=np.float64), np.asarray(dzdy, dtype=np.float64)


def _slope_degrees(dem: FloatArray, resolution_m: float) -> FloatArray:
    dzdx, dzdy = _horn_gradients(dem, resolution_m)
    slope: FloatArray = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    return slope


def topographic_openness_and_svf(
    dem: np.ndarray,
    resolution_m: float,
    *,
    radius_m: float = 15.0,
    radii_steps: int = 8,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute true 8-direction Yokoyama openness (degrees) and horizon SVF.

    For each of the eight compass directions the horizon angle is the maximum
    elevation angle over log-spaced radial samples out to ``radius_m``.
    Positive openness is ``90 - mean(horizon)`` so any inclined plane scores
    exactly 90 degrees, pits score below 90, and peaks above 90. Negative
    openness is the same measurement on the inverted surface. Sky view factor
    is the projection-weighted sky fraction ``mean(cos^2(max(horizon, 0)))``,
    which is 1.0 on flat ground and on unobstructed peaks.
    """
    resolution = _validate_resolution(resolution_m)
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        msg = f"radius_m must be a positive finite number, got {radius_m}"
        raise ValueError(msg)
    if radii_steps < 2:
        msg = f"radii_steps must be at least 2, got {radii_steps}"
        raise ValueError(msg)
    array = np.asarray(dem, dtype=np.float64)
    if array.ndim != 2:
        msg = f"dem must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        msg = "dem must not be empty"
        raise ValueError(msg)
    valid = np.isfinite(array)
    if not valid.any():
        msg = "DEM has no valid cells"
        raise ValueError(msg)
    filled = _fill_missing(array, valid)

    radius_px = max(1, round(radius_m / resolution))
    rows, cols = filled.shape
    pos_horizon_sum = np.zeros(filled.shape, dtype=np.float64)
    neg_horizon_sum = np.zeros(filled.shape, dtype=np.float64)
    svf_sum = np.zeros(filled.shape, dtype=np.float64)
    n_directions = len(_OPENNESS_DIRECTIONS)
    for row_dir, col_dir in _OPENNESS_DIRECTIONS:
        step_len = math.hypot(row_dir, col_dir)
        step_len_m = step_len * resolution
        max_step = max(1, round(radius_px / step_len))
        offsets = np.unique(
            np.clip(
                np.round(np.geomspace(1.0, float(max_step), radii_steps)).astype(np.int64),
                1,
                max_step,
            )
        )
        padded = np.pad(filled, max_step, mode="edge")
        max_slope = np.full(filled.shape, -np.inf, dtype=np.float64)
        min_slope = np.full(filled.shape, np.inf, dtype=np.float64)
        base = max_step
        for offset in offsets:
            row_start = base + row_dir * int(offset)
            col_start = base + col_dir * int(offset)
            sample = padded[row_start : row_start + rows, col_start : col_start + cols]
            slope = (sample - filled) / (float(offset) * step_len_m)
            max_slope = np.maximum(max_slope, slope)
            min_slope = np.minimum(min_slope, slope)
        pos_horizon = np.degrees(np.arctan(max_slope))
        neg_horizon = np.degrees(np.arctan(-min_slope))
        pos_horizon_sum += pos_horizon
        neg_horizon_sum += neg_horizon
        blocked = np.maximum(pos_horizon, 0.0)
        svf_sum += np.cos(np.radians(blocked)) ** 2

    mean_pos = pos_horizon_sum / float(n_directions)
    mean_neg = neg_horizon_sum / float(n_directions)
    pos_openness = 90.0 - mean_pos
    neg_openness = 90.0 - mean_neg
    svf = svf_sum / float(n_directions)
    return (
        np.asarray(pos_openness, dtype=np.float64),
        np.asarray(neg_openness, dtype=np.float64),
        np.asarray(svf, dtype=np.float64),
    )


def derive_fixed_metric_stack(
    dem: np.ndarray,
    resolution_m: float,
    *,
    support_pts_m2: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    config: FixedMetricConfig | None = None,
) -> Float32Array:
    """Return the ``(8, H, W)`` float32 fixed-metric stack in ``[0, 1]``.

    Band order follows :data:`METRIC_BAND_NAMES`. Invalid cells are zeroed in
    every band. ``support_pts_m2=None`` encodes full support (1.0) so DEM-only
    inputs are not penalised.
    """
    cfg = config if config is not None else FixedMetricConfig()
    resolution = _validate_resolution(resolution_m)
    array = np.asarray(dem, dtype=np.float64)
    if array.ndim != 2:
        msg = f"dem must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        msg = "dem must not be empty"
        raise ValueError(msg)
    finite = np.isfinite(array)
    if valid is None:
        valid_mask = finite
    else:
        valid_input = np.asarray(valid)
        if valid_input.shape != array.shape:
            msg = f"valid mask shape {valid_input.shape} does not match dem {array.shape}"
            raise ValueError(msg)
        valid_mask = np.asarray(valid_input, dtype=np.bool_) & finite
    if not valid_mask.any():
        msg = "DEM has no valid cells"
        raise ValueError(msg)
    filled = _fill_missing(array, valid_mask)

    bands = np.empty((len(METRIC_BAND_NAMES), *array.shape), dtype=np.float64)
    for index, (scale, clip) in enumerate(zip(cfg.scales_m, cfg.clips_m, strict=True)):
        bands[index] = _lrm_band(filled, resolution, scale, clip)

    pos_deg, neg_deg, svf = topographic_openness_and_svf(
        filled,
        resolution,
        radius_m=cfg.openness_radius_m,
        radii_steps=cfg.openness_radii_steps,
    )
    low, high = cfg.openness_bounds_deg
    span = high - low
    bands[3] = np.clip((pos_deg - low) / span, 0.0, 1.0)
    bands[4] = np.clip((neg_deg - low) / span, 0.0, 1.0)
    bands[5] = np.clip(svf, 0.0, 1.0)
    slope_deg = _slope_degrees(filled, resolution)
    bands[6] = np.clip(slope_deg / cfg.slope_max_deg, 0.0, 1.0)

    if support_pts_m2 is None:
        bands[7] = 1.0
    else:
        support = np.asarray(support_pts_m2, dtype=np.float64)
        if support.shape != array.shape:
            msg = f"support_pts_m2 shape {support.shape} does not match dem {array.shape}"
            raise ValueError(msg)
        clean = np.where(np.isfinite(support), np.maximum(support, 0.0), 0.0)
        bands[7] = np.clip(np.log1p(clean) / math.log1p(cfg.support_max_pts_m2), 0.0, 1.0)

    bands[:, ~valid_mask] = 0.0
    return np.asarray(bands, dtype=np.float32)


def render_chiba_red_relief(
    pos_openness_deg: np.ndarray,
    neg_openness_deg: np.ndarray,
    slope_deg: np.ndarray,
    *,
    diff_clip_deg: float = 18.0,
    slope_max_deg: float = 45.0,
) -> Uint8Array:
    """Render a Chiba red-relief image as ``(H, W, 3)`` uint8 RGB.

    Brightness encodes inverse slope (white flat, black cliff). Convex relief
    (positive minus negative openness) pushes the pixel toward red, concave
    relief toward cyan, and flat ground renders neutral white-grey.
    """
    if not math.isfinite(diff_clip_deg) or diff_clip_deg <= 0.0:
        msg = f"diff_clip_deg must be positive, got {diff_clip_deg}"
        raise ValueError(msg)
    if not math.isfinite(slope_max_deg) or slope_max_deg <= 0.0:
        msg = f"slope_max_deg must be positive, got {slope_max_deg}"
        raise ValueError(msg)
    pos = np.asarray(pos_openness_deg, dtype=np.float64)
    neg = np.asarray(neg_openness_deg, dtype=np.float64)
    slope = np.asarray(slope_deg, dtype=np.float64)
    if pos.ndim != 2:
        msg = f"openness arrays must be 2-D, got shape {pos.shape}"
        raise ValueError(msg)
    if neg.shape != pos.shape or slope.shape != pos.shape:
        msg = (
            "openness and slope arrays must share one shape, got "
            f"{pos.shape}, {neg.shape}, {slope.shape}"
        )
        raise ValueError(msg)
    pos = np.nan_to_num(pos, nan=90.0, posinf=90.0, neginf=90.0)
    neg = np.nan_to_num(neg, nan=90.0, posinf=90.0, neginf=90.0)
    slope = np.nan_to_num(slope, nan=0.0, posinf=slope_max_deg, neginf=0.0)
    relief = np.clip((pos - neg) / diff_clip_deg, -1.0, 1.0)
    shade = 1.0 - np.clip(slope / slope_max_deg, 0.0, 1.0)
    red = shade
    green = np.clip(shade * (1.0 - 0.5 * relief), 0.0, 1.0)
    blue = green
    rgb = np.stack([red, green, blue], axis=-1) * 255.0
    return np.asarray(np.clip(np.rint(rgb), 0.0, 255.0), dtype=np.uint8)


def _hillshade_channels(
    dem: FloatArray,
    resolution_m: float,
    azimuths: Sequence[float],
    altitude_deg: float,
    z_factor: float,
) -> Uint8Array:
    dzdx, dzdy = _horn_gradients(dem, resolution_m)
    dzdx *= z_factor
    dzdy *= z_factor
    normal = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    altitude = math.radians(altitude_deg)
    channels: list[FloatArray] = []
    for azimuth_deg in azimuths:
        azimuth = math.radians(azimuth_deg)
        light = np.array(
            [
                math.sin(azimuth) * math.cos(altitude),
                math.cos(azimuth) * math.cos(altitude),
                math.sin(altitude),
            ],
            dtype=np.float64,
        )
        illumination = np.clip(normal @ light, 0.0, 1.0)
        channels.append(np.asarray(illumination * 255.0, dtype=np.float64))
    return np.asarray(np.clip(np.rint(np.stack(channels, axis=-1)), 0.0, 255.0), dtype=np.uint8)


def render_multi_hillshade(
    dem: np.ndarray,
    resolution_m: float,
    *,
    azimuths: Sequence[float] = (315.0, 45.0, 135.0),
    altitude_deg: float = 45.0,
    z_factor: float = 2.0,
) -> Uint8Array:
    """Render a three-azimuth multi-directional hillshade as RGB uint8."""
    resolution = _validate_resolution(resolution_m)
    if len(azimuths) != 3:
        msg = f"azimuths must hold exactly three entries, got {len(azimuths)}"
        raise ValueError(msg)
    if not math.isfinite(altitude_deg) or not 0.0 < altitude_deg <= 90.0:
        msg = f"altitude_deg must lie in (0, 90], got {altitude_deg}"
        raise ValueError(msg)
    if not math.isfinite(z_factor) or z_factor <= 0.0:
        msg = f"z_factor must be positive, got {z_factor}"
        raise ValueError(msg)
    array = np.asarray(dem, dtype=np.float64)
    if array.ndim != 2:
        msg = f"dem must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        msg = "dem must not be empty"
        raise ValueError(msg)
    valid = np.isfinite(array)
    if not valid.any():
        msg = "DEM has no valid cells"
        raise ValueError(msg)
    filled = _fill_missing(array, valid)
    rgb = _hillshade_channels(filled, resolution, azimuths, altitude_deg, z_factor)
    if not valid.all():
        rgb[~valid] = 0
    return rgb
