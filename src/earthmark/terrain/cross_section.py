"""Radial cross-section measurements for candidate ring and compound earthworks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Float32Array = NDArray[np.float32]

BASELINE_INNER_FACTOR = 1.25
BASELINE_OUTER_FACTOR = 1.5
RIM_INNER_FACTOR = 0.7
RIM_OUTER_FACTOR = 1.3
INTERIOR_FACTOR = 0.5


@dataclass(frozen=True, slots=True, eq=False)
class CrossSectionReport:
    """Summary of radial profiles measured around a candidate centre.

    ``max_delta_z_m`` is the largest absolute detrended deviation inside
    ``+-1.3R`` (wall height or trench depth). ``mean_slope_deg`` is measured on
    the raw profiles so regional slopes and cliff faces survive detrending.
    """

    center_yx: tuple[float, float]
    radius_m: float
    resolution_m: float
    max_delta_z_m: float
    mean_rim_relief_m: float
    interior_delta_z_m: float
    closure_ratio: float
    mean_slope_deg: float
    n_spokes: int
    distances_m: Float32Array
    spokes_detrended_m: Float32Array

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable scalar summary without the sample arrays."""
        return {
            "center_yx": [float(self.center_yx[0]), float(self.center_yx[1])],
            "radius_m": float(self.radius_m),
            "resolution_m": float(self.resolution_m),
            "max_delta_z_m": float(self.max_delta_z_m),
            "mean_rim_relief_m": float(self.mean_rim_relief_m),
            "interior_delta_z_m": float(self.interior_delta_z_m),
            "closure_ratio": float(self.closure_ratio),
            "mean_slope_deg": float(self.mean_slope_deg),
            "n_spokes": int(self.n_spokes),
            "n_samples": int(self.spokes_detrended_m.shape[1]),
            "section_span_m": float(self.distances_m[-1] - self.distances_m[0]),
        }


def _fill_nonfinite(values: NDArray[np.float64], valid: NDArray[np.bool_]) -> NDArray[np.float64]:
    if valid.all():
        return values.copy()
    # scipy is untyped here; the overload with return_indices=True yields (2, H, W).
    indices: Any = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    row_index = np.asarray(indices[0], dtype=np.intp)
    col_index = np.asarray(indices[1], dtype=np.intp)
    filled: NDArray[np.float64] = np.asarray(values[row_index, col_index], dtype=np.float64)
    return filled


def measure_candidate_sections(
    dem: np.ndarray,
    center_yx: tuple[float, float],
    radius_m: float,
    resolution_m: float,
    *,
    n_spokes: int = 8,
    n_samples: int = 65,
    relief_threshold_m: float = 0.15,
) -> CrossSectionReport:
    """Measure detrended radial profiles through ``center_yx`` (row, col pixels).

    Each of ``n_spokes`` diameters is sampled from ``-1.5R`` to ``+1.5R`` and
    linearly detrended against the outer baseline bands ``1.25R..1.5R`` on both
    sides, so a regional slope cannot masquerade as ring relief. The rim search
    window is ``0.7R..1.3R`` on each side of the centre; a rim crossing counts
    as closed when its peak exceeds ``relief_threshold_m``. ``closure_ratio``
    is the fraction of the ``2 * n_spokes`` crossings that are closed.
    ``max_delta_z_m`` reports the largest absolute detrended deviation so
    trenches and pits report their depth alongside wall heights, while
    ``mean_slope_deg`` is computed from the raw profiles so regional tilt and
    cliff faces are preserved for downstream veto checks.
    """
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be a positive finite number, got {resolution_m}"
        raise ValueError(msg)
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        msg = f"radius_m must be a positive finite number, got {radius_m}"
        raise ValueError(msg)
    if radius_m < 2.0 * resolution_m:
        msg = f"radius_m {radius_m} must span at least two pixels at {resolution_m} m"
        raise ValueError(msg)
    if n_spokes < 3:
        msg = f"n_spokes must be at least 3, got {n_spokes}"
        raise ValueError(msg)
    if n_samples < 9:
        msg = f"n_samples must be at least 9, got {n_samples}"
        raise ValueError(msg)
    if not math.isfinite(relief_threshold_m) or relief_threshold_m < 0.0:
        msg = f"relief_threshold_m must be non-negative, got {relief_threshold_m}"
        raise ValueError(msg)
    array = np.asarray(dem, dtype=np.float64)
    if array.ndim != 2:
        msg = f"dem must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    height, width = array.shape
    center_row, center_col = (float(center_yx[0]), float(center_yx[1]))
    if not (0.0 <= center_row < height and 0.0 <= center_col < width):
        msg = f"center_yx {center_yx} lies outside DEM bounds ({height}, {width})"
        raise ValueError(msg)
    valid = np.isfinite(array)
    if not valid.any():
        msg = "DEM has no valid cells"
        raise ValueError(msg)
    filled = _fill_nonfinite(array, valid)

    half_span = BASELINE_OUTER_FACTOR * radius_m
    distances = np.linspace(-half_span, half_span, n_samples, dtype=np.float64)
    angles = np.linspace(0.0, math.pi, n_spokes, endpoint=False, dtype=np.float64)
    rows = center_row + np.sin(angles)[:, None] * distances[None, :] / resolution_m
    cols = center_col + np.cos(angles)[:, None] * distances[None, :] / resolution_m
    coords = [rows.ravel(), cols.ravel()]
    sampled = ndimage.map_coordinates(filled, coords, order=1, mode="nearest")
    profiles = np.asarray(sampled, dtype=np.float64).reshape(n_spokes, n_samples)

    baseline_mask = (distances <= -BASELINE_INNER_FACTOR * radius_m) | (
        distances >= BASELINE_INNER_FACTOR * radius_m
    )
    design = np.stack([distances[baseline_mask], np.ones(int(baseline_mask.sum()))], axis=1)
    baseline = profiles[:, baseline_mask]
    solution = np.linalg.lstsq(design, baseline.T, rcond=None)
    coefficients = np.asarray(solution[0], dtype=np.float64)
    slopes = coefficients[0]
    intercepts = coefficients[1]
    detrended = profiles - (slopes[:, None] * distances[None, :] + intercepts[:, None])

    abs_distances = np.abs(distances)
    interior_mask = abs_distances <= INTERIOR_FACTOR * radius_m
    plus_rim = (distances >= RIM_INNER_FACTOR * radius_m) & (
        distances <= RIM_OUTER_FACTOR * radius_m
    )
    minus_rim = (distances <= -RIM_INNER_FACTOR * radius_m) & (
        distances >= -RIM_OUTER_FACTOR * radius_m
    )
    max_mask = abs_distances <= RIM_OUTER_FACTOR * radius_m

    plus_peaks = detrended[:, plus_rim].max(axis=1)
    minus_peaks = detrended[:, minus_rim].max(axis=1)
    rim_samples = np.concatenate([plus_peaks, minus_peaks])
    max_delta_z_m = float(np.abs(detrended[:, max_mask]).max())
    mean_rim_relief_m = float(rim_samples.mean())
    interior_delta_z_m = float(detrended[:, interior_mask].mean())
    closure_ratio = float((rim_samples >= relief_threshold_m).mean())
    raw_slopes = np.degrees(np.arctan(np.abs(np.gradient(profiles, distances, axis=1))))
    mean_slope_deg = float(raw_slopes[:, max_mask].mean())

    return CrossSectionReport(
        center_yx=(center_row, center_col),
        radius_m=float(radius_m),
        resolution_m=float(resolution_m),
        max_delta_z_m=max_delta_z_m,
        mean_rim_relief_m=mean_rim_relief_m,
        interior_delta_z_m=interior_delta_z_m,
        closure_ratio=closure_ratio,
        mean_slope_deg=mean_slope_deg,
        n_spokes=int(n_spokes),
        distances_m=np.asarray(distances, dtype=np.float32),
        spokes_detrended_m=np.asarray(detrended, dtype=np.float32),
    )
