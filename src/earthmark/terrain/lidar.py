"""PDAL pipeline construction and point-density support masks for raw LiDAR."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] - fixed local binary
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

PDAL_FALLBACK_PATHS: tuple[str, ...] = ("/opt/homebrew/bin/pdal", "/usr/local/bin/pdal")
NOISE_CLASSES: tuple[int, ...] = (7, 18)
GROUND_CLASS = 2
BUILDING_CLASS = 6
GROUND_FILTER = f"Classification[{GROUND_CLASS}:{GROUND_CLASS}]"


def find_pdal_binary() -> str | None:
    """Return the PDAL executable path, checking PATH then known install prefixes."""
    found = shutil.which("pdal")
    if found is not None:
        return found
    for candidate in PDAL_FALLBACK_PATHS:
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _validate_positive(value: float, *, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        msg = f"{name} must be a positive finite number, got {value}"
        raise ValueError(msg)
    return float(value)


def _format_bounds(bounds: Sequence[float]) -> str:
    if len(bounds) != 4:
        msg = f"bounds must have four coordinates, got {len(bounds)}"
        raise ValueError(msg)
    min_x, min_y, max_x, max_y = (float(value) for value in bounds)
    if not all(math.isfinite(value) for value in (min_x, min_y, max_x, max_y)):
        msg = f"bounds must be finite, got {tuple(bounds)}"
        raise ValueError(msg)
    if min_x >= max_x or min_y >= max_y:
        msg = f"bounds must be increasing, got {(min_x, min_y, max_x, max_y)}"
        raise ValueError(msg)
    return f"([{min_x},{max_x}],[{min_y},{max_y}])"


def _noise_filter_limits() -> str:
    return ",".join(f"Classification![{cls}:{cls}]" for cls in NOISE_CLASSES)


def _dfm_filter(max_wall_height_m: float) -> str:
    return (
        f"{GROUND_FILTER} || (HeightAboveGround[0:{max_wall_height_m}]"
        f" && Classification![{BUILDING_CLASS}:{BUILDING_CLASS}])"
    )


def _gdal_writer(
    filename: str | Path,
    *,
    output_type: str,
    where: str,
    resolution_m: float,
    bounds: str | None,
) -> dict[str, Any]:
    stage: dict[str, Any] = {
        "type": "writers.gdal",
        "filename": str(filename),
        "output_type": output_type,
        "where": where,
        "resolution": resolution_m,
        "radius": resolution_m * 2.0,
        "gdalopts": "COMPRESS=LZW,TILED=YES",
    }
    if bounds is not None:
        stage["bounds"] = bounds
    return stage


def build_pdal_dfm_pipeline(
    laz_path: str | Path,
    out_dfm_tif: str | Path,
    out_support_tif: str | Path,
    out_dtm_tif: str | Path,
    *,
    resolution_m: float = 0.5,
    max_wall_height_m: float = 2.5,
    bounds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build a PDAL JSON pipeline producing DFM, ground-support, and DTM rasters.

    ASPRS noise classes 7 and 18 are dropped before SMRF ground classification
    and height-above-ground annotation. The DFM keeps bare earth plus every
    non-building return whose height above ground lies in
    ``[0, max_wall_height_m]``, preserving low stone walls while rejecting tall
    vegetation and roof structures.
    """
    resolution = _validate_positive(resolution_m, name="resolution_m")
    max_wall = _validate_positive(max_wall_height_m, name="max_wall_height_m")
    formatted_bounds = None if bounds is None else _format_bounds(bounds)
    return {
        "pipeline": [
            {"type": "readers.las", "filename": str(laz_path)},
            {"type": "filters.range", "limits": _noise_filter_limits()},
            {"type": "filters.smrf"},
            {"type": "filters.hag_nn"},
            _gdal_writer(
                out_dfm_tif,
                output_type="idw",
                where=_dfm_filter(max_wall),
                resolution_m=resolution,
                bounds=formatted_bounds,
            ),
            _gdal_writer(
                out_support_tif,
                output_type="count",
                where=GROUND_FILTER,
                resolution_m=resolution,
                bounds=formatted_bounds,
            ),
            _gdal_writer(
                out_dtm_tif,
                output_type="idw",
                where=GROUND_FILTER,
                resolution_m=resolution,
                bounds=formatted_bounds,
            ),
        ]
    }


def run_pdal_pipeline(pipeline: Mapping[str, Any], *, timeout_s: float = 600.0) -> str:
    """Execute a PDAL pipeline JSON document and return its standard output."""
    timeout = _validate_positive(timeout_s, name="timeout_s")
    binary = find_pdal_binary()
    if binary is None:
        msg = "PDAL binary not found in PATH, /opt/homebrew/bin, or /usr/local/bin"
        raise RuntimeError(msg)
    payload = json.dumps(pipeline, sort_keys=True)
    try:
        # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
        completed = subprocess.run(
            [binary, "pipeline", "--stdin"],
            input=payload,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"PDAL pipeline timed out after {timeout} s"
        raise TimeoutError(msg) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        msg = f"PDAL pipeline failed with exit code {completed.returncode}: {stderr}"
        raise RuntimeError(msg)
    return completed.stdout


def compute_support_mask(
    support_pts_m2: np.ndarray,
    *,
    min_pts_m2: float = 2.0,
) -> NDArray[np.bool_]:
    """Return the mask of cells whose ground-return support reaches the threshold."""
    if not math.isfinite(min_pts_m2) or min_pts_m2 < 0.0:
        msg = f"min_pts_m2 must be a non-negative finite number, got {min_pts_m2}"
        raise ValueError(msg)
    support = np.asarray(support_pts_m2, dtype=np.float64)
    if support.ndim != 2:
        msg = f"support raster must be 2-D, got shape {support.shape}"
        raise ValueError(msg)
    return np.asarray(np.isfinite(support) & (support >= min_pts_m2), dtype=np.bool_)
