"""Synthetic terrain and planted archaeological feature injection.

Generates deterministic benchmark tiles with known positive earthworks
(stone rings, rectangular compounds, mounds, linear canals) and decoys
(ranch berms, gully cuts, natural outcrops) plus a simulated LiDAR density
stratum controlling point support and vertical noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type Float32Array = NDArray[np.float32]

SYNTHETIC_BASE_ELEVATION_M = 1_400.0
LIDAR_VERTICAL_NOISE_M = 0.08
DEFAULT_GRID_PLACEMENT_FRACTION = 0.42


class FeatureKind(StrEnum):
    """Relief feature classes available to the planted benchmark."""

    STONE_RING = "stone_ring"
    RECTANGULAR_COMPOUND = "rectangular_compound"
    MOUND = "mound"
    LINEAR_CANAL = "linear_canal"
    RANCH_BERM = "ranch_berm"
    GULLY_CUT = "gully_cut"
    NATURAL_OUTCROP = "natural_outcrop"


POSITIVE_KINDS: tuple[FeatureKind, ...] = (
    FeatureKind.STONE_RING,
    FeatureKind.RECTANGULAR_COMPOUND,
    FeatureKind.MOUND,
    FeatureKind.LINEAR_CANAL,
)
DECOY_KINDS: tuple[FeatureKind, ...] = (
    FeatureKind.RANCH_BERM,
    FeatureKind.GULLY_CUT,
    FeatureKind.NATURAL_OUTCROP,
)
DENSITY_STRATA: tuple[tuple[str, float, float], ...] = (
    ("0.5-1", 0.5, 1.0),
    ("1-5", 1.0, 5.0),
    (">=5", 5.0, 12.0),
)

# Nominal half extents (circumradius of the disturbed footprint) and signed
# relief amplitudes in metres at a 512 x 512 tile with 0.5 m pixels.
_FEATURE_HALF_EXTENT_M: dict[FeatureKind, float] = {
    FeatureKind.STONE_RING: 10.0,
    FeatureKind.RECTANGULAR_COMPOUND: 13.5,
    FeatureKind.MOUND: 9.0,
    FeatureKind.LINEAR_CANAL: 23.0,
    FeatureKind.RANCH_BERM: 19.0,
    FeatureKind.GULLY_CUT: 26.0,
    FeatureKind.NATURAL_OUTCROP: 10.5,
}
_FEATURE_RELIEF_M: dict[FeatureKind, float] = {
    FeatureKind.STONE_RING: 0.9,
    FeatureKind.RECTANGULAR_COMPOUND: 1.1,
    FeatureKind.MOUND: 1.6,
    FeatureKind.LINEAR_CANAL: -1.2,
    FeatureKind.RANCH_BERM: 0.8,
    FeatureKind.GULLY_CUT: -1.1,
    FeatureKind.NATURAL_OUTCROP: 2.2,
}


@dataclass(frozen=True, slots=True)
class PlantedFeature:
    """One injected feature with its pixel-space centre and nominal geometry."""

    kind: FeatureKind
    center_yx: tuple[float, float]
    half_extent_m: float
    relief_m: float
    azimuth_deg: float

    @property
    def is_positive(self) -> bool:
        """True when the kind is an archaeological earthwork."""
        return self.kind in POSITIVE_KINDS


@dataclass(frozen=True, slots=True, eq=False)
class PlantedTile:
    """Truth, simulated-LiDAR observation, and labels for one planted tile."""

    tile_id: str
    resolution_m: float
    density_stratum: str
    dem_true: Float32Array
    dem_observed: Float32Array
    support_pts_m2: Float32Array
    features: tuple[PlantedFeature, ...]
    seed: int

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the tile and its labels."""
        return {
            "tile_id": self.tile_id,
            "resolution_m": float(self.resolution_m),
            "density_stratum": self.density_stratum,
            "seed": int(self.seed),
            "shape": [int(self.dem_true.shape[0]), int(self.dem_true.shape[1])],
            "features": [
                {
                    "kind": feature.kind.value,
                    "center_yx": [
                        float(feature.center_yx[0]),
                        float(feature.center_yx[1]),
                    ],
                    "half_extent_m": float(feature.half_extent_m),
                    "relief_m": float(feature.relief_m),
                    "azimuth_deg": float(feature.azimuth_deg),
                    "is_positive": bool(feature.is_positive),
                }
                for feature in self.features
            ],
        }


def _density_bounds(density_stratum: str) -> tuple[float, float]:
    for name, low, high in DENSITY_STRATA:
        if name == density_stratum:
            return (low, high)
    valid = ", ".join(f"'{name}'" for name, _, _ in DENSITY_STRATA)
    msg = f"unknown density stratum {density_stratum!r}; expected one of {valid}"
    raise ValueError(msg)


def _coerce_kind(kind: FeatureKind | str) -> FeatureKind:
    if isinstance(kind, FeatureKind):
        return kind
    try:
        return FeatureKind(kind)
    except ValueError as exc:
        msg = f"unknown planted feature kind: {kind!r}"
        raise ValueError(msg) from exc


def _coerce_kinds(kinds: Sequence[FeatureKind | str]) -> tuple[FeatureKind, ...]:
    return tuple(_coerce_kind(kind) for kind in kinds)


def generate_synthetic_hill_dem(
    *,
    size: int = 512,
    resolution_m: float = 0.5,
    seed: int = 42,
    relief_m: float = 18.0,
) -> Float32Array:
    """Return a smooth fractal hill DEM with exact ``relief_m`` peak-to-peak span.

    The surface is synthesised from seeded white noise shaped by a ``1/k^1.6``
    spectrum with a pixel-scale roll-off, plus a gentle regional tilt. It is
    rescaled to a peak-to-peak range of ``relief_m`` metres and offset to
    :data:`SYNTHETIC_BASE_ELEVATION_M`.
    """
    if size < 8:
        msg = f"size must be at least 8, got {size}"
        raise ValueError(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be a positive finite number, got {resolution_m}"
        raise ValueError(msg)
    if not math.isfinite(relief_m) or relief_m <= 0.0:
        msg = f"relief_m must be a positive finite number, got {relief_m}"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    white = np.asarray(rng.standard_normal((size, size)), dtype=np.float64)
    spectrum = np.fft.rfft2(white)
    ky = np.fft.fftfreq(size)[:, None]
    kx = np.fft.rfftfreq(size)[None, :]
    k = np.hypot(kx, ky)
    amplitude = 1.0 / np.maximum(k, 1.0 / size) ** 1.6
    amplitude *= np.exp(-((k * 8.0) ** 2))
    amplitude[0, 0] = 0.0
    terrain = np.asarray(np.fft.irfft2(spectrum * amplitude, s=(size, size)), dtype=np.float64)
    axis = np.linspace(-0.5, 0.5, size, dtype=np.float64)
    east, south = np.meshgrid(axis, axis)
    terrain += 0.35 * east + 0.15 * south
    terrain -= terrain.mean()
    span = float(terrain.max() - terrain.min())
    if span <= 0.0:
        msg = "synthetic terrain collapsed to a constant surface"
        raise ValueError(msg)
    terrain *= relief_m / span
    terrain += SYNTHETIC_BASE_ELEVATION_M
    return np.asarray(terrain, dtype=np.float32)


def simulate_lidar_density(
    dem_true: np.ndarray,
    resolution_m: float,
    *,
    density_stratum: str,
    seed: int = 0,
) -> tuple[Float32Array, Float32Array]:
    """Simulate LiDAR ground-return sampling for one density stratum.

    A target density is drawn uniformly inside the stratum range, ground returns
    are Poisson-distributed per cell, and each return carries independent
    vertical noise. Cells without returns have ``NaN`` observed elevation and
    zero support; ``support_pts_m2`` is returns per square metre.
    """
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be a positive finite number, got {resolution_m}"
        raise ValueError(msg)
    array = np.asarray(dem_true, dtype=np.float64)
    if array.ndim != 2:
        msg = f"dem_true must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    if not np.isfinite(array).any():
        msg = "dem_true has no finite cells"
        raise ValueError(msg)
    low, high = _density_bounds(density_stratum)
    rng = np.random.default_rng(seed)
    target_pts_m2 = float(rng.uniform(low, high))
    cell_area_m2 = resolution_m * resolution_m
    counts = np.asarray(
        rng.poisson(target_pts_m2 * cell_area_m2, size=array.shape), dtype=np.float64
    )
    jitter = np.asarray(rng.standard_normal(array.shape), dtype=np.float64)
    safe_counts = np.where(counts > 0.0, counts, 1.0)
    noise = LIDAR_VERTICAL_NOISE_M * jitter / np.sqrt(safe_counts)
    observed = np.where(counts > 0.0, array + noise, np.nan)
    support = counts / cell_area_m2
    return np.asarray(observed, dtype=np.float32), np.asarray(support, dtype=np.float32)


def _gaussian_wall(distance_m: FloatArray, width_m: float) -> FloatArray:
    sigma = max(width_m / 2.5, 1e-6)
    wall: FloatArray = np.exp(-0.5 * (distance_m / sigma) ** 2)
    return wall


def _windowed_line(
    x: FloatArray,
    y: FloatArray,
    *,
    half_length_m: float,
    width_m: float,
) -> FloatArray:
    along = np.clip(1.0 - (x / half_length_m) ** 2, 0.0, 1.0) ** 1.5
    across = _gaussian_wall(y, width_m)
    across = np.where(np.abs(y) <= 1.25 * width_m, across, 0.0)
    profile: FloatArray = along * across
    return profile


def _feature_delta(
    kind: FeatureKind,
    x: FloatArray,
    y: FloatArray,
    *,
    scale: float,
    resolution_m: float,
    phases: tuple[float, float, float],
) -> FloatArray:
    """Return the height delta (metres) for a feature in rotated local coords."""
    relief = _FEATURE_RELIEF_M[kind]
    min_width = 2.0 * resolution_m
    if kind is FeatureKind.STONE_RING:
        radius = 8.0 * scale
        wall = max(1.8 * scale, min_width)
        distance = np.hypot(x, y)
        delta = relief * _gaussian_wall(distance - radius, wall)
        return np.asarray(delta, dtype=np.float64)
    if kind is FeatureKind.RECTANGULAR_COMPOUND:
        half_x = 10.0 * scale
        half_y = 8.0 * scale
        wall = max(1.8 * scale, min_width)
        boundary = np.maximum(np.abs(x) - half_x, np.abs(y) - half_y)
        delta = relief * _gaussian_wall(boundary, wall)
        return np.asarray(np.where(boundary <= wall, delta, 0.0), dtype=np.float64)
    if kind is FeatureKind.MOUND:
        radius = 8.0 * scale
        r = np.hypot(x, y) / radius
        delta = relief * np.clip(1.0 - r**2, 0.0, 1.0) ** 2
        return np.asarray(delta, dtype=np.float64)
    if kind is FeatureKind.LINEAR_CANAL:
        profile = _windowed_line(
            x, y, half_length_m=22.0 * scale, width_m=max(3.0 * scale, min_width)
        )
        return np.asarray(relief * profile, dtype=np.float64)
    if kind is FeatureKind.RANCH_BERM:
        profile = _windowed_line(
            x, y, half_length_m=18.0 * scale, width_m=max(3.5 * scale, min_width)
        )
        return np.asarray(relief * profile, dtype=np.float64)
    if kind is FeatureKind.GULLY_CUT:
        half_length = 24.0 * scale
        width = max(4.5 * scale, min_width)
        wavelength = max(20.0 * scale, 4.0 * resolution_m)
        meander = 2.0 * scale * np.sin(2.0 * math.pi * x / wavelength + phases[0])
        profile = _windowed_line(x, y - meander, half_length_m=half_length, width_m=width)
        return np.asarray(relief * profile, dtype=np.float64)
    if kind is FeatureKind.NATURAL_OUTCROP:
        radius = 7.0 * scale
        distance = np.hypot(x, y)
        theta = np.arctan2(y, x)
        factor = (
            1.0 + 0.25 * np.sin(3.0 * theta + phases[0]) + 0.15 * np.sin(5.0 * theta + phases[1])
        )
        clipped_factor = np.clip(factor, 0.4, 1.8)
        r_eff = distance / clipped_factor
        roughness = 1.0 + 0.12 * np.sin(x / max(1.7 * scale, resolution_m) + phases[2])
        blob = np.clip(1.0 - (r_eff / radius) ** 2, 0.0, 1.0) ** 2
        delta = relief * roughness * blob
        return np.asarray(delta, dtype=np.float64)
    msg = f"unhandled feature kind: {kind}"
    raise ValueError(msg)


def _apply_feature(
    dem: FloatArray,
    *,
    center_yx: tuple[float, float],
    half_extent_m: float,
    resolution_m: float,
    azimuth_rad: float,
    kind: FeatureKind,
    scale: float,
    phases: tuple[float, float, float],
) -> None:
    """Add one feature patch into ``dem`` in place, clipped to the tile."""
    height, width = dem.shape
    center_row, center_col = center_yx
    half_px = math.ceil(half_extent_m / resolution_m) + 1
    row_start = max(0, math.floor(center_row) - half_px)
    row_stop = min(height, math.ceil(center_row) + half_px + 1)
    col_start = max(0, math.floor(center_col) - half_px)
    col_stop = min(width, math.ceil(center_col) + half_px + 1)
    if row_start >= row_stop or col_start >= col_stop:
        return
    rows = np.arange(row_start, row_stop, dtype=np.float64)[:, None]
    cols = np.arange(col_start, col_stop, dtype=np.float64)[None, :]
    x_m = (cols - center_col) * resolution_m
    y_m = (rows - center_row) * resolution_m
    cos_a = math.cos(azimuth_rad)
    sin_a = math.sin(azimuth_rad)
    x_rot = cos_a * x_m + sin_a * y_m
    y_rot = -sin_a * x_m + cos_a * y_m
    delta = _feature_delta(
        kind, x_rot, y_rot, scale=scale, resolution_m=resolution_m, phases=phases
    )
    dem[row_start:row_stop, col_start:col_stop] += delta


def _resolve_kinds(
    positive_kinds: Sequence[FeatureKind | str] | None,
    decoy_kinds: Sequence[FeatureKind | str] | None,
) -> tuple[FeatureKind, ...]:
    positives = POSITIVE_KINDS if positive_kinds is None else _coerce_kinds(positive_kinds)
    decoys = DECOY_KINDS if decoy_kinds is None else _coerce_kinds(decoy_kinds)
    for kind in positives:
        if kind not in POSITIVE_KINDS:
            msg = f"kind {kind.value!r} is not a positive kind"
            raise ValueError(msg)
    for kind in decoys:
        if kind not in DECOY_KINDS:
            msg = f"kind {kind.value!r} is not a decoy kind"
            raise ValueError(msg)
    kinds = tuple(positives) + tuple(decoys)
    if not kinds:
        msg = "at least one planted feature kind is required"
        raise ValueError(msg)
    return kinds


def _place_feature(
    dem_true: FloatArray,
    *,
    kind: FeatureKind,
    index: int,
    n_cols: int,
    cell_h_px: float,
    cell_w_px: float,
    cell_m: float,
    resolution_m: float,
    rng: np.random.Generator,
) -> PlantedFeature:
    """Place one feature on its grid cell and return its label record."""
    cell_row = index // n_cols
    cell_col = index % n_cols
    azimuth_rad = float(rng.uniform(0.0, math.pi))
    phases = (
        float(rng.uniform(0.0, 2.0 * math.pi)),
        float(rng.uniform(0.0, 2.0 * math.pi)),
        float(rng.uniform(0.0, 2.0 * math.pi)),
    )
    nominal_extent = _FEATURE_HALF_EXTENT_M[kind]
    scale = min(1.0, DEFAULT_GRID_PLACEMENT_FRACTION * cell_m / nominal_extent)
    extent_m = nominal_extent * scale
    extent_px = extent_m / resolution_m
    base_row = (cell_row + 0.5) * cell_h_px
    base_col = (cell_col + 0.5) * cell_w_px
    room_y = max(cell_h_px / 2.0 - extent_px - 1.0, 0.0)
    room_x = max(cell_w_px / 2.0 - extent_px - 1.0, 0.0)
    center_row = base_row + float(rng.uniform(-0.6, 0.6)) * room_y
    center_col = base_col + float(rng.uniform(-0.6, 0.6)) * room_x
    height, width = dem_true.shape
    center_row = float(
        np.clip(
            center_row,
            min(extent_px + 1.0, height / 2.0),
            max(height - extent_px - 1.0, height / 2.0),
        )
    )
    center_col = float(
        np.clip(
            center_col,
            min(extent_px + 1.0, width / 2.0),
            max(width - extent_px - 1.0, width / 2.0),
        )
    )
    center = (center_row, center_col)
    _apply_feature(
        dem_true,
        center_yx=center,
        half_extent_m=extent_m,
        resolution_m=resolution_m,
        azimuth_rad=azimuth_rad,
        kind=kind,
        scale=scale,
        phases=phases,
    )
    return PlantedFeature(
        kind=kind,
        center_yx=center,
        half_extent_m=float(extent_m),
        relief_m=float(_FEATURE_RELIEF_M[kind]),
        azimuth_deg=float(math.degrees(azimuth_rad)),
    )


def inject_planted_features(
    base_dem: np.ndarray,
    *,
    tile_id: str,
    resolution_m: float = 0.5,
    density_stratum: str = ">=5",
    positive_kinds: Sequence[FeatureKind | str] | None = None,
    decoy_kinds: Sequence[FeatureKind | str] | None = None,
    seed: int = 42,
) -> PlantedTile:
    """Place deterministic planted features on ``base_dem`` and simulate LiDAR.

    Features are laid out on a jittered grid sized to the tile, so all seven
    kinds fit without overlap on a 512 x 512 tile at 0.5 m resolution. Smaller
    tiles shrink feature footprints while preserving relief amplitude.
    """
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be a positive finite number, got {resolution_m}"
        raise ValueError(msg)
    _density_bounds(density_stratum)
    array = np.asarray(base_dem, dtype=np.float64)
    if array.ndim != 2:
        msg = f"base_dem must be 2-D, got shape {array.shape}"
        raise ValueError(msg)
    height, width = array.shape
    if height < 8 or width < 8:
        msg = f"base_dem must be at least 8 x 8 pixels, got {array.shape}"
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = "base_dem contains non-finite elevations"
        raise ValueError(msg)
    kinds = _resolve_kinds(positive_kinds, decoy_kinds)

    dem_true = array.copy()
    n_cols = math.ceil(math.sqrt(len(kinds)))
    n_rows = math.ceil(len(kinds) / n_cols)
    cell_h_px = height / n_rows
    cell_w_px = width / n_cols
    cell_m = min(cell_h_px, cell_w_px) * resolution_m
    rng = np.random.default_rng(seed)
    features = [
        _place_feature(
            dem_true,
            kind=kind,
            index=index,
            n_cols=n_cols,
            cell_h_px=cell_h_px,
            cell_w_px=cell_w_px,
            cell_m=cell_m,
            resolution_m=resolution_m,
            rng=rng,
        )
        for index, kind in enumerate(kinds)
    ]

    observed, support = simulate_lidar_density(
        dem_true, resolution_m, density_stratum=density_stratum, seed=seed + 1
    )
    return PlantedTile(
        tile_id=tile_id,
        resolution_m=float(resolution_m),
        density_stratum=density_stratum,
        dem_true=np.asarray(dem_true, dtype=np.float32),
        dem_observed=observed,
        support_pts_m2=support,
        features=tuple(features),
        seed=int(seed),
    )
