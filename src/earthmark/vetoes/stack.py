"""Zero-ML deterministic physics and GIS veto stack for Earthmark v2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast, runtime_checkable

import numpy as np
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

_D8_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
_MIN_STRIPING_BAND = 4
_MIN_OFF_AXIS_DENOMINATOR = 1e-2
_RING_SECTOR_COUNT = 36
_CLOSURE_MIN_EXCESS_M = 0.02
_CLOSURE_RELATIVE_FRACTION = 0.25


@dataclass(frozen=True)
class VetoThresholds:
    """Deterministic threshold bundle for the Stage 2 veto stack."""

    min_support_pts_m2: float = 2.0
    min_support_coverage: float = 0.75
    min_support_pixel_pts_m2: float = 0.25
    max_thalweg_flow_acc: float = 1500.0
    max_seam_step_m: float = 0.75
    max_striping_ratio: float = 12.0
    min_relief_delta_z_m: float = 0.15
    max_cliff_slope_deg: float = 38.0
    min_closure_ratio: float = 0.25
    road_buffer_m: float = 12.0
    building_buffer_m: float = 10.0
    water_buffer_m: float = 8.0
    powerline_buffer_m: float = 15.0
    mine_buffer_m: float = 25.0


@runtime_checkable
class SectionStats(Protocol):
    """Structural cross-section statistics consumed by veto checks."""

    @property
    def max_delta_z_m(self) -> float: ...

    @property
    def mean_rim_relief_m(self) -> float: ...

    @property
    def closure_ratio(self) -> float: ...

    @property
    def mean_slope_deg(self) -> float: ...


@dataclass(frozen=True)
class SectionMetrics:
    """Self-contained cross-section metrics derived from a window DEM."""

    max_delta_z_m: float
    mean_rim_relief_m: float
    closure_ratio: float
    mean_slope_deg: float


class VectorLayerProvider(Protocol):
    """Object exposing named vector layers, e.g. ``VetoLayers``."""

    def by_name(self, name: str) -> Sequence[BaseGeometry]:
        """Return geometries for one named layer."""
        ...


type VectorLayerMap = Mapping[str, Sequence[BaseGeometry]] | VectorLayerProvider


@dataclass(frozen=True)
class VetoDecision:
    """Outcome of one veto-stack evaluation."""

    passed: bool
    reasons: list[str]
    metrics: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the decision."""
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


def _as_float_dem(dem: np.ndarray, *, min_size: int, name: str) -> np.ndarray:
    arr = np.asarray(dem, dtype=np.float64)
    if arr.ndim != 2:
        msg = f"{name} must be 2-D, got {arr.ndim} dimensions"
        raise ValueError(msg)
    if arr.shape[0] < min_size or arr.shape[1] < min_size:
        msg = f"{name} must be at least {min_size}x{min_size}, got {arr.shape}"
        raise ValueError(msg)
    if not np.isfinite(arr).all():
        msg = f"{name} must contain only finite elevations"
        raise ValueError(msg)
    return arr


def _validate_resolution(resolution_m: float) -> float:
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolution_m}"
        raise ValueError(msg)
    return resolution_m


def compute_d8_flow_accumulation(dem: np.ndarray, *, resolution_m: float = 0.5) -> np.ndarray:
    """Return D8 steepest-descent flow accumulation in cells for a DEM window."""
    z = _as_float_dem(dem, min_size=2, name="dem")
    _validate_resolution(resolution_m)
    h, w = z.shape
    padded = np.pad(z, 1, mode="constant", constant_values=np.inf)
    rows = np.arange(h)
    cols = np.arange(w)
    best_slope = np.zeros((h, w), dtype=np.float64)
    receiver = np.full((h, w), -1, dtype=np.intp)
    for dy, dx in _D8_OFFSETS:
        distance = resolution_m * (math.sqrt(2.0) if dy != 0 and dx != 0 else 1.0)
        neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        slope = (z - neighbor) / distance
        better = slope > best_slope
        if not bool(better.any()):
            continue
        best_slope[better] = slope[better]
        neighbor_idx = (rows[:, None] + dy) * w + (cols[None, :] + dx)
        receiver[better] = neighbor_idx[better]
    order = np.argsort(-z.ravel(), kind="stable")
    rec = receiver.ravel().tolist()
    acc = [1.0] * (h * w)
    for cell in order.tolist():
        target = rec[cell]
        if target >= 0:
            acc[target] += acc[cell]
    return np.asarray(acc, dtype=np.float64).reshape(h, w)


def detect_seam_and_striping(window_dem: np.ndarray) -> tuple[float, float]:
    """Return ``(seam_step_m, striping_ratio)`` for a DEM window.

    The seam metric is the largest row/column median absolute difference minus
    the background median absolute difference. The striping metric subtracts a
    least-squares 2D plane and applies a 2D Hann window before the FFT, then
    compares the peak high-frequency axial FFT magnitude (excluding low axial
    frequencies below ``max(4, dim // 6)`` on each axis) against the mean
    off-axis FFT magnitude so sloped terrain and smooth circular stone rings are
    not mistaken for periodic stripes.
    """
    z = _as_float_dem(window_dem, min_size=8, name="window_dem")
    h, w = z.shape
    row_diffs = np.median(np.abs(np.diff(z, axis=0)), axis=1)
    col_diffs = np.median(np.abs(np.diff(z, axis=1)), axis=0)
    background = float(np.median(np.concatenate((row_diffs, col_diffs))))
    seam_step_m = max(float(np.max(row_diffs)), float(np.max(col_diffs))) - background

    rows = np.arange(h, dtype=np.float64)[:, None]
    cols = np.arange(w, dtype=np.float64)[None, :]
    row_grid = np.broadcast_to(rows, (h, w))
    col_grid = np.broadcast_to(cols, (h, w))
    design = np.column_stack((row_grid.ravel(), col_grid.ravel(), np.ones(h * w, dtype=np.float64)))
    coeffs, *_ = np.linalg.lstsq(design, z.ravel(), rcond=None)
    plane = coeffs[0] * row_grid + coeffs[1] * col_grid + coeffs[2]
    window = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.abs(np.fft.fft2((z - plane) * window))
    low_y = max(_MIN_STRIPING_BAND, h // 6)
    low_x = max(_MIN_STRIPING_BAND, w // 6)
    axial_x = spectrum[0, low_x : w // 2 + 1]
    axial_y = spectrum[low_y : h // 2 + 1, 0]
    peak_axial = max(
        float(np.max(axial_x)) if axial_x.size else 0.0,
        float(np.max(axial_y)) if axial_y.size else 0.0,
    )
    freq_y = np.minimum(np.arange(h), h - np.arange(h))[:, None]
    freq_x = np.minimum(np.arange(w), w - np.arange(w))[None, :]
    off_axis_mask = (freq_y > 0) & (freq_x > 0)
    off_axis = float(np.mean(spectrum[off_axis_mask]))
    striping_ratio = peak_axial / max(off_axis, _MIN_OFF_AXIS_DENOMINATOR)
    return max(seam_step_m, 0.0), striping_ratio


def radial_section_stats(
    window_dem: np.ndarray,
    *,
    resolution_m: float = 0.5,
    n_sectors: int = _RING_SECTOR_COUNT,
) -> SectionMetrics:
    """Derive linear-detrended radial section metrics from a window DEM."""
    z = _as_float_dem(window_dem, min_size=8, name="window_dem")
    _validate_resolution(resolution_m)
    if n_sectors < 4:
        msg = f"n_sectors must be at least 4, got {n_sectors}"
        raise ValueError(msg)
    h, w = z.shape
    rows = (np.arange(h, dtype=np.float64) - (h - 1) / 2.0)[:, None] * resolution_m
    cols = (np.arange(w, dtype=np.float64) - (w - 1) / 2.0)[None, :] * resolution_m
    x_m = np.broadcast_to(cols, (h, w))
    y_m = np.broadcast_to(rows, (h, w))

    design = np.column_stack((x_m.ravel(), y_m.ravel(), np.ones(h * w, dtype=np.float64)))
    coeffs, *_ = np.linalg.lstsq(design, z.ravel(), rcond=None)
    plane = coeffs[0] * x_m + coeffs[1] * y_m + coeffs[2]
    residual = z - plane
    max_delta_z_m = float(np.max(residual) - np.min(residual))

    grad_y, grad_x = np.gradient(z, resolution_m)
    mean_slope_deg = float(np.mean(np.degrees(np.arctan(np.hypot(grad_x, grad_y)))))

    radius_m = np.hypot(x_m, y_m)
    max_radius_m = 0.5 * min(h, w) * resolution_m
    in_disk = radius_m <= max_radius_m
    n_bins = max(4, int(max_radius_m / resolution_m))
    bin_idx = np.clip((radius_m[in_disk] / resolution_m).astype(np.intp), 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)
    sums = np.bincount(bin_idx, weights=residual[in_disk], minlength=n_bins)
    profile = np.divide(sums, counts, out=np.zeros(n_bins, dtype=np.float64), where=counts > 0)
    search_start = max(1, n_bins // 6)
    search_end = min(max(search_start + 1, int(0.85 * n_bins)), n_bins)
    rim_bin = search_start + int(np.argmax(profile[search_start:search_end]))
    rim_radius_m = (rim_bin + 0.5) * resolution_m

    interior_mask = in_disk & (radius_m < 0.5 * rim_radius_m)
    rim_mask = in_disk & (np.abs(radius_m - rim_radius_m) <= 1.5 * resolution_m)
    angles = np.arctan2(y_m, x_m)
    sector_index = np.clip(
        np.floor((angles + math.pi) / (2.0 * math.pi) * n_sectors).astype(np.intp),
        0,
        n_sectors - 1,
    )
    rim_excess = np.zeros(n_sectors, dtype=np.float64)
    for sector in range(n_sectors):
        sector_sel = sector_index == sector
        rim_sel = sector_sel & rim_mask
        inner_sel = sector_sel & interior_mask
        if not bool(rim_sel.any()) or not bool(inner_sel.any()):
            continue
        rim_excess[sector] = float(np.mean(residual[rim_sel]) - np.mean(residual[inner_sel]))
    mean_rim_relief_m = float(np.mean(rim_excess))
    if mean_rim_relief_m > 0.0:
        threshold = max(_CLOSURE_MIN_EXCESS_M, _CLOSURE_RELATIVE_FRACTION * mean_rim_relief_m)
    else:
        threshold = _CLOSURE_MIN_EXCESS_M
    closure_ratio = float(np.count_nonzero(rim_excess > threshold) / n_sectors)
    return SectionMetrics(
        max_delta_z_m=max_delta_z_m,
        mean_rim_relief_m=mean_rim_relief_m,
        closure_ratio=closure_ratio,
        mean_slope_deg=mean_slope_deg,
    )


def _layer_geometries(layers: VectorLayerMap, name: str) -> tuple[BaseGeometry, ...]:
    if isinstance(layers, Mapping):
        layer_map = cast("Mapping[str, Sequence[BaseGeometry]]", layers)
        geoms = layer_map.get(name)
        if geoms is None:
            return ()
        return tuple(geoms)
    return tuple(layers.by_name(name))


def _vector_buffer_vetoes(
    vectors: VectorLayerMap,
    geometry: BaseGeometry,
    thresholds: VetoThresholds,
) -> tuple[list[str], dict[str, float]]:
    layers: tuple[tuple[str, float], ...] = (
        ("roads", thresholds.road_buffer_m),
        ("buildings", thresholds.building_buffer_m),
        ("water", thresholds.water_buffer_m),
        ("powerlines", thresholds.powerline_buffer_m),
        ("mines", thresholds.mine_buffer_m),
    )
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    for name, buffer_m in layers:
        layer_geometries = _layer_geometries(vectors, name)
        hit = False
        if layer_geometries:
            tree = STRtree(layer_geometries)
            query = geometry.buffer(buffer_m) if buffer_m > 0.0 else geometry
            hit = len(tree.query(query, predicate="intersects")) > 0
        metrics[f"{name}_hit"] = 1.0 if hit else 0.0
        if hit:
            reasons.append(f"{name}_buffer")
    return reasons, metrics


def _flow_vetoes(
    dem: np.ndarray,
    thresholds: VetoThresholds,
    *,
    resolution_m: float,
    radius_m: float | None,
) -> tuple[list[str], dict[str, float]]:
    flow_acc = compute_d8_flow_accumulation(dem, resolution_m=resolution_m)
    radius_px: float
    if radius_m is not None:
        radius_px = max(radius_m / resolution_m, 1.0)
    else:
        radius_px = max(0.25 * int(min(dem.shape)), 1.0)
    thalweg_limit = max(
        thresholds.max_thalweg_flow_acc,
        1.5 * math.pi * radius_px * radius_px,
    )
    max_flow_acc = float(np.max(flow_acc))
    metrics: dict[str, float] = {
        "max_flow_acc": max_flow_acc,
        "thalweg_limit": float(thalweg_limit),
    }
    reasons = ["thalweg_flow_accumulation"] if max_flow_acc > thalweg_limit else []
    return reasons, metrics


def _section_vetoes(
    stats: SectionStats,
    thresholds: VetoThresholds,
    *,
    require_closure: bool,
) -> tuple[list[str], dict[str, float]]:
    metrics = {
        "section_max_delta_z_m": float(stats.max_delta_z_m),
        "section_mean_rim_relief_m": float(stats.mean_rim_relief_m),
        "section_closure_ratio": float(stats.closure_ratio),
        "section_mean_slope_deg": float(stats.mean_slope_deg),
    }
    reasons: list[str] = []
    if stats.max_delta_z_m < thresholds.min_relief_delta_z_m:
        reasons.append("insufficient_relief")
    if stats.mean_slope_deg > thresholds.max_cliff_slope_deg:
        reasons.append("cliff_slope")
    if require_closure and stats.closure_ratio < thresholds.min_closure_ratio:
        reasons.append("low_enclosure_closure")
    return reasons, metrics


def _support_coverage(
    support: np.ndarray,
    thresholds: VetoThresholds,
    *,
    name: str,
) -> float:
    array = np.asarray(support)
    if (
        array.ndim != 2
        or array.size == 0
        or not (np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer))
    ):
        msg = (
            f"{name} must be a non-empty 2-D numeric array, "
            f"got shape {array.shape} dtype {array.dtype}"
        )
        raise ValueError(msg)
    return float(np.mean(np.isfinite(array) & (array >= thresholds.min_support_pixel_pts_m2)))


def _support_window_vetoes(
    window_support: np.ndarray,
    thresholds: VetoThresholds,
) -> tuple[list[str], dict[str, float]]:
    support_coverage = _support_coverage(window_support, thresholds, name="window_support")
    reasons: list[str] = []
    if support_coverage < thresholds.min_support_coverage:
        reasons.append("partial_ground_support_void")
    return reasons, {"support_coverage": support_coverage}


def _support_vetoes(
    *,
    window_support: np.ndarray | None,
    box_support: np.ndarray | None,
    thresholds: VetoThresholds,
) -> tuple[list[str], dict[str, float]]:
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    if window_support is not None:
        window_reasons, window_metrics = _support_window_vetoes(window_support, thresholds)
        reasons.extend(window_reasons)
        metrics.update(window_metrics)
    if box_support is not None:
        box_support_coverage = _support_coverage(box_support, thresholds, name="box_support")
        metrics["box_support_coverage"] = box_support_coverage
        if box_support_coverage < thresholds.min_support_coverage and (
            "partial_ground_support_void" not in reasons
        ):
            reasons.append("partial_ground_support_void")
    return reasons, metrics


@dataclass(frozen=True)
class VetoStack:
    """Deterministic Stage 2 veto stack over DEM windows and vector layers."""

    thresholds: VetoThresholds = field(default_factory=VetoThresholds)
    resolution_m: float = 0.5

    def evaluate(
        self,
        window_dem: np.ndarray,
        *,
        support_pts_m2: float,
        radius_m: float | None = None,
        section: SectionStats | None = None,
        vectors: VectorLayerMap | None = None,
        geometry: BaseGeometry | None = None,
        require_closure: bool = True,
        window_support: np.ndarray | None = None,
        box_support: np.ndarray | None = None,
    ) -> VetoDecision:
        """Evaluate all veto checks for one candidate window."""
        _validate_resolution(self.resolution_m)
        if not math.isfinite(support_pts_m2):
            msg = f"support_pts_m2 must be finite, got {support_pts_m2}"
            raise ValueError(msg)
        if radius_m is not None and (not math.isfinite(radius_m) or radius_m < 0.0):
            msg = f"radius_m must be non-negative and finite, got {radius_m}"
            raise ValueError(msg)
        t = self.thresholds
        dem = _as_float_dem(window_dem, min_size=8, name="window_dem")
        reasons: list[str] = []
        metrics: dict[str, float] = {}

        metrics["support_pts_m2"] = float(support_pts_m2)
        if support_pts_m2 < t.min_support_pts_m2:
            reasons.append("insufficient_ground_support")

        support_reasons, support_metrics = _support_vetoes(
            window_support=window_support,
            box_support=box_support,
            thresholds=t,
        )
        reasons.extend(support_reasons)
        metrics.update(support_metrics)

        flow_reasons, flow_metrics = _flow_vetoes(
            dem,
            t,
            resolution_m=self.resolution_m,
            radius_m=radius_m,
        )
        reasons.extend(flow_reasons)
        metrics.update(flow_metrics)

        seam_step_m, striping_ratio = detect_seam_and_striping(dem)
        metrics["seam_step_m"] = seam_step_m
        metrics["striping_ratio"] = striping_ratio
        if seam_step_m > t.max_seam_step_m:
            reasons.append("tile_seam")
        if striping_ratio > t.max_striping_ratio:
            reasons.append("periodic_striping")

        if (vectors is None) != (geometry is None):
            msg = "vectors and geometry must be provided together"
            raise ValueError(msg)
        if vectors is not None and geometry is not None:
            vector_reasons, vector_metrics = _vector_buffer_vetoes(vectors, geometry, t)
            reasons.extend(vector_reasons)
            metrics.update(vector_metrics)

        stats: SectionStats = (
            radial_section_stats(dem, resolution_m=self.resolution_m)
            if section is None
            else section
        )
        section_reasons, section_metrics = _section_vetoes(
            stats,
            t,
            require_closure=require_closure,
        )
        reasons.extend(section_reasons)
        metrics.update(section_metrics)

        return VetoDecision(passed=not reasons, reasons=reasons, metrics=metrics)
