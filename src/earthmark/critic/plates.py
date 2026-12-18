"""Six-panel dark-theme diagnostic plates rendered for the Stage 3 critic."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.axes import Axes
    from numpy.typing import ArrayLike, NDArray

mpl.use("Agg")

_BACKGROUND = "#0d1117"
_PANEL_BACKGROUND = "#161b22"
_TEXT_COLOR = "#e6edf3"
_MUTED_COLOR = "#8b949e"
_GRID_COLOR = "#30363d"
_CANDIDATE_EDGE = "#ff7b72"
_SPOKE_COLORS: tuple[str, ...] = (
    "#58a6ff",
    "#3fb950",
    "#d29922",
    "#f85149",
    "#bc8cff",
    "#39c5cf",
    "#db61a2",
    "#e3b341",
)
_FIGSIZE_IN = (12.0, 8.0)
_DPI = 100
_LRM_WINDOW_M = 6.0
_HILLSHADE_AZIMUTHS_DEG: tuple[float, ...] = (
    0.0,
    45.0,
    90.0,
    135.0,
    180.0,
    225.0,
    270.0,
    315.0,
)
_HILLSHADE_ALTITUDE_DEG = 45.0


class CrossSectionLike(Protocol):
    """Structural contract for radial cross-section inputs."""

    @property
    def distances_m(self) -> NDArray[np.float64]: ...

    @property
    def spokes_detrended_m(self) -> NDArray[np.float64]: ...

    @property
    def max_delta_z_m(self) -> float: ...

    @property
    def closure_ratio(self) -> float: ...


@dataclass(frozen=True, slots=True)
class _PlateLayers:
    lrm: NDArray[np.float64]
    red_relief_rgb: NDArray[np.uint8]
    hillshade_rgb: NDArray[np.uint8]
    naip_rgb: NDArray[np.uint8] | None
    support: NDArray[np.float64] | None
    cross_section: CrossSectionLike
    bbox: tuple[float, float, float, float] | None


def _ensure_agg_backend() -> None:
    if "matplotlib.pyplot" not in sys.modules:
        mpl.use("Agg")


def _as_2d_float(value: ArrayLike, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        msg = f"{name} must be a 2D array, got shape {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if not bool(np.isfinite(array).all()):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return array


def _normalize01(values: NDArray[np.float64]) -> NDArray[np.float64]:
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low <= 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _to_uint8_rgb(value: ArrayLike, *, name: str) -> NDArray[np.uint8]:
    array = np.asarray(value)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in {3, 4}:
        msg = f"{name} must be an RGB array of shape (H, W, 3) or (H, W, 4), got {array.shape}"
        raise ValueError(msg)
    if array.size == 0:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    is_float = np.issubdtype(array.dtype, np.floating)
    rgb = np.nan_to_num(array.astype(np.float64, copy=False))
    if is_float:
        peak = float(np.max(rgb))
        low = float(np.min(rgb))
        if low >= 0.0 and peak <= 1.0:
            rgb *= 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _extract_lrm_band(
    dem: NDArray[np.float64],
    stack: Mapping[str, ArrayLike],
    resolution_m: float,
) -> NDArray[np.float64]:
    for key in ("slrm", "lrm"):
        if key in stack:
            band = _as_2d_float(stack[key], name=f"stack[{key!r}]")
            if band.shape != dem.shape:
                msg = f"stack[{key!r}] shape {band.shape} does not match dem shape {dem.shape}"
                raise ValueError(msg)
            return band
    sigma = max(_LRM_WINDOW_M / resolution_m / 2.0, 0.5)
    return dem - gaussian_filter(dem, sigma=sigma)


def _fallback_red_relief(dem: NDArray[np.float64], resolution_m: float) -> NDArray[np.uint8]:
    dz_dy = np.gradient(dem, resolution_m, axis=0)
    dz_dx = np.gradient(dem, resolution_m, axis=1)
    slope = _normalize01(np.hypot(dz_dx, dz_dy))
    sigma = max(10.0 / resolution_m, 0.5)
    residual = dem - gaussian_filter(dem, sigma=sigma)
    scale = float(np.percentile(np.abs(residual), 98.0))
    if scale <= 1e-9:
        positive = np.zeros_like(dem, dtype=np.float64)
        negative = np.zeros_like(dem, dtype=np.float64)
    else:
        positive = np.clip(residual / scale, 0.0, 1.0)
        negative = np.clip(-residual / scale, 0.0, 1.0)
    rgb = np.stack([slope, positive, negative], axis=-1) * 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _fallback_hillshade(dem: NDArray[np.float64], resolution_m: float) -> NDArray[np.uint8]:
    dz_dy = np.gradient(dem, resolution_m, axis=0)
    dz_dx = np.gradient(dem, resolution_m, axis=1)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(-dz_dx, dz_dy)
    altitude = np.deg2rad(_HILLSHADE_ALTITUDE_DEG)
    accumulated = np.zeros_like(dem, dtype=np.float64)
    for azimuth_deg in _HILLSHADE_AZIMUTHS_DEG:
        azimuth = np.deg2rad(azimuth_deg)
        shade = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
            azimuth - aspect
        )
        accumulated += np.clip(shade, 0.0, 1.0)
    mean_shade = _normalize01(accumulated / len(_HILLSHADE_AZIMUTHS_DEG)) * 255.0
    gray = np.clip(mean_shade, 0.0, 255.0).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _validate_bbox(
    candidate_bbox_yx: tuple[float, float, float, float] | None,
    shape: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    if candidate_bbox_yx is None:
        return None
    if len(candidate_bbox_yx) != 4:
        msg = "candidate_bbox_yx must be (y_min, x_min, y_max, x_max)"
        raise ValueError(msg)
    y0, x0, y1, x1 = (float(value) for value in candidate_bbox_yx)
    if y1 <= y0 or x1 <= x0:
        msg = f"candidate_bbox_yx must have y_max > y_min and x_max > x_min: {candidate_bbox_yx}"
        raise ValueError(msg)
    height, width = shape
    if y0 < 0.0 or x0 < 0.0 or y1 > height or x1 > width:
        msg = f"candidate_bbox_yx {candidate_bbox_yx} lies outside raster shape {shape}"
        raise ValueError(msg)
    return (y0, x0, y1, x1)


def _style_axis(ax: Axes, title: str) -> None:
    ax.set_facecolor(_PANEL_BACKGROUND)
    ax.set_title(title, color=_TEXT_COLOR, fontsize=10, loc="left", pad=6)
    ax.tick_params(colors=_MUTED_COLOR, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color(_GRID_COLOR)


def _hide_ticks(ax: Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_unavailable_card(ax: Axes, title: str, message: str) -> None:
    _style_axis(ax, title)
    _hide_ticks(ax)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=_MUTED_COLOR,
        fontsize=12,
    )


def _mark_candidate(ax: Axes, bbox: tuple[float, float, float, float] | None) -> None:
    if bbox is None:
        return
    y0, x0, y1, x1 = bbox
    rectangle = Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        fill=False,
        edgecolor=_CANDIDATE_EDGE,
        linewidth=1.5,
    )
    ax.add_patch(rectangle)


def _render_rgb_panel(
    ax: Axes,
    rgb: NDArray[np.uint8],
    title: str,
    bbox: tuple[float, float, float, float] | None,
) -> None:
    _style_axis(ax, title)
    ax.imshow(rgb, interpolation="nearest")
    _hide_ticks(ax)
    _mark_candidate(ax, bbox)


def _render_lrm_panel(
    ax: Axes,
    lrm: NDArray[np.float64],
    bbox: tuple[float, float, float, float] | None,
) -> None:
    _style_axis(ax, "Fixed-Metric LRM 6 m")
    limit = float(np.percentile(np.abs(lrm), 98.0))
    if limit <= 1e-12:
        limit = 1.0
    ax.imshow(lrm, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    _hide_ticks(ax)
    _mark_candidate(ax, bbox)


def _render_naip_panel(
    ax: Axes,
    naip_rgb: NDArray[np.uint8] | None,
    bbox: tuple[float, float, float, float] | None,
) -> None:
    if naip_rgb is None:
        _draw_unavailable_card(ax, "NAIP RGB", "NAIP RGB\nUnavailable")
        return
    _render_rgb_panel(ax, naip_rgb, "NAIP RGB", bbox)


def _render_support_panel(
    ax: Axes,
    support: NDArray[np.float64] | None,
    bbox: tuple[float, float, float, float] | None,
) -> None:
    if support is None:
        _draw_unavailable_card(
            ax, "Ground-Return Support", "Ground-Return Support Density\nUnavailable"
        )
        return
    _style_axis(ax, "Ground-Return Support Density")
    ax.imshow(support, cmap="magma", interpolation="nearest")
    _hide_ticks(ax)
    _mark_candidate(ax, bbox)


def _render_cross_section_panel(ax: Axes, cross_section: CrossSectionLike) -> None:
    distances = np.asarray(cross_section.distances_m, dtype=np.float64)
    if distances.ndim != 1 or distances.size < 2:
        msg = "cross_section.distances_m must be a 1D array with at least two samples"
        raise ValueError(msg)
    spokes = np.asarray(cross_section.spokes_detrended_m, dtype=np.float64)
    if spokes.ndim == 1:
        spokes = spokes[None, :]
    elif spokes.ndim != 2:
        msg = f"cross_section.spokes_detrended_m must be 1D or 2D, got ndim {spokes.ndim}"
        raise ValueError(msg)
    if spokes.shape[-1] != distances.size:
        if spokes.shape[0] == distances.size:
            spokes = spokes.T
        else:
            msg = (
                "cross_section.spokes_detrended_m does not align with distances_m: "
                f"{spokes.shape} vs {distances.size}"
            )
            raise ValueError(msg)

    _style_axis(ax, "Detrended Radial Cross-Section")
    for index in range(spokes.shape[0]):
        color = _SPOKE_COLORS[index % len(_SPOKE_COLORS)]
        ax.plot(distances, spokes[index], color=color, linewidth=1.2, alpha=0.9)
    ax.plot(distances, np.mean(spokes, axis=0), color=_TEXT_COLOR, linewidth=1.6)
    ax.axhline(0.0, color=_MUTED_COLOR, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Radial distance (m)", color=_MUTED_COLOR, fontsize=8)
    ax.set_ylabel("Detrended relief (m)", color=_MUTED_COLOR, fontsize=8)
    ax.grid(color=_GRID_COLOR, linewidth=0.5, alpha=0.6)
    summary = (
        f"max |dz| = {float(cross_section.max_delta_z_m):.2f} m\n"
        f"closure = {float(cross_section.closure_ratio):.3f}"
    )
    ax.text(
        0.02,
        0.98,
        summary,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=_TEXT_COLOR,
        fontsize=8,
    )


def _prepare_layers(
    dem: ArrayLike,
    stack: Mapping[str, ArrayLike],
    cross_section: CrossSectionLike,
    *,
    naip_rgb: ArrayLike | None,
    support_pts_m2: ArrayLike | None,
    red_relief: ArrayLike | None,
    hillshade: ArrayLike | None,
    resolution_m: float,
    candidate_bbox_yx: tuple[float, float, float, float] | None,
) -> _PlateLayers:
    dem_array = _as_2d_float(dem, name="dem")
    bbox = _validate_bbox(candidate_bbox_yx, dem_array.shape)
    lrm = _extract_lrm_band(dem_array, stack, resolution_m)
    red_relief_rgb = (
        _to_uint8_rgb(red_relief, name="red_relief")
        if red_relief is not None
        else _fallback_red_relief(dem_array, resolution_m)
    )
    hillshade_rgb = (
        _to_uint8_rgb(hillshade, name="hillshade")
        if hillshade is not None
        else _fallback_hillshade(dem_array, resolution_m)
    )
    naip = None if naip_rgb is None else _to_uint8_rgb(naip_rgb, name="naip_rgb")
    support = (
        None if support_pts_m2 is None else _as_2d_float(support_pts_m2, name="support_pts_m2")
    )
    return _PlateLayers(
        lrm=lrm,
        red_relief_rgb=red_relief_rgb,
        hillshade_rgb=hillshade_rgb,
        naip_rgb=naip,
        support=support,
        cross_section=cross_section,
        bbox=bbox,
    )


def _build_plate_figure(
    layers: _PlateLayers,
    *,
    title: str,
) -> tuple[Figure, FigureCanvasAgg]:
    fig = Figure(figsize=_FIGSIZE_IN, dpi=_DPI, facecolor=_BACKGROUND)
    canvas = FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 3, wspace=0.12, hspace=0.24)

    _render_lrm_panel(fig.add_subplot(grid[0, 0]), layers.lrm, layers.bbox)
    _render_rgb_panel(
        fig.add_subplot(grid[0, 1]),
        layers.red_relief_rgb,
        "Chiba Red Relief",
        layers.bbox,
    )
    _render_rgb_panel(
        fig.add_subplot(grid[0, 2]),
        layers.hillshade_rgb,
        "Multi-Azimuth Hillshade",
        layers.bbox,
    )
    _render_naip_panel(fig.add_subplot(grid[1, 0]), layers.naip_rgb, layers.bbox)
    _render_support_panel(fig.add_subplot(grid[1, 1]), layers.support, layers.bbox)
    _render_cross_section_panel(fig.add_subplot(grid[1, 2]), layers.cross_section)
    if title:
        fig.suptitle(title, color=_TEXT_COLOR, fontsize=13, x=0.01, ha="left", y=0.985)
    fig.subplots_adjust(
        left=0.03,
        right=0.98,
        top=0.92 if title else 0.95,
        bottom=0.06,
    )
    return fig, canvas


def render_six_panel_plate(
    dem: ArrayLike,
    stack: Mapping[str, ArrayLike],
    cross_section: CrossSectionLike,
    *,
    naip_rgb: ArrayLike | None = None,
    support_pts_m2: ArrayLike | None = None,
    red_relief: ArrayLike | None = None,
    hillshade: ArrayLike | None = None,
    resolution_m: float = 0.5,
    title: str = "",
    candidate_bbox_yx: tuple[float, float, float, float] | None = None,
    out_path: Path | str | None = None,
) -> NDArray[np.uint8]:
    """Render a dark-themed 2x3 critic plate and optionally write it as PNG.

    Panels are Fixed-Metric LRM 6 m, Chiba Red Relief, Multi-Azimuth Hillshade,
    NAIP RGB (or an Unavailable card), Ground-Return Support density, and the
    Detrended Radial Cross-Section plot. Precomputed RGB layers are optional;
    lightweight NumPy/SciPy fallbacks are derived from ``dem`` when omitted.
    Figures use the Agg canvas directly and are cleared after each render.
    """
    if resolution_m <= 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise ValueError(msg)
    layers = _prepare_layers(
        dem,
        stack,
        cross_section,
        naip_rgb=naip_rgb,
        support_pts_m2=support_pts_m2,
        red_relief=red_relief,
        hillshade=hillshade,
        resolution_m=resolution_m,
        candidate_bbox_yx=candidate_bbox_yx,
    )
    _ensure_agg_backend()
    fig, canvas = _build_plate_figure(layers, title=title)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    rgb_plate = np.ascontiguousarray(rgba[:, :, :3])
    if out_path is not None:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_plate).save(destination, format="PNG")
    fig.clear()
    return rgb_plate
