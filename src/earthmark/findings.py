"""Verification packets and the public/private findings registry.

A packet is deliberately conservative: it renders the candidate against the
terrain derivatives and imagery, records the model scores, and states that no
field inspection took place.  Coordinates stay in ``data/verification`` and in
the private registry; the public JSON never exposes restricted locations.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import anyio
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from matplotlib import colormaps
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

from earthmark.config import ROOT, WebConfig, load_web_config
from earthmark.geo import haversine_m
from earthmark.terrain import STACK_BANDS
from earthmark.types import Candidate, Finding, VerificationLevel

if TYPE_CHECKING:
    from pathlib import Path

    from rasterio.coords import BoundingBox

IMAGE_PX = 1024
PANEL_M = 600.0
LRM_CLIP_M = 3.0
SATELLITE_SIZE = 1024

#: AOIs whose coordinates are already published by authoritative sources.
PUBLIC_AOIS: frozenset[str] = frozenset({"circlestone", "cane_spring"})

AOI_COUNTY: dict[str, str] = {
    "circlestone": "Pinal",
    "cane_spring": "Pinal",
    "queen_valley": "Pinal",
    "perry_mesa": "Yavapai",
    "phoenix": "Maricopa",
    "flagstaff": "Coconino",
    "tucson": "Pima",
    "neg_lava": "Coconino",
    "neg_ag": "Yuma",
    "neg_forest": "Coconino",
}

_USER_AGENT = "earthmark/0.1 (research)"
_BBOX_INVALID = (0.0, 0.0, 0.0, 0.0)
_HTTP_OK = 200
_MIN_IMAGE_BYTES = 2_000


# --------------------------------------------------------------------------- #
# Small paths / geometry helpers
# --------------------------------------------------------------------------- #
def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return cleaned or "candidate"


def _square_bounds(
    cx: float, cy: float, panel_m: float, dataset_bounds: BoundingBox
) -> tuple[float, float, float, float]:
    """Square bounds around a point, shifted to stay inside the raster."""
    half = panel_m / 2.0
    width = dataset_bounds.right - dataset_bounds.left
    height = dataset_bounds.top - dataset_bounds.bottom
    half = min(half, width / 2.0, height / 2.0)
    x = min(max(cx, dataset_bounds.left + half), dataset_bounds.right - half)
    y = min(max(cy, dataset_bounds.bottom + half), dataset_bounds.top - half)
    return (float(x - half), float(y - half), float(x + half), float(y + half))


def _to_crs(crs: rasterio.crs.CRS, lon: float, lat: float) -> tuple[float, float]:
    xs, ys = warp_transform("EPSG:4326", crs, [lon], [lat])
    return float(xs[0]), float(ys[0])


def _read_band(
    path: Path,
    bounds: tuple[float, float, float, float],
    *,
    band: int = 1,
    size: int = IMAGE_PX,
) -> np.ndarray | None:
    """Read a resampled square window; NaN where the source is nodata."""
    if not path.exists():
        return None
    try:
        with rasterio.open(path) as ds:
            window = from_bounds(*bounds, transform=ds.transform)
            window = window.round_offsets().round_lengths()
            col_off = max(0, int(window.col_off))
            row_off = max(0, int(window.row_off))
            width = min(int(window.width), ds.width - col_off)
            height = min(int(window.height), ds.height - row_off)
            if width < 1 or height < 1 or band > ds.count:
                return None
            data = ds.read(
                band,
                window=((row_off, row_off + height), (col_off, col_off + width)),
                out_shape=(size, size),
                resampling=Resampling.bilinear,
                masked=True,
            )
            arr = np.ma.filled(data.astype("float32"), np.nan)
    except rasterio.errors.RasterioError, OSError:
        return None
    return np.asarray(arr, dtype=np.float32)


def _to_rgb(arr: np.ndarray, cmap_name: str, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-6)
    scaled = np.clip((arr - lo) / span, 0.0, 1.0)
    scaled = np.nan_to_num(scaled, nan=0.0)
    rgba = np.asarray(colormaps[cmap_name](scaled))
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    rgb[~np.isfinite(arr)] = 0
    return rgb


def _gray_rgb(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-6)
    scaled = np.clip((arr - lo) / span, 0.0, 1.0)
    scaled = np.nan_to_num(scaled, nan=0.0)
    gray = (scaled * 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _save_jpeg(rgb: np.ndarray, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(dest, format="JPEG", quality=88, optimize=True)
    return dest


def _save_png(rgb: np.ndarray, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(dest, format="PNG", optimize=True)
    return dest


def _hillshade_from_dem(dem: np.ndarray, pixel_m: float, azimuth: float = 315.0) -> np.ndarray:
    filled = np.where(np.isfinite(dem), dem, np.nan)
    if not np.isfinite(filled).any():
        return np.zeros_like(filled)
    mean = float(np.nanmean(filled))
    filled = np.where(np.isfinite(filled), filled, mean)
    dy, dx = np.gradient(filled, pixel_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    azimuth_r = math.radians(azimuth)
    altitude_r = math.radians(45.0)
    shaded = math.sin(altitude_r) * np.cos(slope) + math.cos(altitude_r) * np.sin(slope) * np.cos(
        azimuth_r - aspect
    )
    return np.clip(shaded * 255.0, 0.0, 255.0)


def _lrm_from_dem(dem: np.ndarray, pixel_m: float) -> np.ndarray:
    filled = np.where(np.isfinite(dem), dem, np.nan)
    if not np.isfinite(filled).any():
        return np.zeros_like(filled)
    mean = float(np.nanmean(filled))
    smooth_source = np.where(np.isfinite(filled), filled, mean)
    sigma_px = max(10.0 / max(pixel_m, 0.01), 1.0)
    smooth = ndimage.gaussian_filter(smooth_source, sigma=sigma_px, mode="nearest")
    lrm = np.where(np.isfinite(filled), filled - smooth, np.nan)
    return np.clip(lrm, -LRM_CLIP_M, LRM_CLIP_M)


def _nearest_known_site(lat: float, lon: float) -> tuple[float, str] | None:
    path = ROOT / "data" / "private" / "sites.parquet"
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path, columns=["name", "lat", "lon"])
    except OSError, ValueError:
        return None
    best: tuple[float, str] | None = None
    for record in frame.to_dict("records"):
        distance = haversine_m(lat, lon, float(record["lat"]), float(record["lon"]))
        if best is None or distance < best[0]:
            best = (distance, str(record["name"]))
    return best


def _manifest_sources(stack_dir: Path) -> list[str]:
    manifest = stack_dir / "manifest.json"
    if not manifest.exists():
        return []
    try:
        parsed = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return []
    found: list[str] = []

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            for item in value:
                walk(item, key)
        elif isinstance(value, str) and (
            value.endswith((".tif", ".laz", ".las")) or "tile" in key.lower()
        ):
            found.append(value)

    walk(parsed)
    return found[:20]


# --------------------------------------------------------------------------- #
# Packet rendering (CPU-bound, runs in a worker thread)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _Packet:
    images: dict[str, str] = field(default_factory=dict)
    bounds_4326: tuple[float, float, float, float] | None = None
    context: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    level: VerificationLevel = "L0_candidate"


def _resolve_optional(stack_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = stack_dir / name
        if candidate.exists():
            return candidate
    return None


def _manifest_stack_bands(stack_dir: Path, *, band_count: int) -> list[str] | None:
    manifest = stack_dir / "manifest.json"
    if not manifest.exists():
        return None
    try:
        parsed = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw = parsed.get("stack_bands")
    if (
        isinstance(raw, list)
        and len(raw) == band_count
        and all(isinstance(name, str) for name in raw)
    ):
        return [str(name) for name in raw]
    return None


def _stack_band_indices(stack_dir: Path, *, band_count: int) -> dict[str, int]:
    names = _manifest_stack_bands(stack_dir, band_count=band_count)
    if names is not None:
        return {name: index + 1 for index, name in enumerate(names)}
    if band_count >= len(STACK_BANDS):
        return {name: index + 1 for index, name in enumerate(STACK_BANDS)}
    return {}


def _probability_grid(stack_dir: Path, aoi: str) -> Path | None:
    found = _resolve_optional(
        stack_dir,
        ("probability_5m.tif", "patch_probability_5m.tif", "prob_5m.tif"),
    )
    if found is not None:
        return found
    candidates = (
        stack_dir.parent.parent / "candidates" / f"{aoi}_prob.tif",
        ROOT / "data" / "candidates" / f"{aoi}_prob.tif",
    )
    return next((path for path in candidates if path.exists()), None)


def _render_overlay(
    hillshade: np.ndarray,
    candidate: Candidate,
    *,
    bounds: tuple[float, float, float, float],
    crs: rasterio.crs.CRS,
    probability: np.ndarray | None,
    dest: Path,
) -> None:
    base = Image.fromarray(_gray_rgb(hillshade, 0.0, 255.0), "RGB").convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    if probability is not None and np.isfinite(probability).any():
        prob = np.clip(np.nan_to_num(probability, nan=0.0), 0.0, 1.0)
        heat = np.zeros((*prob.shape, 4), dtype=np.uint8)
        heat[..., 0] = 255
        heat[..., 1] = 60
        heat[..., 2] = 20
        heat[..., 3] = (prob * 190.0).astype(np.uint8)
        layer = Image.alpha_composite(layer, Image.fromarray(heat, "RGBA"))

    draw = ImageDraw.Draw(layer)
    minx, miny, maxx, maxy = bounds
    span_x = max(maxx - minx, 1e-9)
    span_y = max(maxy - miny, 1e-9)

    def to_px(lon: float, lat: float) -> tuple[float, float]:
        x, y = _to_crs(crs, lon, lat)
        px = (x - minx) / span_x * IMAGE_PX
        py = (maxy - y) / span_y * IMAGE_PX
        return px, py

    bbox = candidate.bbox
    if bbox != _BBOX_INVALID and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        x0, y0 = to_px(bbox[0], bbox[3])
        x1, y1 = to_px(bbox[2], bbox[1])
    else:
        side = max(24.0, math.sqrt(max(candidate.area_m2, 400.0)))
        half = side / 2.0
        x0, y0 = to_px(candidate.lon - half / 111_320.0, candidate.lat + half / 111_320.0)
        x1, y1 = to_px(candidate.lon + half / 111_320.0, candidate.lat - half / 111_320.0)
    draw.rectangle((x0, y0, x1, y1), outline=(255, 224, 0, 255), width=4)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    draw.line((cx - 18, cy, cx + 18, cy), fill=(255, 255, 255, 255), width=3)
    draw.line((cx, cy - 18, cx, cy + 18), fill=(255, 255, 255, 255), width=3)

    composite = Image.alpha_composite(base, layer).convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    composite.save(dest, format="PNG", optimize=True)


def _render_half_meter(
    stack_dir: Path, bounds: tuple[float, float, float, float], out_dir: Path
) -> dict[str, str]:
    images: dict[str, str] = {}
    hs = _resolve_optional(stack_dir, ("hillshade_315_0.5m.tif", "hillshade_0.5m.tif"))
    lrm = _resolve_optional(stack_dir, ("lrm_10m_0.5m.tif", "lrm_0.5m.tif"))
    dem = _resolve_optional(stack_dir, ("dem_0.5m.tif", "dem_05m.tif"))
    if hs is not None:
        arr = _read_band(hs, bounds)
        if arr is not None:
            _save_jpeg(_gray_rgb(arr, 0.0, 255.0), out_dir / "lidar_0.5m_hs.jpg")
            images["lidar_0.5m_hs.jpg"] = "lidar_0.5m_hs.jpg"
    elif dem is not None:
        arr = _read_band(dem, bounds, size=IMAGE_PX * 2)
        if arr is not None:
            pixel_m = PANEL_M / (IMAGE_PX * 2)
            shaded = _hillshade_from_dem(arr, pixel_m)
            _save_jpeg(_gray_rgb(shaded, 0.0, 255.0), out_dir / "lidar_0.5m_hs.jpg")
            images["lidar_0.5m_hs.jpg"] = "lidar_0.5m_hs.jpg"
    if lrm is not None:
        arr = _read_band(lrm, bounds)
        if arr is not None:
            _save_jpeg(
                _to_rgb(arr, "RdBu_r", -LRM_CLIP_M, LRM_CLIP_M),
                out_dir / "lidar_0.5m_lrm.jpg",
            )
            images["lidar_0.5m_lrm.jpg"] = "lidar_0.5m_lrm.jpg"
    elif dem is not None:
        arr = _read_band(dem, bounds, size=IMAGE_PX * 2)
        if arr is not None:
            relief = _lrm_from_dem(arr, PANEL_M / (IMAGE_PX * 2))
            _save_jpeg(
                _to_rgb(relief, "RdBu_r", -LRM_CLIP_M, LRM_CLIP_M),
                out_dir / "lidar_0.5m_lrm.jpg",
            )
            images["lidar_0.5m_lrm.jpg"] = "lidar_0.5m_lrm.jpg"
    return images


def _render_packet(stack: Path, candidate: Candidate, out_dir: Path) -> _Packet:
    stack_dir = stack.parent
    if not stack.exists():
        notes = (
            f"# Verification notes — {candidate.candidate_id}\n\n"
            "No terrain stack was available for this AOI, so no lidar panels could be "
            "rendered. The candidate remains L0 (model only).\n"
        )
        context = {
            "finding_id": candidate.candidate_id,
            "aoi": candidate.aoi,
            "error": f"missing terrain stack: {stack}",
            "score": {
                "final": candidate.score,
                "patch": candidate.patch_score,
                "unet": candidate.unet_score,
            },
            "rank": candidate.rank,
            "model_run_id": candidate.model_run_id,
            "screening_minutes": None,
            "location": {"lat": candidate.lat, "lon": candidate.lon},
        }
        (out_dir / "context.json").write_text(
            json.dumps(context, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "notes.md").write_text(notes, encoding="utf-8")
        return _Packet(context=context, notes=notes)

    with rasterio.open(stack) as ds:
        crs = ds.crs
        band_count = ds.count
        dataset_bounds = ds.bounds
        center_x, center_y = _to_crs(crs, candidate.lon, candidate.lat)
        short_side = min(
            dataset_bounds.right - dataset_bounds.left,
            dataset_bounds.top - dataset_bounds.bottom,
        )
        panel_m = min(PANEL_M, max(160.0, short_side * 0.5))
        bounds = _square_bounds(center_x, center_y, panel_m, dataset_bounds)
        bounds_4326 = transform_bounds(crs, "EPSG:4326", *bounds)

    images: dict[str, str] = {}
    bands = _stack_band_indices(stack_dir, band_count=band_count)
    hillshade_band = bands.get("hillshade_315", bands.get("hillshade", 2))
    lrm_band = bands.get("slrm_5m", bands.get("lrm_5m", bands.get("lrm", 1)))
    slope_band = bands.get("slope", 3)
    hs315 = _resolve_optional(stack_dir, ("hillshade_315.tif",))
    hs45 = _resolve_optional(stack_dir, ("hillshade_45.tif",))
    lrm = _resolve_optional(stack_dir, ("slrm_5m.tif", "lrm_5m.tif", "lrm_10m.tif"))
    slope = _resolve_optional(stack_dir, ("slope.tif",))
    dem = _resolve_optional(stack_dir, ("dem_1m.tif",))

    hillshade = (
        _read_band(hs315, bounds) if hs315 else _read_band(stack, bounds, band=hillshade_band)
    )
    if hillshade is not None:
        _save_jpeg(_gray_rgb(hillshade, 0.0, 255.0), out_dir / "lidar_1m_hs315.jpg")
        images["lidar_1m_hs315.jpg"] = "lidar_1m_hs315.jpg"

    hs45_arr = _read_band(hs45, bounds) if hs45 else None
    if hs45_arr is not None:
        _save_jpeg(_gray_rgb(hs45_arr, 0.0, 255.0), out_dir / "lidar_1m_hs45.jpg")
        images["lidar_1m_hs45.jpg"] = "lidar_1m_hs45.jpg"

    lrm_arr = _read_band(lrm, bounds) if lrm else _read_band(stack, bounds, band=lrm_band)
    if lrm_arr is not None:
        _save_jpeg(
            _to_rgb(lrm_arr, "RdBu_r", -LRM_CLIP_M, LRM_CLIP_M), out_dir / "lidar_1m_lrm.jpg"
        )
        images["lidar_1m_lrm.jpg"] = "lidar_1m_lrm.jpg"

    slope_arr = _read_band(slope, bounds) if slope else _read_band(stack, bounds, band=slope_band)
    if slope_arr is not None:
        _save_jpeg(_to_rgb(slope_arr, "magma", 0.0, 45.0), out_dir / "lidar_1m_slope.jpg")
        images["lidar_1m_slope.jpg"] = "lidar_1m_slope.jpg"

    prob_path = _probability_grid(stack_dir, candidate.aoi)
    prob_arr = _read_band(prob_path, bounds) if prob_path else None
    if prob_arr is not None:
        _save_png(_to_rgb(prob_arr, "inferno", 0.0, 1.0), out_dir / "patch_probability.png")
        images["patch_probability.png"] = "patch_probability.png"

    mask_path = _resolve_optional(stack_dir, ("unet_mask.tif", "unet_probability.tif"))
    if mask_path is not None:
        mask_arr = _read_band(mask_path, bounds)
        if mask_arr is not None:
            _save_png(_to_rgb(mask_arr, "gray", 0.0, 1.0), out_dir / "unet_mask.png")
            images["unet_mask.png"] = "unet_mask.png"

    if hillshade is not None:
        _render_overlay(
            hillshade,
            candidate,
            bounds=bounds,
            crs=crs,
            probability=prob_arr,
            dest=out_dir / "overlay.png",
        )
        images["overlay.png"] = "overlay.png"

    images.update(_render_half_meter(stack_dir, bounds, out_dir))

    elevation = _read_band(dem, bounds) if dem else None
    slope_values = slope_arr
    context: dict[str, Any] = {
        "finding_id": candidate.candidate_id,
        "aoi": candidate.aoi,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "panel_extent_m": round(bounds[2] - bounds[0], 2),
        "crs": str(crs),
        "score": {
            "final": candidate.score,
            "patch": candidate.patch_score,
            "unet": candidate.unet_score,
        },
        "rank": candidate.rank,
        "model_run_id": candidate.model_run_id,
        "screening_minutes": None,
        "screening_minutes_source": "not recorded by the detector; analyst records review time",
        "terrain": {
            "elevation_m_mean": (
                round(float(np.nanmean(elevation)), 1)
                if elevation is not None and np.isfinite(elevation).any()
                else None
            ),
            "elevation_m_min": (
                round(float(np.nanmin(elevation)), 1)
                if elevation is not None and np.isfinite(elevation).any()
                else None
            ),
            "elevation_m_max": (
                round(float(np.nanmax(elevation)), 1)
                if elevation is not None and np.isfinite(elevation).any()
                else None
            ),
            "slope_deg_mean": (
                round(float(np.nanmean(slope_values)), 1)
                if slope_values is not None and np.isfinite(slope_values).any()
                else None
            ),
        },
        "landcover": None,
        "distance_to_water_m": None,
        "data_sources": _manifest_sources(stack_dir),
        "location": {"lat": candidate.lat, "lon": candidate.lon},
    }
    nearest = _nearest_known_site(candidate.lat, candidate.lon)
    context["distance_to_nearest_known_site_m"] = (
        round(nearest[0], 1) if nearest is not None else None
    )
    context["nearest_known_site"] = nearest[1] if nearest is not None else None

    has_lidar = {"lidar_1m_hs315.jpg", "lidar_1m_lrm.jpg"} <= set(images)
    level: VerificationLevel = "L1_lidar" if has_lidar else "L0_candidate"
    context["verification_level"] = level

    notes = _packet_notes(candidate, images, level)
    (out_dir / "context.json").write_text(
        json.dumps(context, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "notes.md").write_text(notes, encoding="utf-8")
    return _Packet(
        images=images,
        bounds_4326=(
            float(bounds_4326[0]),
            float(bounds_4326[1]),
            float(bounds_4326[2]),
            float(bounds_4326[3]),
        ),
        context=context,
        notes=notes,
        level=level,
    )


def _plain_notes(markdown: str) -> str:
    lines: list[str] = []
    for line in markdown.splitlines():
        stripped = line.lstrip()
        cleaned = stripped.lstrip("#").strip() if stripped.startswith("#") else line
        lines.append(cleaned)
    return "\n".join(lines).strip()


def _packet_notes(candidate: Candidate, images: dict[str, str], level: VerificationLevel) -> str:
    lines = [
        f"# Verification notes — {candidate.candidate_id}",
        "",
        "Potential earthwork (candidate detector output). Not a discovery claim.",
        "",
        "## Model",
        f"- AOI: {candidate.aoi}",
        f"- Rank: {candidate.rank}",
        (
            f"- Final score: {candidate.score:.3f} (patch {candidate.patch_score:.3f}, "
            f"U-Net {candidate.unet_score:.3f})"
        ),
        f"- Model run: {candidate.model_run_id or 'unknown'}",
        f"- Verification level: {level}",
        "",
        "## Evidence rendered",
    ]
    lines.extend(f"- `{name}`" for name in sorted(images))
    lines.extend(
        [
            "",
            "## Alternative explanations to check",
            "- natural rock outcrop or lava edge",
            "- modern berm, stock tank, or fenceline",
            "- road, two-track, or graded pad",
            "- agricultural terracing or drainage",
            "",
            "## Status",
            "Desk verification only. No field inspection was performed; field access requires",
            "landowner, tribal, and SHPO coordination. Location remains private until review.",
            "",
            "## Analyst observations",
            "_(to be completed during review: geometry, visibility across renderings, satellite",
            "corroboration, public-record check, and confidence.)_",
            "",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Satellite imagery
# --------------------------------------------------------------------------- #
async def _fetch_satellite(
    config: WebConfig,
    bounds: tuple[float, float, float, float],
    dest: Path,
) -> bool:
    minx, miny, maxx, maxy = bounds
    params = {
        "bbox": f"{minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{SATELLITE_SIZE},{SATELLITE_SIZE}",
        "format": "jpg",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    headers = {"User-Agent": _USER_AGENT}
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0), follow_redirects=True, headers=headers
    ) as client:
        for attempt in range(2):
            try:
                response = await client.get(config.satellite_service, params=params)
            except httpx.HTTPError, ValueError:
                await asyncio.sleep(1.0 + attempt)
                continue
            content = response.content
            if (
                response.status_code == _HTTP_OK
                and len(content) > _MIN_IMAGE_BYTES
                and content[:2] == b"\xff\xd8"
            ):
                await anyio.Path(dest).write_bytes(content)
                return True
            await asyncio.sleep(1.0 + attempt)
    return False


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
async def verify_finding(
    finding: Candidate,
    *,
    stack: Path,
    out_dir: Path,
    satellite: bool = True,
) -> Finding:
    """Render a verification packet for one candidate and return its registry row."""
    candidate = finding
    finding_id = _safe_id(candidate.candidate_id)
    packet_dir = out_dir / finding_id
    packet_dir.mkdir(parents=True, exist_ok=True)

    packet = await asyncio.to_thread(_render_packet, stack, candidate, packet_dir)

    satellite_ok = False
    if satellite and packet.bounds_4326 is not None:
        satellite_ok = await _fetch_satellite(
            await load_web_config(), packet.bounds_4326, packet_dir / "satellite.jpg"
        )
    if satellite_ok:
        packet.images["satellite.jpg"] = "satellite.jpg"

    # A model candidate is a new-site hypothesis by default. Nothing is public
    # until an analyst reviews the packet and explicitly promotes it; known-site
    # AOIs do not make an arbitrary candidate coordinate publishable.
    sensitive = True
    public = False
    level = packet.level

    notes_parts = []
    if packet.notes:
        notes_parts.append(packet.notes.rstrip())
    notes_parts.append(
        "## Satellite\n"
        + (
            "USGS The National Map Orthoimagery rendered for the same extent (`satellite.jpg`). "
            "Satellite absence is not disproof; lidar is the primary evidence."
            if satellite_ok
            else "Satellite export was unavailable or disabled; the packet is lidar-only."
        )
    )
    notes_markdown = "\n\n".join(notes_parts)
    verification_notes = _plain_notes(notes_markdown)
    context_path = packet_dir / "context.json"
    if context_path.exists():
        context = json.loads(context_path.read_text(encoding="utf-8"))
        context["satellite_available"] = satellite_ok
        context["verification_level"] = level
        context["sensitive"] = sensitive
        context_path.write_text(
            json.dumps(context, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (packet_dir / "notes.md").write_text(notes_markdown + "\n", encoding="utf-8")

    public_lat: float | None = None
    public_lon: float | None = None

    evidence = tuple(f"verification/{finding_id}/{name}" for name in sorted(packet.images))
    tail = finding_id.rsplit("_", 1)[-1][-6:] or finding_id
    name = f"Potential earthwork {tail}"
    return Finding(
        finding_id=finding_id,
        site_id=candidate.aoi if candidate.aoi in PUBLIC_AOIS else "",
        name=name,
        region="az",
        county=AOI_COUNTY.get(candidate.aoi, ""),
        lat=candidate.lat,
        lon=candidate.lon,
        public_lat=public_lat,
        public_lon=public_lon,
        type="unknown_structure",
        model_score=candidate.score,
        patch_score=candidate.patch_score,
        unet_score=candidate.unet_score,
        rank=candidate.rank,
        verification_level=level,
        verification_notes=verification_notes,
        evidence_urls=evidence,
        screening_minutes=0.0,
        public=public,
        sensitive=sensitive,
        reviewer="",
        date=datetime.now(UTC).date().isoformat(),
        model_run_id=candidate.model_run_id,
    )


def _read_candidate_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            parsed = parsed.get("candidates", parsed.get("findings", []))
        return [dict(item) for item in parsed]
    if suffix == ".parquet":
        return [dict(item) for item in pd.read_parquet(path).to_dict("records")]
    frame = gpd.read_file(path)
    records = [dict(item) for item in frame.to_dict("records")]
    for record, geom in zip(records, frame.geometry, strict=True):
        if geom is not None and hasattr(geom, "y"):
            record.setdefault("lat", geom.y)
            record.setdefault("lon", geom.x)
    return records


def _load_candidates_sync(path: Path) -> list[Candidate]:
    if not path.exists():
        msg = f"candidates file not found: {path}"
        raise FileNotFoundError(msg)
    records = _read_candidate_records(path)
    candidates: list[Candidate] = []
    for index, record in enumerate(records):
        if (
            "bbox" not in record
            and {
                "bbox_minx",
                "bbox_miny",
                "bbox_maxx",
                "bbox_maxy",
            }
            <= record.keys()
        ):
            record["bbox"] = (
                record["bbox_minx"],
                record["bbox_miny"],
                record["bbox_maxx"],
                record["bbox_maxy"],
            )
        payload: dict[str, Any] = {}
        for key in Candidate.model_fields:
            if key in record:
                payload[key] = record[key]
        payload.setdefault("candidate_id", f"candidate-{index:06d}")
        if "lat" not in payload or "lon" not in payload:
            continue
        payload["lat"] = float(payload["lat"])
        payload["lon"] = float(payload["lon"])
        for key in ("score", "patch_score", "unet_score", "area_m2"):
            if key in payload:
                payload[key] = float(payload[key])
        if "bbox" in payload and payload["bbox"] is not None:
            payload["bbox"] = tuple(float(v) for v in payload["bbox"])
        candidates.append(Candidate.model_validate(payload))
    return candidates


async def load_candidates(path: Path) -> list[Candidate]:
    """Read candidates from a GeoPackage, parquet, GeoJSON, or JSON file."""
    return await asyncio.to_thread(_load_candidates_sync, path)


def _write_registry_sync(findings: list[Finding], findings_dir: Path) -> Path:
    findings_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in findings:
        row = item.model_dump(mode="python")
        row["evidence_urls"] = ";".join(item.evidence_urls)
        rows.append(row)
    columns = list(Finding.model_fields)
    frame = pd.DataFrame(rows, columns=columns)
    gpkg = findings_dir / "findings.gpkg"
    if frame.empty:
        gdf = gpd.GeoDataFrame(
            frame.copy(),
            geometry=gpd.GeoSeries([], name="geometry", crs="EPSG:4326"),
            crs="EPSG:4326",
        )
    else:
        gdf = gpd.GeoDataFrame(
            frame.copy(),
            geometry=gpd.points_from_xy(frame["lon"], frame["lat"]),
            crs="EPSG:4326",
        )
    gdf.to_file(gpkg, layer="findings", driver="GPKG")
    frame.to_parquet(findings_dir / "findings.parquet", index=False)
    public_rows = []
    for item in findings:
        if not item.public:
            continue
        entry: dict[str, Any] = {
            "finding_id": item.finding_id,
            "site_id": item.site_id,
            "name": item.name,
            "region": item.region,
            "county": item.county,
            "type": item.type,
            "model_score": item.model_score,
            "patch_score": item.patch_score,
            "unet_score": item.unet_score,
            "rank": item.rank,
            "verification_level": item.verification_level,
            "verification_notes": item.verification_notes,
            "evidence_urls": list(item.evidence_urls),
            "screening_minutes": item.screening_minutes,
            "public": item.public,
            "sensitive": item.sensitive,
            "reviewer": item.reviewer,
            "date": item.date,
            "model_run_id": item.model_run_id,
        }
        if not item.sensitive:
            entry["lat"] = item.public_lat if item.public_lat is not None else item.lat
            entry["lon"] = item.public_lon if item.public_lon is not None else item.lon
        public_rows.append(entry)
    payload = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "count": len(public_rows),
        "findings": public_rows,
    }
    (findings_dir / "public_findings.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return gpkg


async def verify_findings(
    candidates: Path,
    *,
    out_dir: Path,
    limit: int = 200,
) -> Path:
    """Build packets for the top candidates and write both registries.

    Returns the path to the private GeoPackage.  Packets land in ``out_dir``;
    the registry is written next to the data root (``out_dir.parent/findings``).
    """
    loaded = await load_candidates(candidates)
    ordered = sorted(loaded, key=lambda item: item.score, reverse=True)[: max(limit, 0)]
    data_root = out_dir.parent
    findings: list[Finding] = []
    for candidate in ordered:
        stack = data_root / "derived" / candidate.aoi / "stack.tif"
        findings.append(await verify_finding(candidate, stack=stack, out_dir=out_dir))
    return await asyncio.to_thread(_write_registry_sync, findings, data_root / "findings")
