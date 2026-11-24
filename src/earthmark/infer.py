"""AOI inference: probability grid, ranked candidates, overlays, benchmark.

``infer_aoi`` reads ``data/derived/{aoi}/stack.tif`` (3 bands, 1 m, normalised to
``[0, 1]``), slides the patch classifier at 5 m stride, re-scores candidates with
the context U-Net, merges with ``0.7 * patch + 0.3 * unet``, NMS at 20 m, and
writes a candidate GeoPackage/GeoJSON, a 5 m probability GeoTIFF, and a PNG
overlay. All heavy work runs in a worker thread behind an async entry point.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import geopandas as gpd
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from shapely.geometry import Point

from .config import project_path
from .model import (
    NODATA_VALUE,
    PATCH_SIZE,
    PATCH_THRESHOLD,
    UNET_LOW_THRESHOLD,
    UNET_SIZE,
    ContextUNet,
    PatchClassifier,
    combine_scores,
    extract_chip,
    load_patch,
    load_unet,
    peak_probability,
    predict_patch_grid,
    predict_unet,
    rank_candidates,
    resolve_device,
)
from .types import Candidate, Rank

LOGGER = logging.getLogger(__name__)

NMS_RADIUS_M: Final = 20.0
UNET_PEAK_RADIUS_PX: Final = 128
MIN_VALID_FRACTION: Final = 0.05
OVERLAY_DPI: Final = 140
GEOJSON_SUFFIXES: Final = frozenset({".geojson", ".json"})
EARTH_RADIUS_M: Final = 6_371_008.8
DEFAULT_BENCHMARK_CROP_PX: Final = 1024
WGS84_NAMES: Final = frozenset({"EPSG:4326", "OGC:CRS84", "WGS84"})
BANDS: Final = 3
NODATA_TOLERANCE: Final = 1e-6
SENTINEL_TOLERANCE: Final = 0.5
STATEWIDE_HOURS_BUDGET: Final = 72.0
OVERLAY_ALPHA: Final = 0.5

CANDIDATE_COLUMNS: Final = (
    "candidate_id",
    "aoi",
    "lon",
    "lat",
    "score",
    "patch_score",
    "unet_score",
    "rank",
    "area_m2",
    "bbox_minx",
    "bbox_miny",
    "bbox_maxx",
    "bbox_maxy",
    "source",
    "model_run_id",
)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_stack(path: Path) -> tuple[np.ndarray, Affine, str, float]:
    """Read a 3-band terrain stack and normalise nodata to the module sentinel."""
    with rasterio.open(path) as src:
        if src.count < BANDS:
            msg = f"stack must have 3 bands, {path} has {src.count}"
            raise ValueError(msg)
        data = src.read([1, 2, 3]).astype(np.float32)
        transform = src.transform
        nodata = src.nodata
        if src.crs is None:
            msg = f"stack has no CRS: {path}"
            raise ValueError(msg)
        crs = src.crs.to_string()
        resolution = float(abs(src.res[0]))
    if nodata is not None and math.isfinite(float(nodata)):
        data = np.where(np.abs(data - float(nodata)) < NODATA_TOLERANCE, NODATA_VALUE, data)
    return data, transform, crs, resolution


def valid_fraction(stack: np.ndarray) -> float:
    finite = np.isfinite(stack)
    sentinel = np.abs(stack - NODATA_VALUE) < SENTINEL_TOLERANCE
    valid = finite.all(axis=0) & ~sentinel.any(axis=0)
    return float(valid.mean()) if valid.size else 0.0


def lonlat_to_pixel(transform: Affine, crs: str, lon: float, lat: float) -> tuple[int, int]:
    """Invert a raster geotransform (optionally reprojecting WGS84 to ``crs``)."""
    if crs.upper().replace(" ", "") in WGS84_NAMES:
        x, y = lon, lat
    else:
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = transformer.transform(lon, lat)
    inverse = ~transform
    col, row = inverse @ (float(x), float(y))
    return round(row), round(col)


def _haversine_vector(
    lat: float, lon: float, other_lat: np.ndarray, other_lon: np.ndarray
) -> np.ndarray:
    lat1 = math.radians(lat)
    lat2 = np.radians(other_lat)
    delta_lat = np.radians(other_lat - lat)
    delta_lon = np.radians(other_lon - lon)
    a = np.sin(delta_lat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def nms_candidates(
    candidates: Sequence[Candidate], *, radius_m: float = NMS_RADIUS_M
) -> list[Candidate]:
    """Greedy score-ordered suppression by ground distance."""
    ordered = sorted(candidates, key=lambda cand: cand.score, reverse=True)
    kept: list[Candidate] = []
    kept_lat: list[float] = []
    kept_lon: list[float] = []
    for cand in ordered:
        if kept_lat:
            distances = _haversine_vector(
                cand.lat, cand.lon, np.asarray(kept_lat), np.asarray(kept_lon)
            )
            if bool(np.any(distances < radius_m)):
                continue
        kept.append(cand)
        kept_lat.append(cand.lat)
        kept_lon.append(cand.lon)
    return kept


def score_candidates_with_unet(
    candidates: Sequence[Candidate],
    stack: np.ndarray,
    *,
    unet: ContextUNet,
    transform: Affine,
    crs: str,
    device: torch.device | str | None,
    unet_min: float,
) -> list[Candidate]:
    """Attach U-Net peak scores to patch candidates and apply the low gate."""
    scored: list[Candidate] = []
    for cand in candidates:
        row, col = lonlat_to_pixel(transform, crs, cand.lon, cand.lat)
        chip, top, left = extract_chip(stack, row=row, col=col, size=UNET_SIZE)
        probability = predict_unet(unet, chip, device)
        score = peak_probability(
            probability, row=row - top, col=col - left, radius_px=UNET_PEAK_RADIUS_PX
        )
        if score < unet_min:
            continue
        scored.append(
            cand.model_copy(
                update={
                    "unet_score": score,
                    "score": combine_scores(cand.patch_score, score),
                }
            )
        )
    return scored


def finalise_candidates(
    candidates: Sequence[Candidate], *, aoi: str, radius_m: float = NMS_RADIUS_M
) -> list[Candidate]:
    """NMS, rank I/II/III, and assign stable ids."""
    merged = nms_candidates(candidates, radius_m=radius_m)
    ranked = rank_candidates(merged)
    return [
        cand.model_copy(update={"candidate_id": f"{aoi}-{index:05d}"})
        for index, cand in enumerate(ranked)
    ]


def _candidate_records(candidates: Sequence[Candidate]) -> list[dict[str, object]]:
    return [
        {
            "candidate_id": cand.candidate_id,
            "aoi": cand.aoi,
            "lon": cand.lon,
            "lat": cand.lat,
            "score": cand.score,
            "patch_score": cand.patch_score,
            "unet_score": cand.unet_score,
            "rank": cand.rank,
            "area_m2": cand.area_m2,
            "bbox_minx": cand.bbox[0],
            "bbox_miny": cand.bbox[1],
            "bbox_maxx": cand.bbox[2],
            "bbox_maxy": cand.bbox[3],
            "source": cand.source,
            "model_run_id": cand.model_run_id,
            "geometry": Point(cand.lon, cand.lat),
        }
        for cand in candidates
    ]


def write_candidates(candidates: Sequence[Candidate], path: Path) -> Path:
    """Write candidates as GeoPackage or GeoJSON; empty results keep the schema."""
    records = _candidate_records(candidates)
    if records:
        frame = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    else:
        frame = gpd.GeoDataFrame(
            {column: [] for column in CANDIDATE_COLUMNS},
            geometry=[],
            crs="EPSG:4326",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    suffix = path.suffix.lower()
    if suffix in GEOJSON_SUFFIXES:
        frame.to_file(path, driver="GeoJSON")
    elif suffix == ".gpkg":
        frame.to_file(path, driver="GPKG", layer="candidates")
    else:
        msg = f"candidate output must be .gpkg, .geojson, or .json, got {path.suffix}"
        raise ValueError(msg)
    return path


def _rank_value(raw: object) -> Rank:
    value = str(raw)
    if value in {"I", "II", "III"}:
        return value
    return "III"


def read_candidates(path: Path) -> list[Candidate]:
    """Load candidates written by :func:`write_candidates`."""
    frame = gpd.read_file(path)
    candidates: list[Candidate] = []
    for _, row in frame.iterrows():
        candidates.append(
            Candidate(
                candidate_id=str(row["candidate_id"]),
                aoi=str(row["aoi"]),
                lon=float(row["lon"]),
                lat=float(row["lat"]),
                score=float(row["score"]),
                patch_score=float(row["patch_score"]),
                unet_score=float(row["unet_score"]),
                rank=_rank_value(row["rank"]),
                area_m2=float(row["area_m2"]),
                bbox=(
                    float(row["bbox_minx"]),
                    float(row["bbox_miny"]),
                    float(row["bbox_maxx"]),
                    float(row["bbox_maxy"]),
                ),
                source=str(row["source"]),
                model_run_id=str(row["model_run_id"]),
            )
        )
    return candidates


def grid_transform(
    transform: Affine, *, resolution_m: float, stride: int, size: int = PATCH_SIZE
) -> Affine:
    """Georeference the probability grid: stride-sized cells centred on windows."""
    offset = size // 2
    center_x, center_y = transform @ (offset + 0.5, offset + 0.5)
    step = stride * resolution_m
    return from_origin(center_x - step / 2.0, center_y + step / 2.0, step, step)


def write_prob_grid(
    grid: np.ndarray,
    path: Path,
    *,
    transform: Affine,
    crs: str,
    resolution_m: float,
    stride: int,
    size: int = PATCH_SIZE,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=grid_transform(transform, resolution_m=resolution_m, stride=stride, size=size),
        nodata=-1.0,
        compress="deflate",
    ) as dst:
        dst.write(grid.astype(np.float32), 1)
    return path


def _cell_centers_for_extent(extent: int, size: int, stride: int, count: int) -> np.ndarray:
    """Pixel centres of a stride lattice, matching ``model.predict_patch_grid``."""
    if extent < size or count <= 1:
        centers = np.zeros(1, dtype=np.float64)
    else:
        positions = np.arange(0, extent - size + 1, stride, dtype=np.int64)
        last = extent - size
        if positions[-1] != last:
            positions = np.append(positions, np.int64(last))
        centers = np.minimum(positions + size // 2, max(extent - 1, 0)).astype(np.float64)
    if centers.size != count:
        centers = np.linspace(0.0, float(max(extent - 1, 0)), count)
    return centers


def _resample_heatmap(
    heat: np.ndarray, rows: int, cols: int, *, size: int, stride: int
) -> np.ndarray:
    """Upsample a stride-lattice heatmap onto stack pixels.

    The probability grid's first cell is centred half a patch window into the
    stack (56 px for a 112 px patch), not at pixel 0. Plain ``linspace``
    stretching shifted every overlay by half a window; this maps each stack
    pixel through the lattice centre coordinates and samples bilinearly, so a
    peak at cell ``(i, j)`` lands on pixel ``(i*stride + size//2,
    j*stride + size//2)``.
    """
    if heat.size == 0:
        return np.zeros((rows, cols), dtype=np.float32)
    row_centers = _cell_centers_for_extent(rows, size, stride, heat.shape[0])
    col_centers = _cell_centers_for_extent(cols, size, stride, heat.shape[1])
    row_coord = np.interp(
        np.arange(rows, dtype=np.float64), row_centers, np.arange(row_centers.size)
    )
    col_coord = np.interp(
        np.arange(cols, dtype=np.float64), col_centers, np.arange(col_centers.size)
    )
    row0 = np.floor(row_coord).astype(np.int64)
    col0 = np.floor(col_coord).astype(np.int64)
    row1 = np.minimum(row0 + 1, heat.shape[0] - 1)
    col1 = np.minimum(col0 + 1, heat.shape[1] - 1)
    row_weight = (row_coord - row0)[:, None]
    col_weight = (col_coord - col0)[None, :]
    top = heat[np.ix_(row0, col0)] * (1.0 - col_weight) + heat[np.ix_(row0, col1)] * col_weight
    bottom = heat[np.ix_(row1, col0)] * (1.0 - col_weight) + heat[np.ix_(row1, col1)] * col_weight
    result = top * (1.0 - row_weight) + bottom * row_weight
    return result.astype(np.float32)


def _render_overlay(
    stack: np.ndarray,
    grid: np.ndarray,
    candidates: Sequence[Candidate],
    path: Path,
    *,
    aoi: str,
    resolution_m: float,
    transform: Affine,
    crs: str,
    stride: int = 5,
    size: int = PATCH_SIZE,
) -> Path:
    hillshade = np.clip(stack[1], 0.0, 1.0)
    rows, cols = hillshade.shape
    heat = np.clip(grid, 0.0, 1.0)
    heat_full = _resample_heatmap(heat, rows, cols, size=size, stride=stride)
    alpha = (OVERLAY_ALPHA * heat_full)[..., None]
    heat_rgb = np.stack(
        [
            np.ones_like(heat_full),
            0.25 + 0.6 * (1.0 - heat_full),
            0.7 * (1.0 - heat_full),
        ],
        axis=-1,
    )
    base = np.repeat(hillshade[..., None], 3, axis=2)
    blended = np.clip(base * (1.0 - alpha) + heat_rgb * alpha, 0.0, 1.0)
    left = Image.fromarray((hillshade * 255.0).astype(np.uint8)).convert("RGB")
    right = Image.fromarray((blended * 255.0).astype(np.uint8))
    canvas = Image.new("RGB", (cols * 2 + 4, rows), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (cols + 4, 0))
    draw = ImageDraw.Draw(canvas)
    for cand in candidates:
        row, col = lonlat_to_pixel(transform, crs, cand.lon, cand.lat)
        radius = max(3.0, math.sqrt(max(cand.area_m2, 1.0) / math.pi) / resolution_m)
        for offset in (0, cols + 4):
            draw.ellipse(
                [
                    offset + col - radius,
                    row - radius,
                    offset + col + radius,
                    row + radius,
                ],
                outline=(255, 59, 48),
                width=2,
            )
    draw.text(
        (6, 6),
        f"{aoi}: {len(candidates)} candidates | hillshade / probability",
        fill=(255, 255, 255),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
    return path


def _infer_sync(
    aoi: str,
    *,
    patch_ckpt: Path,
    unet_ckpt: Path,
    out: Path,
    stride: int,
    derived_dir: Path | None,
    device: torch.device | str | None,
    threshold: float,
    unet_min: float,
) -> Path:
    started = time.perf_counter()
    root = derived_dir if derived_dir is not None else project_path("data/derived")
    stack_path = root / aoi / "stack.tif"
    if not stack_path.exists():
        msg = f"missing terrain stack: {stack_path} (run `earthmark terrain` first)"
        raise FileNotFoundError(msg)
    stack, transform, crs, resolution = read_stack(stack_path)
    if valid_fraction(stack) < MIN_VALID_FRACTION:
        msg = f"stack has <{MIN_VALID_FRACTION:.0%} valid data: {stack_path}"
        raise ValueError(msg)
    device_obj = resolve_device(device)
    patch = load_patch(patch_ckpt, device_obj)
    unet = load_unet(unet_ckpt, device_obj)
    model_run_id = f"{patch_ckpt.parent.name}+{unet_ckpt.parent.name}"
    grid, candidates = predict_patch_grid(
        patch,
        stack,
        stride=stride,
        threshold=threshold,
        device=device_obj,
        resolution_m=resolution,
        transform=transform,
        crs=crs,
        aoi=aoi,
        model_run_id=model_run_id,
    )
    scored = score_candidates_with_unet(
        candidates,
        stack,
        unet=unet,
        transform=transform,
        crs=crs,
        device=device_obj,
        unet_min=unet_min,
    )
    finalists = finalise_candidates(scored, aoi=aoi)
    write_candidates(finalists, out)
    grid_path = out.with_name(out.stem + "_prob.tif")
    write_prob_grid(
        grid,
        grid_path,
        transform=transform,
        crs=crs,
        resolution_m=resolution,
        stride=stride,
    )
    overlay_path = out.with_name(out.stem + "_overlay.png")
    _render_overlay(
        stack,
        grid,
        finalists,
        overlay_path,
        aoi=aoi,
        resolution_m=resolution,
        transform=transform,
        crs=crs,
        stride=stride,
    )
    elapsed = time.perf_counter() - started
    _write_json(
        out.with_name(out.stem + "_manifest.json"),
        {
            "aoi": aoi,
            "stack": str(stack_path),
            "crs": crs,
            "resolution_m": resolution,
            "stride": stride,
            "threshold": threshold,
            "unet_min": unet_min,
            "patch_checkpoint": str(patch_ckpt),
            "unet_checkpoint": str(unet_ckpt),
            "model_run_id": model_run_id,
            "device": str(device_obj),
            "candidates": len(finalists),
            "raw_candidates": len(candidates),
            "grid_shape": list(grid.shape),
            "elapsed_s": elapsed,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    LOGGER.info(
        "infer %s: %d candidates (%d raw) in %.1fs",
        aoi,
        len(finalists),
        len(candidates),
        elapsed,
    )
    return out


async def infer_aoi(
    aoi: str,
    *,
    patch_ckpt: Path,
    unet_ckpt: Path,
    out: Path,
    stride: int = 5,
    derived_dir: Path | None = None,
    device: torch.device | str | None = None,
    threshold: float = PATCH_THRESHOLD,
    unet_min: float = UNET_LOW_THRESHOLD,
) -> Path:
    """Run two-stage inference on one AOI's terrain stack."""
    if stride < 1:
        msg = "stride must be >= 1"
        raise ValueError(msg)
    return await asyncio.to_thread(
        _infer_sync,
        aoi,
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        out=out,
        stride=stride,
        derived_dir=derived_dir,
        device=device,
        threshold=threshold,
        unet_min=unet_min,
    )


def _benchmark_sync(
    aoi: str,
    *,
    stride_coarse: int,
    statewide_tiles: int,
    derived_dir: Path | None,
    device: torch.device | str | None,
) -> str:
    root = derived_dir if derived_dir is not None else project_path("data/derived")
    stack_path = root / aoi / "stack.tif"
    if not stack_path.exists():
        msg = f"missing terrain stack: {stack_path}"
        raise FileNotFoundError(msg)
    stack, _, _, _ = read_stack(stack_path)
    height, width = stack.shape[1], stack.shape[2]
    crop_h = min(DEFAULT_BENCHMARK_CROP_PX, height)
    crop_w = min(DEFAULT_BENCHMARK_CROP_PX, width)
    row0 = max(0, (height - crop_h) // 2)
    col0 = max(0, (width - crop_w) // 2)
    crop = stack[:, row0 : row0 + crop_h, col0 : col0 + crop_w]
    device_obj = resolve_device(device)
    model = PatchClassifier(pretrained=False).to(device_obj)
    predict_patch_grid(model, crop, stride=stride_coarse, threshold=1.0, device=device_obj)
    started = time.perf_counter()
    grid, _ = predict_patch_grid(
        model, crop, stride=stride_coarse, threshold=1.0, device=device_obj
    )
    elapsed = max(time.perf_counter() - started, 1e-6)
    windows = int(grid.size)
    rate = windows / elapsed
    per_tile = ((10_000 - PATCH_SIZE) // stride_coarse + 1) ** 2
    projected_hours = per_tile * statewide_tiles / rate / 3600.0
    lines = [
        f"benchmark aoi={aoi} device={device_obj} "
        f"coarse_stride={stride_coarse}m random-init backbone",
        f"windows={windows} elapsed={elapsed:.2f}s rate={rate:.1f} windows/s",
        f"per_10km_tile_windows={per_tile} statewide_tiles={statewide_tiles}",
        f"projected_hours={projected_hours:.1f}",
    ]
    if projected_hours > STATEWIDE_HOURS_BUDGET:
        lines.append("projection>72h: use coarse stride 100 m or the us-west-2 Modal executor")
    return "\n".join(lines)


async def benchmark_aoi(
    aoi: str,
    *,
    stride_coarse: int = 50,
    statewide_tiles: int = 4800,
    derived_dir: Path | None = None,
    device: torch.device | str | None = None,
) -> str:
    """Measure patch throughput on a central crop and project statewide hours."""
    if stride_coarse < 1:
        msg = "stride_coarse must be >= 1"
        raise ValueError(msg)
    return await asyncio.to_thread(
        _benchmark_sync,
        aoi,
        stride_coarse=stride_coarse,
        statewide_tiles=statewide_tiles,
        derived_dir=derived_dir,
        device=device,
    )
