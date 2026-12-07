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
import operator
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, cast

import geopandas as gpd
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import features as raster_features
from rasterio.transform import Affine, from_origin
from scipy import ndimage
from shapely import wkt
from shapely.geometry import Point, shape
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union

from earthmark.config import project_path
from earthmark.hires import (
    COMPONENT_MERGE_M,
    COMPONENT_MIN_AREA_M2,
    HIRES_RESOLUTION_M,
    PATCH_FOV_M,
    PATCH_INPUT_PX,
    PATCH_WEIGHT,
    UNET_FOV_M,
    UNET_INPUT_PX,
    UNET_WEIGHT,
)
from earthmark.model import (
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
from earthmark.types import Candidate, Rank

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

LOGGER = logging.getLogger(__name__)

NMS_RADIUS_M: Final = 20.0
UNET_PEAK_RADIUS_PX: Final = 128
MIN_VALID_FRACTION: Final = 0.05
GEOJSON_SUFFIXES: Final = frozenset({".geojson", ".json"})
EARTH_RADIUS_M: Final = 6_371_008.8
DEFAULT_BENCHMARK_CROP_PX: Final = 1024
WGS84_NAMES: Final = frozenset({"EPSG:4326", "OGC:CRS84", "WGS84"})
BANDS: Final = 3
NODATA_TOLERANCE: Final = 1e-6
SENTINEL_TOLERANCE: Final = 0.5
STATEWIDE_HOURS_BUDGET: Final = 72.0
OVERLAY_ALPHA: Final = 0.5
CONV_DIMS: Final = 4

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
    "geometry_wkt",
    "bbox_center_x",
    "bbox_center_y",
    "bbox_size_w",
    "bbox_size_h",
    "predicted_iou",
    "bbox_center_error_m",
    "bbox_corner_error_m",
    "ordinal_rank",
)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _checkpoint_config(path: Path) -> dict[str, object]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except OSError, RuntimeError:
        return {}
    if isinstance(payload, dict):
        config = payload.get("config")
        if isinstance(config, dict):
            return {str(key): value for key, value in config.items()}
    return {}


def _checkpoint_channels(path: Path, *, fallback: int) -> int:
    """Infer the input-channel count from a checkpoint's first convolution."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except OSError, RuntimeError:
        return fallback
    if not isinstance(state, dict):
        return fallback
    for value in state.values():
        if isinstance(value, dict):
            for tensor in value.values():
                if isinstance(tensor, torch.Tensor) and tensor.ndim == CONV_DIMS:
                    return int(tensor.shape[1])
    for tensor in state.values():
        if isinstance(tensor, torch.Tensor) and tensor.ndim == CONV_DIMS:
            return int(tensor.shape[1])
    return fallback


def read_stack(path: Path) -> tuple[np.ndarray, Affine, str, float]:
    """Read a terrain stack and normalise nodata to the module sentinel."""
    with rasterio.open(path) as src:
        if src.count < 1:
            msg = f"stack has no bands: {path}"
            raise ValueError(msg)
        data = src.read().astype(np.float32)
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
    nodata_mask = np.abs(stack - NODATA_VALUE) < SENTINEL_TOLERANCE
    valid = finite.all(axis=0) & ~nodata_mask.any(axis=0)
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


def _candidate_geometry(cand: Candidate) -> object:
    if cand.geometry_wkt:
        return wkt.loads(cand.geometry_wkt)
    return Point(cand.lon, cand.lat)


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
            "geometry_wkt": cand.geometry_wkt,
            "bbox_center_x": cand.bbox_center[0] if cand.bbox_center else None,
            "bbox_center_y": cand.bbox_center[1] if cand.bbox_center else None,
            "bbox_size_w": cand.bbox_size_m[0] if cand.bbox_size_m else None,
            "bbox_size_h": cand.bbox_size_m[1] if cand.bbox_size_m else None,
            "predicted_iou": cand.predicted_iou,
            "bbox_center_error_m": cand.bbox_center_error_m,
            "bbox_corner_error_m": cand.bbox_corner_error_m,
            "ordinal_rank": cand.ordinal_rank,
            "geometry": _candidate_geometry(cand),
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


def _optional_float(row: Any, key: str) -> float | None:
    try:
        value = row[key]  # type: ignore[index]
    except KeyError, IndexError:
        return None
    if value is None:
        return None
    try:
        number = float(value)
    except TypeError, ValueError:
        return None
    return number if math.isfinite(number) else None


def _pair_value(row: Any, x_key: str, y_key: str) -> tuple[float, float] | None:
    x = _optional_float(row, x_key)
    y = _optional_float(row, y_key)
    return (x, y) if x is not None and y is not None else None


def _text_value(row: Any, key: str) -> str:
    try:
        value = row[key]  # type: ignore[index]
    except KeyError, IndexError:
        return ""
    return str(value) if value is not None else ""


def _rank_value(raw: object) -> Rank:
    value = str(raw)
    if value in {"I", "II", "III"}:
        # cast: membership above guarantees one of the Rank literals.
        return cast("Rank", value)
    return "III"


def read_candidates(path: Path) -> list[Candidate]:
    """Load candidates written by :func:`write_candidates`."""
    frame = gpd.read_file(path)
    candidates: list[Candidate] = []
    for _, series in frame.iterrows():
        row = series.to_dict()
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
                geometry_wkt=_text_value(row, "geometry_wkt"),
                bbox_center=_pair_value(row, "bbox_center_x", "bbox_center_y"),
                bbox_size_m=_pair_value(row, "bbox_size_w", "bbox_size_h"),
                predicted_iou=_optional_float(row, "predicted_iou"),
                bbox_center_error_m=_optional_float(row, "bbox_center_error_m"),
                bbox_corner_error_m=_optional_float(row, "bbox_corner_error_m"),
                ordinal_rank=int(_optional_float(row, "ordinal_rank") or 0),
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
    patch_channels = _checkpoint_channels(patch_ckpt, fallback=stack.shape[0])
    unet_channels = _checkpoint_channels(unet_ckpt, fallback=stack.shape[0])
    patch_config = _checkpoint_config(patch_ckpt).get("patch", {})
    unet_config = _checkpoint_config(unet_ckpt).get("unet", {})
    patch_encoder = (
        str(patch_config.get("encoder", "resnet18"))
        if isinstance(patch_config, dict)
        else "resnet18"
    )
    unet_encoder = (
        str(unet_config.get("encoder", "efficientnet-b0"))
        if isinstance(unet_config, dict)
        else "efficientnet-b0"
    )
    patch = load_patch(
        patch_ckpt,
        device_obj,
        encoder=patch_encoder,
        in_channels=patch_channels,
    )
    unet = load_unet(
        unet_ckpt,
        device_obj,
        encoder=unet_encoder,
        in_channels=unet_channels,
    )
    stack = stack[: max(patch_channels, unet_channels)]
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
        (
            f"benchmark aoi={aoi} device={device_obj} "
            f"coarse_stride={stride_coarse}m random-init backbone"
        ),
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


# --------------------------------------------------------------------------
# Hi-res AOI-first mask segmentation
# --------------------------------------------------------------------------


def _resize_stack_window(window: np.ndarray, size: int) -> np.ndarray:
    """Resize a (C, H, W) window to (C, size, size) with bilinear sampling."""
    from PIL import Image

    channels = []
    for band in window:
        image = Image.fromarray(band.astype(np.float32), mode="F")
        channels.append(
            np.asarray(
                image.resize((size, size), resample=Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        )
    return np.stack(channels, axis=0)


def _resize_probability(probability: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(probability.astype(np.float32), mode="F")
    return np.array(
        image.resize((width, height), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
        copy=True,
    )


@torch.inference_mode()
def predict_unet_aoi(
    unet: ContextUNet,
    stacks: Sequence[np.ndarray],
    *,
    device: torch.device | str | None = None,
    window_px: int = UNET_INPUT_PX,
    stride_m: float = 2.0,
    resolution_m: float = HIRES_RESOLUTION_M,
    flip: bool = False,
) -> np.ndarray:
    """Mosaic U-Net probabilities over the full AOI, averaging azimuth/TTA."""
    if not stacks:
        msg = "predict_unet_aoi requires at least one stack"
        raise ValueError(msg)
    height, width = stacks[0].shape[1], stacks[0].shape[2]
    native = round(UNET_FOV_M / resolution_m)
    native = max(1, min(native, height, width))
    stride_px = max(1, round(stride_m / resolution_m))
    accumulator = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    device_obj = resolve_device(device)
    unet = unet.to(device_obj)
    unet.eval()
    rows = list(range(0, max(1, height - native + 1), stride_px))
    cols = list(range(0, max(1, width - native + 1), stride_px))
    if rows[-1] != max(0, height - native):
        rows.append(max(0, height - native))
    if cols[-1] != max(0, width - native):
        cols.append(max(0, width - native))
    for row in rows:
        for col in cols:
            patch = stacks[0][:, row : row + native, col : col + native]
            # Input must be the network size; 1 m windows are upsampled.
            resized = _resize_stack_window(patch, window_px)
            tensor = torch.from_numpy(np.ascontiguousarray(resized)).unsqueeze(0).to(device_obj)
            probability = torch.sigmoid(unet(tensor))[0, 0].cpu().numpy().copy()
            if flip:
                flipped = (
                    torch.from_numpy(np.ascontiguousarray(resized[:, :, ::-1]))
                    .unsqueeze(0)
                    .to(device_obj)
                )
                probability = (
                    probability + torch.sigmoid(unet(flipped))[0, 0].cpu().numpy()[:, ::-1]
                ) / 2.0
            if probability.shape != (native, native):
                probability = _resize_probability(probability, native, native)
            for extra in stacks[1:]:
                other = extra[:, row : row + native, col : col + native]
                other_resized = _resize_stack_window(other, window_px)
                other_tensor = (
                    torch.from_numpy(np.ascontiguousarray(other_resized))
                    .unsqueeze(0)
                    .to(device_obj)
                )
                probability += torch.sigmoid(other_tensor)[0, 0].cpu().numpy()
            probability /= float(len(stacks))
            if probability.shape != (native, native):
                probability = _resize_probability(probability, native, native)
            accumulator[row : row + native, col : col + native] += probability
            counts[row : row + native, col : col + native] += 1.0
    covered = counts > 0
    np.divide(accumulator, counts, out=accumulator, where=covered)
    accumulator[~covered] = 0.0
    return np.clip(accumulator, 0.0, 1.0)


def _patch_score_at(
    patch_model: PatchClassifier,
    stack: np.ndarray,
    *,
    row: float,
    col: float,
    resolution_m: float,
    device: torch.device | str | None,
) -> float:
    pixels = max(2, round(PATCH_FOV_M / resolution_m))
    top = round(row - pixels / 2)
    left = round(col - pixels / 2)
    height, width = stack.shape[1], stack.shape[2]
    top = max(0, min(top, max(0, height - pixels)))
    left = max(0, min(left, max(0, width - pixels)))
    window = stack[:, top : top + pixels, left : left + pixels]
    if window.shape[1] != pixels or window.shape[2] != pixels:
        return 0.0
    resized = _resize_stack_window(window, PATCH_INPUT_PX)
    device_obj = resolve_device(device)
    tensor = torch.from_numpy(np.ascontiguousarray(resized)).unsqueeze(0).to(device_obj)
    with torch.inference_mode():
        return float(torch.sigmoid(patch_model(tensor)).item())


def segment_components(
    probability: np.ndarray,
    *,
    transform: Affine,
    crs: str,
    resolution_m: float,
    thresholds: object,
    patch_model: PatchClassifier | None = None,
    stack: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> list[Candidate]:
    """Threshold, morphologically merge, vectorize, and score mask components."""
    from earthmark.hires import COMPONENT_MAX_AREA_M2, Thresholds

    if not isinstance(thresholds, Thresholds):
        msg = "thresholds must be a Thresholds instance"
        raise TypeError(msg)
    binary = probability >= thresholds.mask
    if not binary.any():
        return []
    merge_px = max(1, round(COMPONENT_MERGE_M / resolution_m / 2.0))
    structure = np.ones((2 * merge_px + 1, 2 * merge_px + 1), dtype=bool)
    merged = ndimage.binary_closing(binary, structure=structure)
    # cast: scipy's ndimage.label stub loses its tuple return type.
    labels, count = cast(
        "tuple[np.ndarray, int]", ndimage.label(merged, structure=np.ones((3, 3), dtype=bool))
    )
    min_cells = max(1, round(COMPONENT_MIN_AREA_M2 / (resolution_m * resolution_m)))
    max_cells = max(min_cells + 1, round(COMPONENT_MAX_AREA_M2 / (resolution_m * resolution_m)))
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    rated: list[tuple[float, Candidate]] = []
    for label_id in range(1, count + 1):
        component = labels == label_id
        cells = int(component.sum())
        if cells < min_cells or cells > max_cells:
            continue
        unet_score = float(probability[component].mean())
        shapes = list(
            raster_features.shapes(
                component.astype(np.uint8),
                mask=component,
                transform=transform,
                connectivity=8,
            )
        )
        polygons = [shape(geom) for geom, _ in shapes]
        if not polygons:
            continue
        geometry = unary_union(polygons).simplify(0.25, preserve_topology=True)
        if geometry.is_empty:
            continue
        centroid = geometry.centroid
        # Candidate row/col for the patch crop.
        col_f, row_f = ~transform @ (centroid.x, centroid.y)
        patch_score = 0.0
        if patch_model is not None and stack is not None:
            patch_score = _patch_score_at(
                patch_model,
                stack,
                row=float(row_f),
                col=float(col_f),
                resolution_m=resolution_m,
                device=device,
            )
        score = PATCH_WEIGHT * patch_score + UNET_WEIGHT * unet_score
        if score < thresholds.score:
            continue
        lon, lat = transformer.transform(centroid.x, centroid.y)
        geometry_4326 = shapely_transform(transformer.transform, geometry)
        minx, miny, maxx, maxy = geometry.bounds
        candidate = Candidate(
            candidate_id="pending",
            aoi="",
            lon=float(lon),
            lat=float(lat),
            score=float(score),
            patch_score=float(patch_score),
            unet_score=float(unet_score),
            area_m2=float(geometry.area),
            bbox=(
                float(transformer.transform(minx, miny)[0]),
                float(transformer.transform(minx, miny)[1]),
                float(transformer.transform(maxx, maxy)[0]),
                float(transformer.transform(maxx, maxy)[1]),
            ),
            source="mask",
            geometry_wkt=geometry_4326.wkt,
            bbox_center=(float(centroid.x), float(centroid.y)),
            bbox_size_m=(float(maxx - minx), float(maxy - miny)),
        )
        rated.append((score, candidate))
    rated.sort(key=operator.itemgetter(0), reverse=True)
    # Merge/drop components within 5 m of a better-scoring kept component.
    kept: list[tuple[float, Candidate]] = []
    kept_geoms: list[object] = []
    for score, candidate in rated:
        geometry = wkt.loads(candidate.geometry_wkt)
        if any(geometry.distance(other) < COMPONENT_MERGE_M for other in kept_geoms):
            continue
        kept.append((score, candidate))
        kept_geoms.append(geometry)
    return [
        candidate.model_copy(update={"ordinal_rank": index + 1})
        for index, (_, candidate) in enumerate(kept)
    ]
