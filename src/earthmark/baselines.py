"""Baseline detectors used to contextualize the primary model.

All baselines write the canonical ``predictions.parquet`` table consumed by
:mod:`earthmark.eval`.  A baseline that cannot run (missing terrain, missing
chip cache, unavailable pretrained weights, absent ADAF install) records a
typed status plus ``FAILED.md`` and still returns its output directory so the
sweep and evaluation can continue.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import os
import platform
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] - fixed argv, no shell
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds

from earthmark.config import AoiConfig, RegionConfig, project_path
from earthmark.eval import DEFAULT_OPERATING_THRESHOLD, write_predictions
from earthmark.geo import bbox_around
from earthmark.types import BBox, Candidate

if TYPE_CHECKING:
    from pathlib import Path

LOGGER = logging.getLogger(__name__)

BaselineName = Literal["random", "classical", "dino", "adaf"]

METERS_PER_DEGREE = 111_320.0
TARGET_HOUGH_RESOLUTION_M = 2.0
MAX_HOUGH_DIMENSION = 2_048
HOUGH_MIN_RADIUS_M = 5.0
HOUGH_MAX_RADIUS_M = 50.0
HOUGH_MAX_PEAKS = 200
HOUGH_NMS_RADIUS_M = 20.0
RANDOM_PER_KM2 = 2.0
RANDOM_MIN_PER_AOI = 10
MAX_TRAIN_CHIPS = 600
MAX_EVAL_CHIPS = 300
MAX_DINO_CANDIDATES = 500
DINO_SIZE = 518
DINO_BATCH = 16
ADAF_DEFAULT_TIMEOUT_S = 14_400.0
TARGET_WGS84 = 4326
LON_MIN = -180.0
LON_MAX = 180.0
LAT_MIN = -90.0
LAT_MAX = 90.0
CHIP_SINGLE_NDIM = 3
AFFINE_PARAMETERS = 6
DEFAULT_CHIP_SIZE = 512
POSITIVE_HEATMAP = 0.5
HEATMAP_NDIM = 2
MIN_VALID_FRACTION = 0.5
SPLIT_TEST_FOLD = 0
SPLIT_VALIDATION_FOLD = 1
SPLIT_TRAIN_FOLD = 2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BaselineError(RuntimeError):
    """A baseline failed because of invalid inputs or configuration."""


class BaselineUnavailableError(BaselineError):
    """A baseline cannot run because data, weights, or software are missing."""


@dataclass(frozen=True, slots=True)
class _Chip:
    array: np.ndarray
    positive: bool
    meta: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _Relief:
    values: np.ndarray
    transform: Affine
    crs: CRS
    resolution_m: float


# ---------------------------------------------------------------------------
# AOIs and output records


def _aoi_bounds(aoi: AoiConfig) -> BBox:
    if aoi.bbox is not None:
        return aoi.bbox
    if aoi.center is None:  # pragma: no cover - validated by AoiConfig
        msg = "AOI has neither center nor bbox"
        raise BaselineError(msg)
    lat, lon = aoi.center
    return bbox_around(lat, lon, aoi.buffer_m)


def _bbox_area_km2(bounds: BBox) -> float:
    minx, miny, maxx, maxy = bounds
    mid_lat = (miny + maxy) / 2.0
    width_m = (maxx - minx) * METERS_PER_DEGREE * math.cos(math.radians(mid_lat))
    height_m = (maxy - miny) * METERS_PER_DEGREE
    return max(0.0, width_m * height_m) / 1_000_000.0


def _contains(bounds: BBox, lat: float, lon: float) -> bool:
    return bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]


def _fold_aois(cfg: RegionConfig, fold: int) -> list[str]:
    """Pick AOIs for a fold, using labels when present and roles otherwise."""
    labels = project_path("data", "labels", f"{cfg.region}_labels.gpkg")
    if labels.exists():
        try:
            layers = gpd.list_layers(labels)["name"].tolist()
            layer = "features" if "features" in layers else (layers[0] if layers else None)
            frame = (
                gpd.read_file(labels, layer=str(layer))
                if layer is not None
                else gpd.read_file(labels)
            )
            if frame.crs is not None and frame.crs.to_epsg() != TARGET_WGS84:
                frame = frame.to_crs(TARGET_WGS84)
            if "split" in frame.columns:
                splits = np.asarray(pd.to_numeric(frame["split"], errors="coerce"), dtype=float)
                subset = frame[splits == fold]
                if not subset.empty:
                    centroids = [geometry.centroid for geometry in subset.geometry]
                    selected = [
                        name
                        for name, aoi in cfg.aois.items()
                        if any(
                            _contains(_aoi_bounds(aoi), float(point.y), float(point.x))
                            for point in centroids
                        )
                    ]
                    if selected:
                        return selected
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("could not use labels for fold AOIs: %s", exc)
    if fold < 0:
        roles = {"negative"}
    elif fold == 0:
        roles = {"test", "test_extra"}
    elif fold == 1:
        roles = {"validation"}
    else:
        roles = {"train"}
    selected = [name for name, aoi in cfg.aois.items() if aoi.role in roles]
    return selected or list(cfg.aois)


# ---------------------------------------------------------------------------
# Ranking and records


def _rank_candidates(candidates: Sequence[Candidate]) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda candidate: (-candidate.score, candidate.candidate_id))
    total = len(ordered)
    rank1 = max(1, math.ceil(total * 0.1)) if total else 0
    rank2 = max(0, math.ceil(total * 0.3)) if total else 0
    ranked: list[Candidate] = []
    for index, candidate in enumerate(ordered):
        rank: Literal["I", "II", "III"]
        if index < rank1:
            rank = "I"
        elif index < rank1 + rank2:
            rank = "II"
        else:
            rank = "III"
        ranked.append(candidate.model_copy(update={"rank": rank}))
    return ranked


def _candidate(
    *,
    candidate_id: str,
    aoi: str,
    lat: float,
    lon: float,
    score: float,
    source: str,
    model_run_id: str,
    radius_m: float = 0.0,
    patch_score: float = 0.0,
    unet_score: float = 0.0,
) -> Candidate:
    bounds = bbox_around(lat, lon, max(radius_m, 1.0))
    return Candidate(
        candidate_id=candidate_id,
        aoi=aoi,
        lat=lat,
        lon=lon,
        score=float(score),
        patch_score=patch_score,
        unet_score=unet_score,
        area_m2=math.pi * radius_m * radius_m if radius_m > 0.0 else 0.0,
        bbox=bounds,
        source=source,
        model_run_id=model_run_id,
    )


# ---------------------------------------------------------------------------
# Random baseline


def _random_predictions(cfg: RegionConfig, fold: int) -> list[Candidate]:
    rng = np.random.default_rng(42 + fold)
    candidates: list[Candidate] = []
    for aoi_name in _fold_aois(cfg, fold):
        bounds = _aoi_bounds(cfg.aois[aoi_name])
        area = _bbox_area_km2(bounds)
        count = max(RANDOM_MIN_PER_AOI, round(area * RANDOM_PER_KM2))
        lons = rng.uniform(bounds[0], bounds[2], count)
        lats = rng.uniform(bounds[1], bounds[3], count)
        scores = rng.uniform(0.0, 1.0, count)
        for index, (lat, lon, score) in enumerate(zip(lats, lons, scores, strict=True)):
            candidates.append(
                _candidate(
                    candidate_id=f"random_f{fold}_{aoi_name}_{index:04d}",
                    aoi=aoi_name,
                    lat=float(lat),
                    lon=float(lon),
                    score=float(score),
                    source="baseline_random",
                    model_run_id=f"baseline_random_fold{fold}",
                )
            )
    return _rank_candidates(candidates)


# ---------------------------------------------------------------------------
# Classical Hough baseline


def _raster_for_aoi(aoi: str) -> Path | None:
    base = project_path("data", "derived", aoi)
    for name in ("lrm_10m.tif", "hillshade_315.tif", "stack.tif"):
        path = base / name
        if path.exists():
            return path
    return None


def _load_relief(path: Path) -> _Relief | None:
    with rasterio.open(path) as dataset:
        if dataset.width == 0 or dataset.height == 0:
            return None
        source_resolution = float(dataset.res[0])
        target_scale = TARGET_HOUGH_RESOLUTION_M / max(source_resolution, 1e-6)
        memory_scale = max(dataset.width, dataset.height) / MAX_HOUGH_DIMENSION
        scale = max(1.0, target_scale, memory_scale)
        out_width = max(1, int(dataset.width / scale))
        out_height = max(1, int(dataset.height / scale))
        data = dataset.read(
            1,
            out_shape=(out_height, out_width),
            resampling=Resampling.average,
            masked=True,
        )
        array = np.asarray(data.filled(np.nan), dtype=np.float32)
        valid = np.isfinite(array)
        if valid.mean() < MIN_VALID_FRACTION:
            return None
        finite = array[valid]
        low, high = np.percentile(finite, [2.0, 98.0])
        if high <= low:
            high = low + 1.0
        array = np.clip((array - low) / (high - low), 0.0, 1.0)
        array[~valid] = float(np.nanmedian(array[valid]))
        bounds = dataset.bounds
        crs = (
            CRS.from_user_input(dataset.crs)
            if dataset.crs is not None
            else CRS.from_epsg(TARGET_WGS84)
        )
        return _Relief(
            values=array,
            transform=from_bounds(*bounds, out_width, out_height),
            crs=crs,
            resolution_m=source_resolution * scale,
        )


def _classical_predictions(cfg: RegionConfig, fold: int) -> list[Candidate]:
    from skimage.feature import canny
    from skimage.transform import hough_circle, hough_circle_peaks

    candidates: list[Candidate] = []
    processed = 0
    for aoi_name in _fold_aois(cfg, fold):
        path = _raster_for_aoi(aoi_name)
        if path is None:
            LOGGER.warning("classical baseline: no relief raster for %s", aoi_name)
            continue
        relief = _load_relief(path)
        if relief is None:
            LOGGER.warning("classical baseline: unusable relief raster for %s", aoi_name)
            continue
        processed += 1
        edges = canny(relief.values, sigma=1.0)
        min_radius = max(2, round(HOUGH_MIN_RADIUS_M / relief.resolution_m))
        max_radius = max(min_radius + 1, round(HOUGH_MAX_RADIUS_M / relief.resolution_m))
        step = max(1, round(TARGET_HOUGH_RESOLUTION_M / relief.resolution_m))
        radii = np.arange(min_radius, max_radius + 1, step)
        if radii.size == 0:
            continue
        accumulator = hough_circle(edges, radii)
        peaks = hough_circle_peaks(
            accumulator,
            radii,
            total_num_peaks=HOUGH_MAX_PEAKS,
            min_xdistance=max(1, round(HOUGH_NMS_RADIUS_M / relief.resolution_m)),
            min_ydistance=max(1, round(HOUGH_NMS_RADIUS_M / relief.resolution_m)),
        )
        accums, xs, ys, detected_radii = peaks
        if len(accums) == 0:
            continue
        top = float(np.max(accums)) or 1.0
        transformer = Transformer.from_crs(relief.crs, CRS.from_epsg(TARGET_WGS84), always_xy=True)
        for index, (accum, col, row, radius_px) in enumerate(
            zip(accums, xs, ys, detected_radii, strict=True)
        ):
            radius_m = float(radius_px) * relief.resolution_m
            x, y = relief.transform @ (float(col) + 0.5, float(row) + 0.5)
            lon, lat = transformer.transform(x, y)
            candidates.append(
                _candidate(
                    candidate_id=f"classical_f{fold}_{aoi_name}_{index:04d}",
                    aoi=aoi_name,
                    lat=float(lat),
                    lon=float(lon),
                    score=float(accum) / top,
                    source="baseline_classical",
                    model_run_id=f"baseline_classical_fold{fold}",
                    radius_m=radius_m,
                )
            )
    if processed == 0:
        msg = (
            "classical baseline found no usable relief rasters under data/derived; "
            "run `earthmark terrain` for the fold AOIs first"
        )
        raise BaselineUnavailableError(msg)
    return _rank_candidates(candidates)


# ---------------------------------------------------------------------------
# DINOv2 baseline


def _chip_paths() -> list[Path]:
    root = project_path("data", "chips")
    if not root.exists():
        return []
    return sorted(root.glob("*/shard_*.npz"))


def _split_fold(name: str) -> int:
    lowered = name.lower()
    if lowered.startswith("fold"):
        digits = "".join(character for character in lowered if character.isdigit())
        return int(digits) if digits else -1
    return {
        "test": SPLIT_TEST_FOLD,
        "validation": SPLIT_VALIDATION_FOLD,
        "val": SPLIT_VALIDATION_FOLD,
        "train": SPLIT_TRAIN_FOLD,
    }.get(lowered, -1)


def _meta_value(raw: object, index: int) -> object:
    if isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            return _meta_value(raw.item(), index)
        return _meta_value(raw[index], index) if index < len(raw) else None
    if isinstance(raw, (str, np.str_)):
        try:
            return json.loads(str(raw))
        except json.JSONDecodeError:
            return None
    if isinstance(raw, list):
        return _meta_value(raw[index], index) if index < len(raw) else None
    return raw


def _meta_for_chip(raw_meta: object, index: int) -> Mapping[str, object]:
    value = _meta_value(raw_meta, index)
    if not isinstance(value, Mapping):
        return {}
    mapping = cast("Mapping[str, object]", value)
    if isinstance(mapping.get("meta"), Mapping):
        return cast("Mapping[str, object]", mapping["meta"])
    if any(
        isinstance(item, np.ndarray) and item.ndim > 0 and index < len(item)
        for item in mapping.values()
    ):
        return {
            key: (
                item[index]
                if isinstance(item, np.ndarray) and item.ndim > 0 and index < len(item)
                else item
            )
            for key, item in mapping.items()
        }
    return mapping


def _load_chips(paths: Sequence[Path], target_fold: int) -> tuple[list[_Chip], list[_Chip]]:
    train: list[_Chip] = []
    evaluation: list[_Chip] = []
    for path in paths:
        fold = _split_fold(path.parent.name)
        if fold < 0:
            continue
        if fold == SPLIT_TEST_FOLD and target_fold != SPLIT_TEST_FOLD:
            continue
        is_eval = fold == target_fold
        if is_eval and len(evaluation) >= MAX_EVAL_CHIPS:
            continue
        if not is_eval and len(train) >= MAX_TRAIN_CHIPS:
            continue
        with np.load(path, allow_pickle=True) as data:
            arrays = data["x"]
            labels = data["y"]
            raw_meta = data.get("meta", None)
            count = 1 if arrays.ndim == CHIP_SINGLE_NDIM else int(arrays.shape[0])
            for index in range(count):
                if is_eval and len(evaluation) >= MAX_EVAL_CHIPS:
                    break
                if not is_eval and len(train) >= MAX_TRAIN_CHIPS:
                    break
                chip_array = arrays if arrays.ndim == CHIP_SINGLE_NDIM else arrays[index]
                label = np.asarray(labels)
                if count > 1 and label.ndim != HEATMAP_NDIM:
                    label = label[index]
                chip = _Chip(
                    array=np.asarray(chip_array, dtype=np.float16),
                    positive=bool(np.squeeze(label).max() >= POSITIVE_HEATMAP),
                    meta=_meta_for_chip(raw_meta, index),
                )
                (evaluation if is_eval else train).append(chip)
    return train, evaluation


def _chip_center(
    meta: Mapping[str, object],
    *,
    default_epsg: int | None = None,
) -> tuple[float, float] | None:
    lon = _meta_float(meta.get("lon"))
    lat = _meta_float(meta.get("lat"))
    if math.isfinite(lon) and math.isfinite(lat):
        return lat, lon
    raw_transform = meta.get("transform")
    if isinstance(raw_transform, str):
        try:
            values = [float(part) for part in json.loads(raw_transform)]
        except json.JSONDecodeError, ValueError:
            values = []
    elif isinstance(raw_transform, (list, tuple, np.ndarray)):
        # Cast: the metadata schema stores affine parameters as JSON numbers.
        values = [float(value) for value in cast("Sequence[float]", raw_transform)]
    else:
        values = []
    if len(values) == AFFINE_PARAMETERS:
        a, b, c, d, e, f = values
        size = _meta_float(meta.get("size"))
        if not math.isfinite(size) or size <= 0.0:
            size = float(DEFAULT_CHIP_SIZE)
        mid = size / 2.0
        x = a * mid + b * mid + c
        y = d * mid + e * mid + f
        crs_value = _meta_float(meta.get("epsg"))
        epsg = int(crs_value) if math.isfinite(crs_value) else _epsg_from_value(meta.get("crs"))
        if epsg is None:
            epsg = default_epsg
        if epsg is None:
            if LON_MIN <= x <= LON_MAX and LAT_MIN <= y <= LAT_MAX:
                return float(y), float(x)
            return None
        if epsg != TARGET_WGS84:
            transformer = Transformer.from_crs(
                CRS.from_epsg(epsg), CRS.from_epsg(TARGET_WGS84), always_xy=True
            )
            x, y = transformer.transform(x, y)
        return float(y), float(x)
    return None


def _epsg_from_value(value: object) -> int | None:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        match = re.search(r"(\d+)\s*$", value)
        if match:
            return int(match.group(1))
    return None


def _epsg_for_aoi(aoi: str, cache: dict[str, int | None]) -> int | None:
    if aoi in cache:
        return cache[aoi]
    epsg: int | None = None
    for name in ("preview.json", "manifest.json"):
        path = project_path("data", "derived", aoi, name)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            epsg = _epsg_from_value(payload.get("crs"))
        if epsg is not None:
            break
    if epsg is None:
        stack = project_path("data", "derived", aoi, "stack.tif")
        if stack.exists():
            try:
                with rasterio.open(stack) as dataset:
                    if dataset.crs is not None:
                        epsg_value = dataset.crs.to_epsg()
                        if isinstance(epsg_value, int):
                            epsg = epsg_value
            except OSError:
                epsg = None
    cache[aoi] = epsg
    return epsg


def _meta_float(value: object) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return math.nan
    return math.nan


def _meta_str(meta: Mapping[str, object], key: str, default: str = "") -> str:
    value = meta.get(key)
    return value if isinstance(value, str) else default


def _embeddings(arrays: Sequence[np.ndarray]) -> np.ndarray:
    import timm
    import torch
    from torch.nn import functional

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0
        )
    except Exception as exc:  # timm/hub raise heterogeneous errors
        msg = f"could not load DINOv2 weights: {exc}"
        raise BaselineUnavailableError(msg) from exc
    model = model.to(device)
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(arrays), DINO_BATCH):
            batch = np.stack(arrays[start : start + DINO_BATCH])
            tensor = torch.from_numpy(batch).float()
            tensor = functional.interpolate(
                tensor, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False
            )
            tensor = (tensor - mean) / std
            try:
                embedded = model(tensor.to(device))
            except RuntimeError:
                model = model.to("cpu")
                embedded = model(tensor)
            outputs.append(embedded.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _dino_predictions(fold: int) -> list[Candidate]:
    paths = _chip_paths()
    if not paths:
        msg = "no chip shards under data/chips; run `earthmark chips build` first"
        raise BaselineUnavailableError(msg)
    train_chips, eval_chips = _load_chips(paths, fold)
    if not train_chips or not eval_chips:
        msg = (
            f"chip cache has {len(train_chips)} training and {len(eval_chips)} "
            f"evaluation chips for fold {fold}"
        )
        raise BaselineUnavailableError(msg)
    labels = np.asarray([chip.positive for chip in train_chips], dtype=np.int64)
    if labels.min() == labels.max():
        msg = "DINOv2 baseline needs both positive and negative training chips"
        raise BaselineUnavailableError(msg)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        train_features = _embeddings([chip.array for chip in train_chips])
        eval_features = _embeddings([chip.array for chip in eval_chips])
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=42),
        )
        classifier.fit(train_features, labels)
        scores = classifier.predict_proba(eval_features)[:, 1]
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        msg = f"DINOv2 baseline failed: {exc}"
        raise BaselineUnavailableError(msg) from exc
    candidates: list[Candidate] = []
    epsg_cache: dict[str, int | None] = {}
    for index, (chip, score) in enumerate(zip(eval_chips, scores, strict=True)):
        aoi = _meta_str(chip.meta, "aoi", f"fold{fold}")
        center = _chip_center(chip.meta, default_epsg=_epsg_for_aoi(aoi, epsg_cache))
        if center is None:
            continue
        lat, lon = center
        candidates.append(
            _candidate(
                candidate_id=f"dino_f{fold}_{index:04d}",
                aoi=aoi,
                lat=lat,
                lon=lon,
                score=float(score),
                source="baseline_dino",
                model_run_id=f"baseline_dino_fold{fold}",
                radius_m=256.0,
            )
        )
    if not candidates:
        msg = (
            "DINOv2 baseline could not resolve chip-center coordinates; "
            "chip metadata needs lon/lat or an affine transform plus CRS"
        )
        raise BaselineUnavailableError(msg)
    ranked = _rank_candidates(candidates)
    return ranked[:MAX_DINO_CANDIDATES]


# ---------------------------------------------------------------------------
# ADAF baseline (timeboxed)


def _adaf_timeout_s() -> float:
    raw = os.environ.get("ADAF_TIMEOUT_S", "")
    try:
        value = float(raw) if raw else ADAF_DEFAULT_TIMEOUT_S
    except ValueError:
        return ADAF_DEFAULT_TIMEOUT_S
    return value if value > 0.0 else ADAF_DEFAULT_TIMEOUT_S


def _adaf_predictions() -> list[Candidate]:
    adaf_home = os.environ.get("ADAF_HOME", "")
    spec = importlib.util.find_spec("adaf")
    if spec is None and not adaf_home:
        msg = (
            "ADAF is not installed and ADAF_HOME is unset. The plan timeboxes ADAF; "
            "install the repository or set ADAF_HOME, then rerun. "
            "See https://github.com/EarthObservation/adaf."
        )
        raise BaselineUnavailableError(msg)
    env = dict(os.environ)
    if adaf_home:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{adaf_home}:{existing}" if existing else adaf_home
    timeout = _adaf_timeout_s()
    probe = (
        "import adaf\n"
        "print(getattr(adaf, '__version__', 'unknown'))\n"
        "print(hasattr(adaf, 'infer'), hasattr(adaf, 'predict'))\n"
    )
    try:
        completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed interpreter invocation, no shell
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"ADAF import probe exceeded the {timeout:.0f}s timebox"
        raise BaselineUnavailableError(msg) from exc
    except OSError as exc:
        msg = f"could not launch the ADAF probe: {exc}"
        raise BaselineUnavailableError(msg) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        msg = f"ADAF import failed: {detail or 'no output'}"
        raise BaselineUnavailableError(msg)
    detail = (completed.stdout or "").strip()
    msg = (
        "ADAF imports but exposes no compatible automatic inference entry point "
        f"(probe output: {detail!r}). Run its CLI manually on 0.5 m relief and import "
        "candidate points with `earthmark sites import --csv`."
    )
    raise BaselineUnavailableError(msg)


# ---------------------------------------------------------------------------
# Orchestration


def _record_failure(
    out_dir: Path,
    name: str,
    message: str,
    *,
    timebox_s: float | None = None,
) -> Path:
    path = out_dir / "FAILED.md"
    lines = [
        f"# Baseline `{name}` did not run",
        "",
        f"- Reason: {message}",
        f"- Python: {platform.python_version()}",
        f"- Platform: {platform.platform()}",
    ]
    if timebox_s is not None:
        lines.append(f"- Timebox: {timebox_s:.0f} s")
    lines.extend(
        [
            "",
            "The comparison sweep continues; this baseline contributes no candidates.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _run_baseline_sync(
    name: BaselineName,
    cfg: RegionConfig,
    fold: int,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    aois = _fold_aois(cfg, fold)
    area_km2 = sum(_bbox_area_km2(_aoi_bounds(cfg.aois[aoi])) for aoi in aois)
    started = time.perf_counter()
    status = "ok"
    message = ""
    candidates: list[Candidate] = []
    try:
        if name == "random":
            candidates = _random_predictions(cfg, fold)
        elif name == "classical":
            candidates = _classical_predictions(cfg, fold)
        elif name == "dino":
            candidates = _dino_predictions(fold)
        elif name == "adaf":
            candidates = _adaf_predictions()
        else:  # pragma: no cover - Literal guards this
            msg = f"unknown baseline: {name}"
            raise BaselineError(msg)
    except (BaselineUnavailableError, ImportError, OSError) as exc:
        status = "unavailable"
        message = str(exc)
        LOGGER.warning("baseline %s unavailable: %s", name, message)
        _record_failure(
            out_dir,
            name,
            message,
            timebox_s=_adaf_timeout_s() if name == "adaf" else None,
        )
    predictions_path = write_predictions(out_dir / "predictions.parquet", candidates, fold=fold)
    elapsed = time.perf_counter() - started
    meta = {
        "baseline": name,
        "region": cfg.region,
        "fold": fold,
        "aois": aois,
        "area_km2": area_km2,
        "operating_threshold": DEFAULT_OPERATING_THRESHOLD,
        "prediction_count": len(candidates),
        "status": status,
        "message": message,
        "seconds": elapsed,
        "predictions": predictions_path.name,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "baseline_status.json").write_text(
        json.dumps(
            {
                "baseline": name,
                "status": status,
                "message": message,
                "predictions": len(candidates),
                "seconds": elapsed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_dir


async def run_baseline(
    name: BaselineName,
    cfg: RegionConfig,
    region: str,
    fold: int,
    out_dir: Path,
) -> Path:
    """Run one baseline and write predictions, metadata, and failure records."""
    if region != cfg.region:
        msg = f"region {region!r} does not match config region {cfg.region!r}"
        raise BaselineError(msg)
    if name not in {"random", "classical", "dino", "adaf"}:
        msg = f"unknown baseline: {name}"
        raise BaselineError(msg)
    return await asyncio.to_thread(_run_baseline_sync, name, cfg, fold, out_dir)
