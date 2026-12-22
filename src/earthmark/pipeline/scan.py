"""Resumable coarse-to-fine Arizona 3DEP EPT discovery scanner."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
import os
import shutil
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

import anyio
import httpx
import numpy as np
import torch
from pyproj import Transformer
from shapely import STRtree
from shapely.errors import GEOSException
from shapely.geometry import box as shapely_box
from shapely.geometry import shape
from shapely.ops import unary_union

from earthmark.arrays import fill_nonfinite_nearest
from earthmark.critic import LocalVLMCritic
from earthmark.evidence import EvidenceLedger, EvidenceRecord
from earthmark.hashing import sha256_bytes
from earthmark.jsonio import read_json, write_json
from earthmark.models.proposer import decode_enclosures
from earthmark.pipeline.infer import (
    CRITIC_BACKENDS,
    _EvalTile,
    _evaluate_box,
    _format_candidate_context,
    _load_proposer_model,
    _lrm_max_residual_m,
    _terrain_summary_stats,
    render_plate,
    safe_name,
)
from earthmark.pipeline.ingest import (
    VETO_LAYER_NAMES,
    _fetch_ept_dfm,
    fetch_overpass_vectors,
    load_ept_index,
)
from earthmark.pipeline.report import render_discovery_explorer_html
from earthmark.sources.naip import fetch_naip_rgba
from earthmark.sources.vectors import VetoLayers, load_veto_layers_from_dir
from earthmark.terrain import derive_fixed_metric_stack

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

    from earthmark.critic.vlm import CriticBackend
    from earthmark.models.proposer import DualStreamProposer, ProposerBox
    from earthmark.pipeline.ingest import _EptIndex
    from earthmark.terrain import CrossSectionReport
    from earthmark.vetoes import VetoDecision

logger = logging.getLogger(__name__)

type Bounds32612 = tuple[float, float, float, float]
type FetchTileFn = Callable[..., Awaitable[Any]]
type FetchNaipFn = Callable[..., Awaitable[np.ndarray | None]]
type FetchVectorsFn = Callable[..., Awaitable[object]]
type CriticFactory = Callable[[], CriticLike]
type KnownSiteLike = KnownSite | Mapping[str, object]

SCAN_SCHEMA = "earthmark.arizona_scan.v1"
SCAN_STATE_FILENAME = "scan_state.jsonl"
SCAN_STATUS_VALUES = frozenset({"empty", "no_data", "coarse_hit", "error"})
SCAN_NAIP_TIMEOUT_S = 20.0
CORRIDOR_PREFETCH_MAX_SPAN_DEG = 0.5
CORRIDOR_VECTORS_DIRNAME = "_corridor_vectors"
CORRIDOR_VECTORS_MARKER = "_complete.json"
CORRIDOR_OVERPASS_TIMEOUT_S = 25.0
EARTH_RADIUS_M = 6_371_008.8
SCAN_ERRORS = (
    RuntimeError,
    OSError,
    ValueError,
    TimeoutError,
    KeyError,
    TypeError,
)


@dataclass(frozen=True, slots=True)
class ScanCell:
    """One coarse scan cell aligned to the metric scan grid."""

    cell_id: str
    row: int
    col: int
    bounds_32612: tuple[float, float, float, float]
    bounds_wgs84: tuple[float, float, float, float]
    ept_urls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScanConfig:
    """Configuration for one resumable Arizona scan run."""

    out_dir: Path
    proposer_checkpoint: Path
    bbox_wgs84: tuple[float, float, float, float] | None = None
    ept_project: str | None = None
    backbone: str = "convnext_small"
    aerial_backbone: str | None = "resnet18"
    hidden_dim: int = 128
    tile_size: int = 512
    stride_px: int = 448
    resolution_m: float = 0.5
    coarse_threshold: float = 0.25
    fine_threshold: float = 0.25
    coarse_concurrency: int = 4
    critic_backend: str = "mlx"
    critic_model: str | None = None
    critic_adapter: Path | None = None
    critic_min_prob: float = 0.65
    max_tiles: int | None = None
    max_critic_plates: int = 100
    known_sites_path: Path | None = None
    known_match_radius_m: float = 150.0
    ept_cache_path: Path | None = None
    device: str = "auto"
    tta: bool = True
    terrain_floor_weight: float = 0.75
    min_support_pts_m2: float = 1.0
    max_missing_fraction: float = 0.5
    metric_crs: str = "EPSG:32612"
    seed: int = 42


@dataclass(frozen=True, slots=True)
class PriorityCorridor:
    """One curated public Arizona archaeological LiDAR corridor."""

    slug: str
    label: str
    bbox: tuple[float, float, float, float]
    default_max_tiles: int
    notes: str


ARIZONA_PRIORITY_CORRIDORS: tuple[PriorityCorridor, ...] = (
    PriorityCorridor(
        slug="pueblo_la_plata",
        label="Pueblo La Plata",
        bbox=(-112.043, 34.244, -112.023, 34.260),
        default_max_tiles=250,
        notes="Public 3DEP LiDAR coverage around the Pueblo La Plata area.",
    ),
    PriorityCorridor(
        slug="agua_fria",
        label="Agua Fria National Monument",
        bbox=(-112.11, 34.18, -112.05, 34.24),
        default_max_tiles=250,
        notes="Public 3DEP LiDAR corridor across the Agua Fria mesa complexes.",
    ),
    PriorityCorridor(
        slug="wupatki",
        label="Wupatki National Monument",
        bbox=(-111.40, 35.50, -111.31, 35.56),
        default_max_tiles=250,
        notes="Public 3DEP LiDAR coverage around Wupatki and nearby box canyons.",
    ),
    PriorityCorridor(
        slug="verde_valley",
        label="Verde Valley",
        bbox=(-112.04, 34.62, -111.82, 34.78),
        default_max_tiles=250,
        notes="Upper Verde Valley public LiDAR corridor across river terraces and benches.",
    ),
    PriorityCorridor(
        slug="homolovi",
        label="Homolovi",
        bbox=(-110.72, 35.02, -110.58, 35.12),
        default_max_tiles=250,
        notes="Public LiDAR corridor along the Little Colorado River near Homolovi.",
    ),
    PriorityCorridor(
        slug="walnut_canyon",
        label="Walnut Canyon",
        bbox=(-111.62, 35.12, -111.42, 35.22),
        default_max_tiles=250,
        notes="Public LiDAR corridor along the Walnut Canyon rim and benches east of Flagstaff.",
    ),
    PriorityCorridor(
        slug="montezuma_castle",
        label="Montezuma Castle",
        bbox=(-111.90, 34.56, -111.77, 34.66),
        default_max_tiles=250,
        notes="Public LiDAR coverage along the Verde Valley escarpment near Montezuma Castle.",
    ),
    PriorityCorridor(
        slug="casa_grande",
        label="Casa Grande",
        bbox=(-111.60, 32.93, -111.46, 33.05),
        default_max_tiles=250,
        notes="Public LiDAR corridor across the Casa Grande basin and Gila River terraces.",
    ),
)


@dataclass(frozen=True, slots=True)
class KnownSite:
    """One known site entry loaded from ``known_sites.json``."""

    name: str
    lat: float
    lon: float
    sensitivity: str = "restricted"


class KnownSiteMatch(NamedTuple):
    """Result of matching a candidate coordinate to known sites."""

    is_known_site: bool
    matched_known_name: str | None
    matched_sensitivity: str | None


class ProposerLike(Protocol):
    """Proposer inference surface used by the coarse and fine stages."""

    def predict_boxes(
        self,
        terrain: np.ndarray,
        aerial: np.ndarray | None,
        *,
        resolution_m: float,
        threshold: float,
        tta: bool,
        terrain_floor_weight: float,
    ) -> list[ProposerBox]:
        """Return decoded candidate boxes for one tile."""


class ProposerFactory(Protocol):
    """Factory creating a proposer for terrain-only or dual-stream inference."""

    def __call__(self, *, with_aerial: bool) -> ProposerLike:
        """Load a proposer instance."""


class CriticLike(Protocol):
    """Critic surface used by the sequential fine Stage 3 pass."""

    def judge_plate(self, plate_path: Path, *, context: str = "") -> object:
        """Return a critic verdict for one rendered six-panel plate."""


@dataclass(frozen=True, slots=True)
class _ScanCandidate:
    candidate_id: str
    cell_id: str
    lat: float
    lon: float
    box: ProposerBox
    decision: VetoDecision
    section: CrossSectionReport
    plate_path: Path | None
    input_hashes: dict[str, str]
    support_pts_m2: float
    lrm_max_residual_m: float
    mean_elevation_m: float
    curvature_std: float
    critic_verdict: dict[str, Any] | None = None
    critic_arch_prob: float | None = None
    combined_score: float = 0.0


class _TorchProposerAdapter:
    """Adapts a ``DualStreamProposer`` model to the scan proposer protocol."""

    def __init__(self, model: DualStreamProposer, device: torch.device) -> None:
        self._model = model
        self._device = device

    def predict_boxes(
        self,
        terrain: np.ndarray,
        aerial: np.ndarray | None,
        *,
        resolution_m: float,
        threshold: float,
        tta: bool,
        terrain_floor_weight: float,
    ) -> list[ProposerBox]:
        terrain_tensor = torch.from_numpy(
            np.ascontiguousarray(terrain, dtype=np.float32),
        )
        aerial_tensor: Tensor | None = None
        if aerial is not None:
            aerial_tensor = torch.from_numpy(
                np.ascontiguousarray(aerial, dtype=np.float32),
            )
        return _predict_boxes_with_tta(
            self._model,
            terrain_tensor,
            aerial_tensor,
            resolution_m=resolution_m,
            threshold=threshold,
            device=self._device,
            tta=tta,
            terrain_floor_weight=terrain_floor_weight,
        )


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _metric_transformers(metric_crs: str) -> tuple[Transformer, Transformer]:
    to_metric = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
    return to_metric, to_wgs84


def _bounds_to_wgs84(
    bounds_32612: tuple[float, float, float, float],
    to_wgs84: Transformer,
) -> tuple[float, float, float, float]:
    min_x, min_y, max_x, max_y = bounds_32612
    xs = [min_x, max_x, min_x, max_x, (min_x + max_x) / 2.0, (min_x + max_x) / 2.0]
    ys = [min_y, min_y, max_y, max_y, min_y, max_y]
    lons, lats = to_wgs84.transform(xs, ys)
    return (float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))


def _ept_geometry_list(ept_index: _EptIndex) -> list[Any]:
    geometries = getattr(ept_index.tree, "geometries", ())
    return list(cast("Sequence[Any]", geometries))


def _validate_grid_planning(
    *,
    tile_size: int,
    stride_px: int,
    resolution_m: float,
    metric_crs: str,
) -> None:
    if tile_size <= 0:
        msg = f"tile_size must be positive, got {tile_size}"
        raise ValueError(msg)
    if stride_px <= 0:
        msg = f"stride_px must be positive, got {stride_px}"
        raise ValueError(msg)
    if stride_px > tile_size:
        msg = f"stride_px {stride_px} must not exceed tile_size {tile_size}"
        raise ValueError(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolution_m}"
        raise ValueError(msg)
    if len(metric_crs.strip()) == 0:
        msg = "metric_crs must be a non-empty CRS string"
        raise ValueError(msg)


def _filter_ept_datasets(
    ept_index: _EptIndex,
    project_token: str | None,
) -> tuple[list[str], list[Any]]:
    urls = list(ept_index.urls)
    geometries = _ept_geometry_list(ept_index)
    feature_count = min(len(urls), len(geometries))
    filtered_urls: list[str] = []
    filtered_geoms: list[Any] = []
    for index in range(feature_count):
        url = urls[index]
        if project_token is not None and project_token not in url.lower():
            continue
        geometry = geometries[index]
        if geometry is None or bool(getattr(geometry, "is_empty", True)):
            continue
        filtered_urls.append(url)
        filtered_geoms.append(geometry)
    return filtered_urls, filtered_geoms


def _resolve_scan_bbox(
    bbox_wgs84: tuple[float, float, float, float] | None,
    filtered_geoms: Sequence[Any],
    *,
    has_project: bool,
) -> tuple[float, float, float, float] | None:
    if bbox_wgs84 is None:
        if not has_project:
            msg = "bbox_wgs84 or ept_project is required to plan a scan grid"
            raise ValueError(msg)
        union = unary_union(list(filtered_geoms))
        if union.is_empty:
            return None
        min_lon, min_lat, max_lon, max_lat = union.bounds
        resolved = (float(min_lon), float(min_lat), float(max_lon), float(max_lat))
    else:
        resolved = (
            float(bbox_wgs84[0]),
            float(bbox_wgs84[1]),
            float(bbox_wgs84[2]),
            float(bbox_wgs84[3]),
        )
    if not all(math.isfinite(value) for value in resolved):
        msg = f"bbox_wgs84 must be finite, got {resolved}"
        raise ValueError(msg)
    if resolved[0] >= resolved[2] or resolved[1] >= resolved[3]:
        msg = f"bbox_wgs84 must be increasing, got {resolved}"
        raise ValueError(msg)
    return resolved


def _grid_index_bounds(
    min_metric: float,
    max_metric: float,
    *,
    tile_m: float,
    step_m: float,
) -> tuple[int, int]:
    start = math.floor((min_metric - tile_m) / step_m) + 1
    stop = math.ceil(max_metric / step_m) - 1
    return start, stop


def _build_scan_cell(
    *,
    row: int,
    col: int,
    tile_m: float,
    step_m: float,
    tree: STRtree,
    filtered_urls: Sequence[str],
    filtered_geoms: Sequence[Any],
    to_wgs84: Transformer,
) -> ScanCell | None:
    origin_x = col * step_m
    origin_y = row * step_m
    bounds = (
        float(origin_x),
        float(origin_y),
        float(origin_x + tile_m),
        float(origin_y + tile_m),
    )
    bounds_wgs84 = _bounds_to_wgs84(bounds, to_wgs84)
    cell_geometry = shapely_box(*bounds_wgs84)
    matched: set[str] = set()
    for raw_index in cast("Sequence[object]", tree.query(cell_geometry)):
        feature_index = int(cast("int", raw_index))
        if feature_index < 0 or feature_index >= len(filtered_geoms):
            continue
        if not filtered_geoms[feature_index].intersects(cell_geometry):
            continue
        matched.add(filtered_urls[feature_index])
    if not matched:
        return None
    return ScanCell(
        cell_id=f"r{row:06d}_c{col:06d}",
        row=row,
        col=col,
        bounds_32612=bounds,
        bounds_wgs84=bounds_wgs84,
        ept_urls=tuple(sorted(matched)),
    )


def plan_scan_grid(
    *,
    bbox_wgs84: tuple[float, float, float, float] | None,
    ept_index: _EptIndex,
    ept_project: str | None = None,
    tile_size: int = 512,
    stride_px: int = 448,
    resolution_m: float = 0.5,
    metric_crs: str = "EPSG:32612",
) -> list[ScanCell]:
    """Plan overlapping metric grid cells that intersect matching EPT datasets."""
    _validate_grid_planning(
        tile_size=tile_size,
        stride_px=stride_px,
        resolution_m=resolution_m,
        metric_crs=metric_crs,
    )
    has_project = ept_project is not None and len(ept_project.strip()) > 0
    if bbox_wgs84 is None and not has_project:
        msg = "bbox_wgs84 or ept_project is required to plan a scan grid"
        raise ValueError(msg)
    project_token = ept_project.strip().lower() if ept_project is not None and has_project else None
    filtered_urls, filtered_geoms = _filter_ept_datasets(ept_index, project_token)
    if not filtered_urls:
        return []
    resolved_bbox = _resolve_scan_bbox(
        bbox_wgs84,
        filtered_geoms,
        has_project=has_project,
    )
    if resolved_bbox is None:
        return []
    to_metric, to_wgs84 = _metric_transformers(metric_crs)
    min_x, min_y, max_x, max_y = to_metric.transform_bounds(*resolved_bbox)
    if min_x >= max_x or min_y >= max_y:
        msg = f"bbox_wgs84 {resolved_bbox} has invalid metric bounds"
        raise ValueError(msg)
    tile_m = tile_size * resolution_m
    step_m = stride_px * resolution_m
    col_start, col_stop = _grid_index_bounds(min_x, max_x, tile_m=tile_m, step_m=step_m)
    row_start, row_stop = _grid_index_bounds(min_y, max_y, tile_m=tile_m, step_m=step_m)
    tree = STRtree(filtered_geoms)
    cells: list[ScanCell] = []
    for row in range(row_start, row_stop + 1):
        for col in range(col_start, col_stop + 1):
            cell = _build_scan_cell(
                row=row,
                col=col,
                tile_m=tile_m,
                step_m=step_m,
                tree=tree,
                filtered_urls=filtered_urls,
                filtered_geoms=filtered_geoms,
                to_wgs84=to_wgs84,
            )
            if cell is not None:
                cells.append(cell)
    return cells


def load_scan_state(state_path: Path) -> dict[str, dict[str, object]]:
    """Load a JSONL scan state log keyed by ``cell_id``."""
    path = Path(state_path)
    if not path.is_file():
        return {}
    state: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed scan state line %d", line_number)
                continue
            if not isinstance(payload, dict):
                logger.warning("Skipping non-object scan state line %d", line_number)
                continue
            entry = cast("dict[str, object]", payload)
            cell_id = entry.get("cell_id")
            if not isinstance(cell_id, str) or not cell_id:
                logger.warning("Skipping scan state line %d without cell_id", line_number)
                continue
            state[cell_id] = entry
    return state


def append_scan_state(state_path: Path, entry: Mapping[str, object]) -> None:
    """Append one scan state entry as a durable JSONL line."""
    cell_id = entry.get("cell_id")
    status = entry.get("status")
    if not isinstance(cell_id, str) or not cell_id:
        msg = "scan state entry requires a non-empty 'cell_id'"
        raise ValueError(msg)
    if not isinstance(status, str) or status not in SCAN_STATUS_VALUES:
        msg = f"scan state status must be one of {sorted(SCAN_STATUS_VALUES)}, got {status!r}"
        raise ValueError(msg)
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(entry), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _status_entry(
    cell: ScanCell,
    status: str,
    **extra: object,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "cell_id": cell.cell_id,
        "status": status,
        "row": cell.row,
        "col": cell.col,
    }
    entry.update(extra)
    return entry


def _release_mps_cache() -> None:
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        empty_cache = getattr(torch.mps, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
    gc.collect()


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    sin_phi = math.sin(delta_phi / 2.0)
    sin_lambda = math.sin(delta_lambda / 2.0)
    chord = sin_phi * sin_phi + math.cos(phi1) * math.cos(phi2) * sin_lambda * sin_lambda
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, chord))))


def _pick_entry_value(
    entry: Mapping[str, object],
    properties: Mapping[str, object],
    key: str,
) -> object:
    if key in entry and entry[key] is not None:
        return entry[key]
    return properties.get(key)


def _coordinate_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _geometry_centroid_lonlat(
    geometry_payload: Mapping[str, object],
) -> tuple[object, object] | None:
    if geometry_payload.get("type") == "Point":
        coords = geometry_payload.get("coordinates")
        if isinstance(coords, (list, tuple)):
            coord_list = cast("Sequence[object]", coords)
            if len(coord_list) >= 2:
                return coord_list[0], coord_list[1]
        return None
    try:
        centroid = shape(cast("Any", dict(geometry_payload))).centroid
    except GEOSException, TypeError, ValueError, AttributeError:
        return None
    return float(centroid.x), float(centroid.y)


def _extract_known_site_coordinates(
    entry: Mapping[str, object],
    properties: Mapping[str, object],
) -> tuple[float, float] | None:
    lat_raw = _pick_entry_value(entry, properties, "lat")
    lon_raw = _pick_entry_value(entry, properties, "lon")
    if lat_raw is None:
        lat_raw = _pick_entry_value(entry, properties, "latitude")
    if lon_raw is None:
        lon_raw = _pick_entry_value(entry, properties, "longitude")
    if lat_raw is None or lon_raw is None:
        raw_geometry = entry.get("geometry")
        if not isinstance(raw_geometry, dict):
            return None
        coords = _geometry_centroid_lonlat(cast("Mapping[str, object]", raw_geometry))
        if coords is None:
            return None
        lon_raw, lat_raw = coords
    lat = _coordinate_number(lat_raw)
    lon = _coordinate_number(lon_raw)
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def _parse_known_site_sensitivity(
    entry: Mapping[str, object],
    properties: Mapping[str, object],
) -> str:
    raw_sensitivity = _pick_entry_value(entry, properties, "sensitivity")
    if isinstance(raw_sensitivity, str) and len(raw_sensitivity.strip()) > 0:
        return raw_sensitivity.strip().lower()
    return "restricted"


def _parse_known_site_name(
    entry: Mapping[str, object],
    properties: Mapping[str, object],
    sensitivity: str,
) -> str:
    for key in ("name", "site_name", "id"):
        raw_name = _pick_entry_value(entry, properties, key)
        if isinstance(raw_name, str) and len(raw_name.strip()) > 0:
            return raw_name.strip()
    return "unknown_site" if sensitivity == "public" else "restricted_site"


def _parse_known_site_entry(entry: Mapping[str, object]) -> KnownSite | None:
    raw_properties = entry.get("properties")
    properties: Mapping[str, object] = (
        cast("Mapping[str, object]", raw_properties) if isinstance(raw_properties, dict) else {}
    )
    coordinates = _extract_known_site_coordinates(entry, properties)
    if coordinates is None:
        return None
    lat, lon = coordinates
    sensitivity = _parse_known_site_sensitivity(entry, properties)
    name = _parse_known_site_name(entry, properties, sensitivity)
    return KnownSite(name=name, lat=lat, lon=lon, sensitivity=sensitivity)


def load_known_sites(path: Path) -> list[KnownSite]:
    """Load known-site entries from a list, ``{"sites": ...}``, or GeoJSON file."""
    resolved = Path(path)
    if not resolved.is_file():
        return []
    try:
        payload = read_json(resolved)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read known sites file %s: %s", resolved, exc)
        return []
    payload_any = cast("Any", payload)
    raw_entries: list[object] = []
    if isinstance(payload_any, list):
        raw_entries = list(cast("list[object]", payload_any))
    elif isinstance(payload_any, dict):
        mapping = cast("dict[str, object]", payload_any)
        for key in ("sites", "features"):
            raw_list = mapping.get(key)
            if isinstance(raw_list, list):
                raw_entries = list(cast("list[object]", cast("Any", raw_list)))
                break
    sites: list[KnownSite] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, dict):
            continue
        parsed = _parse_known_site_entry(cast("dict[str, object]", raw_entry))
        if parsed is not None:
            sites.append(parsed)
    return sites


def match_known_site(
    lat: float,
    lon: float,
    known_sites: Sequence[KnownSiteLike],
    radius_m: float = 150.0,
) -> KnownSiteMatch:
    """Return the nearest known-site match within ``radius_m`` (fail-closed redaction)."""
    if not math.isfinite(radius_m) or radius_m < 0.0:
        msg = f"radius_m must be non-negative and finite, got {radius_m}"
        raise ValueError(msg)
    if not math.isfinite(lat) or not math.isfinite(lon):
        return KnownSiteMatch(
            is_known_site=False,
            matched_known_name=None,
            matched_sensitivity=None,
        )
    best_site: KnownSite | None = None
    best_distance = math.inf
    for raw_site in known_sites:
        site = raw_site if isinstance(raw_site, KnownSite) else _parse_known_site_entry(raw_site)
        if site is None:
            continue
        distance = _haversine_m(lat, lon, site.lat, site.lon)
        if distance < best_distance:
            best_distance = distance
            best_site = site
    if best_site is None or best_distance > radius_m:
        return KnownSiteMatch(
            is_known_site=False,
            matched_known_name=None,
            matched_sensitivity=None,
        )
    sensitivity = best_site.sensitivity.strip().lower() if best_site.sensitivity else "restricted"
    if sensitivity != "public":
        return KnownSiteMatch(
            is_known_site=True,
            matched_known_name="restricted_site",
            matched_sensitivity=best_site.sensitivity or "restricted",
        )
    return KnownSiteMatch(
        is_known_site=True,
        matched_known_name=best_site.name,
        matched_sensitivity="public",
    )


def _flip_dims(*, flip_vertical: bool, flip_horizontal: bool) -> list[int]:
    dims: list[int] = []
    if flip_vertical:
        dims.append(-2)
    if flip_horizontal:
        dims.append(-1)
    return dims


def _forward_maps(
    model: DualStreamProposer,
    terrain_view: Tensor,
    aerial_view: Tensor | None,
    *,
    flip_vertical: bool,
    flip_horizontal: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    output = model(terrain_view, aerial_view)
    fg_prob = torch.sigmoid(output.fg_logits)[0, 0].detach().cpu().numpy()
    class_logits = output.class_logits[0].detach().cpu().numpy()
    fg_array = np.asarray(fg_prob, dtype=np.float64)
    class_array = np.asarray(class_logits, dtype=np.float64)
    if flip_vertical:
        fg_array = fg_array[::-1, :]
        class_array = class_array[:, ::-1, :]
    if flip_horizontal:
        fg_array = fg_array[:, ::-1]
        class_array = class_array[:, :, ::-1]
    return np.ascontiguousarray(fg_array), np.ascontiguousarray(class_array)


def _run_proposer_pass(
    model: DualStreamProposer,
    terrain_batch: Tensor,
    aerial_batch: Tensor | None,
    *,
    tta: bool,
    include_terrain_floor: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    views: list[tuple[bool, bool]] = [(False, False)]
    if tta:
        views.extend(((False, True), (True, False), (True, True)))
    fg_maps: list[NDArray[np.float64]] = []
    class_maps: list[NDArray[np.float64]] = []
    terrain_fg_maps: list[NDArray[np.float64]] = []
    with torch.no_grad():
        for flip_vertical, flip_horizontal in views:
            dims = _flip_dims(
                flip_vertical=flip_vertical,
                flip_horizontal=flip_horizontal,
            )
            terrain_view = torch.flip(terrain_batch, dims=dims) if dims else terrain_batch
            aerial_view = (
                torch.flip(aerial_batch, dims=dims)
                if aerial_batch is not None and dims
                else aerial_batch
            )
            fg_array, class_array = _forward_maps(
                model,
                terrain_view,
                aerial_view,
                flip_vertical=flip_vertical,
                flip_horizontal=flip_horizontal,
            )
            fg_maps.append(fg_array)
            class_maps.append(class_array)
            if include_terrain_floor:
                terrain_fg, _terrain_class = _forward_maps(
                    model,
                    terrain_view,
                    None,
                    flip_vertical=flip_vertical,
                    flip_horizontal=flip_horizontal,
                )
                terrain_fg_maps.append(terrain_fg)
    fg_mean = np.asarray(np.mean(np.stack(fg_maps, axis=0), axis=0), dtype=np.float64)
    class_mean = np.asarray(np.mean(np.stack(class_maps, axis=0), axis=0), dtype=np.float64)
    terrain_mean = (
        np.asarray(np.mean(np.stack(terrain_fg_maps, axis=0), axis=0), dtype=np.float64)
        if terrain_fg_maps
        else None
    )
    return fg_mean, class_mean, terrain_mean


def _predict_boxes_with_tta(
    model: DualStreamProposer,
    terrain: Tensor,
    aerial: Tensor | None,
    *,
    resolution_m: float,
    threshold: float,
    device: torch.device,
    tta: bool,
    terrain_floor_weight: float,
) -> list[ProposerBox]:
    """Run the proposer with flip TTA and a terrain-only probability floor."""
    if terrain.ndim == 3:
        terrain = terrain.unsqueeze(0)
    if aerial is not None and aerial.ndim == 3:
        aerial = aerial.unsqueeze(0)
    model.to(device)
    model.eval()
    terrain_batch = terrain.to(device=device, dtype=torch.float32)
    aerial_batch = aerial.to(device=device, dtype=torch.float32) if aerial is not None else None
    weight = min(max(float(terrain_floor_weight), 0.0), 1.0)
    include_floor = aerial_batch is not None and weight > 0.0
    fg_mean, class_mean, terrain_mean = _run_proposer_pass(
        model,
        terrain_batch,
        aerial_batch,
        tta=tta,
        include_terrain_floor=include_floor,
    )
    if terrain_mean is not None:
        fg_mean = np.maximum(fg_mean, weight * terrain_mean)
    return decode_enclosures(
        fg_mean,
        class_mean,
        resolution_m=resolution_m,
        threshold=threshold,
    )


def _default_proposer_factory(config: ScanConfig) -> ProposerFactory:
    def factory(*, with_aerial: bool) -> ProposerLike:
        torch.manual_seed(config.seed)
        model, resolved_device, _effective_aerial = _load_proposer_model(
            config.proposer_checkpoint,
            backbone=config.backbone,
            aerial_backbone=config.aerial_backbone if with_aerial else None,
            hidden_dim=config.hidden_dim,
            device=config.device,
        )
        return _TorchProposerAdapter(model, resolved_device)

    return factory


def _default_critic_factory(config: ScanConfig) -> CriticLike:
    backend = config.critic_backend.strip().lower()
    if backend == "none" or backend not in CRITIC_BACKENDS:
        msg = f"unsupported critic backend {config.critic_backend!r}"
        raise ValueError(msg)
    kwargs: dict[str, object] = {"backend": cast("CriticBackend", backend)}
    if config.critic_adapter is not None:
        kwargs["adapter_path"] = config.critic_adapter
    if config.critic_model is not None:
        if backend in {"mlx", "auto"}:
            kwargs["mlx_model"] = config.critic_model
        if backend in {"ollama", "auto"}:
            kwargs["model"] = config.critic_model
    return LocalVLMCritic(**cast("Any", kwargs))


def _metric_epsg(metric_crs: str) -> int:
    token = metric_crs.rsplit(":", 1)[-1]
    try:
        value = int(token)
    except ValueError:
        return 32612
    return value if value > 0 else 32612


async def _save_hit_arrays(
    hit_dir: Path,
    dem_raw: NDArray[np.float64],
    support_clean: NDArray[np.float64],
    terrain: NDArray[np.float32],
    meta: Mapping[str, object],
) -> None:
    await anyio.to_thread.run_sync(_ensure_dir, hit_dir)
    await anyio.to_thread.run_sync(np.save, hit_dir / "dem.npy", dem_raw.astype(np.float32))
    await anyio.to_thread.run_sync(
        np.save,
        hit_dir / "support.npy",
        support_clean.astype(np.float32),
    )
    await anyio.to_thread.run_sync(np.save, hit_dir / "terrain.npy", terrain)
    write_json(hit_dir / "meta.json", dict(meta))


@dataclass(frozen=True, slots=True)
class _CoarsePrepared:
    dem_raw: NDArray[np.float64]
    support_clean: NDArray[np.float64]
    terrain: NDArray[np.float32]


def _derive_coarse_terrain(
    dem_raw: NDArray[np.float64],
    support_clean: NDArray[np.float64],
    resolution_m: float,
) -> NDArray[np.float32]:
    return np.asarray(
        derive_fixed_metric_stack(
            dem_raw,
            resolution_m,
            support_pts_m2=support_clean,
        ),
        dtype=np.float32,
    )


async def _prepare_coarse_cell(
    *,
    config: ScanConfig,
    cell: ScanCell,
    work_dir: Path,
    fetch_tile_fn: FetchTileFn,
) -> dict[str, object] | _CoarsePrepared:
    rasters = await fetch_tile_fn(
        cell.ept_urls,
        bounds=cell.bounds_32612,
        metric_crs=config.metric_crs,
        tile_size=config.tile_size,
        resolution_m=config.resolution_m,
        work_dir=work_dir,
    )
    dem_raw = np.asarray(rasters.dem, dtype=np.float64)
    support_raw = np.asarray(rasters.support, dtype=np.float64)
    if dem_raw.ndim != 2 or dem_raw.size == 0:
        return _status_entry(cell, "no_data", reason="invalid_dem")
    if support_raw.shape != dem_raw.shape:
        msg = f"support shape {support_raw.shape} does not match dem shape {dem_raw.shape}"
        raise ValueError(msg)
    missing_fraction = float(np.mean(~np.isfinite(dem_raw)))
    if not math.isfinite(missing_fraction) or missing_fraction > config.max_missing_fraction:
        return _status_entry(
            cell,
            "no_data",
            reason="missing_fraction",
            missing_fraction=missing_fraction,
        )
    support_clean = np.where(np.isfinite(support_raw), np.maximum(support_raw, 0.0), 0.0)
    median_support = float(np.median(support_clean)) if support_clean.size else 0.0
    if not math.isfinite(median_support) or median_support < config.min_support_pts_m2:
        return _status_entry(
            cell,
            "no_data",
            reason="low_support",
            median_support_pts_m2=median_support,
        )
    try:
        terrain = await anyio.to_thread.run_sync(
            _derive_coarse_terrain,
            dem_raw,
            support_clean,
            config.resolution_m,
        )
    except ValueError:
        return _status_entry(cell, "no_data", reason="invalid_dem")
    return _CoarsePrepared(
        dem_raw=dem_raw,
        support_clean=support_clean,
        terrain=terrain,
    )


async def _finalize_coarse_cell(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    prepared: _CoarsePrepared,
    proposer: ProposerLike,
    proposer_lock: asyncio.Lock | None = None,
) -> dict[str, object]:
    if proposer_lock is None:
        boxes = proposer.predict_boxes(
            prepared.terrain,
            None,
            resolution_m=config.resolution_m,
            threshold=config.coarse_threshold,
            tta=False,
            terrain_floor_weight=config.terrain_floor_weight,
        )
    else:
        async with proposer_lock:
            boxes = proposer.predict_boxes(
                prepared.terrain,
                None,
                resolution_m=config.resolution_m,
                threshold=config.coarse_threshold,
                tta=False,
                terrain_floor_weight=config.terrain_floor_weight,
            )
    n_boxes = len(boxes)
    max_prob = max((float(box.score) for box in boxes), default=0.0)
    if n_boxes >= 1 and max_prob >= config.coarse_threshold:
        hit_dir = out_dir / "hits" / cell.cell_id
        await _save_hit_arrays(
            hit_dir,
            prepared.dem_raw,
            prepared.support_clean,
            prepared.terrain,
            {
                "cell_id": cell.cell_id,
                "row": cell.row,
                "col": cell.col,
                "bounds_32612": [float(value) for value in cell.bounds_32612],
                "bounds_wgs84": [float(value) for value in cell.bounds_wgs84],
                "ept_urls": list(cell.ept_urls),
                "coarse_max_prob": max_prob,
                "n_boxes": n_boxes,
            },
        )
        del boxes
        return _status_entry(
            cell,
            "coarse_hit",
            coarse_max_prob=max_prob,
            n_boxes=n_boxes,
            hit_dir=f"hits/{cell.cell_id}",
        )
    del boxes
    return _status_entry(
        cell,
        "empty",
        coarse_max_prob=max_prob,
        n_boxes=n_boxes,
    )


async def _scan_coarse_cell_impl(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    work_dir: Path,
    proposer: ProposerLike,
    fetch_tile_fn: FetchTileFn,
) -> dict[str, object]:
    prepared = await _prepare_coarse_cell(
        config=config,
        cell=cell,
        work_dir=work_dir,
        fetch_tile_fn=fetch_tile_fn,
    )
    if isinstance(prepared, dict):
        return prepared
    return await _finalize_coarse_cell(
        config=config,
        cell=cell,
        out_dir=out_dir,
        prepared=prepared,
        proposer=proposer,
    )


async def _scan_coarse_cell_attempt(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    cell_dir: Path,
    proposer: ProposerLike,
    fetch_tile_fn: FetchTileFn,
    proposer_lock: asyncio.Lock | None,
    fetch_semaphore: asyncio.Semaphore | None,
) -> dict[str, object]:
    if fetch_semaphore is None:
        prepared = await _prepare_coarse_cell(
            config=config,
            cell=cell,
            work_dir=cell_dir,
            fetch_tile_fn=fetch_tile_fn,
        )
    else:
        async with fetch_semaphore:
            prepared = await _prepare_coarse_cell(
                config=config,
                cell=cell,
                work_dir=cell_dir,
                fetch_tile_fn=fetch_tile_fn,
            )
    if isinstance(prepared, dict):
        return prepared
    return await _finalize_coarse_cell(
        config=config,
        cell=cell,
        out_dir=out_dir,
        prepared=prepared,
        proposer=proposer,
        proposer_lock=proposer_lock,
    )


async def _scan_coarse_cell(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    work_dir: Path,
    proposer: ProposerLike,
    fetch_tile_fn: FetchTileFn,
    proposer_lock: asyncio.Lock | None = None,
    fetch_semaphore: asyncio.Semaphore | None = None,
) -> dict[str, object]:
    cell_dir = work_dir / cell.cell_id
    try:
        try:
            return await _scan_coarse_cell_attempt(
                config=config,
                cell=cell,
                out_dir=out_dir,
                cell_dir=cell_dir,
                proposer=proposer,
                fetch_tile_fn=fetch_tile_fn,
                proposer_lock=proposer_lock,
                fetch_semaphore=fetch_semaphore,
            )
        except SCAN_ERRORS as exc:
            logger.warning("Scan cell %s failed: %s", cell.cell_id, exc)
            return _status_entry(cell, "error", error=str(exc))
    finally:
        await anyio.to_thread.run_sync(_remove_tree, cell_dir)


async def _fetch_scan_naip(
    *,
    config: ScanConfig,
    cell: ScanCell,
    dem_shape: tuple[int, int],
    fetch_naip_fn: FetchNaipFn,
) -> np.ndarray | None:
    height, width = dem_shape
    try:
        raw = await fetch_naip_fn(
            cell.bounds_32612,
            epsg=_metric_epsg(config.metric_crs),
            width=int(width),
            height=int(height),
            timeout_s=SCAN_NAIP_TIMEOUT_S,
        )
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, TimeoutError) as exc:
        logger.warning("NAIP fetch failed for scan cell %s: %s", cell.cell_id, exc)
        return None
    if raw is None:
        return None
    array = np.asarray(raw, dtype=np.float32)
    if array.ndim != 3 or tuple(array.shape[-2:]) != (int(height), int(width)):
        logger.warning("NAIP tile shape mismatch for scan cell %s", cell.cell_id)
        return None
    if int(array.shape[0]) == 3:
        alpha = np.ones((1, int(height), int(width)), dtype=np.float32)
        array = np.concatenate([array, alpha], axis=0)
    if int(array.shape[0]) != 4:
        return None
    if not bool(np.isfinite(array).all()):
        array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    return np.ascontiguousarray(array, dtype=np.float32)


def _veto_layer_files_present(vectors_dir: Path) -> bool:
    return all((vectors_dir / f"{name}.geojson").is_file() for name in VETO_LAYER_NAMES)


async def _fetch_scan_vectors(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    fetch_vectors_fn: FetchVectorsFn,
) -> tuple[Path, VetoLayers | None]:
    vectors_dir = out_dir / "vectors" / cell.cell_id
    if not _veto_layer_files_present(vectors_dir):
        await anyio.to_thread.run_sync(_ensure_dir, vectors_dir)
        try:
            await fetch_vectors_fn(cell.bounds_wgs84, vectors_dir, site_id=cell.cell_id)
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, TimeoutError) as exc:
            logger.warning("Overpass fetch failed for scan cell %s: %s", cell.cell_id, exc)
            return vectors_dir, None
    try:
        layers = load_veto_layers_from_dir(vectors_dir, target_crs=config.metric_crs)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logger.warning("Vector layer load failed for scan cell %s: %s", cell.cell_id, exc)
        return vectors_dir, None
    return vectors_dir, layers


async def _load_corridor_vectors(
    *,
    bbox_wgs84: tuple[float, float, float, float],
    out_dir: Path,
    target_crs: str,
) -> tuple[Path, VetoLayers] | None:
    corridor_dir = out_dir / CORRIDOR_VECTORS_DIRNAME
    marker_path = corridor_dir / CORRIDOR_VECTORS_MARKER
    if marker_path.is_file() and _veto_layer_files_present(corridor_dir):
        try:
            marker = read_json(marker_path)
        except OSError, ValueError:
            marker = None
        if isinstance(marker, Mapping) and marker.get("hit") is True:
            try:
                layers = load_veto_layers_from_dir(corridor_dir, target_crs=target_crs)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Corridor vector load failed: %s", exc)
            else:
                return corridor_dir, layers
    await anyio.to_thread.run_sync(_ensure_dir, corridor_dir)
    try:
        hit = await fetch_overpass_vectors(
            bbox_wgs84,
            corridor_dir,
            site_id=f"{out_dir.name}_corridor",
            timeout_s=CORRIDOR_OVERPASS_TIMEOUT_S,
        )
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, TimeoutError) as exc:
        logger.warning("Corridor Overpass fetch failed: %s", exc)
        return None
    if not hit:
        logger.warning("Corridor Overpass fetch missed; falling back to per-cell vectors")
        return None
    write_json(marker_path, {"hit": True})
    try:
        layers = load_veto_layers_from_dir(corridor_dir, target_crs=target_crs)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logger.warning("Corridor vector load failed: %s", exc)
        return None
    return corridor_dir, layers


def _clip_bbox_yx(
    box: ProposerBox,
    shape_yx: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    height, width = shape_yx
    y_min = max(0.0, float(box.bbox_yx[0]))
    x_min = max(0.0, float(box.bbox_yx[1]))
    y_max = min(float(height), float(box.bbox_yx[2]))
    x_max = min(float(width), float(box.bbox_yx[3]))
    if y_max <= y_min or x_max <= x_min:
        return None
    return (y_min, x_min, y_max, x_max)


def _hash_scan_inputs(
    dem: NDArray[np.float64],
    terrain: NDArray[np.float32],
    support: NDArray[np.float64],
    aerial: NDArray[np.float32] | None,
) -> dict[str, str]:
    hashes = {
        "dem": sha256_bytes(np.ascontiguousarray(dem, dtype=np.float32).tobytes()),
        "terrain": sha256_bytes(np.ascontiguousarray(terrain, dtype=np.float32).tobytes()),
        "support": sha256_bytes(np.ascontiguousarray(support, dtype=np.float32).tobytes()),
    }
    if aerial is not None:
        hashes["aerial"] = sha256_bytes(np.ascontiguousarray(aerial, dtype=np.float32).tobytes())
    return hashes


def _verify_hit_arrays(
    out_dir: Path,
    cell: ScanCell,
) -> tuple[Path, NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    hit_dir = out_dir / "hits" / cell.cell_id
    dem_path = hit_dir / "dem.npy"
    support_path = hit_dir / "support.npy"
    terrain_path = hit_dir / "terrain.npy"
    for path in (dem_path, support_path, terrain_path):
        if not path.is_file():
            msg = f"missing coarse hit array {path}"
            raise FileNotFoundError(msg)
    dem_raw = np.asarray(np.load(dem_path, allow_pickle=False), dtype=np.float64)
    support_raw = np.asarray(np.load(support_path, allow_pickle=False), dtype=np.float64)
    terrain = np.asarray(np.load(terrain_path, allow_pickle=False), dtype=np.float32)
    if dem_raw.ndim != 2 or dem_raw.size == 0:
        msg = f"hit dem must be non-empty 2-D, got {dem_raw.shape}"
        raise ValueError(msg)
    if support_raw.shape != dem_raw.shape:
        msg = f"hit support shape {support_raw.shape} does not match dem {dem_raw.shape}"
        raise ValueError(msg)
    if terrain.ndim != 3 or tuple(terrain.shape[1:]) != dem_raw.shape:
        msg = f"hit terrain shape {terrain.shape} does not match dem {dem_raw.shape}"
        raise ValueError(msg)
    dem = fill_nonfinite_nearest(dem_raw, context="scan hit DEM")
    support = np.where(np.isfinite(support_raw), np.maximum(support_raw, 0.0), 0.0)
    return dem_path, dem, support, terrain


def _scan_candidate_from_box(
    *,
    config: ScanConfig,
    cell: ScanCell,
    box: ProposerBox,
    box_index: int,
    decision: VetoDecision,
    section: CrossSectionReport,
    dem: NDArray[np.float64],
    terrain: NDArray[np.float32],
    support: NDArray[np.float64],
    aerial: NDArray[np.float32] | None,
    to_wgs84: Transformer,
    input_hashes: dict[str, str],
    lrm_max_residual_m: float,
    mean_elevation_m: float,
    curvature_std: float,
) -> _ScanCandidate | None:
    candidate_id = f"{cell.cell_id}__c{box_index:03d}"
    box_center_y, box_center_x = box.center_yx
    min_x, _min_y, _max_x, max_y = cell.bounds_32612
    easting = min_x + box_center_x * config.resolution_m
    northing = max_y - box_center_y * config.resolution_m
    lon, lat = to_wgs84.transform(easting, northing)
    plates_dir = Path(config.out_dir) / "plates"
    plate_path: Path | None = plates_dir / f"{safe_name(candidate_id)}.png"
    try:
        render_plate(
            dem=dem,
            stack=terrain,
            support=support,
            aerial=aerial,
            resolution_m=config.resolution_m,
            candidate_bbox_yx=_clip_bbox_yx(
                box,
                (int(dem.shape[0]), int(dem.shape[1])),
            ),
            title=candidate_id,
            plate_path=plate_path,
            section=section,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Plate render failed for candidate %s: %s", candidate_id, exc)
        plate_path = None
    support_pts_m2 = float(
        decision.metrics.get(
            "support_pts_m2",
            float(np.mean(np.where(np.isfinite(support), support, 0.0))),
        )
    )
    return _ScanCandidate(
        candidate_id=candidate_id,
        cell_id=cell.cell_id,
        lat=float(lat),
        lon=float(lon),
        box=box,
        decision=decision,
        section=section,
        plate_path=plate_path,
        input_hashes=input_hashes,
        support_pts_m2=support_pts_m2,
        lrm_max_residual_m=lrm_max_residual_m,
        mean_elevation_m=mean_elevation_m,
        curvature_std=curvature_std,
    )


def _pre_vector_veto_indices(
    tile: _EvalTile,
    boxes: Sequence[ProposerBox],
    *,
    cell_id: str,
    fine_threshold: float,
) -> list[int]:
    surviving: list[int] = []
    for box_index, box in enumerate(boxes):
        if float(box.score) < fine_threshold:
            continue
        try:
            decision, _section = _evaluate_box(tile, box, vectors=None)
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "Veto evaluation failed for scan cell %s box %d: %s",
                cell_id,
                box_index,
                exc,
            )
            continue
        if decision.passed:
            surviving.append(box_index)
    return surviving


async def _scan_fine_cell(
    *,
    config: ScanConfig,
    cell: ScanCell,
    out_dir: Path,
    proposer: ProposerLike,
    fetch_naip_fn: FetchNaipFn,
    fetch_vectors_fn: FetchVectorsFn,
    corridor_vectors: tuple[Path, VetoLayers] | None = None,
) -> list[_ScanCandidate]:
    dem_path, dem, support, terrain = _verify_hit_arrays(out_dir, cell)
    shape_yx = (int(dem.shape[0]), int(dem.shape[1]))
    aerial = await _fetch_scan_naip(
        config=config,
        cell=cell,
        dem_shape=shape_yx,
        fetch_naip_fn=fetch_naip_fn,
    )
    boxes = proposer.predict_boxes(
        terrain,
        aerial,
        resolution_m=config.resolution_m,
        threshold=config.fine_threshold,
        tta=config.tta,
        terrain_floor_weight=config.terrain_floor_weight,
    )
    if not boxes:
        return []
    await anyio.to_thread.run_sync(_ensure_dir, out_dir / "plates")
    to_wgs84 = Transformer.from_crs(config.metric_crs, "EPSG:4326", always_xy=True)
    center_x = (cell.bounds_32612[0] + cell.bounds_32612[2]) / 2.0
    center_y = (cell.bounds_32612[1] + cell.bounds_32612[3]) / 2.0
    center_lon, center_lat = to_wgs84.transform(center_x, center_y)
    tile = _EvalTile(
        site_id=cell.cell_id,
        role="scan",
        lat=float(center_lat),
        lon=float(center_lon),
        bounds_32612=cell.bounds_32612,
        resolution_m=config.resolution_m,
        dem_path=dem_path,
        dem=dem,
        terrain=terrain,
        support=support,
        aerial=aerial,
        vectors_dir=None,
        sensitivity="public",
        references=(),
    )
    surviving_indices = _pre_vector_veto_indices(
        tile,
        boxes,
        cell_id=cell.cell_id,
        fine_threshold=config.fine_threshold,
    )
    if not surviving_indices:
        return []
    if corridor_vectors is not None:
        vectors_dir, vectors = corridor_vectors
    else:
        vectors_dir, vectors = await _fetch_scan_vectors(
            config=config,
            cell=cell,
            out_dir=out_dir,
            fetch_vectors_fn=fetch_vectors_fn,
        )
    if vectors is None:
        return []
    tile = replace(tile, vectors_dir=vectors_dir)
    input_hashes = _hash_scan_inputs(dem, terrain, support, aerial)
    lrm_max_residual_m = _lrm_max_residual_m(terrain)
    mean_elevation_m, curvature_std = _terrain_summary_stats(dem, config.resolution_m)
    candidates: list[_ScanCandidate] = []
    for box_index in surviving_indices:
        box = boxes[box_index]
        try:
            decision, section = _evaluate_box(tile, box, vectors=vectors)
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "Veto evaluation failed for scan cell %s box %d: %s",
                cell.cell_id,
                box_index,
                exc,
            )
            continue
        if not decision.passed:
            continue
        candidate = _scan_candidate_from_box(
            config=config,
            cell=cell,
            box=box,
            box_index=box_index,
            decision=decision,
            section=section,
            dem=dem,
            terrain=terrain,
            support=support,
            aerial=aerial,
            to_wgs84=to_wgs84,
            input_hashes=input_hashes,
            lrm_max_residual_m=lrm_max_residual_m,
            mean_elevation_m=mean_elevation_m,
            curvature_std=curvature_std,
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _verdict_dict_and_prob(verdict_raw: object) -> tuple[dict[str, Any] | None, float | None]:
    payload: dict[str, Any]
    if isinstance(verdict_raw, Mapping):
        payload = dict(cast("Mapping[str, Any]", verdict_raw))
    else:
        dump = getattr(verdict_raw, "model_dump", None)
        if not callable(dump):
            return None, None
        dumped = dump(mode="json")
        if not isinstance(dumped, Mapping):
            return None, None
        payload = dict(cast("Mapping[str, Any]", dumped))
    arch_prob = payload.get("calibrated_arch_prob")
    if isinstance(arch_prob, bool) or not isinstance(arch_prob, (int, float)):
        return payload, None
    probability = float(arch_prob)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        return payload, None
    return payload, probability


def _candidate_row(
    candidate: _ScanCandidate,
    *,
    out_dir: Path,
    matched_known_name: str | None = None,
    matched_sensitivity: str | None = None,
) -> dict[str, object]:
    verdict = candidate.critic_verdict or {}
    raw_winning = verdict.get("winning_hypothesis")
    winning = raw_winning if isinstance(raw_winning, str) else None
    raw_evidence = verdict.get("evidence_observations")
    bullets = (
        [str(item) for item in cast("list[object]", raw_evidence)]
        if isinstance(raw_evidence, list)
        else []
    )
    raw_falsifying = verdict.get("falsifying_check")
    falsifying = raw_falsifying if isinstance(raw_falsifying, str) else None
    plate_rel: str | None = None
    if candidate.plate_path is not None and candidate.plate_path.is_file():
        try:
            plate_rel = candidate.plate_path.relative_to(out_dir).as_posix()
        except ValueError:
            plate_rel = candidate.plate_path.as_posix()
    return {
        "candidate_id": candidate.candidate_id,
        "cell_id": candidate.cell_id,
        "lat": round(candidate.lat, 6),
        "lon": round(candidate.lon, 6),
        "class_name": candidate.box.class_name,
        "proposer_score": float(candidate.box.score),
        "critic_arch_prob": candidate.critic_arch_prob,
        "combined_score": float(candidate.combined_score),
        "winning_hypothesis": winning,
        "evidence": bullets,
        "falsifying_check": falsifying,
        "plate": plate_rel,
        "radius_m": float(candidate.box.radius_m),
        "matched_known_name": matched_known_name,
        "matched_sensitivity": matched_sensitivity,
    }


def _geojson_feature(row: Mapping[str, object]) -> dict[str, object]:
    properties = {
        "candidate_id": row["candidate_id"],
        "cell_id": row["cell_id"],
        "class_name": row["class_name"],
        "proposer_score": row["proposer_score"],
        "critic_arch_prob": row["critic_arch_prob"],
        "combined_score": row["combined_score"],
        "winning_hypothesis": row["winning_hypothesis"],
        "evidence": row["evidence"],
        "falsifying_check": row["falsifying_check"],
        "plate": row["plate"],
    }
    return {
        "type": "Feature",
        "id": row["candidate_id"],
        "geometry": {
            "type": "Point",
            "coordinates": [row["lon"], row["lat"]],
        },
        "properties": properties,
    }


def _render_report_html(
    *,
    summary: Mapping[str, object],
    novel_rows: Sequence[Mapping[str, object]],
    known_rows: Sequence[Mapping[str, object]],
    redacted_restricted_matches: int,
) -> str:
    return render_discovery_explorer_html(
        title="Earthmark Arizona Discovery Explorer",
        summary=summary,
        novel_rows=novel_rows,
        known_rows=known_rows,
        redacted_restricted_matches=redacted_restricted_matches,
    )


def _validate_unit_interval(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        msg = f"{name} must lie in [0, 1], got {value}"
        raise ValueError(msg)


def _validate_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        msg = f"{name} must be non-negative and finite, got {value}"
        raise ValueError(msg)


def _validate_config(config: ScanConfig) -> None:
    _validate_grid_planning(
        tile_size=config.tile_size,
        stride_px=config.stride_px,
        resolution_m=config.resolution_m,
        metric_crs=config.metric_crs,
    )
    if config.hidden_dim <= 0:
        msg = f"hidden_dim must be positive, got {config.hidden_dim}"
        raise ValueError(msg)
    _validate_unit_interval("coarse_threshold", config.coarse_threshold)
    _validate_unit_interval("fine_threshold", config.fine_threshold)
    _validate_unit_interval("critic_min_prob", config.critic_min_prob)
    _validate_unit_interval("max_missing_fraction", config.max_missing_fraction)
    _validate_unit_interval("terrain_floor_weight", config.terrain_floor_weight)
    _validate_non_negative("min_support_pts_m2", config.min_support_pts_m2)
    _validate_non_negative("known_match_radius_m", config.known_match_radius_m)
    if config.max_critic_plates < 0:
        msg = f"max_critic_plates must be non-negative, got {config.max_critic_plates}"
        raise ValueError(msg)
    if config.coarse_concurrency < 1:
        msg = f"coarse_concurrency must be at least 1, got {config.coarse_concurrency}"
        raise ValueError(msg)
    if config.max_tiles is not None and config.max_tiles < 0:
        msg = f"max_tiles must be non-negative or None, got {config.max_tiles}"
        raise ValueError(msg)
    if config.critic_backend not in CRITIC_BACKENDS:
        msg = f"unsupported critic backend {config.critic_backend!r}"
        raise ValueError(msg)


def _config_summary(config: ScanConfig) -> dict[str, object]:
    return {
        "backbone": config.backbone,
        "aerial_backbone": config.aerial_backbone,
        "hidden_dim": config.hidden_dim,
        "tile_size": config.tile_size,
        "stride_px": config.stride_px,
        "resolution_m": config.resolution_m,
        "coarse_threshold": config.coarse_threshold,
        "fine_threshold": config.fine_threshold,
        "coarse_concurrency": config.coarse_concurrency,
        "critic_backend": config.critic_backend,
        "critic_min_prob": config.critic_min_prob,
        "max_tiles": config.max_tiles,
        "max_critic_plates": config.max_critic_plates,
        "known_match_radius_m": config.known_match_radius_m,
        "device": config.device,
        "tta": config.tta,
        "terrain_floor_weight": config.terrain_floor_weight,
        "min_support_pts_m2": config.min_support_pts_m2,
        "max_missing_fraction": config.max_missing_fraction,
        "metric_crs": config.metric_crs,
        "seed": config.seed,
        "ept_project": config.ept_project,
    }


def _evidence_record(candidate: _ScanCandidate) -> EvidenceRecord:
    return EvidenceRecord(
        candidate_id=candidate.candidate_id,
        site_hint=candidate.cell_id,
        lat=candidate.lat,
        lon=candidate.lon,
        radius_m=max(float(candidate.box.radius_m), 1e-3),
        proposer_score=float(candidate.box.score),
        class_name=candidate.box.class_name,
        input_hashes=dict(candidate.input_hashes),
        veto_passed=True,
        veto_reasons=list(candidate.decision.reasons),
        cross_section_summary=candidate.section.summary_dict(),
        critic_verdict=candidate.critic_verdict,
        sensitivity="public",
    )


async def _run_coarse_stage(
    *,
    config: ScanConfig,
    cells: Sequence[ScanCell],
    state: dict[str, dict[str, object]],
    state_path: Path,
    out_dir: Path,
    proposer_factory: ProposerFactory,
    fetch_tile_fn: FetchTileFn,
) -> None:
    pending = [cell for cell in cells if cell.cell_id not in state]
    if config.max_tiles is not None:
        pending = pending[: config.max_tiles]
    if not pending:
        return
    work_dir = out_dir / "_raw_cache"
    await anyio.to_thread.run_sync(_ensure_dir, work_dir)
    proposer = proposer_factory(with_aerial=False)
    fetch_semaphore = asyncio.Semaphore(config.coarse_concurrency)
    proposer_lock = asyncio.Lock()
    window = max(config.coarse_concurrency * 2, 1)
    indexed = list(enumerate(pending))
    in_flight: dict[asyncio.Task[dict[str, object]], int] = {}
    completed: dict[int, dict[str, object]] = {}
    next_schedule = 0
    next_persist = 0
    try:
        while next_persist < len(pending):
            while next_schedule < len(indexed) and len(in_flight) < window:
                index, cell = indexed[next_schedule]
                task = asyncio.create_task(
                    _scan_coarse_cell(
                        config=config,
                        cell=cell,
                        out_dir=out_dir,
                        work_dir=work_dir,
                        proposer=proposer,
                        fetch_tile_fn=fetch_tile_fn,
                        proposer_lock=proposer_lock,
                        fetch_semaphore=fetch_semaphore,
                    )
                )
                in_flight[task] = index
                next_schedule += 1
            if not in_flight:
                break
            done, _pending_tasks = await asyncio.wait(
                in_flight,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                index = in_flight.pop(task)
                completed[index] = task.result()
            while next_persist in completed:
                entry = completed.pop(next_persist)
                cell = pending[next_persist]
                append_scan_state(state_path, entry)
                state[cell.cell_id] = entry
                next_persist += 1
    finally:
        for task in in_flight:
            task.cancel()
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)
        del proposer
        _release_mps_cache()


async def _run_fine_stage(
    *,
    config: ScanConfig,
    hit_entries: Sequence[Mapping[str, object]],
    cells_by_id: Mapping[str, ScanCell],
    out_dir: Path,
    proposer_factory: ProposerFactory,
    fetch_naip_fn: FetchNaipFn,
    fetch_vectors_fn: FetchVectorsFn,
) -> list[_ScanCandidate]:
    if not hit_entries:
        return []
    corridor_vectors: tuple[Path, VetoLayers] | None = None
    bbox_wgs84 = config.bbox_wgs84
    if (
        bbox_wgs84 is not None
        and (bbox_wgs84[2] - bbox_wgs84[0]) <= CORRIDOR_PREFETCH_MAX_SPAN_DEG
        and (bbox_wgs84[3] - bbox_wgs84[1]) <= CORRIDOR_PREFETCH_MAX_SPAN_DEG
        and fetch_vectors_fn is fetch_overpass_vectors
    ):
        corridor_vectors = await _load_corridor_vectors(
            bbox_wgs84=bbox_wgs84,
            out_dir=out_dir,
            target_crs=config.metric_crs,
        )
    proposer = proposer_factory(with_aerial=True)
    candidates: list[_ScanCandidate] = []
    try:
        for entry in hit_entries:
            cell_id = entry.get("cell_id")
            if not isinstance(cell_id, str):
                continue
            cell = cells_by_id.get(cell_id)
            if cell is None:
                logger.warning("Coarse hit %s is not in the current scan grid", cell_id)
                continue
            try:
                candidates.extend(
                    await _scan_fine_cell(
                        config=config,
                        cell=cell,
                        out_dir=out_dir,
                        proposer=proposer,
                        fetch_naip_fn=fetch_naip_fn,
                        fetch_vectors_fn=fetch_vectors_fn,
                        corridor_vectors=corridor_vectors,
                    )
                )
            except SCAN_ERRORS as exc:
                logger.warning("Fine scan failed for cell %s: %s", cell_id, exc)
    finally:
        del proposer
        _release_mps_cache()
    return candidates


def _score_candidate_with_critic(
    critic: CriticLike,
    candidate: _ScanCandidate,
    *,
    min_prob: float,
) -> tuple[_ScanCandidate | None, str]:
    if candidate.plate_path is None or not candidate.plate_path.is_file():
        return None, "missing_plate"
    context = _format_candidate_context(
        section=candidate.section,
        support_pts_m2=candidate.support_pts_m2,
        lrm_max_residual_m=candidate.lrm_max_residual_m,
        mean_elevation_m=candidate.mean_elevation_m,
        curvature_std=candidate.curvature_std,
    )
    try:
        verdict_raw = critic.judge_plate(candidate.plate_path, context=context)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("Critic failed for candidate %s: %s", candidate.candidate_id, exc)
        return None, "failure"
    verdict_dict, arch_prob = _verdict_dict_and_prob(verdict_raw)
    if verdict_dict is None or arch_prob is None:
        return None, "failure"
    if arch_prob < min_prob:
        return None, "rejected"
    return (
        replace(
            candidate,
            critic_verdict=verdict_dict,
            critic_arch_prob=arch_prob,
            combined_score=float(candidate.box.score) * arch_prob,
        ),
        "accepted",
    )


def _run_critic_stage(
    *,
    config: ScanConfig,
    candidates: Sequence[_ScanCandidate],
    critic_factory: CriticFactory | None,
) -> tuple[list[_ScanCandidate], int, int, int]:
    if config.critic_backend == "none":
        return (
            [
                replace(candidate, combined_score=float(candidate.box.score))
                for candidate in candidates
            ],
            0,
            0,
            0,
        )
    if not candidates:
        return [], 0, 0, 0
    critic = critic_factory() if critic_factory is not None else _default_critic_factory(config)
    scored: list[_ScanCandidate] = []
    judged = 0
    failures = 0
    rejected = 0
    try:
        for candidate in candidates:
            scored_candidate, outcome = _score_candidate_with_critic(
                critic,
                candidate,
                min_prob=config.critic_min_prob,
            )
            if outcome in {"missing_plate", "failure"}:
                failures += 1
            elif outcome == "rejected":
                judged += 1
                rejected += 1
            elif scored_candidate is not None:
                judged += 1
                scored.append(scored_candidate)
    finally:
        del critic
        gc.collect()
    return scored, judged, failures, rejected


def _partition_known_sites(
    config: ScanConfig,
    candidates: Sequence[_ScanCandidate],
) -> tuple[list[_ScanCandidate], list[tuple[_ScanCandidate, KnownSiteMatch]], int]:
    known_sites = (
        load_known_sites(config.known_sites_path) if config.known_sites_path is not None else []
    )
    novel: list[_ScanCandidate] = []
    confirmations: list[tuple[_ScanCandidate, KnownSiteMatch]] = []
    redacted = 0
    for candidate in candidates:
        match = match_known_site(
            candidate.lat,
            candidate.lon,
            known_sites,
            config.known_match_radius_m,
        )
        if match.is_known_site and (match.matched_sensitivity or "restricted") != "public":
            redacted += 1
            continue
        if match.is_known_site:
            confirmations.append((candidate, match))
        else:
            novel.append(candidate)
    novel.sort(key=lambda item: (-item.combined_score, item.candidate_id))
    confirmations.sort(key=lambda item: (-item[0].combined_score, item[0].candidate_id))
    return novel, confirmations, redacted


def _seal_scan_evidence(
    out_dir: Path,
    novel: Sequence[_ScanCandidate],
    confirmations: Sequence[tuple[_ScanCandidate, KnownSiteMatch]],
) -> int:
    ledger = EvidenceLedger(out_dir / "evidence.jsonl")
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.touch(exist_ok=True)
    existing_ids: set[str] = set()
    if ledger.path.is_file():
        existing_ids = {record.candidate_id for record in ledger.read_all(verify=True)}
    seal_candidates = [*novel, *(candidate for candidate, _match in confirmations)]
    for candidate in sorted(seal_candidates, key=lambda item: item.candidate_id):
        if candidate.candidate_id in existing_ids:
            continue
        ledger.append(_evidence_record(candidate))
    return len(ledger.read_all(verify=True)) if ledger.path.is_file() else 0


def _write_scan_outputs(
    out_dir: Path,
    payload: Mapping[str, object],
    novel_rows: Sequence[Mapping[str, object]],
    known_rows: Sequence[Mapping[str, object]],
    redacted_restricted_matches: int,
) -> None:
    write_json(out_dir / "discoveries.json", dict(payload))
    write_json(
        out_dir / "discoveries.geojson",
        {
            "type": "FeatureCollection",
            "name": "earthmark_arizona_scan_novel",
            "features": [_geojson_feature(row) for row in novel_rows],
        },
    )
    summary_raw = payload.get("summary")
    summary: Mapping[str, object] = (
        cast("Mapping[str, object]", summary_raw) if isinstance(summary_raw, Mapping) else {}
    )
    report_summary = dict(summary)
    config_raw = payload.get("config")
    if isinstance(config_raw, Mapping):
        config_map = cast("Mapping[str, object]", config_raw)
        for key in ("stride_px", "resolution_m"):
            if key not in report_summary and key in config_map:
                report_summary[key] = config_map[key]
    report_html = _render_report_html(
        summary=report_summary,
        novel_rows=novel_rows,
        known_rows=known_rows,
        redacted_restricted_matches=redacted_restricted_matches,
    )
    (out_dir / "report.html").write_text(report_html, encoding="utf-8")


def _select_hit_entries(
    state: Mapping[str, Mapping[str, object]],
    *,
    max_critic_plates: int,
) -> list[dict[str, object]]:
    hits = [dict(entry) for entry in state.values() if entry.get("status") == "coarse_hit"]

    def sort_key(entry: Mapping[str, object]) -> tuple[float, str]:
        raw_prob = entry.get("coarse_max_prob")
        probability = (
            float(raw_prob)
            if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool)
            else 0.0
        )
        return (-probability, str(entry.get("cell_id", "")))

    hits.sort(key=sort_key)
    return hits[:max_critic_plates]


async def run_arizona_scan(
    config: ScanConfig,
    *,
    fetch_tile_fn: FetchTileFn | None = None,
    fetch_naip_fn: FetchNaipFn | None = None,
    fetch_vectors_fn: FetchVectorsFn | None = None,
    critic_factory: CriticFactory | None = None,
    proposer_factory: ProposerFactory | None = None,
    ept_index: _EptIndex | None = None,
) -> dict[str, object]:
    """Run the resumable coarse-to-fine Arizona EPT discovery scan."""
    _validate_config(config)
    out_dir = Path(config.out_dir)
    await anyio.to_thread.run_sync(_ensure_dir, out_dir)
    state_path = out_dir / SCAN_STATE_FILENAME
    resolved_fetch_tile: FetchTileFn = fetch_tile_fn or _fetch_ept_dfm
    resolved_fetch_naip: FetchNaipFn = fetch_naip_fn or fetch_naip_rgba
    resolved_fetch_vectors: FetchVectorsFn = fetch_vectors_fn or fetch_overpass_vectors
    resolved_proposer_factory = proposer_factory or _default_proposer_factory(config)

    resolved_ept_index = ept_index
    if resolved_ept_index is None:
        cache_path = config.ept_cache_path or (out_dir / "_ept_resources.geojson")
        resolved_ept_index = await anyio.to_thread.run_sync(load_ept_index, cache_path)

    cells = plan_scan_grid(
        bbox_wgs84=config.bbox_wgs84,
        ept_index=resolved_ept_index,
        ept_project=config.ept_project,
        tile_size=config.tile_size,
        stride_px=config.stride_px,
        resolution_m=config.resolution_m,
        metric_crs=config.metric_crs,
    )
    cells_by_id = {cell.cell_id: cell for cell in cells}
    state = load_scan_state(state_path)
    await _run_coarse_stage(
        config=config,
        cells=cells,
        state=state,
        state_path=state_path,
        out_dir=out_dir,
        proposer_factory=resolved_proposer_factory,
        fetch_tile_fn=resolved_fetch_tile,
    )
    hit_entries = _select_hit_entries(state, max_critic_plates=config.max_critic_plates)
    fine_candidates = await _run_fine_stage(
        config=config,
        hit_entries=hit_entries,
        cells_by_id=cells_by_id,
        out_dir=out_dir,
        proposer_factory=resolved_proposer_factory,
        fetch_naip_fn=resolved_fetch_naip,
        fetch_vectors_fn=resolved_fetch_vectors,
    )
    scored_candidates, critic_judged, critic_failures, critic_rejected = _run_critic_stage(
        config=config,
        candidates=fine_candidates,
        critic_factory=critic_factory,
    )
    novel_candidates, known_confirmations, redacted = _partition_known_sites(
        config,
        scored_candidates,
    )
    evidence_records = await anyio.to_thread.run_sync(
        _seal_scan_evidence,
        out_dir,
        novel_candidates,
        known_confirmations,
    )
    novel_rows = [_candidate_row(candidate, out_dir=out_dir) for candidate in novel_candidates]
    known_rows = [
        _candidate_row(
            candidate,
            out_dir=out_dir,
            matched_known_name=match.matched_known_name,
            matched_sensitivity=match.matched_sensitivity,
        )
        for candidate, match in known_confirmations
    ]
    status_counts = dict.fromkeys(sorted(SCAN_STATUS_VALUES), 0)
    for entry in state.values():
        status = entry.get("status")
        if isinstance(status, str) and status in status_counts:
            status_counts[status] += 1
    summary: dict[str, object] = {
        "n_cells_planned": len(cells),
        "n_cells_in_state": len(state),
        "status_counts": status_counts,
        "n_coarse_hits": status_counts["coarse_hit"],
        "n_fine_hits_considered": len(hit_entries),
        "n_veto_passed": len(fine_candidates),
        "n_critic_judged": critic_judged,
        "n_critic_failures": critic_failures,
        "n_critic_rejected": critic_rejected,
        "n_novel_candidates": len(novel_candidates),
        "n_known_confirmations": len(known_confirmations),
        "redacted_restricted_matches": redacted,
        "n_evidence_records": evidence_records,
    }
    payload: dict[str, object] = {
        "schema": SCAN_SCHEMA,
        "config": _config_summary(config),
        "summary": summary,
        "novel_candidates": novel_rows,
        "known_confirmations": known_rows,
        "redacted_restricted_matches": redacted,
    }
    await anyio.to_thread.run_sync(
        _write_scan_outputs,
        out_dir,
        payload,
        novel_rows,
        known_rows,
        redacted,
    )
    return payload
