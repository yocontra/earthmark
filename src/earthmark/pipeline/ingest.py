"""Real-data ingestion for US Southwest sites: clustering, rasters, masks, manifests."""

from __future__ import annotations

import asyncio
import logging
import math
import shutil
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import anyio
import httpx
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from shapely import STRtree
from shapely.errors import GEOSException
from shapely.geometry import Point, Polygon, box, mapping, shape
from shapely.ops import unary_union

from earthmark.arrays import fill_nonfinite_nearest
from earthmark.config import ROOT, AoiRole, AoiSpec, RegionConfig, load_region_config
from earthmark.constants import USER_AGENT
from earthmark.jsonio import read_json, write_json
from earthmark.models.proposer import CLASS_NAMES
from earthmark.models.train import SiteTileSample, assert_site_disjoint
from earthmark.sources import (
    US3DEP,
    VEHICULAR_HIGHWAY_TYPES,
    DemTile,
    LidarTile,
    SourceError,
    build_overpass_query,
    enforce_cache_budget,
    fetch_naip_rgba,
    load_preserved_southwest_labels,
)
from earthmark.sources.vectors import is_archaeological_building_tags
from earthmark.terrain import (
    build_pdal_dfm_pipeline,
    derive_fixed_metric_stack,
    run_pdal_pipeline,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import geopandas
    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

type SourceMode = Literal["ql1_ept_dfm", "ql1_laz_dfm", "dem_1m_cog"]
type Bounds32612 = tuple[float, float, float, float]

CLUSTER_MERGE_RADIUS_M: Final = 2000.0
LEAKAGE_MARGIN_M: Final = 2000.0
LOCALIZED_CLUSTER_MAX_AREA_M2: Final = 7500.0
DEFAULT_TILE_SIZE: Final = 256
DEFAULT_RESOLUTION_M: Final = 0.5
FALLBACK_DISK_RADIUS_M: Final = 15.0
KNOWN_SITE_POSITIVE_TYPES: Final[frozenset[str]] = frozenset(
    {
        "archaeological_site",
        "pueblo_room_block",
        "hilltop_fort_or_wall",
        "settlement",
        "ruins",
        "fortification",
        "site",
        "district",
        "label_cluster",
    }
)
KNOWN_SITE_HARD_NEG_TYPES: Final[frozenset[str]] = frozenset({"building"})
KNOWN_SITE_DISK_RADIUS_M: Final = 20.0
KNOWN_SITE_DEDUP_RADIUS_M: Final = 250.0
KNOWN_SITE_HARD_NEG_MIN_SEPARATION_M: Final = 1_000.0
BACKGROUND_OFFSET_M: Final = 800.0
OVERPASS_URLS: Final = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
EPT_RESOURCES_URL: Final = (
    "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
)
EPT_S3_BASE_URL: Final = "https://s3-us-west-2.amazonaws.com"
EPT_RESOURCES_TIMEOUT_S: Final = 30.0
EPT_PDAL_TIMEOUT_S: Final = 60.0
EPT_MIN_VALID_FRACTION: Final = 0.5
OVERPASS_TIMEOUT_S: Final = 30.0
OVERPASS_MIRROR_FAIL_THRESHOLD: Final = 2
OVERPASS_MIRROR_COOLDOWN_S: Final = 300.0
NAIP_TIMEOUT_S: Final = 30.0
VETO_LAYER_NAMES: Final = ("roads", "buildings", "water", "powerlines", "mines")
PDAL_BOUNDS_PAD_M: Final = 8.0

_OVERPASS_MIRROR_FAILURES: dict[str, int] = {}
_OVERPASS_MIRROR_COOLDOWNS: dict[str, float] = {}

_ENCLOSURE_CLASS: Final = CLASS_NAMES.index("enclosure")
_COMPOUND_CLASS: Final = CLASS_NAMES.index("compound")
_MOUND_CLASS: Final = CLASS_NAMES.index("mound")
_LINEAR_CLASS: Final = CLASS_NAMES.index("linear_earthwork")

_BACKGROUND_OFFSETS_M: Final = (
    (BACKGROUND_OFFSET_M, 0.0),
    (0.0, BACKGROUND_OFFSET_M),
    (-BACKGROUND_OFFSET_M, 0.0),
    (0.0, -BACKGROUND_OFFSET_M),
)


@dataclass(frozen=True, slots=True)
class SiteCluster:
    """Connected cluster of preserved archaeological polygons in the metric CRS."""

    cluster_id: str
    geometry: BaseGeometry
    polygons: tuple[BaseGeometry, ...]
    center_32612: tuple[float, float]
    lat: float
    lon: float
    total_area_m2: float


@dataclass(frozen=True, slots=True)
class SitePlan:
    """One tile site selected for ingestion."""

    site_id: str
    role: str
    lat: float
    lon: float
    center_32612: tuple[float, float]
    is_positive: bool
    sensitivity: str
    named_aoi: bool
    source_polygons: tuple[BaseGeometry, ...] | None = None
    fallback_radius_m: float | None = None


@dataclass(frozen=True, slots=True)
class SiteReference:
    """Reference feature localized within a site tile."""

    item_id: str
    site_id: str
    lat: float
    lon: float
    radius_m: float
    bbox_px: tuple[float, float, float, float]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable mapping."""
        return {
            "item_id": self.item_id,
            "site_id": self.site_id,
            "lat": self.lat,
            "lon": self.lon,
            "radius_m": self.radius_m,
            "bbox_px": list(self.bbox_px),
        }


@dataclass(frozen=True, slots=True)
class _LabelPolygon:
    geometry: BaseGeometry
    lat: float
    lon: float


@dataclass(frozen=True, slots=True)
class _ProcessedSite:
    entry: dict[str, object]
    sample: SiteTileSample
    split: str
    source_mode: SourceMode
    naip_hit: bool
    overpass_hit: bool


@dataclass(frozen=True, slots=True)
class _TileRasters:
    dem: NDArray[np.float64]
    support: NDArray[np.float32]
    source_mode: SourceMode


@dataclass(frozen=True, slots=True)
class _EptIndex:
    urls: tuple[str, ...]
    tree: STRtree


def _default_labels_path() -> Path:
    relative = Path("data_v2/preserved_v1_labels/labels_arch.geojson")
    for candidate in (Path.cwd() / relative, ROOT / relative):
        if candidate.is_file():
            return candidate
    msg = f"preserved labels not found at {relative} under cwd or repository root"
    raise FileNotFoundError(msg)


def _make_transformers(metric_crs: str) -> tuple[Transformer, Transformer]:
    to_metric = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
    return to_metric, to_wgs84


def _aoi_center(aoi: AoiSpec) -> tuple[float, float]:
    if aoi.center is not None:
        return (float(aoi.center[0]), float(aoi.center[1]))
    if aoi.bbox is None:
        msg = "AOI defines neither center nor bbox"
        raise ValueError(msg)
    lon_min, lat_min, lon_max, lat_max = aoi.bbox
    return ((lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0)


def _aoi_metric_geometry(aoi: AoiSpec, to_metric: Transformer) -> BaseGeometry:
    lat, lon = _aoi_center(aoi)
    x, y = to_metric.transform(lon, lat)
    if aoi.center is not None:
        return cast("BaseGeometry", Point(float(x), float(y)).buffer(float(aoi.buffer_m)))
    if aoi.bbox is None:
        msg = "AOI defines neither center nor bbox"
        raise ValueError(msg)
    lon_min, lat_min, lon_max, lat_max = aoi.bbox
    xs, ys = to_metric.transform(
        [lon_min, lon_max, lon_min, lon_max],
        [lat_min, lat_min, lat_max, lat_max],
    )
    return cast(
        "BaseGeometry",
        box(float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))),
    )


def split_leakage_polygons(
    polygons: Sequence[BaseGeometry],
    exclusion_geometries: Sequence[BaseGeometry],
    *,
    radius_m: float = LEAKAGE_MARGIN_M,
) -> tuple[list[BaseGeometry], list[BaseGeometry]]:
    """Split polygons into leakage-safe and excluded sets by metric AOI distance."""
    if radius_m < 0.0:
        msg = f"radius_m must be non-negative, got {radius_m}"
        raise ValueError(msg)
    kept: list[BaseGeometry] = []
    excluded: list[BaseGeometry] = []
    for polygon in polygons:
        if polygon.is_empty:
            continue
        if any(polygon.distance(aoi) <= radius_m for aoi in exclusion_geometries):
            excluded.append(polygon)
        else:
            kept.append(polygon)
    return kept, excluded


def is_within_leakage_radius(
    geometry: BaseGeometry,
    exclusion_geometries: Sequence[BaseGeometry],
    *,
    radius_m: float = LEAKAGE_MARGIN_M,
) -> bool:
    """Return True when ``geometry`` lies within ``radius_m`` of any exclusion AOI."""
    return any(geometry.distance(aoi) <= radius_m for aoi in exclusion_geometries)


def _find_root(parent: list[int], index: int) -> int:
    root = index
    while parent[root] != root:
        root = int(parent[root])
    while parent[index] != index:
        next_index = int(parent[index])
        parent[index] = root
        index = next_index
    return root


def _connected_polygon_groups(
    polygons: Sequence[BaseGeometry],
    *,
    merge_radius_m: float,
) -> list[list[BaseGeometry]]:
    count = len(polygons)
    if count == 0:
        return []
    parent: list[int] = list(range(count))
    tree = STRtree(polygons)
    for index, polygon in enumerate(polygons):
        query_geometry = polygon.buffer(merge_radius_m)
        neighbors = cast("Sequence[object]", tree.query(query_geometry, predicate="intersects"))
        for neighbor in neighbors:
            neighbor_index = int(cast("int", neighbor))
            if neighbor_index <= index:
                continue
            root_first = _find_root(parent, index)
            root_second = _find_root(parent, neighbor_index)
            if root_first != root_second:
                parent[root_second] = root_first
    groups: dict[int, list[BaseGeometry]] = {}
    for index, polygon in enumerate(polygons):
        groups.setdefault(_find_root(parent, index), []).append(polygon)
    return list(groups.values())


def _cluster_polygons(
    polygons: Sequence[BaseGeometry],
    *,
    merge_radius_m: float,
    to_wgs84: Transformer,
) -> list[SiteCluster]:
    groups = _connected_polygon_groups(polygons, merge_radius_m=merge_radius_m)
    clusters: list[SiteCluster] = []
    for members in groups:
        merged = unary_union(members)
        representative = merged.representative_point()
        lon, lat = to_wgs84.transform(float(representative.x), float(representative.y))
        clusters.append(
            SiteCluster(
                cluster_id="",
                geometry=merged,
                polygons=tuple(members),
                center_32612=(float(representative.x), float(representative.y)),
                lat=float(lat),
                lon=float(lon),
                total_area_m2=float(sum(polygon.area for polygon in members)),
            )
        )
    clusters.sort(
        key=lambda cluster: (
            0 if cluster.total_area_m2 <= LOCALIZED_CLUSTER_MAX_AREA_M2 else 1,
            -cluster.total_area_m2,
            cluster.center_32612[0],
            cluster.center_32612[1],
        )
    )
    return [
        SiteCluster(
            cluster_id=f"arch_cluster_{index:04d}",
            geometry=cluster.geometry,
            polygons=cluster.polygons,
            center_32612=cluster.center_32612,
            lat=cluster.lat,
            lon=cluster.lon,
            total_area_m2=cluster.total_area_m2,
        )
        for index, cluster in enumerate(clusters)
    ]


def cluster_label_polygons(
    labels: geopandas.GeoDataFrame,
    *,
    metric_crs: str = "EPSG:32612",
    merge_radius_m: float = CLUSTER_MERGE_RADIUS_M,
    exclusion_geometries: Sequence[BaseGeometry] = (),
    exclusion_radius_m: float = LEAKAGE_MARGIN_M,
) -> tuple[list[SiteCluster], int]:
    """Cluster label polygons in metric CRS, excluding leakage near held-out AOIs.

    Returns ``(clusters, excluded_polygon_count)`` where every excluded polygon
    lies within ``exclusion_radius_m`` of a supplied exclusion AOI geometry.
    """
    if merge_radius_m <= 0.0 or not math.isfinite(merge_radius_m):
        msg = f"merge_radius_m must be positive and finite, got {merge_radius_m}"
        raise ValueError(msg)
    metric_labels = labels.to_crs(metric_crs)
    raw_polygons: list[BaseGeometry] = []
    for geometry in metric_labels.geometry:
        if geometry is None or geometry.is_empty:
            continue
        raw_polygons.append(cast("BaseGeometry", geometry))
    safe_polygons, excluded_polygons = split_leakage_polygons(
        raw_polygons,
        exclusion_geometries,
        radius_m=exclusion_radius_m,
    )
    _to_metric, to_wgs84 = _make_transformers(metric_crs)
    clusters = _cluster_polygons(
        safe_polygons,
        merge_radius_m=merge_radius_m,
        to_wgs84=to_wgs84,
    )
    return clusters, len(excluded_polygons)


def _label_polygons(labels: geopandas.GeoDataFrame, *, metric_crs: str) -> list[_LabelPolygon]:
    metric_labels = labels.to_crs(metric_crs)
    _to_metric, to_wgs84 = _make_transformers(metric_crs)
    has_lat = "lat" in metric_labels.columns
    has_lon = "lon" in metric_labels.columns
    records: list[_LabelPolygon] = []
    for row_index, geometry in enumerate(metric_labels.geometry):
        if geometry is None or geometry.is_empty:
            continue
        lat = math.nan
        lon = math.nan
        if has_lat and has_lon:
            lat = float(metric_labels.iloc[row_index]["lat"])
            lon = float(metric_labels.iloc[row_index]["lon"])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            centroid = cast("BaseGeometry", geometry).centroid
            lon, lat = to_wgs84.transform(float(centroid.x), float(centroid.y))
        records.append(
            _LabelPolygon(
                geometry=cast("BaseGeometry", geometry),
                lat=float(lat),
                lon=float(lon),
            )
        )
    return records


def _bounds_wgs84(
    bounds_32612: Bounds32612, to_wgs84: Transformer
) -> tuple[float, float, float, float]:
    min_x, min_y, max_x, max_y = bounds_32612
    xs = [min_x, max_x, min_x, max_x, (min_x + max_x) / 2.0, (min_x + max_x) / 2.0]
    ys = [min_y, min_y, max_y, max_y, min_y, max_y]
    lons, lats = to_wgs84.transform(xs, ys)
    return (float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))


def _tile_bounds(
    center_32612: tuple[float, float],
    *,
    tile_size: int,
    resolution_m: float,
) -> Bounds32612:
    half = tile_size * resolution_m / 2.0
    center_x, center_y = center_32612
    return (center_x - half, center_y - half, center_x + half, center_y + half)


def _tile_transform(bounds: Bounds32612, tile_size: int) -> Affine:
    return transform_from_bounds(*bounds, tile_size, tile_size)


def _geometry_bbox_px(
    geometry: BaseGeometry,
    bounds: Bounds32612,
    *,
    tile_size: int,
    resolution_m: float,
) -> tuple[float, float, float, float]:
    min_x, _min_y, _max_x, max_y = bounds
    geom_min_x, geom_min_y, geom_max_x, geom_max_y = geometry.bounds
    x_min = (geom_min_x - min_x) / resolution_m
    x_max = (geom_max_x - min_x) / resolution_m
    y_min = (max_y - geom_max_y) / resolution_m
    y_max = (max_y - geom_min_y) / resolution_m
    clamped = (
        float(np.clip(x_min, 0.0, float(tile_size))),
        float(np.clip(y_min, 0.0, float(tile_size))),
        float(np.clip(x_max, 0.0, float(tile_size))),
        float(np.clip(y_max, 0.0, float(tile_size))),
    )
    if clamped[2] <= clamped[0]:
        clamped = (clamped[0], clamped[1], min(clamped[0] + 1.0, float(tile_size)), clamped[3])
    if clamped[3] <= clamped[1]:
        clamped = (clamped[0], clamped[1], clamped[2], min(clamped[1] + 1.0, float(tile_size)))
    return clamped


def _classify_polygon(geometry: BaseGeometry) -> int:
    area = float(geometry.area)
    perimeter = float(geometry.length)
    circularity = 0.0
    if perimeter > 0.0:
        circularity = min(1.0, 4.0 * math.pi * area / (perimeter * perimeter))
    aspect = 1.0
    rectangle = geometry.minimum_rotated_rectangle
    if isinstance(rectangle, Polygon):
        coordinates = list(rectangle.exterior.coords)
        edges = [
            math.hypot(
                coordinates[index + 1][0] - coordinates[index][0],
                coordinates[index + 1][1] - coordinates[index][1],
            )
            for index in range(max(0, len(coordinates) - 2))
        ]
        if len(edges) >= 2:
            long_edge = max(edges[:2])
            short_edge = max(min(edges[:2]), 1e-9)
            aspect = long_edge / short_edge
    if aspect >= 4.0:
        return _LINEAR_CLASS
    if circularity >= 0.72:
        return _ENCLOSURE_CLASS
    if area < 150.0:
        return _MOUND_CLASS
    return _COMPOUND_CLASS


def _rasterize_masks(
    polygons: Sequence[BaseGeometry],
    bounds: Bounds32612,
    *,
    tile_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    shapes: list[tuple[dict[str, object], int]] = []
    for polygon in polygons:
        if polygon.is_empty:
            continue
        class_index = _classify_polygon(polygon)
        shapes.append((cast("dict[str, object]", mapping(polygon)), class_index))
    if not shapes:
        return (
            np.zeros((tile_size, tile_size), dtype=np.float32),
            np.zeros((tile_size, tile_size), dtype=np.int64),
        )
    grid = _tile_transform(bounds, tile_size)
    raw = rasterize(
        cast("Any", shapes),
        out_shape=(tile_size, tile_size),
        transform=grid,
        fill=0,
        dtype="int64",
    )
    class_mask = np.asarray(raw, dtype=np.int64)
    fg_mask = (class_mask > 0).astype(np.float32)
    return fg_mask, class_mask


def _site_masks_and_references(
    site: SitePlan,
    *,
    bounds: Bounds32612,
    tile_size: int,
    resolution_m: float,
    label_polygons: Sequence[_LabelPolygon],
    label_tree: STRtree,
    to_wgs84: Transformer,
) -> tuple[NDArray[np.float32], NDArray[np.int64], list[SiteReference]]:
    zeros_fg = np.zeros((tile_size, tile_size), dtype=np.float32)
    zeros_class = np.zeros((tile_size, tile_size), dtype=np.int64)
    if not site.is_positive:
        return zeros_fg, zeros_class, []
    min_x, min_y, max_x, max_y = bounds
    tile_box = box(min_x, min_y, max_x, max_y)
    selected: list[_LabelPolygon] = []
    if site.source_polygons is not None:
        for polygon in site.source_polygons:
            if polygon.intersects(tile_box):
                centroid = polygon.centroid
                lon, lat = to_wgs84.transform(float(centroid.x), float(centroid.y))
                selected.append(_LabelPolygon(geometry=polygon, lat=float(lat), lon=float(lon)))
    else:
        indices = cast(
            "Sequence[object]",
            label_tree.query(tile_box, predicate="intersects"),
        )
        selected = [label_polygons[int(cast("int", index))] for index in indices]
    if not selected:
        if not site.named_aoi:
            return zeros_fg, zeros_class, []
        center_x, center_y = site.center_32612
        fallback_radius_m = (
            site.fallback_radius_m if site.fallback_radius_m is not None else FALLBACK_DISK_RADIUS_M
        )
        disk = Point(center_x, center_y).buffer(fallback_radius_m)
        fg_mask, class_mask = _rasterize_masks(
            [disk],
            bounds,
            tile_size=tile_size,
        )
        reference = SiteReference(
            item_id=f"{site.site_id}_ref_00",
            site_id=site.site_id,
            lat=site.lat,
            lon=site.lon,
            radius_m=fallback_radius_m,
            bbox_px=_geometry_bbox_px(
                disk,
                bounds,
                tile_size=tile_size,
                resolution_m=resolution_m,
            ),
        )
        return fg_mask, class_mask, [reference]
    polygons = [record.geometry for record in selected]
    fg_mask, class_mask = _rasterize_masks(
        polygons,
        bounds,
        tile_size=tile_size,
    )
    references: list[SiteReference] = []
    for index, record in enumerate(selected):
        area = max(float(record.geometry.area), 1.0)
        radius_m = max(math.sqrt(area / math.pi), 2.0 * resolution_m)
        references.append(
            SiteReference(
                item_id=f"{site.site_id}_ref_{index:02d}",
                site_id=site.site_id,
                lat=record.lat,
                lon=record.lon,
                radius_m=radius_m,
                bbox_px=_geometry_bbox_px(
                    record.geometry,
                    bounds,
                    tile_size=tile_size,
                    resolution_m=resolution_m,
                ),
            )
        )
    return fg_mask, class_mask, references


def _fill_residual_nans(
    array: NDArray[np.float64],
    *,
    max_missing_fraction: float = 0.5,
) -> NDArray[np.float64]:
    return fill_nonfinite_nearest(
        array,
        max_missing_fraction=max_missing_fraction,
        context="raster window",
    )


def _reproject_raster_to_grid(
    raster_path: Path,
    bounds: Bounds32612,
    *,
    metric_crs: str,
    tile_size: int,
    resampling: Resampling,
    band: int = 1,
) -> NDArray[np.float64]:
    destination_transform = _tile_transform(bounds, tile_size)
    with rasterio.open(raster_path) as source:
        raw = np.asarray(source.read(band), dtype=np.float64)
        nodata = source.nodata
        source_crs = source.crs or rasterio.crs.CRS.from_string(metric_crs)
        source_transform = source.transform
    if nodata is not None and math.isfinite(float(nodata)):
        raw[np.isclose(raw, float(nodata), rtol=0.0, atol=0.0)] = np.nan
    destination = np.full((tile_size, tile_size), np.nan, dtype=np.float64)
    reproject(
        source=raw,
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=destination_transform,
        dst_crs=rasterio.crs.CRS.from_string(metric_crs),
        resampling=resampling,
        src_nodata=np.nan if bool(np.isnan(raw).any()) else None,
        dst_nodata=np.nan,
    )
    return destination


def _load_cog_window(
    url: str,
    *,
    bounds: Bounds32612,
    metric_crs: str,
    tile_size: int,
) -> NDArray[np.float64]:
    min_x, min_y, max_x, max_y = bounds
    destination_transform = _tile_transform(bounds, tile_size)
    vsi_url = url if url.startswith("/vsicurl/") else f"/vsicurl/{url}"
    with rasterio.open(vsi_url) as source:
        source_crs = source.crs or rasterio.crs.CRS.from_string("EPSG:4326")
        source_bounds = transform_bounds(
            rasterio.crs.CRS.from_string(metric_crs),
            source_crs,
            min_x,
            min_y,
            max_x,
            max_y,
            densify_pts=21,
        )
        left, bottom, right, top = source_bounds
        pad_x = abs(float(source.transform.a)) * 4.0
        pad_y = abs(float(source.transform.e)) * 4.0
        read_window = (
            window_from_bounds(
                left - pad_x,
                bottom - pad_y,
                right + pad_x,
                top + pad_y,
                transform=source.transform,
            )
            .round_offsets()
            .round_lengths()
        )
        fill_value = np.nan if source.nodata is None else float(source.nodata)
        raw = np.asarray(
            source.read(1, window=read_window, boundless=True, fill_value=fill_value),
            dtype=np.float64,
        )
        nodata = source.nodata
        window_transform = source.window_transform(read_window)
    if nodata is not None and math.isfinite(float(nodata)):
        raw[np.isclose(raw, float(nodata), rtol=0.0, atol=0.0)] = np.nan
    destination = np.full((tile_size, tile_size), np.nan, dtype=np.float64)
    reproject(
        source=raw,
        destination=destination,
        src_transform=window_transform,
        src_crs=source_crs,
        dst_transform=destination_transform,
        dst_crs=rasterio.crs.CRS.from_string(metric_crs),
        resampling=Resampling.bilinear,
        src_nodata=np.nan if bool(np.isnan(raw).any()) else None,
        dst_nodata=np.nan,
    )
    return _fill_residual_nans(destination)


def _bbox_overlap_area(first: Sequence[float], second: Sequence[float]) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return float(width * height)


def _sort_tiles_by_overlap[T: (DemTile, LidarTile)](
    tiles: Sequence[T],
    bbox_wgs84: tuple[float, float, float, float],
) -> list[T]:
    return sorted(
        tiles,
        key=lambda tile: (
            -_bbox_overlap_area(tile.bbox, bbox_wgs84),
            tile.tile_id,
        ),
    )


def _run_pdal_sync(pipeline: Mapping[str, Any]) -> str:
    return run_pdal_pipeline(pipeline, timeout_s=300.0)


def _unlink_files(paths: Sequence[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def _remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _empty_ept_index() -> _EptIndex:
    return _EptIndex(urls=(), tree=STRtree([]))


def _normalize_ept_url(raw_url: str) -> str | None:
    candidate = raw_url.strip()
    if not candidate:
        return None
    if candidate.startswith("s3://"):
        candidate = f"{EPT_S3_BASE_URL}/{candidate.removeprefix('s3://')}"
    elif "://" not in candidate:
        candidate = f"{EPT_S3_BASE_URL}/{candidate.lstrip('/')}"
    candidate = candidate.rstrip("/")
    if not candidate.endswith("/ept.json"):
        candidate = f"{candidate}/ept.json"
    if not candidate.startswith(("http://", "https://")):
        return None
    return candidate


def _ept_url_from_name(raw_name: str) -> str | None:
    candidate = raw_name.strip()
    if not candidate:
        return None
    if "://" not in candidate:
        relative = candidate.removeprefix("usgs-lidar-public/").lstrip("/")
        candidate = f"usgs-lidar-public/{relative}"
    return _normalize_ept_url(candidate)


def _parse_ept_resources(payload: object) -> _EptIndex:
    if not isinstance(payload, dict):
        return _empty_ept_index()
    features = cast("dict[str, object]", payload).get("features")
    if not isinstance(features, list):
        return _empty_ept_index()
    urls: list[str] = []
    geometries: list[BaseGeometry] = []
    for raw_feature in cast("list[object]", features):
        if not isinstance(raw_feature, dict):
            continue
        feature = cast("dict[str, object]", raw_feature)
        raw_geometry = feature.get("geometry")
        if not isinstance(raw_geometry, dict):
            continue
        try:
            geometry = cast("BaseGeometry", shape(cast("Any", raw_geometry)))
        except GEOSException, TypeError, ValueError, AttributeError:
            continue
        if geometry.is_empty:
            continue
        properties = feature.get("properties")
        props = cast("dict[str, object]", properties) if isinstance(properties, dict) else {}
        raw_url = props.get("url")
        ept_url = _normalize_ept_url(raw_url) if isinstance(raw_url, str) else None
        if ept_url is None:
            raw_name = props.get("name")
            ept_url = _ept_url_from_name(raw_name) if isinstance(raw_name, str) else None
        if ept_url is None:
            continue
        urls.append(ept_url)
        geometries.append(geometry)
    return _EptIndex(urls=tuple(urls), tree=STRtree(geometries))


def load_ept_index(cache_path: Path) -> _EptIndex:
    """Load the Hobu/USGS EPT boundary index, caching the GeoJSON on disk."""
    if not cache_path.is_file():
        try:
            with httpx.Client(
                timeout=EPT_RESOURCES_TIMEOUT_S,
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
            ) as client:
                response = client.get(EPT_RESOURCES_URL)
                response.raise_for_status()
            _ensure_dir(cache_path.parent)
            cache_path.write_bytes(response.content)
        except (httpx.HTTPError, OSError) as exc:
            logger.warning(
                "EPT resources index unavailable at %s: %s; continuing without EPT",
                EPT_RESOURCES_URL,
                exc,
            )
            return _empty_ept_index()
    try:
        payload = read_json(cache_path)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to parse EPT resources cache %s: %s", cache_path, exc)
        return _empty_ept_index()
    return _parse_ept_resources(payload)


def find_matching_ept_urls(
    ept_index: _EptIndex,
    bbox_wgs84: tuple[float, float, float, float],
) -> list[str]:
    """Return EPT URLs whose boundary intersects the WGS84 bounding box."""
    if not ept_index.urls:
        return []
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    query_geometry = box(min_lon, min_lat, max_lon, max_lat)
    candidate_indices = cast("Sequence[object]", ept_index.tree.query(query_geometry))
    geometries = cast("Sequence[BaseGeometry]", ept_index.tree.geometries)
    ranked: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    for raw_index in candidate_indices:
        index = int(cast("int", raw_index))
        if index >= len(ept_index.urls) or index >= len(geometries):
            continue
        geometry = geometries[index]
        if not geometry.intersects(query_geometry):
            continue
        url = ept_index.urls[index]
        if url in seen:
            continue
        seen.add(url)
        overlap = float(geometry.intersection(query_geometry).area)
        ranked.append((overlap, index, url))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [url for _overlap, _index, url in ranked]


def _known_site_lat_lon(entry: object) -> tuple[float, float] | None:
    if not isinstance(entry, dict):
        return None
    record = cast("dict[str, object]", entry)
    raw_lat = record.get("lat")
    raw_lon = record.get("lon")
    if isinstance(raw_lat, bool) or isinstance(raw_lon, bool):
        return None
    if not isinstance(raw_lat, (int, float)) or not isinstance(raw_lon, (int, float)):
        return None
    lat = float(raw_lat)
    lon = float(raw_lon)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    return lat, lon


type _KnownSiteCandidate = tuple[dict[str, object], str, float, float, float, float, Point]


def _known_site_candidates(
    payload: Sequence[object],
    *,
    region: RegionConfig,
    ept_index: _EptIndex,
    excluded_geometries: Sequence[BaseGeometry],
    min_separation_m: float,
    to_metric: Transformer,
) -> list[_KnownSiteCandidate]:
    lon_min, lat_min, lon_max, lat_max = region.bounds
    candidates: list[_KnownSiteCandidate] = []
    for raw_entry in payload:
        lat_lon = _known_site_lat_lon(raw_entry)
        if lat_lon is None:
            continue
        lat, lon = lat_lon
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            continue
        entry = cast("dict[str, object]", raw_entry)
        x, y = to_metric.transform(lon, lat)
        center_x = float(x)
        center_y = float(y)
        point = Point(center_x, center_y)
        if any(point.distance(geometry) < min_separation_m for geometry in excluded_geometries):
            continue
        coverage_bbox = (lon - 0.002, lat - 0.002, lon + 0.002, lat + 0.002)
        if not find_matching_ept_urls(ept_index, coverage_bbox):
            continue
        site_type = str(entry.get("type", "")).strip().lower()
        candidates.append((entry, site_type, lat, lon, center_x, center_y, point))
    return candidates


def _known_site_positives(
    candidates: Sequence[_KnownSiteCandidate],
    *,
    max_positives: int,
) -> tuple[list[SitePlan], list[Point]]:
    positives: list[SitePlan] = []
    positive_points: list[Point] = []
    for entry, site_type, lat, lon, center_x, center_y, point in candidates:
        if site_type not in KNOWN_SITE_POSITIVE_TYPES:
            continue
        if len(positives) >= max(0, max_positives):
            continue
        if any(point.distance(other) < KNOWN_SITE_DEDUP_RADIUS_M for other in positive_points):
            continue
        sensitivity = "public" if entry.get("sensitivity") == "public" else "restricted"
        positives.append(
            SitePlan(
                site_id=f"ks_pos_{len(positives) + 1:04d}",
                role="train",
                lat=lat,
                lon=lon,
                center_32612=(center_x, center_y),
                is_positive=True,
                sensitivity=sensitivity,
                named_aoi=True,
                source_polygons=None,
                fallback_radius_m=KNOWN_SITE_DISK_RADIUS_M,
            )
        )
        positive_points.append(point)
    return positives, positive_points


def _known_site_hard_negatives(
    candidates: Sequence[_KnownSiteCandidate],
    *,
    positive_points: Sequence[Point],
    max_hard_neg_buildings: int,
) -> list[SitePlan]:
    hard_negatives: list[SitePlan] = []
    hard_negative_points: list[Point] = []
    for _entry, site_type, lat, lon, center_x, center_y, point in candidates:
        if site_type not in KNOWN_SITE_HARD_NEG_TYPES:
            continue
        if len(hard_negatives) >= max(0, max_hard_neg_buildings):
            continue
        if any(
            point.distance(other) < KNOWN_SITE_HARD_NEG_MIN_SEPARATION_M
            for other in positive_points
        ):
            continue
        if any(point.distance(other) < KNOWN_SITE_DEDUP_RADIUS_M for other in hard_negative_points):
            continue
        hard_negatives.append(
            SitePlan(
                site_id=f"ks_hneg_bldg_{len(hard_negatives) + 1:04d}",
                role="train",
                lat=lat,
                lon=lon,
                center_32612=(center_x, center_y),
                is_positive=False,
                sensitivity="public",
                named_aoi=False,
                source_polygons=(),
            )
        )
        hard_negative_points.append(point)
    return hard_negatives


def load_known_sites_for_training(
    known_sites_path: Path,
    *,
    region: RegionConfig,
    ept_index: _EptIndex,
    excluded_geometries: Sequence[BaseGeometry],
    min_separation_m: float = 5_000.0,
    max_positives: int = 300,
    max_hard_neg_buildings: int = 40,
    to_metric: Transformer,
) -> tuple[list[SitePlan], list[SitePlan]]:
    """Build anonymized training plans from known sites, skipping held-out leakage zones."""
    payload = read_json(Path(known_sites_path))
    if not isinstance(payload, list):
        return [], []
    candidates = _known_site_candidates(
        payload,
        region=region,
        ept_index=ept_index,
        excluded_geometries=excluded_geometries,
        min_separation_m=min_separation_m,
        to_metric=to_metric,
    )
    positives, positive_points = _known_site_positives(candidates, max_positives=max_positives)
    hard_negatives = _known_site_hard_negatives(
        candidates,
        positive_points=positive_points,
        max_hard_neg_buildings=max_hard_neg_buildings,
    )
    return positives, hard_negatives


def build_ept_dfm_pipeline(
    ept_url: str,
    bounds_32612: Bounds32612,
    *,
    metric_crs: str = "EPSG:32612",
    resolution_m: float = DEFAULT_RESOLUTION_M,
    out_tif: Path,
    buffer_m: float = 32.0,
) -> dict[str, Any]:
    """Build a PDAL pipeline streaming ground-classified EPT returns to DFM/count."""
    min_x, min_y, max_x, max_y = bounds_32612
    buffered = (
        min_x - buffer_m,
        min_y - buffer_m,
        max_x + buffer_m,
        max_y + buffer_m,
    )
    transformer = Transformer.from_crs(metric_crs, "EPSG:3857", always_xy=True)
    xs, ys = transformer.transform(
        [buffered[0], buffered[2], buffered[0], buffered[2]],
        [buffered[1], buffered[1], buffered[3], buffered[3]],
    )
    xmin = min(float(value) for value in xs)
    xmax = max(float(value) for value in xs)
    ymin = min(float(value) for value in ys)
    ymax = max(float(value) for value in ys)
    bounds_text = f"([{xmin},{xmax}],[{ymin},{ymax}])"
    return {
        "pipeline": [
            {
                "type": "readers.ept",
                "filename": ept_url,
                "bounds": bounds_text,
                "ignore_unreadable": True,
            },
            {"type": "filters.reprojection", "out_srs": metric_crs},
            {"type": "filters.range", "limits": "Classification[2:2]"},
            {
                "type": "writers.gdal",
                "filename": str(out_tif),
                "resolution": resolution_m,
                "output_type": "idw,count",
                "gdaldriver": "GTiff",
            },
        ]
    }


def _run_ept_pdal_sync(pipeline: Mapping[str, Any]) -> str:
    return run_pdal_pipeline(pipeline, timeout_s=EPT_PDAL_TIMEOUT_S)


def _load_ept_dem_counts(
    out_tif: Path,
    *,
    bounds: Bounds32612,
    metric_crs: str,
    tile_size: int,
    resolution_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
    dem = _reproject_raster_to_grid(
        out_tif,
        bounds,
        metric_crs=metric_crs,
        tile_size=tile_size,
        resampling=Resampling.bilinear,
        band=1,
    )
    counts = _reproject_raster_to_grid(
        out_tif,
        bounds,
        metric_crs=metric_crs,
        tile_size=tile_size,
        resampling=Resampling.nearest,
        band=2,
    )
    valid_fraction = float(np.isfinite(dem).mean())
    if valid_fraction < EPT_MIN_VALID_FRACTION:
        msg = f"EPT DEM valid fraction {valid_fraction:.2f} below {EPT_MIN_VALID_FRACTION:.2f}"
        raise RuntimeError(msg)
    filled = _fill_residual_nans(dem)
    scale = 1.0 / (resolution_m * resolution_m)
    support_array = np.nan_to_num(counts * scale, nan=0.0, posinf=0.0, neginf=0.0)
    support_array = np.maximum(support_array, 0.0)
    return filled, np.asarray(support_array, dtype=np.float32)


async def _fetch_ept_dfm(
    ept_urls: Sequence[str],
    *,
    bounds: Bounds32612,
    metric_crs: str,
    tile_size: int,
    resolution_m: float,
    work_dir: Path,
) -> _TileRasters:
    if not ept_urls:
        msg = "no matching EPT URLs"
        raise RuntimeError(msg)
    await anyio.to_thread.run_sync(_ensure_dir, work_dir)
    last_error: Exception | None = None
    for candidate_index, ept_url in enumerate(ept_urls[:2]):
        out_tif = work_dir / f"ept_{candidate_index}_dfm.tif"
        try:
            pipeline = build_ept_dfm_pipeline(
                ept_url,
                bounds,
                metric_crs=metric_crs,
                resolution_m=resolution_m,
                out_tif=out_tif,
            )
            await anyio.to_thread.run_sync(_run_ept_pdal_sync, pipeline)
            dem, support = await anyio.to_thread.run_sync(
                partial(
                    _load_ept_dem_counts,
                    out_tif,
                    bounds=bounds,
                    metric_crs=metric_crs,
                    tile_size=tile_size,
                    resolution_m=resolution_m,
                )
            )
        except (
            RuntimeError,
            OSError,
            ValueError,
            TimeoutError,
            rasterio.errors.RasterioError,
        ) as exc:
            last_error = exc
            logger.warning("EPT fetch failed for %s: %s", ept_url, exc)
            continue
        finally:
            await anyio.to_thread.run_sync(_unlink_files, (out_tif,))
        return _TileRasters(dem=dem, support=support, source_mode="ql1_ept_dfm")
    msg = f"all EPT candidates failed: {last_error}"
    raise RuntimeError(msg)


async def _fetch_ql1_dfm(
    us3dep: US3DEP,
    *,
    bbox_wgs84: tuple[float, float, float, float],
    bounds: Bounds32612,
    metric_crs: str,
    tile_size: int,
    resolution_m: float,
    work_dir: Path,
    cache_cap_bytes: int = 1 << 30,
) -> _TileRasters:
    tiles = await us3dep.query_lidar(bbox_wgs84, quality_level="QL1")
    if not tiles:
        msg = "no QL1 lidar tiles returned"
        raise RuntimeError(msg)
    ordered = _sort_tiles_by_overlap(tiles, bbox_wgs84)
    intersecting = [tile for tile in ordered if _bbox_overlap_area(tile.bbox, bbox_wgs84) > 0.0]
    selected = intersecting[:2]
    if not selected:
        msg = "no LAZ tile intersects the site window"
        raise RuntimeError(msg)
    min_x, min_y, max_x, max_y = bounds
    pdal_bounds = (
        min_x - PDAL_BOUNDS_PAD_M,
        min_y - PDAL_BOUNDS_PAD_M,
        max_x + PDAL_BOUNDS_PAD_M,
        max_y + PDAL_BOUNDS_PAD_M,
    )
    dem_accumulator = np.full((tile_size, tile_size), np.nan, dtype=np.float64)
    support_accumulator = np.zeros((tile_size, tile_size), dtype=np.float64)
    support_scale = 1.0 / (resolution_m * resolution_m)
    await anyio.to_thread.run_sync(_ensure_dir, work_dir)
    for tile in selected:
        safe_name = "".join(
            character for character in str(tile.tile_id) if character.isalnum() or character in "-_"
        )
        stem = safe_name or "tile"
        laz_path = work_dir / f"{stem}.laz"
        dfm_path = work_dir / f"{stem}_dfm.tif"
        support_path = work_dir / f"{stem}_support.tif"
        dtm_path = work_dir / f"{stem}_dtm.tif"
        try:
            await us3dep.download(tile.url, laz_path, expected_size=int(tile.size_bytes))
            pipeline = build_pdal_dfm_pipeline(
                laz_path,
                dfm_path,
                support_path,
                dtm_path,
                resolution_m=resolution_m,
                max_wall_height_m=2.5,
                bounds=list(pdal_bounds),
            )
            await anyio.to_thread.run_sync(_run_pdal_sync, pipeline)
            dem_part = _reproject_raster_to_grid(
                dfm_path,
                bounds,
                metric_crs=metric_crs,
                tile_size=tile_size,
                resampling=Resampling.bilinear,
            )
            support_part = _reproject_raster_to_grid(
                support_path,
                bounds,
                metric_crs=metric_crs,
                tile_size=tile_size,
                resampling=Resampling.nearest,
            )
            finite_part = np.isfinite(dem_part)
            if not bool(finite_part.any()):
                continue
            missing_accumulator = ~np.isfinite(dem_accumulator)
            fill_mask = missing_accumulator & finite_part
            dem_accumulator[fill_mask] = dem_part[fill_mask]
            support_finite = np.isfinite(support_part)
            support_accumulator[support_finite] += support_part[support_finite] * support_scale
        finally:
            await anyio.to_thread.run_sync(
                _unlink_files,
                (laz_path, dfm_path, support_path, dtm_path),
            )
            _ = enforce_cache_budget(work_dir, cache_cap_bytes)
    if not bool(np.isfinite(dem_accumulator).any()):
        msg = "QL1 PDAL pipeline produced no finite DEM cells"
        raise RuntimeError(msg)
    dem = _fill_residual_nans(dem_accumulator)
    support = np.nan_to_num(support_accumulator, nan=0.0, posinf=0.0, neginf=0.0)
    support = np.maximum(support, 0.0)
    return _TileRasters(
        dem=dem,
        support=np.asarray(support, dtype=np.float32),
        source_mode="ql1_laz_dfm",
    )


async def _fetch_dem_cog(
    us3dep: US3DEP,
    *,
    bbox_wgs84: tuple[float, float, float, float],
    bounds: Bounds32612,
    metric_crs: str,
    tile_size: int,
) -> _TileRasters:
    tiles = await us3dep.query_dem(bbox_wgs84)
    if not tiles:
        msg = "no 1 m DEM tiles returned"
        raise RuntimeError(msg)
    ordered = _sort_tiles_by_overlap(tiles, bbox_wgs84)
    last_error: Exception | None = None
    for tile in ordered:
        try:
            dem = _load_cog_window(
                str(tile.url),
                bounds=bounds,
                metric_crs=metric_crs,
                tile_size=tile_size,
            )
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            last_error = exc
            continue
        support = np.full((tile_size, tile_size), 4.0, dtype=np.float32)
        return _TileRasters(dem=dem, support=support, source_mode="dem_1m_cog")
    msg = f"all DEM COG windows failed: {last_error}"
    raise RuntimeError(msg)


async def _maybe_fetch_naip(
    bbox_wgs84: tuple[float, float, float, float],
    *,
    tile_size: int,
    site_id: str,
) -> NDArray[np.float32] | None:
    try:
        aerial = await fetch_naip_rgba(
            bbox_wgs84,
            epsg=4326,
            width=tile_size,
            height=tile_size,
            timeout_s=NAIP_TIMEOUT_S,
        )
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        logger.warning("NAIP fetch failed for %s: %s", site_id, exc)
        return None
    array = np.asarray(aerial, dtype=np.float32)
    if array.shape != (4, tile_size, tile_size):
        logger.warning("NAIP tile shape mismatch for %s: %s", site_id, array.shape)
        return None
    if not bool(np.isfinite(array).all()):
        array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    return array


def _overpass_layer(tags: Mapping[str, object]) -> str | None:
    if "highway" in tags and str(tags.get("highway", "")) in VEHICULAR_HIGHWAY_TYPES:
        return "roads"
    if "building" in tags and not is_archaeological_building_tags(tags):
        return "buildings"
    if tags.get("natural") == "water" or "waterway" in tags or tags.get("landuse") == "reservoir":
        return "water"
    if tags.get("power") in {"line", "minor_line"}:
        return "powerlines"
    if (
        tags.get("landuse") == "quarry"
        or tags.get("man_made") == "mine"
        or tags.get("historic") == "mine"
    ):
        return "mines"
    return None


def _overpass_geometry(
    element: Mapping[str, object],
    layer: str,
) -> dict[str, object] | None:
    element_type = element.get("type")
    if element_type == "node":
        lat = element.get("lat")
        lon = element.get("lon")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            return {"type": "Point", "coordinates": [float(lon), float(lat)]}
        return None
    raw_geometry = element.get("geometry")
    if not isinstance(raw_geometry, list):
        return None
    coordinates: list[list[float]] = []
    for point in cast("list[object]", raw_geometry):
        if not isinstance(point, dict):
            continue
        point_map = cast("dict[str, object]", point)
        lat = point_map.get("lat")
        lon = point_map.get("lon")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            coordinates.append([float(lon), float(lat)])
    if len(coordinates) < 2:
        return None
    closed = (
        len(coordinates) >= 4
        and coordinates[0][0] == coordinates[-1][0]
        and coordinates[0][1] == coordinates[-1][1]
    )
    if closed and layer in {"buildings", "water"}:
        return {"type": "Polygon", "coordinates": [coordinates]}
    return {"type": "LineString", "coordinates": coordinates}


def _parse_overpass_elements(
    elements: Sequence[object],
    features_by_layer: dict[str, list[dict[str, object]]],
) -> None:
    for raw_element in elements:
        if not isinstance(raw_element, dict):
            continue
        element = cast("dict[str, object]", raw_element)
        raw_tags = element.get("tags")
        if not isinstance(raw_tags, dict):
            continue
        tags = cast("dict[str, object]", raw_tags)
        layer = _overpass_layer(tags)
        if layer is None:
            continue
        geometry = _overpass_geometry(element, layer)
        if geometry is None:
            continue
        features_by_layer[layer].append(
            {
                "type": "Feature",
                "properties": dict(tags),
                "geometry": geometry,
            }
        )


def _write_veto_geojson(
    vectors_dir: Path,
    features_by_layer: Mapping[str, list[dict[str, object]]],
) -> None:
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for name in VETO_LAYER_NAMES:
        write_json(
            vectors_dir / f"{name}.geojson",
            {"type": "FeatureCollection", "features": features_by_layer[name]},
        )


def reset_overpass_circuit_breaker() -> None:
    """Clear per-mirror Overpass failure streaks and cooldown deadlines."""
    _OVERPASS_MIRROR_FAILURES.clear()
    _OVERPASS_MIRROR_COOLDOWNS.clear()


def _record_overpass_mirror_failure(url: str) -> None:
    streak = _OVERPASS_MIRROR_FAILURES.get(url, 0) + 1
    _OVERPASS_MIRROR_FAILURES[url] = streak
    if streak >= OVERPASS_MIRROR_FAIL_THRESHOLD:
        _OVERPASS_MIRROR_COOLDOWNS[url] = time.monotonic() + OVERPASS_MIRROR_COOLDOWN_S


async def _try_overpass_mirrors(
    client: httpx.AsyncClient,
    *,
    query: str,
    features_by_layer: dict[str, list[dict[str, object]]],
    site_id: str,
    timeout_s: float,
) -> bool:
    headers = {"User-Agent": USER_AGENT}
    for url in OVERPASS_URLS:
        deadline = _OVERPASS_MIRROR_COOLDOWNS.get(url)
        if deadline is not None and time.monotonic() < deadline:
            logger.debug("Skipping Overpass mirror %s for %s during cooldown", url, site_id)
            continue
        try:
            response = await client.post(
                url,
                data={"data": query},
                headers=headers,
                timeout=timeout_s,
            )
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            _record_overpass_mirror_failure(url)
            logger.warning("Overpass mirror %s failed for %s: %s", url, site_id, exc)
            continue
        if response.status_code != 200:
            _record_overpass_mirror_failure(url)
            logger.warning(
                "Overpass mirror %s returned HTTP %s for %s; trying next mirror",
                url,
                response.status_code,
                site_id,
            )
            continue
        try:
            payload = cast("object", response.json())
        except (ValueError, httpx.HTTPError) as exc:
            _record_overpass_mirror_failure(url)
            logger.warning(
                "Overpass mirror %s returned non-JSON body for %s: %s; trying next mirror",
                url,
                site_id,
                exc,
            )
            continue
        if not isinstance(payload, dict):
            _record_overpass_mirror_failure(url)
            logger.warning("Overpass mirror %s returned unexpected payload for %s", url, site_id)
            continue
        elements = cast("dict[str, object]", payload).get("elements")
        if not isinstance(elements, list):
            _record_overpass_mirror_failure(url)
            logger.warning(
                "Overpass mirror %s returned JSON without elements for %s; trying next mirror",
                url,
                site_id,
            )
            continue
        _OVERPASS_MIRROR_FAILURES[url] = 0
        _OVERPASS_MIRROR_COOLDOWNS.pop(url, None)
        _parse_overpass_elements(cast("list[object]", elements), features_by_layer)
        logger.info("Overpass mirror %s succeeded for %s", url, site_id)
        return True
    logger.warning(
        "All Overpass mirrors failed or were skipped for %s; writing empty layers", site_id
    )
    return False


async def _fetch_overpass_layers(
    bbox_wgs84: tuple[float, float, float, float],
    *,
    site_id: str,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = OVERPASS_TIMEOUT_S,
) -> tuple[bool, dict[str, list[dict[str, object]]]]:
    features_by_layer: dict[str, list[dict[str, object]]] = {name: [] for name in VETO_LAYER_NAMES}
    query = build_overpass_query(bbox_wgs84)
    if client is not None:
        hit = await _try_overpass_mirrors(
            client,
            query=query,
            features_by_layer=features_by_layer,
            site_id=site_id,
            timeout_s=timeout_s,
        )
        return hit, features_by_layer
    try:
        async with httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as owned:
            hit = await _try_overpass_mirrors(
                owned,
                query=query,
                features_by_layer=features_by_layer,
                site_id=site_id,
                timeout_s=timeout_s,
            )
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.warning("Overpass fetch failed for %s: %s; writing empty layers", site_id, exc)
        return False, features_by_layer
    return hit, features_by_layer


async def fetch_overpass_vectors(
    bbox_wgs84: tuple[float, float, float, float],
    vectors_dir: Path,
    *,
    site_id: str,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = OVERPASS_TIMEOUT_S,
) -> bool:
    """Fetch OSM veto vectors and write the five GeoJSON layers; never raises."""
    hit, features_by_layer = await _fetch_overpass_layers(
        bbox_wgs84,
        site_id=site_id,
        client=client,
        timeout_s=timeout_s,
    )
    _write_veto_geojson(vectors_dir, features_by_layer)
    return hit


def _vector_layers_nonempty(vectors_dir: Path) -> bool:
    for name in VETO_LAYER_NAMES:
        path = vectors_dir / f"{name}.geojson"
        if not path.is_file():
            continue
        try:
            payload = read_json(path)
        except OSError, TypeError, ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        features = cast("dict[str, Any]", payload).get("features")
        if isinstance(features, list) and len(cast("list[object]", features)) > 0:
            return True
    return False


def _existing_layer_counts(vectors_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in VETO_LAYER_NAMES:
        path = vectors_dir / f"{name}.geojson"
        count = 0
        if path.is_file():
            try:
                payload = read_json(path)
            except OSError, TypeError, ValueError:
                payload = None
            if isinstance(payload, dict):
                features = cast("dict[str, Any]", payload).get("features")
                if isinstance(features, list):
                    count = len(cast("list[object]", features))
        counts[name] = count
    return counts


def _manifest_vector_sites(
    manifest_path: Path,
) -> list[tuple[str, dict[str, Any], Path]]:
    payload = read_json(manifest_path)
    if not isinstance(payload, dict):
        msg = f"test manifest must be a JSON object: {manifest_path}"
        raise TypeError(msg)
    mapping = cast("dict[str, Any]", payload)
    base = manifest_path.parent
    sites: list[tuple[str, dict[str, Any], Path]] = []
    index = 0
    for split in ("test", "negative_control"):
        raw_entries = mapping.get(split, [])
        if not isinstance(raw_entries, list):
            msg = f"test manifest {split!r} must be a list"
            raise TypeError(msg)
        for raw_entry in cast("list[object]", raw_entries):
            if not isinstance(raw_entry, dict):
                msg = f"test manifest {split!r} entries must be JSON objects"
                raise TypeError(msg)
            entry = cast("dict[str, Any]", raw_entry)
            raw_site_id = entry.get("site_id")
            site_id = (
                raw_site_id if isinstance(raw_site_id, str) and raw_site_id else f"site_{index:03d}"
            )
            index += 1
            raw_vectors = entry.get("vectors_dir")
            if isinstance(raw_vectors, str) and raw_vectors:
                candidate = Path(raw_vectors)
                vectors_dir = candidate if candidate.is_absolute() else base / candidate
            else:
                vectors_dir = base / "vectors" / site_id
            sites.append((site_id, entry, vectors_dir))
    return sites


def _entry_bbox_wgs84(
    entry: Mapping[str, Any],
    *,
    to_wgs84: Transformer,
) -> tuple[float, float, float, float]:
    raw_bounds = entry.get("bounds_32612")
    if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
        items = cast("list[object] | tuple[object, ...]", raw_bounds)
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in items):
            numbers = [float(cast("float", value)) for value in items]
            return _bounds_wgs84(
                (numbers[0], numbers[1], numbers[2], numbers[3]),
                to_wgs84,
            )
    lat = entry.get("lat")
    lon = entry.get("lon")
    if (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and not isinstance(lat, bool)
        and not isinstance(lon, bool)
    ):
        delta = 0.005
        return (
            float(cast("float", lon)) - delta,
            float(cast("float", lat)) - delta,
            float(cast("float", lon)) + delta,
            float(cast("float", lat)) + delta,
        )
    msg = "manifest site requires bounds_32612 or lat/lon"
    raise ValueError(msg)


async def _refresh_overpass_vectors_async(
    sites: Sequence[tuple[str, dict[str, Any], Path]],
    *,
    timeout_s: float,
    skip_if_nonempty: bool,
) -> dict[str, Any]:
    to_wgs84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    layer_counts: dict[str, int] = dict.fromkeys(VETO_LAYER_NAMES, 0)
    hits = 0
    async with httpx.AsyncClient(
        timeout=timeout_s,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for site_id, entry, vectors_dir in sites:
            if skip_if_nonempty and _vector_layers_nonempty(vectors_dir):
                existing = _existing_layer_counts(vectors_dir)
                for name in VETO_LAYER_NAMES:
                    layer_counts[name] += existing[name]
                continue
            bbox_wgs84 = _entry_bbox_wgs84(entry, to_wgs84=to_wgs84)
            hit, features_by_layer = await _fetch_overpass_layers(
                bbox_wgs84,
                site_id=site_id,
                client=client,
                timeout_s=timeout_s,
            )
            _write_veto_geojson(vectors_dir, features_by_layer)
            if hit:
                hits += 1
            for name in VETO_LAYER_NAMES:
                layer_counts[name] += len(features_by_layer[name])
    return {"sites": len(sites), "hits": hits, "layer_counts": layer_counts}


def refresh_overpass_vectors(
    test_manifest_path: Path,
    *,
    timeout_s: float = 45.0,
    skip_if_nonempty: bool = False,
) -> dict[str, Any]:
    """Refresh OSM Overpass veto GeoJSONs for test and negative-control sites.

    ``hits`` counts sites whose fresh fetch succeeded through a working mirror;
    sites skipped by ``skip_if_nonempty`` contribute their existing layer counts
    to ``layer_counts`` but are not counted as fresh hits.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        msg = f"timeout_s must be positive and finite, got {timeout_s}"
        raise ValueError(msg)
    manifest_path = Path(test_manifest_path)
    if not manifest_path.is_file():
        msg = f"test manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)
    sites = _manifest_vector_sites(manifest_path)
    return asyncio.run(
        _refresh_overpass_vectors_async(
            sites,
            timeout_s=timeout_s,
            skip_if_nonempty=skip_if_nonempty,
        )
    )


def _cap_plan(
    region: RegionConfig,
    clusters: Sequence[SiteCluster],
    *,
    max_train_sites: int,
    max_val_sites: int,
    max_neg_sites: int,
    to_metric: Transformer,
) -> tuple[list[SitePlan], list[SitePlan], list[SitePlan], list[SitePlan]]:
    train_plans: list[SitePlan] = []
    val_plans: list[SitePlan] = []
    test_plans: list[SitePlan] = []
    neg_plans: list[SitePlan] = []
    for name in region.role_names("train"):
        aoi = region.aoi(name)
        lat, lon = _aoi_center(aoi)
        center_x, center_y = to_metric.transform(lon, lat)
        train_plans.append(
            SitePlan(
                site_id=name,
                role="train",
                lat=lat,
                lon=lon,
                center_32612=(float(center_x), float(center_y)),
                is_positive=True,
                sensitivity=aoi.sensitivity,
                named_aoi=True,
            )
        )
    for name in region.role_names("val"):
        aoi = region.aoi(name)
        lat, lon = _aoi_center(aoi)
        center_x, center_y = to_metric.transform(lon, lat)
        val_plans.append(
            SitePlan(
                site_id=name,
                role="val",
                lat=lat,
                lon=lon,
                center_32612=(float(center_x), float(center_y)),
                is_positive=True,
                sensitivity=aoi.sensitivity,
                named_aoi=True,
            )
        )
    for name in region.role_names("test"):
        aoi = region.aoi(name)
        lat, lon = _aoi_center(aoi)
        center_x, center_y = to_metric.transform(lon, lat)
        test_plans.append(
            SitePlan(
                site_id=name,
                role="test",
                lat=lat,
                lon=lon,
                center_32612=(float(center_x), float(center_y)),
                is_positive=True,
                sensitivity=aoi.sensitivity,
                named_aoi=True,
            )
        )
    for name in region.role_names("negative_control"):
        aoi = region.aoi(name)
        lat, lon = _aoi_center(aoi)
        center_x, center_y = to_metric.transform(lon, lat)
        neg_plans.append(
            SitePlan(
                site_id=name,
                role="negative_control",
                lat=lat,
                lon=lon,
                center_32612=(float(center_x), float(center_y)),
                is_positive=False,
                sensitivity=aoi.sensitivity,
                named_aoi=False,
                source_polygons=(),
            )
        )
    train_plans = train_plans[: max(0, max_train_sites)]
    val_plans = val_plans[: max(0, max_val_sites)]
    neg_plans = neg_plans[: max(0, max_neg_sites)]
    train_slots = max(0, max_train_sites - len(train_plans))
    val_slots = max(0, max_val_sites - len(val_plans))
    for cluster in clusters[:train_slots]:
        train_plans.append(
            SitePlan(
                site_id=cluster.cluster_id,
                role="train",
                lat=cluster.lat,
                lon=cluster.lon,
                center_32612=cluster.center_32612,
                is_positive=True,
                sensitivity="public",
                named_aoi=False,
                source_polygons=cluster.polygons,
            )
        )
    for cluster in clusters[train_slots : train_slots + val_slots]:
        val_plans.append(
            SitePlan(
                site_id=cluster.cluster_id,
                role="val",
                lat=cluster.lat,
                lon=cluster.lon,
                center_32612=cluster.center_32612,
                is_positive=True,
                sensitivity="public",
                named_aoi=False,
                source_polygons=cluster.polygons,
            )
        )
    return train_plans, val_plans, test_plans, neg_plans


def _background_plans(
    parent_plans: Sequence[SitePlan],
    *,
    role: str,
    region: RegionConfig,
    tile_size: int,
    resolution_m: float,
    label_tree: STRtree,
    exclusion_geometries: Sequence[BaseGeometry],
    to_wgs84: Transformer,
) -> list[SitePlan]:
    region_lon_min, region_lat_min, region_lon_max, region_lat_max = region.bounds
    backgrounds: list[SitePlan] = []
    for site in parent_plans:
        center_x, center_y = site.center_32612
        chosen: SitePlan | None = None
        for delta_x, delta_y in _BACKGROUND_OFFSETS_M:
            candidate_x = center_x + delta_x
            candidate_y = center_y + delta_y
            bounds = _tile_bounds(
                (candidate_x, candidate_y),
                tile_size=tile_size,
                resolution_m=resolution_m,
            )
            tile_box = box(*bounds)
            if (
                len(cast("Sequence[object]", label_tree.query(tile_box, predicate="intersects")))
                > 0
            ):
                continue
            if is_within_leakage_radius(tile_box, exclusion_geometries, radius_m=LEAKAGE_MARGIN_M):
                continue
            lon, lat = to_wgs84.transform(candidate_x, candidate_y)
            if not (
                region_lon_min <= float(lon) <= region_lon_max
                and region_lat_min <= float(lat) <= region_lat_max
            ):
                continue
            chosen = SitePlan(
                site_id=f"{site.site_id}_bg",
                role=role,
                lat=float(lat),
                lon=float(lon),
                center_32612=(candidate_x, candidate_y),
                is_positive=False,
                sensitivity=site.sensitivity,
                named_aoi=False,
                source_polygons=(),
            )
            break
        if chosen is not None:
            backgrounds.append(chosen)
    return backgrounds


def _tile_metrics(
    dem: NDArray[np.float64],
    *,
    resolution_m: float,
) -> tuple[float, float, float]:
    gradient_y, gradient_x = np.gradient(dem, resolution_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
    curvature = np.gradient(np.gradient(dem, resolution_m, axis=0), resolution_m, axis=0)
    return (
        float(np.mean(slope_deg)),
        float(np.mean(dem)),
        float(np.std(curvature)),
    )


def _relative_to(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


async def _fetch_site_rasters(
    us3dep: US3DEP,
    *,
    site: SitePlan,
    bounds: Bounds32612,
    bbox_wgs84: tuple[float, float, float, float],
    metric_crs: str,
    tile_size: int,
    resolution_m: float,
    use_ql1: bool,
    work_dir: Path,
    cache_cap_bytes: int = 1 << 30,
    ept_index: _EptIndex | None = None,
    allow_slow_laz: bool = False,
) -> _TileRasters:
    if use_ql1:
        ept_urls = find_matching_ept_urls(ept_index, bbox_wgs84) if ept_index is not None else []
        if ept_urls:
            try:
                return await _fetch_ept_dfm(
                    ept_urls,
                    bounds=bounds,
                    metric_crs=metric_crs,
                    tile_size=tile_size,
                    resolution_m=resolution_m,
                    work_dir=work_dir,
                )
            except (
                RuntimeError,
                OSError,
                ValueError,
                TimeoutError,
                rasterio.errors.RasterioError,
            ) as exc:
                logger.warning(
                    "EPT fetch failed for %s; falling back: %s",
                    site.site_id,
                    exc,
                )
        if allow_slow_laz:
            try:
                return await _fetch_ql1_dfm(
                    us3dep,
                    bbox_wgs84=bbox_wgs84,
                    bounds=bounds,
                    metric_crs=metric_crs,
                    tile_size=tile_size,
                    resolution_m=resolution_m,
                    work_dir=work_dir,
                    cache_cap_bytes=cache_cap_bytes,
                )
            except (
                SourceError,
                RuntimeError,
                OSError,
                ValueError,
                TimeoutError,
                rasterio.errors.RasterioError,
            ) as exc:
                logger.warning(
                    "QL1 LAZ fetch failed for %s; falling back to DEM: %s",
                    site.site_id,
                    exc,
                )
    return await _fetch_dem_cog(
        us3dep,
        bbox_wgs84=bbox_wgs84,
        bounds=bounds,
        metric_crs=metric_crs,
        tile_size=tile_size,
    )


async def _process_site(
    us3dep: US3DEP,
    *,
    site: SitePlan,
    split: str,
    out_dir: Path,
    bounds: Bounds32612,
    bbox_wgs84: tuple[float, float, float, float],
    metric_crs: str,
    tile_size: int,
    resolution_m: float,
    use_ql1: bool,
    work_dir: Path,
    label_polygons: Sequence[_LabelPolygon],
    label_tree: STRtree,
    to_wgs84: Transformer,
    skip_overpass: bool,
    skip_naip: bool,
    cache_cap_bytes: int,
    ept_index: _EptIndex | None = None,
    allow_slow_laz: bool = False,
) -> _ProcessedSite:
    rasters = await _fetch_site_rasters(
        us3dep,
        site=site,
        bounds=bounds,
        bbox_wgs84=bbox_wgs84,
        metric_crs=metric_crs,
        tile_size=tile_size,
        resolution_m=resolution_m,
        use_ql1=use_ql1,
        work_dir=work_dir,
        cache_cap_bytes=cache_cap_bytes,
        ept_index=ept_index,
        allow_slow_laz=allow_slow_laz,
    )
    dem = np.asarray(rasters.dem, dtype=np.float64)
    support = np.asarray(rasters.support, dtype=np.float32)
    fg_mask, class_mask, references = _site_masks_and_references(
        site,
        bounds=bounds,
        tile_size=tile_size,
        resolution_m=resolution_m,
        label_polygons=label_polygons,
        label_tree=label_tree,
        to_wgs84=to_wgs84,
    )
    stack = derive_fixed_metric_stack(dem, resolution_m, support_pts_m2=support)
    aerial = (
        None
        if skip_naip
        else await _maybe_fetch_naip(bbox_wgs84, tile_size=tile_size, site_id=site.site_id)
    )
    vectors_dir: Path | None = None
    overpass_hit = False
    if site.role in {"test", "negative_control"} and not skip_overpass:
        vectors_dir = out_dir / "vectors" / site.site_id
        overpass_hit = await fetch_overpass_vectors(
            bbox_wgs84,
            vectors_dir,
            site_id=site.site_id,
        )
    mean_slope_deg, mean_elevation_m, curvature_std = _tile_metrics(
        dem,
        resolution_m=resolution_m,
    )
    site_dir = out_dir / "sites" / site.site_id
    await anyio.to_thread.run_sync(_ensure_dir, site_dir)
    np.save(site_dir / "dem.npy", dem.astype(np.float32))
    np.save(site_dir / "support.npy", support.astype(np.float32))
    np.save(site_dir / "terrain.npy", stack)
    np.save(site_dir / "fg_mask.npy", fg_mask)
    np.save(site_dir / "class_mask.npy", class_mask)
    aerial_path: str | None = None
    if aerial is not None:
        np.save(site_dir / "aerial.npy", aerial.astype(np.float32))
        aerial_path = _relative_to(site_dir / "aerial.npy", out_dir)
    if split == "train" or site.role == "negative_control":
        ssl_dir = out_dir / "ssl_stacks"
        await anyio.to_thread.run_sync(_ensure_dir, ssl_dir)
        np.save(ssl_dir / f"{site.site_id}.npy", stack)
    entry: dict[str, object] = {
        "site_id": site.site_id,
        "sample_id": site.site_id,
        "role": site.role,
        "lat": site.lat,
        "lon": site.lon,
        "bounds_32612": list(bounds),
        "resolution_m": resolution_m,
        "source_mode": rasters.source_mode,
        "dem": _relative_to(site_dir / "dem.npy", out_dir),
        "terrain": _relative_to(site_dir / "terrain.npy", out_dir),
        "support": _relative_to(site_dir / "support.npy", out_dir),
        "aerial": aerial_path,
        "vectors_dir": None if vectors_dir is None else _relative_to(vectors_dir, out_dir),
        "references": [reference.as_dict() for reference in references],
        "sensitivity": site.sensitivity,
        "fg_mask": _relative_to(site_dir / "fg_mask.npy", out_dir),
        "class_mask": _relative_to(site_dir / "class_mask.npy", out_dir),
        "is_positive": site.is_positive,
        "mean_slope_deg": mean_slope_deg,
        "mean_elevation_m": mean_elevation_m,
        "curvature_std": curvature_std,
    }
    sample = SiteTileSample(
        sample_id=site.site_id,
        site_id=site.site_id,
        terrain=stack,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=mean_slope_deg,
        mean_elevation_m=mean_elevation_m,
        curvature_std=curvature_std,
        is_positive=site.is_positive,
        aerial=aerial,
    )
    return _ProcessedSite(
        entry=entry,
        sample=sample,
        split=split,
        source_mode=rasters.source_mode,
        naip_hit=aerial is not None,
        overpass_hit=overpass_hit,
    )


def _disk_usage_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total


@dataclass(frozen=True, slots=True)
class _IngestPreparation:
    region: RegionConfig
    resolved_labels: Path
    metric_crs: str
    to_wgs84: Transformer
    label_polygons: list[_LabelPolygon]
    label_tree: STRtree
    train_sites: list[SitePlan]
    val_plans: list[SitePlan]
    val_backgrounds: list[SitePlan]
    test_plans: list[SitePlan]
    neg_plans: list[SitePlan]
    backgrounds: list[SitePlan]
    ql1_site_ids: set[str]
    excluded_polygon_count: int
    cluster_count: int
    cache_cap_bytes: int


@dataclass(slots=True)
class _IngestState:
    train_entries: list[dict[str, object]] = field(default_factory=list)
    val_entries: list[dict[str, object]] = field(default_factory=list)
    test_entries: list[dict[str, object]] = field(default_factory=list)
    neg_entries: list[dict[str, object]] = field(default_factory=list)
    train_samples: list[SiteTileSample] = field(default_factory=list)
    val_samples: list[SiteTileSample] = field(default_factory=list)
    test_samples: list[SiteTileSample] = field(default_factory=list)
    neg_samples: list[SiteTileSample] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    source_modes: dict[str, int] = field(
        default_factory=lambda: {"ql1_ept_dfm": 0, "ql1_laz_dfm": 0, "dem_1m_cog": 0}
    )
    source_modes_by_split: dict[str, dict[str, int]] = field(default_factory=dict)
    naip_hits: int = 0
    naip_attempts: int = 0
    overpass_hits: int = 0
    overpass_attempts: int = 0


def _assign_ql1_ids(
    *,
    test_plans: Sequence[SitePlan],
    train_plans: Sequence[SitePlan],
    val_plans: Sequence[SitePlan],
    neg_plans: Sequence[SitePlan],
    background_plans: Sequence[SitePlan] = (),
    max_ql1_sites: int,
    skip_ql1: bool = False,
) -> set[str]:
    if skip_ql1:
        return set()
    test_ids = {site.site_id for site in test_plans}
    candidates = [*train_plans, *val_plans, *neg_plans]
    selected_ids = {site.site_id for site in candidates[:max_ql1_sites]}
    parent_ids = test_ids | selected_ids
    paired_backgrounds = {
        plan.site_id
        for plan in background_plans
        if plan.site_id.endswith("_bg") and plan.site_id.removesuffix("_bg") in parent_ids
    }
    return {*parent_ids, *paired_backgrounds}


def _count_excluded_clusters(
    labels: geopandas.GeoDataFrame,
    *,
    metric_crs: str,
    merge_radius_m: float,
    exclusion_geometries: Sequence[BaseGeometry],
    exclusion_radius_m: float,
) -> int:
    metric_labels = labels.to_crs(metric_crs)
    polygons = [
        cast("BaseGeometry", geometry)
        for geometry in metric_labels.geometry
        if geometry is not None and not geometry.is_empty
    ]
    _to_metric, to_wgs84 = _make_transformers(metric_crs)
    clusters = _cluster_polygons(
        polygons,
        merge_radius_m=merge_radius_m,
        to_wgs84=to_wgs84,
    )
    return sum(
        1
        for cluster in clusters
        if is_within_leakage_radius(
            cluster.geometry,
            exclusion_geometries,
            radius_m=exclusion_radius_m,
        )
    )


def _prepare_ingest(
    *,
    region_name: str,
    labels_path: Path | None,
    max_train_sites: int,
    max_val_sites: int,
    max_neg_sites: int,
    max_ql1_sites: int,
    tile_size: int,
    resolution_m: float,
    skip_ql1: bool = False,
    include_known_sites: bool = False,
    known_sites_path: Path | None = None,
    max_hard_neg_buildings: int = 40,
    ept_cache_path: Path | None = None,
    ept_index: _EptIndex | None = None,
) -> _IngestPreparation:
    region = load_region_config(region_name)
    resolved_labels = labels_path if labels_path is not None else _default_labels_path()
    labels = load_preserved_southwest_labels(resolved_labels)
    metric_crs = region.metric_crs
    to_metric, to_wgs84 = _make_transformers(metric_crs)
    leakage_roles: tuple[AoiRole, ...] = ("test", "val")
    exclusion_geometries = [
        _aoi_metric_geometry(region.aoi(name), to_metric)
        for role in leakage_roles
        for name in region.role_names(role)
    ]
    held_out_geometries = [
        _aoi_metric_geometry(region.aoi(name), to_metric)
        for role in ("test", "negative_control")
        for name in region.role_names(role)
    ]
    clusters, excluded_polygon_count = cluster_label_polygons(
        labels,
        metric_crs=metric_crs,
        merge_radius_m=CLUSTER_MERGE_RADIUS_M,
        exclusion_geometries=exclusion_geometries,
        exclusion_radius_m=LEAKAGE_MARGIN_M,
    )
    excluded_cluster_count = _count_excluded_clusters(
        labels,
        metric_crs=metric_crs,
        merge_radius_m=CLUSTER_MERGE_RADIUS_M,
        exclusion_geometries=exclusion_geometries,
        exclusion_radius_m=LEAKAGE_MARGIN_M,
    )
    label_polygons = _label_polygons(labels, metric_crs=metric_crs)
    label_tree = STRtree([record.geometry for record in label_polygons])
    train_plans, val_plans, test_plans, neg_plans = _cap_plan(
        region,
        clusters,
        max_train_sites=max_train_sites,
        max_val_sites=max_val_sites,
        max_neg_sites=max_neg_sites,
        to_metric=to_metric,
    )
    if include_known_sites:
        resolved_known_sites = (
            known_sites_path
            if known_sites_path is not None
            else Path("data_v2/preserved_v1_labels/known_sites.json")
        )
        if ept_index is not None:
            resolved_ept_index = ept_index
        elif ept_cache_path is not None:
            resolved_ept_index = load_ept_index(ept_cache_path)
        else:
            resolved_ept_index = _empty_ept_index()
        known_positives, known_hard_negatives = load_known_sites_for_training(
            resolved_known_sites,
            region=region,
            ept_index=resolved_ept_index,
            excluded_geometries=held_out_geometries,
            max_hard_neg_buildings=max_hard_neg_buildings,
            to_metric=to_metric,
        )
        existing_positive_points = [
            Point(plan.center_32612) for plan in (*train_plans, *val_plans) if plan.is_positive
        ]
        positive_slots = max(0, max_train_sites - len(train_plans))
        for candidate in known_positives:
            if positive_slots <= 0:
                break
            candidate_point = Point(candidate.center_32612)
            if any(
                candidate_point.distance(existing) < KNOWN_SITE_DEDUP_RADIUS_M
                for existing in existing_positive_points
            ):
                continue
            train_plans.append(candidate)
            existing_positive_points.append(candidate_point)
            positive_slots -= 1
        train_plans.extend(known_hard_negatives)
    backgrounds = _background_plans(
        [plan for plan in train_plans if plan.is_positive],
        role="train",
        region=region,
        tile_size=tile_size,
        resolution_m=resolution_m,
        label_tree=label_tree,
        exclusion_geometries=exclusion_geometries,
        to_wgs84=to_wgs84,
    )
    val_exclusion_geometries: list[BaseGeometry] = [*held_out_geometries]
    train_site_geometries = [
        box(*_tile_bounds(plan.center_32612, tile_size=tile_size, resolution_m=resolution_m))
        for plan in (*train_plans, *backgrounds)
    ]
    val_backgrounds = _background_plans(
        val_plans,
        role="val",
        region=region,
        tile_size=tile_size,
        resolution_m=resolution_m,
        label_tree=label_tree,
        exclusion_geometries=[*val_exclusion_geometries, *train_site_geometries],
        to_wgs84=to_wgs84,
    )
    ql1_site_ids = _assign_ql1_ids(
        test_plans=test_plans,
        train_plans=train_plans,
        val_plans=val_plans,
        neg_plans=neg_plans,
        background_plans=[*backgrounds, *val_backgrounds],
        max_ql1_sites=max_ql1_sites,
        skip_ql1=skip_ql1,
    )
    return _IngestPreparation(
        region=region,
        resolved_labels=resolved_labels,
        metric_crs=metric_crs,
        to_wgs84=to_wgs84,
        label_polygons=label_polygons,
        label_tree=label_tree,
        train_sites=[*train_plans, *backgrounds],
        val_plans=val_plans,
        val_backgrounds=val_backgrounds,
        test_plans=test_plans,
        neg_plans=neg_plans,
        backgrounds=backgrounds,
        ql1_site_ids=ql1_site_ids,
        excluded_polygon_count=excluded_polygon_count,
        cluster_count=excluded_cluster_count,
        cache_cap_bytes=int(region.max_cache_gb * 1024**3),
    )


def _record_processed(
    state: _IngestState,
    processed: _ProcessedSite,
    *,
    site: SitePlan,
    skip_overpass: bool,
    skip_naip: bool,
) -> None:
    state.source_modes[processed.source_mode] += 1
    split_counts = state.source_modes_by_split.setdefault(
        processed.split,
        {"ql1_ept_dfm": 0, "ql1_laz_dfm": 0, "dem_1m_cog": 0},
    )
    split_counts[processed.source_mode] += 1
    if not skip_naip:
        state.naip_attempts += 1
    if processed.naip_hit:
        state.naip_hits += 1
    if site.role in {"test", "negative_control"} and not skip_overpass:
        state.overpass_attempts += 1
    if processed.overpass_hit:
        state.overpass_hits += 1
    targets: dict[str, tuple[list[dict[str, object]], list[SiteTileSample]]] = {
        "train": (state.train_entries, state.train_samples),
        "val": (state.val_entries, state.val_samples),
        "test": (state.test_entries, state.test_samples),
        "negative_control": (state.neg_entries, state.neg_samples),
    }
    entries, samples = targets[processed.split]
    entries.append(processed.entry)
    samples.append(processed.sample)


async def _ingest_site_safe(
    us3dep: US3DEP,
    prep: _IngestPreparation,
    site: SitePlan,
    split: str,
    *,
    out_dir: Path,
    tile_size: int,
    resolution_m: float,
    work_dir: Path,
    skip_overpass: bool,
    skip_naip: bool,
    ept_index: _EptIndex | None = None,
    allow_slow_laz: bool = False,
) -> tuple[_ProcessedSite | None, str | None]:
    bounds = _tile_bounds(
        site.center_32612,
        tile_size=tile_size,
        resolution_m=resolution_m,
    )
    bbox_wgs84 = _bounds_wgs84(bounds, prep.to_wgs84)
    try:
        processed = await _process_site(
            us3dep,
            site=site,
            split=split,
            out_dir=out_dir,
            bounds=bounds,
            bbox_wgs84=bbox_wgs84,
            metric_crs=prep.metric_crs,
            tile_size=tile_size,
            resolution_m=resolution_m,
            use_ql1=site.site_id in prep.ql1_site_ids,
            work_dir=work_dir,
            label_polygons=prep.label_polygons,
            label_tree=prep.label_tree,
            to_wgs84=prep.to_wgs84,
            skip_overpass=skip_overpass,
            skip_naip=skip_naip,
            cache_cap_bytes=prep.cache_cap_bytes,
            ept_index=ept_index,
            allow_slow_laz=allow_slow_laz,
        )
    except (
        SourceError,
        RuntimeError,
        OSError,
        ValueError,
        TimeoutError,
        rasterio.errors.RasterioError,
    ) as exc:
        logger.exception("Skipping site %s", site.site_id)
        return None, str(exc)
    return processed, None


async def _run_ingest_loop(
    prep: _IngestPreparation,
    state: _IngestState,
    *,
    out_dir: Path,
    tile_size: int,
    resolution_m: float,
    skip_overpass: bool,
    skip_naip: bool,
    allow_slow_laz: bool = False,
) -> None:
    us3dep = US3DEP()
    work_dir = out_dir / "_raw_cache"
    ept_index = await anyio.to_thread.run_sync(
        load_ept_index,
        out_dir / "_ept_resources.geojson",
    )
    ordered_groups: tuple[tuple[str, Sequence[SitePlan]], ...] = (
        ("test", prep.test_plans),
        ("negative_control", prep.neg_plans),
        ("train", prep.train_sites),
        ("val", [*prep.val_plans, *prep.val_backgrounds]),
    )
    try:
        for split, plans in ordered_groups:
            for site in plans:
                processed, error = await _ingest_site_safe(
                    us3dep,
                    prep,
                    site,
                    split,
                    out_dir=out_dir,
                    tile_size=tile_size,
                    resolution_m=resolution_m,
                    work_dir=work_dir,
                    skip_overpass=skip_overpass,
                    skip_naip=skip_naip,
                    ept_index=ept_index,
                    allow_slow_laz=allow_slow_laz,
                )
                if processed is None:
                    state.skipped.append({"site_id": site.site_id, "reason": error or "unknown"})
                    continue
                _record_processed(
                    state,
                    processed,
                    site=site,
                    skip_overpass=skip_overpass,
                    skip_naip=skip_naip,
                )
    finally:
        await anyio.to_thread.run_sync(_remove_tree, work_dir)


def _write_ingest_outputs(
    prep: _IngestPreparation,
    state: _IngestState,
    *,
    out_dir: Path,
    tile_size: int,
    resolution_m: float,
) -> dict[str, object]:
    assert_site_disjoint(
        state.train_samples,
        state.val_samples,
        [*state.test_samples, *state.neg_samples],
    )
    write_json(
        out_dir / "train_manifest.json",
        {"train": state.train_entries, "val": state.val_entries},
    )
    write_json(
        out_dir / "test_manifest.json",
        {"test": state.test_entries, "negative_control": state.neg_entries},
    )
    ssl_dir = out_dir / "ssl_stacks"
    ssl_stacks = sorted(path.name for path in ssl_dir.glob("*.npy")) if ssl_dir.is_dir() else []
    summary: dict[str, object] = {
        "region": prep.region.region,
        "labels_path": str(prep.resolved_labels),
        "tile_size": tile_size,
        "resolution_m": resolution_m,
        "split_counts": {
            "train": len(state.train_entries),
            "val": len(state.val_entries),
            "test": len(state.test_entries),
            "negative_control": len(state.neg_entries),
        },
        "source_mode_counts": state.source_modes,
        "source_modes_by_split": state.source_modes_by_split,
        "naip_hits": state.naip_hits,
        "naip_attempts": state.naip_attempts,
        "overpass_hits": state.overpass_hits,
        "overpass_attempts": state.overpass_attempts,
        "leakage_check": "passed",
        "excluded_polygons_near_test_val": prep.excluded_polygon_count,
        "excluded_clusters_near_test_val": prep.cluster_count,
        "skipped_sites": state.skipped,
        "ql1_site_ids": sorted(prep.ql1_site_ids),
        "background_negative_sites": [
            plan.site_id for plan in (*prep.backgrounds, *prep.val_backgrounds)
        ],
        "ssl_stacks": ssl_stacks,
        "total_disk_bytes": _disk_usage_bytes(out_dir),
    }
    write_json(out_dir / "ingest_summary.json", summary)
    return summary


async def ingest_southwest(
    *,
    out_dir: Path,
    region_name: str = "us_southwest",
    labels_path: Path | None = None,
    max_train_sites: int = 16,
    max_val_sites: int = 8,
    max_neg_sites: int = 4,
    max_ql1_sites: int = 80,
    tile_size: int = DEFAULT_TILE_SIZE,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    skip_overpass: bool = False,
    skip_naip: bool = False,
    skip_ql1: bool = False,
    allow_slow_laz: bool = False,
    include_known_sites: bool = False,
    known_sites_path: Path | None = None,
    max_hard_neg_buildings: int = 40,
) -> dict[str, object]:
    """Ingest US Southwest training/validation/test tiles and write manifests."""
    if tile_size <= 0:
        msg = f"tile_size must be positive, got {tile_size}"
        raise ValueError(msg)
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        msg = f"resolution_m must be positive and finite, got {resolution_m}"
        raise ValueError(msg)
    if max_train_sites < 0 or max_val_sites < 0 or max_neg_sites < 0 or max_ql1_sites < 0:
        msg = "site caps must be non-negative"
        raise ValueError(msg)
    if max_hard_neg_buildings < 0:
        msg = "max_hard_neg_buildings must be non-negative"
        raise ValueError(msg)
    prep = _prepare_ingest(
        region_name=region_name,
        labels_path=labels_path,
        max_train_sites=max_train_sites,
        max_val_sites=max_val_sites,
        max_neg_sites=max_neg_sites,
        max_ql1_sites=max_ql1_sites,
        tile_size=tile_size,
        resolution_m=resolution_m,
        skip_ql1=skip_ql1,
        include_known_sites=include_known_sites,
        known_sites_path=known_sites_path,
        max_hard_neg_buildings=max_hard_neg_buildings,
        ept_cache_path=out_dir / "_ept_resources.geojson",
    )
    await anyio.to_thread.run_sync(_ensure_dir, out_dir)
    state = _IngestState()
    await _run_ingest_loop(
        prep,
        state,
        out_dir=out_dir,
        tile_size=tile_size,
        resolution_m=resolution_m,
        skip_overpass=skip_overpass,
        skip_naip=skip_naip,
        allow_slow_laz=allow_slow_laz,
    )
    return _write_ingest_outputs(
        prep,
        state,
        out_dir=out_dir,
        tile_size=tile_size,
        resolution_m=resolution_m,
    )
