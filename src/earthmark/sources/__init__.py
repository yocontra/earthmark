"""Stage 0 source adapters for Earthmark v2."""

from __future__ import annotations

from earthmark.sources.naip import build_naip_export_url, fetch_naip_rgba
from earthmark.sources.transfer import (
    TRANSFER_SOURCES,
    TransferSource,
    load_preserved_southwest_labels,
)
from earthmark.sources.us_3dep import (
    US3DEP,
    DemTile,
    DownloadError,
    LidarTile,
    QueryError,
    SourceError,
    aoi_bbox,
    enforce_cache_budget,
)
from earthmark.sources.vectors import (
    ARCHAEOLOGICAL_BUILDING_VALUES,
    ARCHAEOLOGICAL_HISTORIC_VALUES,
    NON_VEHICULAR_HIGHWAY_TYPES,
    VEHICULAR_HIGHWAY_TYPES,
    VetoLayers,
    build_overpass_query,
    is_archaeological_building_tags,
    load_veto_layers_from_dir,
)

__all__ = [
    "ARCHAEOLOGICAL_BUILDING_VALUES",
    "ARCHAEOLOGICAL_HISTORIC_VALUES",
    "NON_VEHICULAR_HIGHWAY_TYPES",
    "TRANSFER_SOURCES",
    "US3DEP",
    "VEHICULAR_HIGHWAY_TYPES",
    "DemTile",
    "DownloadError",
    "LidarTile",
    "QueryError",
    "SourceError",
    "TransferSource",
    "VetoLayers",
    "aoi_bbox",
    "build_naip_export_url",
    "build_overpass_query",
    "enforce_cache_budget",
    "fetch_naip_rgba",
    "is_archaeological_building_tags",
    "load_preserved_southwest_labels",
    "load_veto_layers_from_dir",
]
