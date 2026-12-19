"""Deterministic GIS veto vector layers and Overpass query helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import geopandas
from pyproj import CRS

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

    from earthmark.geo import BBox

_LAYER_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("powerlines", ("power", "transmission")),
    ("roads", ("road", "highway")),
    ("buildings", ("building", "structure")),
    ("water", ("water", "hydro", "reservoir")),
    ("mines", ("mine", "quarry")),
)
_VECTOR_SUFFIXES: frozenset[str] = frozenset({".gpkg", ".geojson", ".parquet"})
ARCHAEOLOGICAL_BUILDING_VALUES: frozenset[str] = frozenset({"ruins", "ruin"})
ARCHAEOLOGICAL_HISTORIC_VALUES: frozenset[str] = frozenset(
    {"ruins", "archaeological_site", "fort", "monument", "memorial", "heritage"}
)
VEHICULAR_HIGHWAY_TYPES: frozenset[str] = frozenset(
    {
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "unclassified",
        "residential",
        "service",
        "living_street",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
        "tertiary_link",
        "busway",
        "road",
    }
)
NON_VEHICULAR_HIGHWAY_TYPES: frozenset[str] = frozenset(
    {
        "footway",
        "path",
        "steps",
        "bridleway",
        "pedestrian",
        "cycleway",
        "track",
        "corridor",
        "via_ferrata",
    }
)


@dataclass(slots=True)
class VetoLayers:
    """Veto-relevant vector geometries in the target metric CRS."""

    roads: list[BaseGeometry] = field(default_factory=list)
    buildings: list[BaseGeometry] = field(default_factory=list)
    water: list[BaseGeometry] = field(default_factory=list)
    powerlines: list[BaseGeometry] = field(default_factory=list)
    mines: list[BaseGeometry] = field(default_factory=list)

    def by_name(self, name: str) -> list[BaseGeometry]:
        """Return the geometry list for one named layer."""
        layers: dict[str, list[BaseGeometry]] = {
            "roads": self.roads,
            "buildings": self.buildings,
            "water": self.water,
            "powerlines": self.powerlines,
            "mines": self.mines,
        }
        try:
            return layers[name]
        except KeyError:
            msg = f"unknown veto layer {name!r}; expected one of {', '.join(sorted(layers))}"
            raise KeyError(msg) from None


def build_overpass_query(bbox: BBox, *, timeout_s: int = 30) -> str:
    """Build an Overpass QL query for the five veto feature families."""
    if timeout_s <= 0:
        msg = f"timeout_s must be positive, got {timeout_s}"
        raise ValueError(msg)
    lon_min, lat_min, lon_max, lat_max = bbox
    if lon_min >= lon_max or lat_min >= lat_max:
        msg = f"bbox must have increasing extents: {bbox}"
        raise ValueError(msg)
    area = f"{lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f}"
    highway_pattern = "|".join(sorted(VEHICULAR_HIGHWAY_TYPES))
    lines = [
        f"[out:json][timeout:{timeout_s}];",
        "(",
        f'  way["highway"~"^({highway_pattern})$"]({area});',
        f'  nwr["building"]({area});',
        f'  nwr["natural"="water"]({area});',
        f'  nwr["waterway"]({area});',
        f'  nwr["landuse"="reservoir"]({area});',
        f'  way["power"="line"]({area});',
        f'  way["power"="minor_line"]({area});',
        f'  nwr["landuse"="quarry"]({area});',
        f'  nwr["man_made"="mine"]({area});',
        f'  nwr["historic"="mine"]({area});',
        ");",
        "out geom;",
    ]
    return "\n".join(lines) + "\n"


def _layer_attribute(name: str) -> str | None:
    lowered = name.lower()
    for attribute, keywords in _LAYER_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return attribute
    return None


def _iter_layers(path: Path) -> Iterator[tuple[str, geopandas.GeoDataFrame]]:
    suffix = path.suffix.lower()
    if suffix == ".gpkg":
        layers = geopandas.list_layers(path)
        names = [str(name) for name in layers["name"].tolist()]
        for name in names:
            frame = cast("geopandas.GeoDataFrame", geopandas.read_file(path, layer=name))
            yield name, frame
        return
    if suffix == ".geojson":
        yield path.stem, cast("geopandas.GeoDataFrame", geopandas.read_file(path))
        return
    if suffix == ".parquet":
        yield path.stem, cast("geopandas.GeoDataFrame", geopandas.read_parquet(path))


def _is_non_vehicular_highway(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value not in VEHICULAR_HIGHWAY_TYPES


def is_archaeological_building_tags(tags: Mapping[str, object]) -> bool:
    """Return True when OSM tags describe an archaeological ruin or historic site."""
    building = tags.get("building")
    if isinstance(building, str) and building.strip().lower() in ARCHAEOLOGICAL_BUILDING_VALUES:
        return True
    historic = tags.get("historic")
    if isinstance(historic, str) and historic.strip().lower() in ARCHAEOLOGICAL_HISTORIC_VALUES:
        return True
    ruins = tags.get("ruins")
    return isinstance(ruins, str) and ruins.strip().lower() == "yes"


def _iter_bucket_geometries(
    projected: geopandas.GeoDataFrame,
    attribute: str,
) -> Iterator[BaseGeometry]:
    if attribute == "roads" and "highway" in projected.columns:
        for highway, geometry in zip(
            projected["highway"],
            projected.geometry,
            strict=True,
        ):
            if _is_non_vehicular_highway(highway):
                continue
            if geometry is not None and not geometry.is_empty:
                yield cast("BaseGeometry", geometry)
        return
    if attribute == "buildings":
        tag_columns = tuple(
            column for column in ("building", "historic", "ruins") if column in projected.columns
        )
        if tag_columns:
            yield from _iter_filtered_building_geometries(projected, tag_columns)
            return
    for geometry in projected.geometry:
        if geometry is not None and not geometry.is_empty:
            yield cast("BaseGeometry", geometry)


def _iter_filtered_building_geometries(
    projected: geopandas.GeoDataFrame,
    tag_columns: tuple[str, ...],
) -> Iterator[BaseGeometry]:
    for *values, geometry in zip(
        *(projected[column] for column in tag_columns),
        projected.geometry,
        strict=True,
    ):
        row_tags = dict(zip(tag_columns, values, strict=True))
        if is_archaeological_building_tags(row_tags):
            continue
        if geometry is not None and not geometry.is_empty:
            yield cast("BaseGeometry", geometry)


def _to_target_crs(gdf: geopandas.GeoDataFrame, target: CRS) -> geopandas.GeoDataFrame:
    if gdf.crs is None:
        return gdf.set_crs(target)
    if gdf.crs != target:
        return gdf.to_crs(target)
    return gdf


def load_veto_layers_from_dir(
    directory: Path,
    *,
    target_crs: str = "EPSG:32612",
) -> VetoLayers:
    """Load veto layers from GeoPackage, GeoJSON, or Parquet files.

    Layer names (or file stems) are matched to ``roads``, ``buildings``,
    ``water``, ``powerlines``, and ``mines`` by keyword, then reprojected to
    ``target_crs`` when needed.
    """
    target = CRS.from_user_input(target_crs)
    layers = VetoLayers()
    buckets: dict[str, list[BaseGeometry]] = {
        "roads": layers.roads,
        "buildings": layers.buildings,
        "water": layers.water,
        "powerlines": layers.powerlines,
        "mines": layers.mines,
    }
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _VECTOR_SUFFIXES:
            continue
        for layer_name, gdf in _iter_layers(path):
            attribute = _layer_attribute(layer_name) or _layer_attribute(path.stem)
            if attribute is None:
                continue
            projected = _to_target_crs(gdf, target)
            buckets[attribute].extend(_iter_bucket_geometries(projected, attribute))
    return layers
