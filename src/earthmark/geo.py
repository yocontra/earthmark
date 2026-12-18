"""Geospatial helpers for bounding boxes, distances, and public coordinates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

type BBox = tuple[float, float, float, float]
type LatLon = tuple[float, float]

EARTH_RADIUS_M = 6_371_008.8
METERS_PER_DEGREE_LAT = 111_320.0
PUBLIC_COORD_DECIMALS = 3


def _validate_lat_lon(lat: float, lon: float) -> None:
    if not -90.0 <= lat <= 90.0:
        msg = f"latitude out of range: {lat}"
        raise ValueError(msg)
    if not -180.0 <= lon <= 180.0:
        msg = f"longitude out of range: {lon}"
        raise ValueError(msg)


def bbox_around(lat: float, lon: float, buffer_m: float) -> BBox:
    """Return a WGS84 lon/lat bounding box around a point."""
    _validate_lat_lon(lat, lon)
    if buffer_m < 0:
        msg = f"buffer_m must be non-negative, got {buffer_m}"
        raise ValueError(msg)
    dlat = buffer_m / METERS_PER_DEGREE_LAT
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    dlon = buffer_m / (METERS_PER_DEGREE_LAT * cos_lat)
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def bbox_intersects(a: Sequence[float], b: Sequence[float]) -> bool:
    """Return True when two lon/lat bounding boxes overlap or touch."""
    if len(a) != 4 or len(b) != 4:
        msg = f"bounding boxes must have exactly four coordinates, got {len(a)} and {len(b)}"
        raise ValueError(msg)
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in meters between two WGS84 points."""
    _validate_lat_lon(lat1, lon1)
    _validate_lat_lon(lat2, lon2)
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def round_coords_for_public(
    lat: float,
    lon: float,
    *,
    decimals: int = PUBLIC_COORD_DECIMALS,
) -> LatLon:
    """Round a WGS84 coordinate pair to public-release precision."""
    if decimals < 0:
        msg = f"decimals must be non-negative, got {decimals}"
        raise ValueError(msg)
    _validate_lat_lon(lat, lon)
    return (round(lat, decimals), round(lon, decimals))
