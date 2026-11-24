"""Small, dependency-light geospatial helpers used across modules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from shapely.geometry import Point, Polygon, box

BBox = tuple[float, float, float, float]


def bbox_around(lat: float, lon: float, buffer_m: float) -> BBox:
    """Approximate WGS84 bbox around a point for AOI queries."""
    dlat = buffer_m / 111_320.0
    dlon = buffer_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def bbox_union(boxes: Iterable[Sequence[float]]) -> BBox:
    vals = list(boxes)
    if not vals:
        msg = "empty bbox list"
        raise ValueError(msg)
    return (
        min(b[0] for b in vals),
        min(b[1] for b in vals),
        max(b[2] for b in vals),
        max(b[3] for b in vals),
    )


def bbox_intersects(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def bbox_polygon(bbox: Sequence[float]) -> Polygon:
    return box(*bbox)


def point_from_latlon(lat: float, lon: float) -> Point:
    return Point(lon, lat)


def metric_buffer(lat: float, lon: float, radius_m: float) -> Polygon:
    """Small-area local metric approximation; fine for AOI-scale buffers."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def nms_boxes(boxes: list[dict[str, float]], iou_threshold: float = 0.2) -> list[dict[str, float]]:
    """Greedy NMS over dicts with x1,y1,x2,y2,score."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda item: item.get("score", 0.0), reverse=True)
    keep: list[dict[str, float]] = []
    for candidate in ordered:
        discard = False
        for kept in keep:
            ix1, iy1 = max(candidate["x1"], kept["x1"]), max(candidate["y1"], kept["y1"])
            ix2, iy2 = min(candidate["x2"], kept["x2"]), min(candidate["y2"], kept["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area = max(
                1e-9, (candidate["x2"] - candidate["x1"]) * (candidate["y2"] - candidate["y1"])
            )
            area_kept = max(1e-9, (kept["x2"] - kept["x1"]) * (kept["y2"] - kept["y1"]))
            if inter / max(1e-9, area + area_kept - inter) > iou_threshold:
                discard = True
                break
        if not discard:
            keep.append(candidate)
    return keep
