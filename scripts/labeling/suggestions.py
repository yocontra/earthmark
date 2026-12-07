"""Turn Omni frontier or Codex polygons into stable UI suggestions.

Omni frontier predictions are preferred when ``data_hires/frontier/predictions``
contains them; otherwise the legacy Codex ``filled.png`` path is used. The raw
Codex output is deliberately verbose: Wupatki s4 arrives as 37 wall/room
fragments, Kinishba as 346. A reviewer wants compounds, not a wall of walls.
This module merges touching fragments, drops slivers and road/wall artifacts,
and emits polygon suggestions in crop pixel coordinates (origin top-left,
``0..size``) with deterministic ids.

Persistence and HTTP live elsewhere; this module is pure geometry + JSON I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from PIL import Image
from shapely.errors import GEOSException
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

# --- Tuning constants (development diagnostic; see tests + metric table) -----------------
MERGE_BUFFER_PX = 1.0
MIN_AREA_M2 = 5.0
RECTANGLE_FILL = 0.82
MAX_ASPECT = 6.0
L_SHAPED_ASPECT = 3.5
L_SHAPED_MIN_FILL = 0.45
SIMPLIFY_PX = 0.6
DEDUPE_IOU = 0.55
MAX_SUGGESTIONS = 200
FRONTIER_DEDUPE_IOU = 0.55
MIN_RING_POINTS = 3
MIN_LINE_POINTS = 2
CHAIKIN_MIN_POINTS = 4
QUAD_SIDES = 4
MIN_SIDE_LENGTH = 1e-9
MAX_DESCRIPTION_CHARS = 500
MIN_POINT_COORDS = 2

# Pure-red paint detection for ``filled.png`` (the raster render of the AI polygons).
RED_MIN = 200
RED_MAX_OFF = 80
RED_RATIO = 1.8
RED_MAX_FRACTION = 0.25
RED_CLOSE_PX = 3

SOURCE = "codex_fill"
FRONTIER_SOURCE = "frontier"


@dataclass(frozen=True, slots=True)
class _Fragment:
    """One parsed AI polygon plus enough provenance to keep descriptions."""

    polygon: Polygon
    name: str = ""
    description: str = ""
    source: str = SOURCE


# --- Public API --------------------------------------------------------------------------


def load_suggestions(crop: str, meta: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    """Return compound suggestions for ``crop`` in crop pixel coordinates.

    Vector polygons in ``data_hires/codex_fill/<crop>/structures.geojson`` are
    authoritative.  If that file has no usable geometry, the pure-red raster
    ``filled.png`` is used as a fallback only when it yields plausible regions.

    Args:
        crop: Crop/site stem, e.g. ``"kinishba"``.
        meta: Crop metadata containing ``half_m`` and optionally ``size``.
        root: Repository root containing ``data_hires/``.

    Returns:
        Largest-first list of ``{id, source, name, points, score, area_px,
        description}`` dictionaries.  Points are ``[x, y]`` floats within the
        image bounds; ids are deterministic for the same geometry.
    """
    frontier = _load_frontier_predictions(crop, root)
    if frontier:
        return frontier

    fragments = _load_vector_fragments(crop, root)
    suggestions = _suggestions_from_fragments(
        crop, fragments, meta, merge_px=MERGE_BUFFER_PX, filters=True
    )
    if suggestions:
        return suggestions

    # Only fall back when the vector artifact produced no usable shape at all.
    if not fragments:
        red = _load_red_fragments(crop, root, meta)
        return _suggestions_from_fragments(crop, red, meta, merge_px=MERGE_BUFFER_PX, filters=True)
    return []


def _suggestions_from_fragments(
    crop: str,
    fragments: list[_Fragment],
    meta: dict[str, Any],
    *,
    merge_px: float | None,
    filters: bool,
) -> list[dict[str, Any]]:
    """Post-process fragments.  ``merge_px=None`` keeps raw components (diagnostic)."""
    if not fragments:
        return []

    size, px_per_m = _scale(meta)
    parts, owners = _merge_fragments(fragments, merge_px)

    kept: list[tuple[Polygon, list[_Fragment]]] = []
    for part, group in zip(parts, owners, strict=True):
        cleaned = _clean_part(part, size)
        if cleaned is None:
            continue
        if filters and not _passes_filters(cleaned, px_per_m):
            continue
        kept.append((cleaned, group))

    kept = _dedupe(kept)
    kept.sort(key=lambda item: (-item[0].area, _geometry_key(item[0])))
    kept = kept[:MAX_SUGGESTIONS]

    suggestions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for part, group in kept:
        identifier = _stable_id(crop, part, seen_ids)
        seen_ids.add(identifier)
        name, description = _describe(group)
        suggestions.append(
            {
                "id": identifier,
                "source": SOURCE,
                "name": name,
                "points": _points(part),
                "score": 0.0,
                "area_px": round(float(part.area), 2),
                "description": description,
            }
        )
    return suggestions


def _load_frontier_predictions(crop: str, root: Path) -> list[dict[str, Any]]:
    """Load frontend-ready wall lines and closed structure proposals."""
    path = Path(root) / "data_hires" / "frontier" / "predictions" / f"{crop}.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return []
    proposals = payload.get("proposals", []) if isinstance(payload, dict) else []
    if not isinstance(proposals, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for index, proposal in enumerate(proposals):
        if not isinstance(proposal, dict):
            continue
        points = proposal.get("points")
        if not isinstance(points, list):
            continue
        score = proposal.get("score", 0.0)
        try:
            score_float = float(score)
        except TypeError, ValueError:
            score_float = 0.0
        name = str(proposal.get("name") or f"{crop} frontier {index + 1}")
        kind = str(proposal.get("kind", "polygon"))
        try:
            coords = [(float(point[0]), float(point[1])) for point in points]
        except TypeError, ValueError, IndexError:
            continue
        if kind == "line":
            if len(coords) < MIN_LINE_POINTS:
                continue
            line = LineString(coords).simplify(0.75, preserve_topology=False)
            if line.is_empty or len(line.coords) < MIN_LINE_POINTS:
                continue
            cleaned.append(
                {
                    "id": str(proposal.get("id") or f"frontier-{crop}-wall-{index:04d}"),
                    "source": FRONTIER_SOURCE,
                    "kind": "line",
                    "name": name,
                    "points": [[float(x), float(y)] for x, y in line.coords],
                    "score": max(0.0, min(1.0, score_float)),
                    "area_px": 0.0,
                    "description": str(proposal.get("description", "Omni wall draft")),
                }
            )
            continue
        if len(coords) < MIN_RING_POINTS:
            continue
        polygon = Polygon(coords)
        if polygon.is_empty or polygon.area <= 0:
            continue
        polygon = _smooth_part(polygon, 1024.0) or polygon
        cleaned.append(
            {
                "id": str(proposal.get("id") or f"frontier-{crop}-{index:04d}"),
                "source": FRONTIER_SOURCE,
                "kind": "polygon",
                "name": name,
                "points": [[float(x), float(y)] for x, y in polygon.exterior.coords[:-1]],
                "score": max(0.0, min(1.0, score_float)),
                "area_px": float(polygon.area),
                "description": str(proposal.get("description", "Omni frontier proposal")),
            }
        )
    cleaned = _dedupe_suggestions(cleaned)
    cleaned.sort(key=lambda item: (-item["score"], -item["area_px"]))
    return cleaned[:MAX_SUGGESTIONS]


def _dedupe_suggestions(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep larger proposals when boxes overlap heavily or contain one another."""
    kept: list[dict[str, Any]] = []
    line_keys: set[tuple[tuple[float, float], ...]] = set()
    for item in sorted(items, key=lambda value: -float(value.get("area_px", 0.0))):
        if item.get("kind") == "line":
            key = _line_key(item)
            if key in line_keys:
                continue
            line_keys.add(key)
            kept.append(item)
            continue
        polygon = Polygon(item["points"])
        duplicate = False
        for existing in kept:
            if existing.get("kind") == "line":
                continue
            other = Polygon(existing["points"])
            intersection = polygon.intersection(other).area
            if intersection <= 0:
                continue
            union = polygon.union(other).area
            if union > 0 and intersection / union >= FRONTIER_DEDUPE_IOU:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def _line_key(item: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    """Canonical key for an open line, ignoring direction and noise."""
    points = tuple((round(float(x), 3), round(float(y), 3)) for x, y in item.get("points") or [])
    if points and points[0] > points[-1]:
        points = tuple(reversed(points))
    return points


# --- Geometry pipeline -------------------------------------------------------------------


def _scale(meta: dict[str, Any]) -> tuple[float, float]:
    raw_size = meta.get("size", [1024, 1024])
    size = float(raw_size[0]) if isinstance(raw_size, (list, tuple)) else float(raw_size)
    half_m = float(meta["half_m"])
    if size <= 0 or half_m <= 0:
        msg = f"invalid crop scale: size={size}, half_m={half_m}"
        raise ValueError(msg)
    return size, size / (2.0 * half_m)


def _merge_fragments(
    fragments: list[_Fragment], merge_px: float | None
) -> tuple[list[Polygon], list[list[_Fragment]]]:
    if merge_px is None:
        parts = [frag.polygon for frag in fragments]
        return parts, [[frag] for frag in fragments]

    buffered = [frag.polygon.buffer(merge_px) for frag in fragments]
    merged = unary_union(buffered)
    if merge_px > 0:
        merged = merged.buffer(-merge_px)
    parts = _explode_polygons(merged)
    if not parts:
        return [], []

    owners: list[list[_Fragment]] = []
    for part in parts:
        group = [
            frag
            for frag in fragments
            if part.intersects(frag.polygon)
            or part.distance(frag.polygon) <= merge_px + 1.0
            or part.contains(frag.polygon.representative_point())
        ]
        owners.append(group)
    return parts, owners


def _explode_polygons(geometry: Any) -> list[Polygon]:
    """Flatten a (possibly nested) geometry into valid, non-empty polygons."""
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        out: list[Polygon] = []
        for geom in geometry.geoms:
            out.extend(_explode_polygons(geom))
        return out
    return []


def _largest_polygon(geometry: Any) -> Polygon | None:
    polygons = _explode_polygons(geometry)
    if not polygons:
        return None
    return max(polygons, key=lambda item: item.area)


def _chaikin(points: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    """Corner-cut a closed ring without collapsing short edges."""
    ring = _dedupe_consecutive(points)
    if len(ring) < CHAIKIN_MIN_POINTS or iterations <= 0:
        return ring
    if ring[0] == ring[-1]:
        ring = ring[:-1]
    for _ in range(iterations):
        if len(ring) < CHAIKIN_MIN_POINTS:
            break
        out: list[tuple[float, float]] = []
        for index, first in enumerate(ring):
            second = ring[(index + 1) % len(ring)]
            out.extend(
                (
                    (0.75 * first[0] + 0.25 * second[0], 0.75 * first[1] + 0.25 * second[1]),
                    (0.25 * first[0] + 0.75 * second[0], 0.25 * first[1] + 0.75 * second[1]),
                )
            )
        ring = out
    return ring


def _smooth_part(part: Polygon, size: float) -> Polygon | None:
    """Smooth SAM/box outlines and fit near-rectangular compounds cleanly."""
    if part.is_empty:
        return None
    try:
        coords = [(float(x), float(y)) for x, y in part.exterior.coords]
        ring = _chaikin(coords, iterations=2)
        if len(ring) < MIN_RING_POINTS:
            return None
        candidate = Polygon(ring)
        if not candidate.is_valid:
            candidate = _repair(candidate)
        if candidate is None or candidate.is_empty:
            return None
        tolerance = max(1.0, min(3.0, candidate.length / 200.0))
        candidate = candidate.simplify(tolerance, preserve_topology=True)
        candidate = candidate.buffer(0.45, join_style=1).buffer(-0.45, join_style=1)
        candidate = candidate.simplify(1.0, preserve_topology=True)
        if candidate.is_empty:
            return None
        rectangle = candidate.minimum_rotated_rectangle
        if rectangle.area > 0 and candidate.area / rectangle.area >= RECTANGLE_FILL:
            candidate = rectangle
        return _clamp_polygon(candidate, size)
    except TypeError, ValueError, GEOSException:
        return None


def _clean_part(part: Polygon, size: float) -> Polygon | None:
    if part.is_empty:
        return None
    clipped = _clip(part, size)
    if clipped is None:
        return None
    if not clipped.is_valid:
        clipped = _repair(clipped)
    if clipped is None:
        return None
    smoothed = _smooth_part(clipped, size)
    if smoothed is None:
        return None
    simplified = smoothed.simplify(SIMPLIFY_PX, preserve_topology=True)
    if simplified.is_empty:
        return None
    clamped = _clamp_polygon(simplified, size)
    if clamped is None:
        return None
    return clamped if len(_unique_points(clamped)) >= MIN_RING_POINTS else None


def _clip(part: Polygon, size: float) -> Polygon | None:
    try:
        clipped = part.intersection(box(0.0, 0.0, size, size))
    except GEOSException:
        return None
    return _largest_polygon(clipped)


def _repair(part: Polygon) -> Polygon | None:
    try:
        fixed = make_valid(part)
    except GEOSException:
        try:
            fixed = part.buffer(0)
        except GEOSException:
            return None
    return _largest_polygon(fixed)


def _clamp_polygon(part: Polygon, size: float) -> Polygon | None:
    coords = [
        (min(max(float(x), 0.0), size), min(max(float(y), 0.0), size))
        for x, y in part.exterior.coords
    ]
    coords = _dedupe_consecutive(coords)
    if len(coords) < MIN_RING_POINTS:
        return None
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) < MIN_RING_POINTS:
        return None
    candidate = Polygon(coords)
    if candidate.is_empty or candidate.area <= 0:
        return None
    if not candidate.is_valid:
        candidate = _repair(candidate)
    if candidate is None or candidate.is_empty or candidate.area <= 0:
        return None
    return candidate


def _passes_filters(part: Polygon, px_per_m: float) -> bool:
    """Sliver + road/wall + L-shape rejection, measured against human labels."""
    area_px = part.area
    if area_px < MIN_AREA_M2 * px_per_m * px_per_m:
        return False
    aspect, fill = _aspect_and_fill(part)
    if aspect > MAX_ASPECT:
        return False
    return not (aspect > L_SHAPED_ASPECT and fill < L_SHAPED_MIN_FILL)


def _aspect_and_fill(part: Polygon) -> tuple[float, float]:
    if part.is_empty or part.area <= 0:
        return math.inf, 0.0
    # ``minimum_rotated_rectangle`` is an untyped property in shapely 2.x.
    rect = cast("Polygon | None", part.minimum_rotated_rectangle)
    if rect is None or rect.is_empty:
        return math.inf, 0.0
    corners = list(rect.exterior.coords)[:QUAD_SIDES]
    if len(corners) < QUAD_SIDES:
        return math.inf, 0.0
    sides = [
        math.dist(corners[index], corners[(index + 1) % QUAD_SIDES]) for index in range(QUAD_SIDES)
    ]
    longest = max(sides)
    shortest = min(sides)
    if shortest <= MIN_SIDE_LENGTH:
        return math.inf, 0.0
    return longest / shortest, float(part.area) / float(rect.area)


def _dedupe(parts: list[tuple[Polygon, list[_Fragment]]]) -> list[tuple[Polygon, list[_Fragment]]]:
    ordered = sorted(parts, key=lambda item: -item[0].area)
    unique: list[tuple[Polygon, list[_Fragment]]] = []
    for part, group in ordered:
        duplicate = False
        for existing, _ in unique:
            if existing.covers(part) and existing.area > part.area * 1.05:
                duplicate = True
                break
            overlap = part.intersection(existing).area
            smaller = min(part.area, existing.area)
            if smaller > 0 and overlap / smaller > DEDUPE_IOU:
                duplicate = True
                break
        if not duplicate:
            unique.append((part, group))
    return unique


def _points(part: Polygon) -> list[list[float]]:
    return [[round(float(x), 3), round(float(y), 3)] for x, y in part.exterior.coords[:-1]]


def _unique_points(part: Polygon) -> list[tuple[float, float]]:
    return _dedupe_consecutive([(float(x), float(y)) for x, y in part.exterior.coords])


def _dedupe_consecutive(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for point in points:
        if not out or point != out[-1]:
            out.append(point)
    return out


def _geometry_key(part: Polygon) -> tuple[float, float, float]:
    centroid = part.centroid
    return (round(centroid.x, 3), round(centroid.y, 3), round(part.area, 3))


def _stable_id(crop: str, part: Polygon, seen: set[str]) -> str:
    ring = [[round(float(x), 3), round(float(y), 3)] for x, y in part.exterior.coords]
    payload = json.dumps(ring, separators=(",", ":"))
    digest = hashlib.sha256(f"{crop}|{SOURCE}|{payload}".encode()).hexdigest()[:12]
    identifier = f"{SOURCE}-{digest}"
    if identifier not in seen:
        return identifier
    suffix = 2
    while f"{identifier}-{suffix}" in seen:
        suffix += 1
    return f"{identifier}-{suffix}"


def _describe(group: list[_Fragment]) -> tuple[str, str]:
    names = [frag.name for frag in group if frag.name]
    name = names[0] if len(group) == 1 and names else "compound"
    seen: set[str] = set()
    descriptions: list[str] = []
    for frag in group:
        text = frag.description.strip()
        if text and text not in seen:
            seen.add(text)
            descriptions.append(text)
    description = " | ".join(descriptions)
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[: MAX_DESCRIPTION_CHARS - 3].rstrip() + "..."
    return name, description


# --- Input readers -----------------------------------------------------------------------


def _load_vector_fragments(crop: str, root: Path) -> list[_Fragment]:
    base = Path(root) / "data_hires" / "codex_fill" / crop
    # The refined file is produced by scripts/refine_codex_multimodal.py and
    # reviews the same proposals with both satellite and registered LiDAR.
    path = base / "structures.refined.geojson"
    if not path.exists():
        path = base / "structures.geojson"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []
    features = payload.get("features")
    if not isinstance(features, list):
        return []

    fragments: list[_Fragment] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties")
        props = properties if isinstance(properties, dict) else {}
        name = str(props.get("name") or props.get("kind") or feature.get("name") or "").strip()
        description = str(props.get("description") or feature.get("reason") or "").strip()
        fragments.extend(
            _Fragment(polygon=polygon, name=name, description=description, source=SOURCE)
            for polygon in _geometry_polygons(feature.get("geometry"))
        )
    return fragments


def _geometry_polygons(geometry: Any) -> list[Polygon]:
    if not isinstance(geometry, dict):
        return []
    kind = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list):
        return []

    rings_list: list[list[Any]] = []
    if kind == "Polygon":
        rings_list = [coordinates]
    elif kind == "MultiPolygon":
        rings_list = [item for item in coordinates if isinstance(item, list)]

    out: list[Polygon] = []
    for rings in rings_list:
        if not rings or not isinstance(rings[0], list):
            continue
        shell = _ring(rings[0])
        if len(shell) < MIN_RING_POINTS:
            continue
        try:
            # Filled outer footprint: ignore interior holes, matching the
            # annotation reference semantics for enclosures.
            candidate = Polygon(shell)
        except TypeError, ValueError, GEOSException:
            continue
        if candidate.is_empty:
            continue
        if not candidate.is_valid:
            candidate = _repair(candidate)
        if candidate is None or candidate.is_empty or candidate.area <= 0:
            continue
        out.append(candidate)
    return out


def _ring(ring: Any) -> list[tuple[float, float]]:
    if not isinstance(ring, list):
        return []
    out: list[tuple[float, float]] = []
    for point in ring:
        if not isinstance(point, (list, tuple)) or len(point) < MIN_POINT_COORDS:
            continue
        try:
            out.append((float(point[0]), float(point[1])))
        except TypeError, ValueError:
            continue
    return _dedupe_consecutive(out)


def _load_red_fragments(crop: str, root: Path, meta: dict[str, Any]) -> list[_Fragment]:
    path = Path(root) / "data_hires" / "codex_fill" / crop / "filled.png"
    if not path.exists():
        return []
    _, px_per_m = _scale(meta)
    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    except OSError, ValueError:
        return []

    red, green, blue = (rgb[..., index].astype(np.int16) for index in range(3))
    mask = (
        (red >= RED_MIN)
        & (green <= RED_MAX_OFF)
        & (blue <= RED_MAX_OFF)
        & (red >= RED_RATIO * np.maximum(green, blue))
    ).astype(np.uint8)
    fraction = float(mask.sum()) / float(mask.size)
    if fraction <= 0.0 or fraction > RED_MAX_FRACTION:
        return []

    kernel = np.ones((RED_CLOSE_PX, RED_CLOSE_PX), np.uint8)
    mask = cv2.morphologyEx(mask * 255, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area_px = MIN_AREA_M2 * px_per_m * px_per_m
    fragments: list[_Fragment] = []
    for contour in contours:
        if float(cv2.contourArea(contour)) < min_area_px:
            continue
        epsilon = max(0.5, 0.005 * float(cv2.arcLength(contour, closed=True)))
        approx = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(approx) < MIN_RING_POINTS:
            continue
        polygon = Polygon([(float(x), float(y)) for x, y in approx])
        if polygon.is_empty or polygon.area <= 0:
            continue
        if not polygon.is_valid:
            polygon = _repair(polygon)
        if polygon is None or polygon.is_empty:
            continue
        fragments.append(
            _Fragment(
                polygon=polygon,
                name="filled region",
                description="vectorized from filled.png (no vector geometry)",
                source=SOURCE,
            )
        )
    return fragments
