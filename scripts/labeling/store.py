"""File-backed store for human structure labels.

The store owns all reads and writes below ``data_hires``.  It deliberately keeps
the on-disk schema small: label JSON files contain crop-pixel coordinates only;
lon/lat conversion happens exclusively in the canonical export.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from shapely.geometry import LineString, Polygon, mapping

ROOT = Path(__file__).resolve().parents[2]

MIN_POLYGON_POINTS = 3
MIN_LINE_POINTS = 2
MIN_POINT_COMPONENTS = 2

# Dedupe constants mirror the legacy annotate_ui.py behaviour.  A polygon is
# discarded if an already accepted polygon contains it (with a 5 % area
# advantage), if their centroids are closer than 8 px, or if the intersection
# covers more than 60 % of the smaller polygon.
DEDUPE_SAVE_DISTANCE_PX = 8.0
DEDUPE_SAVE_OVERLAP = 0.6
DEDUPE_CONTAIN_AREA_RATIO = 1.05

COORD_EPSILON = 1e-9
STATUS_LABELED = "labeled"
STATUS_REVIEWED_EMPTY = "reviewed-empty"
STATUS_UNREVIEWED = "unreviewed"

_SUB_CROP = re.compile(r"^(?P<parent>.+)_s\d+$")

Json = dict[str, Any]


class CropNotFoundError(LookupError):
    """Raised when a crop has no meta JSON (or no requested asset)."""

    def __init__(self, crop: str) -> None:
        self.crop = crop
        super().__init__(f"unknown crop: {crop}")


class InvalidGeometryError(ValueError):
    """Raised when a submitted shape cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_json_write(path: Path, payload: Json) -> None:
    """Write JSON via a same-directory temp file, fsync, and ``Path.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_unlink(path: Path) -> None:
    path.unlink(missing_ok=True)
    _fsync_dir(path.parent)


def _asset_version(path: Path | None) -> int:
    """Return a change detector for cache-busted image URLs.

    ``st_mtime_ns`` changes whenever a raster is regenerated, including two
    writes inside the same wall-clock second, so the browser cannot keep a
    stale satellite or lidar tile.
    """
    if path is None:
        return 0
    try:
        return int(path.stat().st_mtime_ns)
    except OSError:
        return 0


def _coerce_float(value: object, *, error: str) -> float:
    """Convert a JSON scalar to ``float`` or raise ``InvalidGeometryError``."""
    if not isinstance(value, (int, float, str)):
        raise InvalidGeometryError(error)
    try:
        return float(value)
    except ValueError as exc:
        raise InvalidGeometryError(error) from exc


def _float_or_zero(value: object) -> float:
    """Return ``value`` as a float, falling back to ``0.0`` for unusable input."""
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _coerce_points(raw: object, *, label: str) -> list[list[float]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        message = f"{label} points must be a list of [x, y] pairs"
        raise InvalidGeometryError(message)
    points: list[list[float]] = []
    for point in raw:
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)):
            message = f"{label} point must be an [x, y] pair"
            raise InvalidGeometryError(message)
        if len(point) < MIN_POINT_COMPONENTS:
            message = f"{label} point must contain x and y"
            raise InvalidGeometryError(message)
        x = _coerce_float(point[0], error=f"{label} coordinates must be numbers")
        y = _coerce_float(point[1], error=f"{label} coordinates must be numbers")
        if not (math.isfinite(x) and math.isfinite(y)):
            message = f"{label} coordinates must be finite"
            raise InvalidGeometryError(message)
        if (
            points
            and abs(x - points[-1][0]) <= COORD_EPSILON
            and (abs(y - points[-1][1]) <= COORD_EPSILON)
        ):
            continue
        points.append([x, y])
    # Canonical shape is an open ring: drop an explicit closing point.
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def _polygon(points: Sequence[Sequence[float]]) -> Polygon:
    shape = Polygon(points)
    if not shape.is_valid:
        repaired = shape.buffer(0)
        if isinstance(repaired, Polygon):
            shape = repaired
    return shape


def dedupe_polygons(polygons: list[list[list[float]]]) -> list[list[list[float]]]:
    """Drop consecutive duplicates and overlapping/contained polygons.

    Containment semantics are identical to the legacy harness: the larger
    polygon wins when it covers the smaller one by more than
    ``DEDUPE_CONTAIN_AREA_RATIO``; near-identical centroids and strongly
    overlapping shapes are treated as the same feature.
    """
    kept: list[list[list[float]]] = []
    seen: list[Polygon] = []
    for pixels in polygons:
        candidate = _polygon(pixels)
        if candidate.is_empty or candidate.area <= 0.0:
            continue
        duplicate = False
        index = 0
        while index < len(seen):
            existing = seen[index]
            if (
                existing.covers(candidate)
                and existing.area > candidate.area * DEDUPE_CONTAIN_AREA_RATIO
            ):
                duplicate = True
                break
            if (
                candidate.covers(existing)
                and candidate.area > existing.area * DEDUPE_CONTAIN_AREA_RATIO
            ):
                seen.pop(index)
                kept.pop(index)
                continue
            if candidate.centroid.distance(existing.centroid) < DEDUPE_SAVE_DISTANCE_PX:
                duplicate = True
                break
            intersection = candidate.intersection(existing).area
            smaller = min(candidate.area, existing.area)
            if smaller > 0.0 and intersection / smaller > DEDUPE_SAVE_OVERLAP:
                duplicate = True
                break
            index += 1
        if duplicate:
            continue
        seen.append(candidate)
        kept.append(pixels)
    return kept


def _normalise_polygons(raw: object) -> list[list[list[float]]]:
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        message = "polygons must be a list"
        raise InvalidGeometryError(message)
    polygons: list[list[list[float]]] = []
    for item in raw:
        # Label bodies submit plain coordinate rings.  A 2-point shape is a
        # line, never a polygon, so it must not be coerced here even when the
        # caller forgot to use the ``lines`` field.
        points = _coerce_points(item, label="polygon")
        if len(points) < MIN_POLYGON_POINTS:
            continue
        polygons.append(points)
    return dedupe_polygons(polygons)


def _normalise_lines(raw: object) -> list[list[list[float]]]:
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        message = "lines must be a list"
        raise InvalidGeometryError(message)
    lines: list[list[list[float]]] = []
    for item in raw:
        points = _coerce_points(item, label="line")
        if len(points) < MIN_LINE_POINTS:
            continue
        lines.append(points)
    return lines


def _suppressed(raw: object) -> list[int | str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    values: list[int | str] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        if isinstance(item, int) or (isinstance(item, str) and item):
            values.append(item)
    return values


def _clean_suggestions(raw: object, *, crop: str) -> list[Json]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    cleaned: list[Json] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        try:
            points = _coerce_points(item.get("points"), label=f"{crop} suggestion")
        except InvalidGeometryError:
            continue
        kind = "line" if item.get("kind") == "line" else "polygon"
        minimum = MIN_LINE_POINTS if kind == "line" else MIN_POLYGON_POINTS
        if len(points) < minimum:
            continue
        score_value = _float_or_zero(item.get("score", 0.0))
        area_value = _float_or_zero(item.get("area_px", 0.0))
        cleaned.append(
            {
                "id": item.get("id", index),
                "source": str(item.get("source", "")),
                "name": str(item.get("name", "")),
                "kind": kind,
                "points": points,
                "score": score_value if math.isfinite(score_value) else 0.0,
                "area_px": area_value if math.isfinite(area_value) else 0.0,
            }
        )
    return cleaned


def _load_suggestions(crop: str, meta: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    """Load proposals from the sibling suggestions module when it exists."""
    try:
        from .suggestions import load_suggestions
    except ImportError:
        return []
    return load_suggestions(crop, meta, root)


def _status(human: Mapping[str, Any]) -> str:
    if human.get("polygons") or human.get("lines"):
        return STATUS_LABELED
    if human.get("reviewed"):
        return STATUS_REVIEWED_EMPTY
    return STATUS_UNREVIEWED


def _pixels_to_lonlat(
    points: Sequence[Sequence[float]],
    *,
    width: float,
    height: float,
    west: float,
    south: float,
    east: float,
    north: float,
) -> list[list[float]]:
    return [
        [
            west + (float(x) / width) * (east - west),
            north - (float(y) / height) * (north - south),
        ]
        for x, y in points
    ]


class LabelStore:
    """Thread-safe, file-backed crop label store."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else ROOT
        self.crops_dir = self.root / "data_hires" / "annotation_crops"
        self.lidar_hi_dir = self.root / "data_hires" / "lidar_hi"
        self.lidar_registered_dir = self.root / "data_hires" / "lidar_registered"
        self.human_dir = self.root / "data_hires" / "human_labels"
        self.labels_dir = self.root / "data_hires" / "labels"
        self.config_path = self.root / "configs" / "regions" / "az_hires.yaml"
        self.gpkg_path = self.labels_dir / "reviewed_labels.gpkg"
        self.audit_path = self.root / "data_hires" / "audit" / "crop_audit.json"
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._export_lock = threading.Lock()

    # -- paths and metadata -------------------------------------------------

    @staticmethod
    def _validate_crop(crop: str) -> None:
        if not crop or crop in {".", ".."} or "/" in crop or "\\" in crop or "\x00" in crop:
            raise CropNotFoundError(crop)

    def _lock(self, crop: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(crop)
            if lock is None:
                lock = threading.Lock()
                self._locks[crop] = lock
            return lock

    def meta(self, crop: str) -> dict[str, Any]:
        self._validate_crop(crop)
        path = self.crops_dir / f"{crop}.json"
        if not path.is_file():
            raise CropNotFoundError(crop)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CropNotFoundError(crop) from exc
        if not isinstance(payload, dict):
            raise CropNotFoundError(crop)
        return payload

    def _lidar_path(self, crop: str) -> Path | None:
        self._validate_crop(crop)
        # Prefer the structure-focused layer (intensity high-pass fused with
        # hillshade). Bare-earth LRM flattens low masonry walls and is very
        # noisy on steep, rocky sites, so it is only a last resort.
        candidates = (
            self.lidar_hi_dir / crop / "structure_legacy.png",
            self.lidar_hi_dir / crop / "structure_0p25m_preview.png",
            self.lidar_hi_dir / crop / "hillshade_multi_0p25m_preview.png",
            self.lidar_hi_dir / crop / "hillshade_multi_0p5m.png",
            self.lidar_hi_dir / crop / "lrm_0p25m_preview.png",
            self.lidar_hi_dir / crop / "lrm_0p5m.png",
            self.lidar_registered_dir / f"{crop}.png",
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if candidate.parent.name == "lidar_registered":
                sidecar = candidate.with_suffix(".json")
                try:
                    info = json.loads(sidecar.read_text(encoding="utf-8"))
                except OSError, json.JSONDecodeError:
                    info = {}
                if info.get("kind") == "dem_relief":
                    # A regional DEM is not lidar. Do not present it as one.
                    continue
            return candidate
        # Never show an unregistered legacy raster: its extent is not the
        # annotation extent and labels would visibly shift between views.
        return None

    @staticmethod
    def _lidar_label(crop: str, lidar_path: Path | None) -> str:
        if lidar_path is None:
            return ""
        if lidar_path.parent.name == crop:
            hi_meta_path = lidar_path.with_name("meta.json")
            try:
                hi_meta = json.loads(hi_meta_path.read_text(encoding="utf-8"))
            except OSError, json.JSONDecodeError:
                hi_meta = {}
            source = hi_meta.get("source", {}) if isinstance(hi_meta, Mapping) else {}
            quality = str(source.get("quality_level", "")).replace(" ", "") or "QL?"
            detail = str(hi_meta.get("detail", "native"))
            if lidar_path.name == "structure_legacy.png":
                label = f"Lidar {quality} · 0.1 m wall relief (label-aligned)"
            elif lidar_path.name.startswith("structure_"):
                label = f"Lidar {quality} · 0.25 m structure view"
            elif lidar_path.name.startswith("hillshade_"):
                label = f"Lidar {quality} · 0.25 m hillshade"
            elif (hi_meta_path.parent / "lrm_0p25m_preview.png").is_file():
                label = f"Lidar {quality} · 0.25 m preview"
            elif detail != "native":
                label = f"Lidar {quality} · interpolated 0.5 m"
            else:
                label = f"Lidar {quality} · 0.5 m"
            return label
        if lidar_path.parent.name == "lidar_registered":
            sidecar = lidar_path.with_suffix(".json")
            try:
                info = json.loads(sidecar.read_text(encoding="utf-8"))
            except OSError, json.JSONDecodeError:
                info = {}
            if info.get("kind") == "dem_relief":
                native = float(info.get("native_resolution_m") or 10.0)
                return f"3DEP DEM terrain · {native:.0f} m (no lidar)"
            return "Lidar terrain · registered 1 m"
        return "Lidar 1 m preview"

    def image_path(self, crop: str, *, lidar: bool = False) -> Path:
        self._validate_crop(crop)
        if lidar:
            path = self._lidar_path(crop)
        else:
            path = self.crops_dir / f"{crop}.png"
            if not path.is_file():
                path = None
        if path is None:
            raise CropNotFoundError(crop)
        return path

    # -- human labels -------------------------------------------------------

    def _human_path(self, crop: str) -> Path:
        return self.human_dir / f"{crop}.json"

    @staticmethod
    def _empty_human() -> Json:
        return {
            "polygons": [],
            "lines": [],
            "notes": "",
            "reviewed": False,
            "suppress_ai": False,
            "suppressed_ai": [],
            "updated": "",
        }

    def human(self, crop: str) -> Json:
        path = self._human_path(crop)
        if not path.is_file():
            return self._empty_human()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            return self._empty_human()
        if not isinstance(payload, dict):
            return self._empty_human()
        polygons: list[list[list[float]]] = []
        for item in payload.get("polygons") or []:
            try:
                points = _coerce_points(item, label="polygon")
            except InvalidGeometryError:
                continue
            if len(points) >= MIN_POLYGON_POINTS:
                polygons.append(points)
        lines: list[list[list[float]]] = []
        for item in payload.get("lines") or []:
            try:
                points = _coerce_points(item, label="line")
            except InvalidGeometryError:
                continue
            if len(points) >= MIN_LINE_POINTS:
                lines.append(points)
        return {
            "polygons": dedupe_polygons(polygons),
            "lines": lines,
            "notes": str(payload.get("notes", "")),
            "reviewed": bool(payload.get("reviewed", False)),
            "suppress_ai": bool(payload.get("suppress_ai", False)),
            "suppressed_ai": _suppressed(payload.get("suppressed_ai")),
            "updated": str(payload.get("updated", "")),
        }

    def labels(self, crop: str) -> Json:
        self.meta(crop)
        return self.human(crop)

    def save(self, crop: str, body: Mapping[str, Any]) -> Json:
        self.meta(crop)
        if self.audit(crop).get("status") != "verified":
            message = f"crop {crop!r} is not audit-verified; labeling is frozen"
            raise InvalidGeometryError(message)
        if not isinstance(body, Mapping):
            message = "label body must be an object"
            raise InvalidGeometryError(message)
        polygons = _normalise_polygons(body.get("polygons"))
        lines = _normalise_lines(body.get("lines"))
        notes = body.get("notes", "")
        notes_text = "" if notes is None else str(notes)
        reviewed = bool(body.get("reviewed", False))
        suppress_ai = bool(body.get("suppress_ai", False))
        suppressed_ai = _suppressed(body.get("suppressed_ai"))
        path = self._human_path(crop)
        with self._lock(crop):
            has_content = any((polygons, lines, reviewed, suppress_ai, suppressed_ai, notes_text))
            if not has_content:
                _atomic_unlink(path)
                return {"saved": 0, "lines": 0, "reviewed": False}
            payload: Json = {
                "polygons": polygons,
                "lines": lines,
                "notes": notes_text,
                "reviewed": reviewed,
                "suppress_ai": suppress_ai,
                "suppressed_ai": suppressed_ai,
                "updated": _now(),
            }
            _atomic_json_write(path, payload)
        return {"saved": len(polygons), "lines": len(lines), "reviewed": reviewed}

    # -- tasks --------------------------------------------------------------

    def _crops(self) -> list[str]:
        if not self.crops_dir.is_dir():
            return []
        crops: list[str] = []
        for meta_path in sorted(self.crops_dir.glob("*.json")):
            crop = meta_path.stem
            if (self.crops_dir / f"{crop}.png").is_file():
                crops.append(crop)
        return crops

    def audit(self, crop: str) -> dict[str, Any]:
        if self.audit_path.is_file():
            try:
                payload = json.loads(self.audit_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get(crop), dict):
                    return {"status": "unverified", **payload[crop]}
            except OSError, json.JSONDecodeError:
                pass
        return {"status": "unverified"}

    def task(self, crop: str) -> Json:
        meta = self.meta(crop)
        if not (self.crops_dir / f"{crop}.png").is_file():
            raise CropNotFoundError(crop)
        human = self.human(crop)
        suppressed = set(human["suppressed_ai"])
        proposals = _clean_suggestions(_load_suggestions(crop, meta, self.root), crop=crop)
        if human["suppress_ai"]:
            ai: list[Json] = []
        else:
            ai = [
                item
                for index, item in enumerate(proposals)
                if index not in suppressed and item.get("id") not in suppressed
            ]
        status = _status(human)
        lidar_path = self._lidar_path(crop)
        lidar_label = self._lidar_label(crop, lidar_path)
        audit = self.audit(crop)
        image_path = self.crops_dir / f"{crop}.png"
        image_version = _asset_version(image_path if image_path.is_file() else None)
        lidar_version = _asset_version(lidar_path)
        return {
            "crop": crop,
            "half_m": meta.get("half_m"),
            "audit": audit,
            "image": f"/images/{crop}.png?v={image_version}",
            "lidar": f"/lidar/{crop}.png?v={lidar_version}" if lidar_path is not None else "",
            "lidar_label": lidar_label,
            "satellite_label": (
                "Satellite NAIP · 0.3 m"
                if (self.root / "data_hires" / "sat_hi" / "naip" / crop / "native.tif").is_file()
                else "Satellite NAIP"
            ),
            "ai": ai,
            "human": human,
            "labeled": status != STATUS_UNREVIEWED,
            "status": status,
        }

    def tasks(self) -> list[Json]:
        entries: list[tuple[bool, Json]] = []
        for crop in self._crops():
            try:
                task = self.task(crop)
            except CropNotFoundError:
                continue
            proposals = task["ai"]
            entries.append((bool(proposals), task))
        entries.sort(
            key=lambda entry: (
                0 if entry[0] else 1,
                0 if entry[1]["status"] == STATUS_UNREVIEWED else 1,
                entry[1]["crop"],
            )
        )
        return [task for _, task in entries]

    # -- export -------------------------------------------------------------

    def _roles(self) -> dict[str, str]:
        if not self.config_path.is_file():
            return {}
        try:
            payload = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        except OSError, yaml.YAMLError:
            return {}
        if not isinstance(payload, Mapping):
            return {}
        aois = payload.get("aois")
        if not isinstance(aois, Mapping):
            return {}
        roles: dict[str, str] = {}
        for name, entry in aois.items():
            if isinstance(entry, Mapping):
                roles[str(name)] = str(entry.get("role", ""))
        return roles

    @staticmethod
    def _role_for(crop: str, roles: Mapping[str, str]) -> str:
        role = roles.get(crop, "")
        if role:
            return role
        current = crop
        while True:
            match = _SUB_CROP.match(current)
            if match is None:
                return ""
            current = match.group("parent")
            role = roles.get(current, "")
            if role:
                return role

    @staticmethod
    def _split_for(role: str) -> int:
        if role == "train":
            return 2
        if role == "validation":
            return 1
        return 0

    @staticmethod
    def _dimensions(meta: Mapping[str, Any]) -> tuple[float, float]:
        size = meta.get("size")
        if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
            width = float(size[0]) if len(size) > 0 else 1024.0
            height = float(size[1]) if len(size) > 1 else width
        elif isinstance(size, (int, float)):
            width = height = float(size)
        else:
            width = height = 1024.0
        if width <= 0 or height <= 0:
            width = height = 1024.0
        return width, height

    def _export_rows(self) -> list[dict[str, Any]]:
        if not self.human_dir.is_dir():
            return []
        roles = self._roles()
        rows: list[dict[str, Any]] = []
        for path in sorted(self.human_dir.glob("*.json")):
            crop = path.stem
            try:
                meta = self.meta(crop)
            except CropNotFoundError:
                continue
            human = self.human(crop)
            polygons = human["polygons"]
            lines = human["lines"]
            if not polygons and not lines:
                continue
            width, height = self._dimensions(meta)
            west = float(meta["west"])
            south = float(meta["south"])
            east = float(meta["east"])
            north = float(meta["north"])
            split = self._split_for(self._role_for(crop, roles))
            notes = str(human.get("notes", ""))[:500]
            for index, pixels in enumerate(polygons):
                geometry = _polygon(pixels)
                if geometry.is_empty:
                    continue
                lonlat = _pixels_to_lonlat(
                    pixels,
                    width=width,
                    height=height,
                    west=west,
                    south=south,
                    east=east,
                    north=north,
                )
                rows.append(
                    {
                        "feature_id": f"human-{crop}-{index:03d}",
                        "site_id": crop,
                        "crop": crop,
                        "type": "structure",
                        "split": split,
                        "annotator": "human",
                        "confidence": "high",
                        "geometry_type": "Polygon",
                        "notes": notes,
                        "geometry": Polygon(lonlat),
                    }
                )
            for index, pixels in enumerate(lines):
                if len(pixels) < MIN_LINE_POINTS:
                    continue
                lonlat = _pixels_to_lonlat(
                    pixels,
                    width=width,
                    height=height,
                    west=west,
                    south=south,
                    east=east,
                    north=north,
                )
                rows.append(
                    {
                        "feature_id": f"human-{crop}-line-{index:03d}",
                        "site_id": crop,
                        "crop": crop,
                        "type": "linear_feature",
                        "split": split,
                        "annotator": "human",
                        "confidence": "high",
                        "geometry_type": "LineString",
                        "notes": notes,
                        "geometry": LineString(lonlat),
                    }
                )
        return rows

    @staticmethod
    def _write_frame(frame: Any, gpkg_path: Path) -> None:
        gpkg_path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        gpkg_tmp = gpkg_path.parent / f".{gpkg_path.name}.{token}.gpkg"
        try:
            frame.to_file(
                gpkg_tmp,
                layer="features",
                driver="GPKG",
                engine="pyogrio",
                index=False,
            )
            _fsync_file(gpkg_tmp)
            gpkg_tmp.replace(gpkg_path)
            _fsync_dir(gpkg_path.parent)
        finally:
            gpkg_tmp.unlink(missing_ok=True)

    def reset_labels(self) -> Json:
        """Back up and clear the per-crop labeler state, preserving training GPKG."""
        if not self.human_dir.is_dir():
            return {"cleared": 0, "backup": None}
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        base = self.human_dir.with_name(f"{self.human_dir.name}.backup-{stamp}")
        backup = base
        counter = 1
        while backup.exists():
            counter += 1
            backup = base.with_name(f"{base.name}-{counter}")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.human_dir, backup)
        cleared = 0
        for path in sorted(self.human_dir.glob("*.json")):
            _atomic_unlink(path)
            cleared += 1
        return {"cleared": cleared, "backup": str(backup)}

    def geojson(self) -> Json:
        """Return the current review labels as an in-memory FeatureCollection.

        The labeler must never write ``human.geojson`` (frozen evaluation
        reference data); this payload is streamed to the browser instead.
        """
        features: list[Json] = []
        for row in self._export_rows():
            properties = {key: value for key, value in row.items() if key != "geometry"}
            features.append(
                {
                    "type": "Feature",
                    "properties": properties,
                    "geometry": mapping(row["geometry"]),
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def export(self) -> Json:
        import geopandas as gpd
        from scripts.freeze_reference_data import assert_safe_export

        with self._export_lock:
            target = assert_safe_export(self.gpkg_path, root=self.root)
            rows = self._export_rows()
            if not rows:
                _atomic_unlink(target)
                return {"exported": 0, "by_geometry": {}}
            frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
            self._write_frame(frame, target)
            counts = frame["geometry_type"].value_counts().to_dict()
            return {
                "exported": len(frame),
                "path": str(target),
                "by_geometry": {str(key): int(value) for key, value in counts.items()},
            }
