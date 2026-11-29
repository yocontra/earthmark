"""Historic England Aerial Investigation Mapping + EA LiDAR adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final
from xml.etree import ElementTree

import httpx

from .base import SourceTile

FEATURESERVER: Final[str] = "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/HE_AIM_data/FeatureServer/0/query"
WCS_CAPS: Final[str] = "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs?request=GetCapabilities&service=WCS&version=2.0.1"
LICENSE: Final[str] = "OGL"
PAGE: Final[int] = 2000


def fetch_labels(out: Path, *, limit: int | None = None) -> Path:
    """Paginate the public HE FeatureServer to GeoJSON."""
    features: list[dict[str, Any]] = []
    offset = 0
    while limit is None or offset < limit:
        response = httpx.get(
            FEATURESERVER,
            params={
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": PAGE,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            msg = f"HE query error: {payload['error']}"
            raise RuntimeError(msg)
        page = payload.get("features", [])
        features.extend(page)
        if len(page) < PAGE or not payload.get("properties", {}).get("exceededTransferLimit", False):
            break
        offset += PAGE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def wcs_coverage_id() -> str:
    """Resolve the DTM coverage identifier from GetCapabilities."""
    response = httpx.get(WCS_CAPS, timeout=60.0)
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    for element in root.iter():
        if element.tag.endswith("CoverageId") and element.text:
            text = element.text.strip()
            if "dtm" in text.lower():
                return text
    msg = "no DTM coverage id in EA WCS capabilities"
    raise RuntimeError(msg)


def fetch_wcs(bbox: tuple[float, float, float, float], out: Path) -> Path:
    """Fetch a small EPSG:4326 bbox as GeoTIFF from the EA 1 m DTM WCS.

    The EA coverage exposes EPSG:27700 E/N axes; Long/Lat subsets return 404.
    """
    from pyproj import Transformer  # noqa: PLC0415

    coverage = wcs_coverage_id()
    west, south, east, north = bbox
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    min_x, min_y = transformer.transform(west, south)
    max_x, max_y = transformer.transform(east, north)
    response = httpx.get(
        WCS_CAPS.split("?")[0],
        params={
            "service": "WCS",
            "version": "2.0.1",
            "request": "GetCoverage",
            "coverageid": coverage,
            "format": "image/tiff",
            "subset": [f"E({min_x},{max_x})", f"N({min_y},{max_y})"],
        },
        timeout=180.0,
    )
    response.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(response.content)
    return out


def _slug(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)[:80]


def fetch_tiles(labels_path: Path, dem_dir: Path, *, max_tiles: int = 2500) -> list[Path]:
    """Fetch one 1 km WCS tile per selected Project_Area.

    The selection is deterministic: areas with the most mapped features first,
    capped at ``max_tiles``. This is intentionally serial to respect the public
    endpoint; callers can lower ``max_tiles`` for smoke runs.
    """
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    groups: dict[str, list[dict[str, Any]]] = {}
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area") or properties.get("project") or "unknown")
        groups.setdefault(project, []).append(feature)
    selected = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))[:max_tiles]
    dem_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for project, features in selected:
        coordinates: list[tuple[float, float]] = []
        for feature in features:
            geometry = feature.get("geometry") or {}
            for ring in geometry.get("coordinates", []):
                if not isinstance(ring, list):
                    continue
                for point in ring:
                    if isinstance(point, list) and len(point) >= 2:
                        coordinates.append((float(point[0]), float(point[1])))
        if not coordinates:
            continue
        xs = [point[0] for point in coordinates]
        ys = [point[1] for point in coordinates]
        west, east = min(xs), max(xs)
        south, north = min(ys), max(ys)
        if east - west < 1e-5:
            east += 1e-4
        if north - south < 1e-5:
            north += 1e-4
        out = dem_dir / f"uk_{_slug(project)}.tif"
        if out.is_file() and out.stat().st_size > 0:
            written.append(out)
            continue
        try:
            written.append(fetch_wcs((west, south, east, north), out))
        except Exception as exc:  # noqa: BLE001
            (dem_dir / "fetch_errors.log").open("a", encoding="utf-8").write(
                f"{project}: {type(exc).__name__}: {exc}\n"
            )
    return written


def build_rows(labels_path: Path, dem_dir: Path) -> list[SourceTile]:
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    rows: list[SourceTile] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area") or properties.get("project") or "unknown")
        direct = dem_dir / f"uk_{_slug(project)}.tif"
        tiles = [direct] if direct.is_file() else sorted(dem_dir.glob(f"*{_slug(project)}*.tif"))
        if not tiles:
            continue
        rows.append(
            SourceTile(
                tile_id=f"he_{properties.get('OBJECTID', len(rows))}",
                source="he_uk",
                region="england",
                biome="temperate",
                split="val" if len(rows) % 10 == 8 else "train",
                crs="EPSG:27700",
                gsd_m=1.0,
                fov_m=1000.0,
                dem_path=str(tiles[0]),
                label_path=str(labels_path),
                label_kind="public_external_weak",
                license=LICENSE,
            )
        )
    return rows
