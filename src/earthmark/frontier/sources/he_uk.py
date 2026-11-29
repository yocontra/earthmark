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
    """Fetch a small EPSG:4326 bbox as GeoTIFF from the EA 1 m DTM WCS."""
    coverage = wcs_coverage_id()
    west, south, east, north = bbox
    response = httpx.get(
        WCS_CAPS.split("?")[0],
        params={
            "service": "WCS",
            "version": "2.0.1",
            "request": "GetCoverage",
            "coverageid": coverage,
            "format": "image/tiff",
            "subset": [f"Long({west},{east})", f"Lat({south},{north})"],
        },
        timeout=180.0,
    )
    response.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(response.content)
    return out


def build_rows(labels_path: Path, dem_dir: Path) -> list[SourceTile]:
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    rows: list[SourceTile] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area", "unknown"))
        tiles = sorted(dem_dir.glob(f"*{project}*.tif"))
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
