"""Global high-resolution LiDAR catalog and US 3DEP resolver.

Only public/open services are listed. A source that cannot be resolved is
returned as a recorded error; coarse fallbacks are never relabeled as hi-res.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import httpx

TNM_API: Final[str] = "https://tnmaccess.nationalmap.gov/api/v1/products"
CATALOG: Final[dict[str, dict[str, Any]]] = {
    "us_3dep": {
        "region": "US",
        "resolution_m": 0.5,
        "density_pts_m2": "6-16",
        "license": "public domain",
        "endpoint": TNM_API,
    },
    "france_lidar_hd": {
        "region": "France",
        "resolution_m": 0.5,
        "density_pts_m2": ">=10",
        "license": "Licence Ouverte 2.0",
        "endpoint": "https://data.geopf.fr/",
    },
    "netherlands_ahn": {
        "region": "Netherlands",
        "resolution_m": 0.5,
        "density_pts_m2": ">=10",
        "license": "open data",
        "endpoint": "https://www.pdok.nl/",
    },
    "spain_pnoa": {
        "region": "Spain",
        "resolution_m": 0.5,
        "density_pts_m2": ">=4",
        "license": "IGN open data",
        "endpoint": "https://centrodedescargas.cnig.es/",
        "note": "reject 5 m DTM-only fallback",
    },
}


def query_3dep(
    bbox: tuple[float, float, float, float],
    *,
    limit: int = 50,
    max_resolution_m: float = 1.0,
) -> list[dict[str, Any]]:
    """Find 3DEP products intersecting a WGS84 bbox."""
    west, south, east, north = bbox
    response = httpx.get(
        TNM_API,
        params={
            "datasets": "Lidar Point Cloud (LPC),Digital Elevation Model (DEM) 1 meter",
            "bbox": f"{west},{south},{east},{north}",
            "max": limit,
            "outputFormat": "JSON",
        },
        timeout=120.0,
    )
    response.raise_for_status()
    items = response.json().get("items", [])
    selected: list[dict[str, Any]] = []
    for item in items:
        resolution = float(item.get("resolution", 0) or 0)
        if resolution and resolution > max_resolution_m:
            continue
        selected.append(
            {
                "title": item.get("title", ""),
                "download_url": item.get("downloadUrl", ""),
                "resolution_m": resolution,
                "source": "us_3dep",
                "license": "public domain",
                "published": item.get("published", ""),
            }
        )
    return selected


def download_3dep(url: str, out: Path) -> Path:
    response = httpx.get(url, follow_redirects=True, timeout=600.0)
    response.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(response.content)
    return out


def catalog_report() -> dict[str, Any]:
    return {"sources": CATALOG, "coarse_fallback_allowed": False}


def unresolved_report(root: Path) -> Path:
    path = root / "data" / "frontier" / "unresolved_sources.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "sources": {
                    name: "cataloged; country service/API resolution not completed"
                    for name in CATALOG
                    if name != "us_3dep"
                }
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
