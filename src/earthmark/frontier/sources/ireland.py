"""Ireland SMR points/zones: weak positives only, never exact masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import httpx

FEATURESERVER: Final[str] = "https://services-eu1.arcgis.com/HyjXgkV6KGMSF3jt/arcgis/rest/services/SMROpenData/FeatureServer/0/query"
LICENSE: Final[str] = "CC BY 4.0"
PAGE: Final[int] = 2000


def fetch(out: Path, *, limit: int | None = None) -> Path:
    """Download SMR features as GeoJSON; zones remain approximate."""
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
        page = response.json().get("features", [])
        features.extend(page)
        if len(page) < PAGE:
            break
        offset += PAGE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    return {
        "path": str(path),
        "features": len(features),
        "licence": LICENSE,
        "mask_supervision": False,
        "note": "SMRZones are approximate and must never be rasterized as exact masks",
    }
