"""Ireland SMR points/zones: weak positives only, never exact masks."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, Final

from earthmark.frontier.sources.base import SourceTile
from earthmark.net import make_client

if TYPE_CHECKING:
    from pathlib import Path

FEATURESERVER: Final[str] = (
    "https://services-eu1.arcgis.com/HyjXgkV6KGMSF3jt/arcgis/rest/services/SMROpenData/FeatureServer/0/query"
)
LICENSE: Final[str] = "CC BY 4.0"
PAGE: Final[int] = 2000


async def fetch(out: Path, *, limit: int | None = None) -> Path:
    """Download SMR features as GeoJSON; zones remain approximate."""
    features: list[dict[str, Any]] = []
    offset = 0
    async with make_client() as client:
        while limit is None or offset < limit:
            params = {
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": PAGE,
            }
            response = await client.get(FEATURESERVER, params=params, timeout=120.0)
            response.raise_for_status()
            page = response.json().get("features", [])
            features.extend(page)
            if len(page) < PAGE:
                break
            offset += PAGE
    payload = json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n"
    await asyncio.to_thread(out.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out.write_text, payload, encoding="utf-8")
    return out


def build_rows(labels_path: Path, dem_dir: Path) -> list[SourceTile]:
    """Build weak SMR rows only when a real LiDAR tile exists."""
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    rows: list[SourceTile] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        identifier = str(properties.get("OBJECTID", properties.get("SMR_ID", len(rows))))
        matches = sorted(dem_dir.glob(f"*{identifier}*.tif"))
        if not matches:
            continue
        rows.append(
            SourceTile(
                tile_id=f"ie_{identifier}",
                source="ireland",
                region="ireland",
                biome="temperate",
                split="val" if len(rows) % 10 == 8 else "train",
                crs="EPSG:2157",
                gsd_m=1.0,
                fov_m=1000.0,
                dem_path=str(matches[0]),
                label_path=str(labels_path),
                label_kind="public_external_weak",
                license=LICENSE,
            )
        )
    return rows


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
