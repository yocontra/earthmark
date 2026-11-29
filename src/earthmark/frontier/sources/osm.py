"""OSM weak positives, modern hard negatives, and retrieval geography."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import httpx

OVERPASS: Final[str] = "https://overpass-api.de/api/interpreter"
LICENSE: Final[str] = "ODbL"
QUERY: Final[str] = """
[out:json][timeout:120];
(
  node["historic"="archaeological_site"];
  way["historic"="archaeological_site"];
  relation["historic"="archaeological_site"];
  way["building"];
  way["landuse"~"industrial|quarry|residential|commercial|retail"];
  way["amenity"="parking"];
  way["highway"~"motorway|trunk|primary|secondary"];
);
out center tags;
"""


def fetch_bbox(
    bbox: tuple[float, float, float, float],
    out: Path,
    *,
    query: str = QUERY,
) -> Path:
    """Fetch weak positives/negatives in a WGS84 bbox (south,west,north,east)."""
    south, west, north, east = bbox
    scoped = query.replace(
        "[out:json][timeout:120];",
        f"[out:json][timeout:120][bbox:{south},{west},{north},{east}];",
    )
    response = httpx.post(OVERPASS, data={"data": scoped}, timeout=180.0)
    response.raise_for_status()
    payload = response.json()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"licence": LICENSE, "bbox": bbox, "elements": payload.get("elements", [])},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    elements = payload.get("elements", [])
    return {
        "path": str(path),
        "elements": len(elements),
        "licence": payload.get("licence", LICENSE),
        "exact_masks": False,
    }
