"""G-LiHT Yucatán adapter (CC BY 4.0, OpenTopography)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Final

import httpx

COLLECTIONS: Final[dict[str, str]] = {
    "west": "OT.112026.32615.1",
    "east": "OT.112026.32616.1",
}
DOI: Final[dict[str, str]] = {
    "west": "10.5069/G9Z899N1",
    "east": "10.5069/G9TH8JX9",
}
METADATA: Final[str] = "https://portal.opentopography.org/datasetMetadata"
API: Final[str] = "https://portal.opentopography.org/API/bulk"
LICENSE: Final[str] = "CC BY 4.0"


def metadata(side: str = "west") -> dict[str, Any]:
    collection = COLLECTIONS[side]
    response = httpx.get(
        METADATA,
        params={"format": "text", "otCollectionID": collection},
        timeout=60.0,
    )
    response.raise_for_status()
    return {
        "side": side,
        "collection": collection,
        "doi": DOI[side],
        "text": response.text[:4000],
    }


def request_bulk(
    *,
    side: str,
    bbox: tuple[float, float, float, float],
    out: Path,
    api_key: str | None = None,
) -> Path:
    """Request a clipped G-LiHT bulk product; requires ``OT_API_KEY``."""
    key = api_key or os.environ.get("OT_API_KEY", "")
    if not key:
        msg = "OT_API_KEY is required for G-LiHT bulk downloads"
        raise RuntimeError(msg)
    west, south, east, north = bbox
    response = httpx.get(
        API,
        params={
            "dataset": COLLECTIONS[side],
            "south": south,
            "north": north,
            "west": west,
            "east": east,
            "outputFormat": "GTiff",
            "API_Key": key,
        },
        timeout=600.0,
    )
    response.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(response.content)
    (out.with_suffix(".json")).write_text(
        json.dumps(
            {"side": side, "doi": DOI[side], "bbox": bbox, "licence": LICENSE},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return out
