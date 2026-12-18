"""NAIP aerial imagery adapter using the USGS National Map ImageServer."""

from __future__ import annotations

import math
from io import BytesIO
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

import httpx
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from earthmark.geo import BBox

NAIP_EXPORT_URL: Final = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
USER_AGENT: Final = "earthmark/0.2 (research)"


def build_naip_export_url(
    bounds: BBox,
    *,
    epsg: int = 32612,
    width: int = 512,
    height: int = 512,
    bands: str = "0,1,2,3",
) -> str:
    """Build an ArcGIS ImageServer ``exportImage`` URL for projected bounds."""
    if width <= 0 or height <= 0:
        msg = f"width and height must be positive, got {width}x{height}"
        raise ValueError(msg)
    if epsg <= 0:
        msg = f"epsg must be positive, got {epsg}"
        raise ValueError(msg)
    minx, miny, maxx, maxy = bounds
    coords = (minx, miny, maxx, maxy)
    if not all(math.isfinite(coord) for coord in coords):
        msg = f"bounds must be finite: {bounds}"
        raise ValueError(msg)
    if minx >= maxx or miny >= maxy:
        msg = f"bounds must be increasing (minx, miny, maxx, maxy): {bounds}"
        raise ValueError(msg)
    params = {
        "bbox": f"{minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f}",
        "bboxSR": str(epsg),
        "imageSR": str(epsg),
        "size": f"{width},{height}",
        "format": "png32",
        "bandIds": bands,
        "f": "image",
    }
    return f"{NAIP_EXPORT_URL}?{urlencode(params)}"


async def fetch_naip_rgba(
    bounds: BBox,
    *,
    epsg: int = 32612,
    width: int = 512,
    height: int = 512,
    bands: str = "0,1,2,3",
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 60.0,
) -> np.ndarray:
    """Fetch a NAIP tile as a ``(4, H, W)`` float32 RGBA array in ``[0, 1]``.

    Grayscale and three-band RGB responses are expanded to RGBA with opaque
    alpha. Pass ``client`` to reuse an existing ``httpx.AsyncClient``.
    """
    url = build_naip_export_url(bounds, epsg=epsg, width=width, height=height, bands=bands)
    headers = {"User-Agent": USER_AGENT}
    if client is None:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as owned:
            response = await owned.get(url, headers=headers, timeout=timeout_s)
    else:
        response = await client.get(url, headers=headers, timeout=timeout_s)
    response.raise_for_status()
    with Image.open(BytesIO(response.content)) as image:
        converted = image.convert("RGBA")
        if converted.size != (width, height):
            converted = converted.resize((width, height), Image.Resampling.BILINEAR)
        rgba = np.array(converted, dtype=np.float32) / 255.0
    return np.ascontiguousarray(np.moveaxis(rgba, -1, 0), dtype=np.float32)
