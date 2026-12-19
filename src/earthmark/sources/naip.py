"""NAIP aerial imagery adapter using the USGS National Map ImageServer."""

from __future__ import annotations

import math
from io import BytesIO
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

import anyio
import httpx
import numpy as np
from PIL import Image

from earthmark.constants import USER_AGENT

if TYPE_CHECKING:
    from earthmark.geo import BBox

NAIP_EXPORT_URL: Final = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)

NAIP_RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})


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


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    timeout_s: float,
    max_attempts: int,
    retry_backoff_s: float,
) -> httpx.Response:
    """GET ``url`` with linear backoff on transient statuses and transport errors."""
    attempt = 1
    while True:
        try:
            response = await client.get(url, headers=headers, timeout=timeout_s)
        except httpx.TransportError:
            if attempt >= max_attempts:
                raise
        else:
            if response.status_code not in NAIP_RETRY_STATUS or attempt >= max_attempts:
                response.raise_for_status()
                return response
        if retry_backoff_s > 0.0:
            await anyio.sleep(retry_backoff_s * attempt)
        attempt += 1


async def fetch_naip_rgba(
    bounds: BBox,
    *,
    epsg: int = 32612,
    width: int = 512,
    height: int = 512,
    bands: str = "0,1,2,3",
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 60.0,
    max_attempts: int = 3,
    retry_backoff_s: float = 0.5,
) -> np.ndarray:
    """Fetch a NAIP tile as a ``(4, H, W)`` float32 RGBA array in ``[0, 1]``.

    Grayscale and three-band RGB responses are expanded to RGBA with opaque
    alpha. Pass ``client`` to reuse an existing ``httpx.AsyncClient``.
    Transient HTTP statuses (429, 500, 502, 503, 504) and transport errors are
    retried up to ``max_attempts`` times with linear backoff.
    """
    if max_attempts < 1:
        msg = f"max_attempts must be at least 1, got {max_attempts}"
        raise ValueError(msg)
    if retry_backoff_s < 0.0:
        msg = f"retry_backoff_s must be non-negative, got {retry_backoff_s}"
        raise ValueError(msg)
    url = build_naip_export_url(bounds, epsg=epsg, width=width, height=height, bands=bands)
    headers = {"User-Agent": USER_AGENT}
    if client is None:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as owned:
            response = await _get_with_retry(
                owned,
                url,
                headers=headers,
                timeout_s=timeout_s,
                max_attempts=max_attempts,
                retry_backoff_s=retry_backoff_s,
            )
    else:
        response = await _get_with_retry(
            client,
            url,
            headers=headers,
            timeout_s=timeout_s,
            max_attempts=max_attempts,
            retry_backoff_s=retry_backoff_s,
        )
    with Image.open(BytesIO(response.content)) as image:
        converted = image.convert("RGBA")
        if converted.size != (width, height):
            converted = converted.resize((width, height), Image.Resampling.BILINEAR)
        rgba = np.array(converted, dtype=np.float32) / 255.0
    return np.ascontiguousarray(np.moveaxis(rgba, -1, 0), dtype=np.float32)
