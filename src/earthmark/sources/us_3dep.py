"""USGS 3DEP source adapter: TNM DEM/lidar queries, EPT listing, and cache I/O."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final, Literal, cast
from urllib.parse import urlparse
from xml.etree import ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import] - trusted AWS S3 XML payloads

import anyio
import httpx

from earthmark.geo import bbox_around

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from earthmark.config import AoiSpec, RegionConfig
    from earthmark.geo import BBox

TNM_PRODUCTS_URL: Final = "https://tnmaccess.nationalmap.gov/api/v1/products"
DEM_DATASET: Final = "Digital Elevation Model (DEM) 1 meter"
LIDAR_DATASET: Final = "Lidar Point Cloud (LPC)"
S3_BUCKET_URL: Final = "https://usgs-lidar-public.s3.us-west-2.amazonaws.com/"
USER_AGENT: Final = "earthmark/0.2 (research)"

_RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})
_HTTP_ERROR_FLOOR: Final = 400
_RETRY_DELAYS: Final = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_MAX_PAGE: Final = 1000
_PAGE_ALIGN: Final = 5
_ALIGN_AFTER_OFFSET: Final = 100
_CHUNK_SIZE: Final = 1 << 20
_REQUEST_HEADERS: Final = {"User-Agent": USER_AGENT}

# Project ids look like ``AZ_NorthCentral_B23`` / ``AZ_MaricopaPinal_2020_B20``.
_PROJECT_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-Z]{2}_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)\b")
_QUALITY_RE: Final[re.Pattern[str]] = re.compile(r"\bQL\s*([012])\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class DemTile:
    """One USGS 3DEP 1 m DEM product tile."""

    tile_id: str
    name: str
    url: str
    bbox: BBox
    size_bytes: int = 0
    project: str = ""
    publication_date: str = ""
    crs: str = "EPSG:4326"
    resolution_m: float = 1.0


@dataclass(frozen=True, slots=True)
class LidarTile:
    """One USGS 3DEP lidar point cloud tile."""

    tile_id: str
    name: str
    url: str
    bbox: BBox
    size_bytes: int = 0
    project: str = ""
    publication_date: str = ""
    format: Literal["laz", "las", "ept"] = "laz"
    quality_level: str = ""


class SourceError(RuntimeError):
    """Base error for source adapters."""


class QueryError(SourceError):
    """A product or bucket listing request failed."""

    def __init__(self, url: str, *, status: int | None = None) -> None:
        self.url = url
        self.status = status
        msg = f"request failed for {url}"
        if status is not None:
            msg = f"{msg}; status={status}"
        super().__init__(msg)


class DownloadError(SourceError):
    """A tile download failed."""

    def __init__(self, url: str, *, status: int | None = None, detail: str = "") -> None:
        self.url = url
        self.status = status
        parts = [f"download failed for {url}"]
        if status is not None:
            parts.append(f"status={status}")
        if detail:
            parts.append(detail)
        super().__init__("; ".join(parts))


class _RetryableDownloadError(Exception):
    """Internal signal that a download attempt may be retried."""

    def __init__(self, status: int | None) -> None:
        self.status = status
        super().__init__(f"retryable download failure (status={status})")


async def _sleep(seconds: float) -> None:
    """Indirection so tests can observe backoff without waiting."""
    await anyio.sleep(seconds)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return None
    return None


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        text: str = value
        return text.strip()
    return ""


def _bbox_param(bbox: BBox) -> str:
    return ",".join(f"{coord:.6f}" for coord in bbox)


def _item_bbox(item: Mapping[str, Any]) -> BBox | None:
    raw = item.get("boundingBox")
    if not isinstance(raw, Mapping):
        return None
    minx = _as_float(raw.get("minX"))
    miny = _as_float(raw.get("minY"))
    maxx = _as_float(raw.get("maxX"))
    maxy = _as_float(raw.get("maxY"))
    if minx is None or miny is None or maxx is None or maxy is None:
        return None
    if maxx <= minx or maxy <= miny:
        return None
    return (minx, miny, maxx, maxy)


def _project_from_item(item: Mapping[str, Any]) -> str:
    for key in ("title", "project", "sourceName"):
        value = item.get(key)
        if not isinstance(value, str):
            continue
        match = _PROJECT_RE.search(value)
        if match is not None:
            return str(match.group(1))
    return ""


def _tile_id(url: str, name: str) -> str:
    stem = PurePosixPath(urlparse(url).path).stem
    if stem:
        return stem
    fallback = name.strip().replace(" ", "_")
    return fallback or url


def _download_url(item: Mapping[str, Any]) -> str:
    for key in ("downloadURL", "downloadUrl", "url"):
        value = _as_text(item.get(key))
        if value:
            return value
    return ""


def _quality_level(item: Mapping[str, Any]) -> str:
    for key in ("qualityLevel", "quality_level", "ql"):
        value = _as_text(item.get(key))
        if not value:
            continue
        match = _QUALITY_RE.search(value)
        if match is not None:
            return f"QL{match.group(1)}"
        if value.upper() in {"QL0", "QL1", "QL2"}:
            return value.upper()
    for key in ("title", "name", "sourceName"):
        text = _as_text(item.get(key))
        match = _QUALITY_RE.search(text)
        if match is not None:
            return f"QL{match.group(1)}"
    return ""


def _dem_tile(item: Mapping[str, Any]) -> DemTile | None:
    url = _download_url(item)
    bbox = _item_bbox(item)
    if not url or bbox is None:
        return None
    tile_id = _tile_id(url, _as_text(item.get("title")))
    return DemTile(
        tile_id=tile_id,
        name=_as_text(item.get("title")) or tile_id,
        url=url,
        bbox=bbox,
        size_bytes=_as_int(item.get("sizeInBytes")) or 0,
        project=_project_from_item(item),
        publication_date=_as_text(item.get("publicationDate")),
        crs="EPSG:4326",
        resolution_m=1.0,
    )


def _lidar_tile(item: Mapping[str, Any]) -> LidarTile | None:
    url = _download_url(item)
    bbox = _item_bbox(item)
    if not url or bbox is None:
        return None
    tile_id = _tile_id(url, _as_text(item.get("title")))
    suffix = PurePosixPath(urlparse(url).path).suffix.lower()
    tile_format: Literal["laz", "las", "ept"] = "las" if suffix == ".las" else "laz"
    return LidarTile(
        tile_id=tile_id,
        name=_as_text(item.get("title")) or tile_id,
        url=url,
        bbox=bbox,
        size_bytes=_as_int(item.get("sizeInBytes")) or 0,
        project=_project_from_item(item),
        publication_date=_as_text(item.get("publicationDate")),
        format=tile_format,
        quality_level=_quality_level(item),
    )


def _dedupe[T: (DemTile, LidarTile)](tiles: Sequence[T]) -> list[T]:
    seen: set[str] = set()
    unique: list[T] = []
    for tile in tiles:
        key = tile.url.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(tile)
    return unique


def aoi_bbox(aoi: AoiSpec) -> BBox:
    """Resolve an AOI's center plus buffer, or explicit bbox, to a WGS84 bbox."""
    if aoi.center is not None:
        lat, lon = aoi.center
        return bbox_around(lat, lon, float(aoi.buffer_m))
    if aoi.bbox is not None:
        return aoi.bbox
    msg = "AOI defines neither center nor bbox"
    raise ValueError(msg)


def enforce_cache_budget(cache_dir: Path, max_bytes: int) -> list[Path]:
    """Evict least-recently-modified cache files until usage fits ``max_bytes``.

    ``.part`` files from in-flight downloads are ignored. Missing directories
    return an empty list instead of raising.
    """
    if max_bytes < 0:
        msg = f"max_bytes must be non-negative, got {max_bytes}"
        raise ValueError(msg)
    if not cache_dir.is_dir():
        return []
    entries: list[tuple[float, Path, int]] = []
    total = 0
    for path in cache_dir.rglob("*"):
        if not path.is_file() or path.name.endswith(".part"):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, path, stat.st_size))
        total += stat.st_size
    if total <= max_bytes:
        return []
    entries.sort(key=lambda entry: (entry[0], str(entry[1])))
    evicted: list[Path] = []
    for _, path, size in entries:
        if total <= max_bytes:
            break
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        evicted.append(path)
    return evicted


def _content_length(response: httpx.Response) -> int:
    if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
        return 0
    return _as_int(response.headers.get("content-length")) or 0


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _local_name(child.tag) == name and child.text is not None:
            return child.text.strip()
    return ""


async def _unlink_quietly(path: Path) -> None:
    with suppress(OSError):
        await anyio.Path(path).unlink(missing_ok=True)


async def _file_size(path: Path) -> int:
    anyio_path = anyio.Path(path)
    try:
        if not await anyio_path.exists():
            return -1
        return (await anyio_path.stat()).st_size
    except OSError:
        return -1


class US3DEP:
    """USGS 3DEP adapter over TNM's product API and the public EPT bucket."""

    def __init__(self, *, client: httpx.AsyncClient | None = None, timeout_s: float = 60.0) -> None:
        self._client = client
        self._timeout_s = timeout_s

    @asynccontextmanager
    async def _http(self) -> AsyncGenerator[httpx.AsyncClient]:
        if self._client is not None:
            yield self._client
            return
        async with httpx.AsyncClient(
            headers=_REQUEST_HEADERS,
            timeout=self._timeout_s,
            follow_redirects=True,
        ) as client:
            yield client

    async def _get_bytes(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> bytes:
        attempts = len(_RETRY_DELAYS) + 1
        last_status: int | None = None
        for attempt in range(attempts):
            try:
                response = await client.get(
                    url,
                    params=params,
                    headers=_REQUEST_HEADERS,
                    timeout=self._timeout_s,
                    follow_redirects=True,
                )
            except httpx.TransportError as exc:
                if attempt >= attempts - 1:
                    raise QueryError(url) from exc
                await _sleep(_RETRY_DELAYS[attempt])
                continue
            last_status = response.status_code
            if response.status_code in _RETRY_STATUS and attempt < attempts - 1:
                await _sleep(_RETRY_DELAYS[attempt])
                continue
            if response.status_code >= _HTTP_ERROR_FLOOR:
                raise QueryError(url, status=response.status_code)
            return response.content
        raise QueryError(url, status=last_status)

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload = await self._get_bytes(client, url, params=params)
        try:
            parsed: Any = json.loads(payload)
        except ValueError as exc:
            raise QueryError(url) from exc
        if not isinstance(parsed, dict):
            raise QueryError(url)
        return cast("dict[str, Any]", parsed)

    async def _query_products(
        self,
        bbox: BBox,
        dataset: str,
        *,
        page_size: int,
    ) -> list[dict[str, Any]]:
        if page_size < 1:
            msg = "page_size must be positive"
            raise ValueError(msg)
        size = min(page_size, _MAX_PAGE)
        # TNM requires ``max`` to be a multiple of 5 once the offset passes 100.
        if size > _ALIGN_AFTER_OFFSET:
            size -= size % _PAGE_ALIGN
        collected: list[dict[str, Any]] = []
        offset = 0
        total: int | None = None
        async with self._http() as client:
            while True:
                payload = await self._get_json(
                    client,
                    TNM_PRODUCTS_URL,
                    params={
                        "datasets": dataset,
                        "bbox": _bbox_param(bbox),
                        "outputFormat": "JSON",
                        "max": size,
                        "offset": offset,
                    },
                )
                raw_items = payload.get("items")
                items: list[dict[str, Any]] = (
                    [cast("dict[str, Any]", item) for item in raw_items if isinstance(item, dict)]
                    if isinstance(raw_items, list)
                    else []
                )
                collected.extend(items)
                if total is None:
                    total = _as_int(payload.get("total"))
                if not items:
                    break
                offset += len(items)
                if total is not None and offset >= total:
                    break
                if total is None and len(items) < size:
                    break
        return collected

    async def query_dem(self, bbox: BBox, *, max_items: int = 1000) -> list[DemTile]:
        """Return deduplicated 1 m DEM products intersecting ``bbox``."""
        items = await self._query_products(bbox, DEM_DATASET, page_size=max_items)
        tiles = [tile for item in items if (tile := _dem_tile(item)) is not None]
        return _dedupe(tiles)

    async def query_lidar(
        self,
        bbox: BBox,
        *,
        max_items: int = 1000,
        quality_level: str | None = "QL1",
    ) -> list[LidarTile]:
        """Return deduplicated LAZ lidar products intersecting ``bbox``.

        Only ``.laz`` products are returned. When ``quality_level`` is set,
        products that explicitly declare a different quality level are
        excluded; products without declared quality are kept for downstream
        density verification.
        """
        items = await self._query_products(bbox, LIDAR_DATASET, page_size=max_items)
        wanted: str | None = None
        if quality_level is not None:
            wanted = quality_level.upper() or None
        tiles: list[LidarTile] = []
        for item in items:
            tile = _lidar_tile(item)
            if tile is None or tile.format != "laz":
                continue
            if wanted is not None and tile.quality_level and tile.quality_level != wanted:
                continue
            tiles.append(tile)
        return _dedupe(tiles)

    async def query_dem_for_aoi(
        self,
        config: RegionConfig,
        name: str,
        *,
        max_items: int = 1000,
    ) -> list[DemTile]:
        """Return DEM tiles for a named AOI in a loaded region config."""
        return await self.query_dem(aoi_bbox(config.aoi(name)), max_items=max_items)

    async def query_lidar_for_aoi(
        self,
        config: RegionConfig,
        name: str,
        *,
        max_items: int = 1000,
        quality_level: str | None = "QL1",
    ) -> list[LidarTile]:
        """Return lidar tiles for a named AOI in a loaded region config."""
        return await self.query_lidar(
            aoi_bbox(config.aoi(name)),
            max_items=max_items,
            quality_level=quality_level,
        )

    async def list_s3_prefixes(self, *, prefix: str = "") -> list[str]:
        """List EPT project prefixes in the public 3DEP lidar S3 bucket."""
        names: set[str] = set()
        token: str | None = None
        async with self._http() as client:
            while True:
                params: dict[str, Any] = {
                    "list-type": "2",
                    "delimiter": "/",
                    "max-keys": str(_MAX_PAGE),
                }
                if prefix:
                    params["prefix"] = prefix
                if token is not None:
                    params["continuation-token"] = token
                payload = await self._get_bytes(client, S3_BUCKET_URL, params=params)
                try:
                    root = ET.fromstring(payload)  # ruff: ignore[suspicious-xml-element-tree-usage] - trusted AWS S3 endpoint
                except ET.ParseError as exc:
                    raise QueryError(S3_BUCKET_URL) from exc
                for element in root.iter():
                    if _local_name(element.tag) != "CommonPrefixes":
                        continue
                    item = _xml_text(element, "Prefix").rstrip("/")
                    if item:
                        names.add(item)
                truncated = _xml_text(root, "IsTruncated").lower() == "true"
                token = _xml_text(root, "NextContinuationToken") or None
                if not truncated or token is None:
                    break
        return sorted(names)

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path:
        """Stream ``url`` to ``dest`` atomically via a ``.part`` file.

        Existing files whose size already matches ``expected_size`` are
        reused without a request. Retryable statuses use exponential backoff.
        """
        destination = Path(dest)
        await anyio.Path(destination.parent).mkdir(parents=True, exist_ok=True)
        if expected_size > 0 and await _file_size(destination) == expected_size:
            return destination
        part = destination.with_name(f"{destination.name}.part")
        last_error: _RetryableDownloadError | None = None
        attempts = len(_RETRY_DELAYS) + 1
        async with self._http() as client:
            for attempt in range(attempts):
                try:
                    written, expected = await self._attempt_download(
                        client, url, part, expected_size
                    )
                except _RetryableDownloadError as exc:
                    last_error = exc
                    if attempt >= attempts - 1:
                        break
                    await _sleep(_RETRY_DELAYS[attempt])
                    continue
                except DownloadError:
                    await _unlink_quietly(part)
                    raise
                if expected > 0 and written != expected:
                    await _unlink_quietly(part)
                    detail = f"expected {expected} bytes, received {written}"
                    raise DownloadError(url, detail=detail)
                await anyio.to_thread.run_sync(part.replace, destination)
                return destination
        await _unlink_quietly(part)
        raise DownloadError(url) from last_error

    async def _attempt_download(
        self,
        client: httpx.AsyncClient,
        url: str,
        part: Path,
        expected_size: int,
    ) -> tuple[int, int]:
        try:
            return await self._stream_once(client, url, part, expected_size)
        except httpx.TransportError as exc:
            raise _RetryableDownloadError(None) from exc

    async def _stream_once(
        self,
        client: httpx.AsyncClient,
        url: str,
        part: Path,
        expected_size: int,
    ) -> tuple[int, int]:
        async with client.stream(
            "GET",
            url,
            headers=_REQUEST_HEADERS,
            timeout=self._timeout_s,
            follow_redirects=True,
        ) as response:
            if response.status_code in _RETRY_STATUS:
                raise _RetryableDownloadError(response.status_code)
            if response.status_code >= _HTTP_ERROR_FLOOR:
                raise DownloadError(url, status=response.status_code)
            expected = expected_size or _content_length(response)
            written = 0
            async with await anyio.open_file(part, "wb") as handle:
                async for chunk in response.aiter_bytes(_CHUNK_SIZE):
                    await handle.write(chunk)
                    written += len(chunk)
            return written, expected
