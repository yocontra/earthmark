"""USGS 3DEP region adapter (TNM products API + unsigned S3 listing).

All public I/O is async. Every request uses a descriptive ``User-Agent`` (TNM
rejects anonymous/blank agents for some endpoints), retries the transient status
codes listed by the 3DEP access notes, and writes downloads through ``.part``
files so a failed transfer never leaves a truncated artifact behind.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final, Literal, overload
from urllib.parse import urlparse
from xml.etree import ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import] - trusted USGS/AWS XML payloads

import anyio
import httpx

from earthmark.geo import bbox_around
from earthmark.types import BBox, DemTile, LidarTile

if TYPE_CHECKING:
    from earthmark.config import RegionConfig

TNM_PRODUCTS_URL: Final = "https://tnmaccess.nationalmap.gov/api/v1/products"
DEM_DATASET: Final = "Digital Elevation Model (DEM) 1 meter"
LIDAR_DATASET: Final = "Lidar Point Cloud (LPC)"
S3_BUCKET_URL: Final = "https://usgs-lidar-public.s3.us-west-2.amazonaws.com/"
USER_AGENT: Final = "earthmark/0.1 (research)"

_RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})
_HTTP_ERROR_FLOOR: Final = 400
_RETRY_DELAYS: Final = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_MAX_PAGE: Final = 1000
_PAGE_ALIGN: Final = 5
_ALIGN_AFTER_OFFSET: Final = 100
_CHUNK_SIZE: Final = 1 << 20
_MIN_FREE_BYTES: Final = 10 * 1024**3
_REQUEST_HEADERS: Final = {"User-Agent": USER_AGENT}

# Project ids look like ``AZ_NorthCentral_B23`` / ``AZ_MaricopaPinal_2020_B20``.
_PROJECT_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-Z]{2}_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)\b")

_DATASETS: Final[dict[str, str]] = {"dem": DEM_DATASET, "lidar": LIDAR_DATASET}


# --------------------------------------------------------------------------- errors


class RegionError(RuntimeError):
    """Base error for region adapters."""


class CoverageError(RegionError):
    """No products intersect a requested bbox."""

    def __init__(self, bbox: BBox, dataset: str) -> None:
        self.bbox = bbox
        self.dataset = dataset
        msg = f"no {dataset!r} products intersect bbox {bbox}"
        super().__init__(msg)


class UnknownAoiError(RegionError):
    """The AOI name is not present in the region config."""


class DownloadError(RegionError):
    """A tile download failed (HTTP error, truncated body, or exhausted retries)."""

    def __init__(self, url: str, *, status: int | None = None, detail: str = "") -> None:
        self.url = url
        self.status = status
        parts = [f"download failed for {url}"]
        if status is not None:
            parts.append(f"status={status}")
        if detail:
            parts.append(detail)
        msg = "; ".join(parts)
        super().__init__(msg)


class QueryError(RegionError):
    """A TNM/S3 query failed after retries."""

    def __init__(self, url: str, *, status: int | None = None) -> None:
        self.url = url
        self.status = status
        msg = f"request failed for {url}"
        if status is not None:
            msg = f"{msg}; status={status}"
        super().__init__(msg)


class InsufficientDiskError(RegionError):
    """Free disk space is below the 10 GiB floor or the tile size."""

    def __init__(self, *, free_bytes: int, required_bytes: int) -> None:
        self.free_bytes = free_bytes
        self.required_bytes = required_bytes
        msg = f"insufficient disk space: need {required_bytes} bytes free, have {free_bytes} bytes"
        super().__init__(msg)


class _RetryableDownloadError(Exception):
    """Internal signal that a download attempt may be retried."""

    def __init__(self, status: int | None) -> None:
        self.status = status
        super().__init__(f"retryable download failure (status={status})")


# --------------------------------------------------------------------------- helpers


async def _sleep(seconds: float) -> None:
    """Indirection so tests can observe backoff without waiting."""
    await anyio.sleep(seconds)


async def _free_disk_bytes(path: Path) -> int:
    usage = await anyio.to_thread.run_sync(shutil.disk_usage, path)
    return usage.free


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


def _aoi_bbox(cfg: RegionConfig, aoi: str) -> BBox:
    try:
        aoi_cfg = cfg.aois[aoi]
    except KeyError:
        msg = f"unknown AOI {aoi!r} for region {cfg.region!r}"
        raise UnknownAoiError(msg) from None
    if aoi_cfg.center is not None:
        lat, lon = aoi_cfg.center
        return bbox_around(lat, lon, float(aoi_cfg.buffer_m))
    if aoi_cfg.bbox is not None:
        minx, miny, maxx, maxy = aoi_cfg.bbox
        return (minx, miny, maxx, maxy)
    msg = f"AOI {aoi!r} defines neither center nor bbox"
    raise UnknownAoiError(msg)


def _is_rate_limited(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return "rockyweb" in host


def _content_length(response: httpx.Response) -> int:
    if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
        return 0
    return _as_int(response.headers.get("content-length")) or 0


async def _unlink_quietly(path: Path) -> None:
    with suppress(OSError):
        await anyio.Path(path).unlink(missing_ok=True)


# --------------------------------------------------------------------------- adapter


class US3DEP:
    """USGS 3DEP adapter built on TNM's product API and the public lidar bucket."""

    def __init__(self, *, client: httpx.AsyncClient | None = None, timeout: float = 60.0) -> None:
        self._client = client
        self._timeout = timeout
        # rockyweb throttles parallel full-file GETs (HTTP 429 on range storms).
        self._rockyweb_lock = asyncio.Lock()

    # ------------------------------------------------------------------ HTTP

    @asynccontextmanager
    async def _http(self) -> AsyncGenerator[httpx.AsyncClient]:
        if self._client is not None:
            yield self._client
            return
        async with httpx.AsyncClient(
            headers=_REQUEST_HEADERS,
            timeout=self._timeout,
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
        last_status: int | None = None
        for attempt in range(len(_RETRY_DELAYS) + 1):
            try:
                response = await client.get(
                    url,
                    params=params,
                    headers=_REQUEST_HEADERS,
                    timeout=self._timeout,
                    follow_redirects=True,
                )
            except httpx.TransportError as exc:
                if attempt >= len(_RETRY_DELAYS):
                    raise QueryError(url) from exc
                await _sleep(_RETRY_DELAYS[attempt])
                continue
            last_status = response.status_code
            if response.status_code in _RETRY_STATUS and attempt < len(_RETRY_DELAYS):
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
        return parsed

    # ------------------------------------------------------------------ TNM queries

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
        page_size = min(page_size, _MAX_PAGE)
        # TNM requires max to be a multiple of 5 once the offset passes 100.
        if page_size > _ALIGN_AFTER_OFFSET:
            page_size -= page_size % _PAGE_ALIGN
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
                        "max": page_size,
                        # ``offset`` is the current TNM pagination field; ``start``
                        # is the publication-date filter and rejects integers.
                        "offset": offset,
                    },
                )
                raw_items = payload.get("items")
                items = (
                    [item for item in raw_items if isinstance(item, dict)]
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
                if total is None and len(items) < page_size:
                    break
        if not collected:
            raise CoverageError(bbox, dataset)
        return collected

    async def _count_products(
        self,
        client: httpx.AsyncClient,
        bbox: BBox,
        dataset: str,
    ) -> int:
        payload = await self._get_json(
            client,
            TNM_PRODUCTS_URL,
            params={
                "datasets": dataset,
                "bbox": _bbox_param(bbox),
                "outputFormat": "JSON",
                "max": 1,
                "offset": 0,
            },
        )
        total = _as_int(payload.get("total"))
        if total is not None:
            return total
        raw_items = payload.get("items")
        return len(raw_items) if isinstance(raw_items, list) else 0

    async def query_dem(self, bbox: BBox, *, max_items: int = 1000) -> list[DemTile]:
        """Return 1 m DEM products intersecting ``bbox`` (all pages, deduped)."""
        items = await self._query_products(bbox, DEM_DATASET, page_size=max_items)
        tiles = [tile for item in items if (tile := _dem_tile(item)) is not None]
        return _dedupe(tiles)

    async def query_lidar(self, bbox: BBox, *, max_items: int = 1000) -> list[LidarTile]:
        """Return Lidar Point Cloud products intersecting ``bbox`` (all pages, deduped)."""
        items = await self._query_products(bbox, LIDAR_DATASET, page_size=max_items)
        tiles = [tile for item in items if (tile := _lidar_tile(item)) is not None]
        return _dedupe(tiles)

    async def coverage(
        self,
        cfg: RegionConfig,
        *,
        kind: Literal["dem", "lidar"] = "dem",
    ) -> dict[str, int]:
        """Per-AOI product counts using only the first TNM page's ``total``.

        Deliberately does not walk the 253k-tile national listing: each AOI query
        asks for one record and reads the response's total instead.
        """
        dataset = _DATASETS[kind]
        counts: dict[str, int] = {}
        async with self._http() as client:
            for aoi in cfg.aois:
                counts[aoi] = await self._count_products(client, _aoi_bbox(cfg, aoi), dataset)
        return counts

    @overload
    async def aoi_tiles(
        self,
        cfg: RegionConfig,
        aoi: str,
        kind: Literal["dem"] = "dem",
    ) -> list[DemTile]: ...

    @overload
    async def aoi_tiles(
        self,
        cfg: RegionConfig,
        aoi: str,
        kind: Literal["lidar"],
    ) -> list[LidarTile]: ...

    async def aoi_tiles(
        self,
        cfg: RegionConfig,
        aoi: str,
        kind: Literal["dem", "lidar"] = "dem",
    ) -> list[DemTile] | list[LidarTile]:
        """Return tiles for a configured AOI (center+buffer or explicit bbox)."""
        bbox = _aoi_bbox(cfg, aoi)
        if kind == "lidar":
            return await self.query_lidar(bbox)
        return await self.query_dem(bbox)

    # ------------------------------------------------------------------ S3 listing

    async def discover_projects(self) -> list[str]:
        """List project prefixes in the public 3DEP lidar bucket (unsigned)."""
        names: set[str] = set()
        token: str | None = None
        async with self._http() as client:
            while True:
                params: dict[str, Any] = {
                    "list-type": "2",
                    "delimiter": "/",
                    "max-keys": str(_MAX_PAGE),
                }
                if token is not None:
                    params["continuation-token"] = token
                payload = await self._get_bytes(client, S3_BUCKET_URL, params=params)
                try:
                    root = ET.fromstring(payload)  # ruff: ignore[suspicious-xml-element-tree-usage] - trusted AWS endpoint
                except ET.ParseError as exc:
                    raise QueryError(S3_BUCKET_URL) from exc
                for element in root.iter():
                    if _local_name(element.tag) != "CommonPrefixes":
                        continue
                    prefix = _xml_text(element, "Prefix").rstrip("/")
                    if prefix:
                        names.add(prefix)
                truncated = _xml_text(root, "IsTruncated").lower() == "true"
                token = _xml_text(root, "NextContinuationToken") or None
                if not truncated or token is None:
                    break
        return sorted(names)

    # ------------------------------------------------------------------ downloads

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path:
        """Stream ``url`` to ``dest`` atomically, verifying the byte count.

        Existing files whose size already matches ``expected_size`` are reused.
        rockyweb URLs are serialized to one download at a time.
        """
        dest = Path(dest)
        await anyio.Path(dest.parent).mkdir(parents=True, exist_ok=True)
        if expected_size > 0 and await self._file_size(dest) == expected_size:
            return dest
        await self._require_disk(dest.parent, expected_size)
        if _is_rate_limited(url):
            async with self._rockyweb_lock:
                return await self._download_streaming(url, dest, expected_size)
        return await self._download_streaming(url, dest, expected_size)

    async def _download_streaming(self, url: str, dest: Path, expected_size: int) -> Path:
        part = dest.with_name(f"{dest.name}.part")
        last_error: _RetryableDownloadError | None = None
        async with self._http() as client:
            for attempt in range(len(_RETRY_DELAYS) + 1):
                try:
                    written, expected = await self._attempt_download(
                        client, url, part, expected_size
                    )
                except _RetryableDownloadError as exc:
                    last_error = exc
                    if attempt >= len(_RETRY_DELAYS):
                        break
                    await _sleep(_RETRY_DELAYS[attempt])
                    continue
                if expected > 0 and written != expected:
                    await _unlink_quietly(part)
                    detail = f"expected {expected} bytes, received {written}"
                    raise DownloadError(url, detail=detail)
                await anyio.to_thread.run_sync(part.replace, dest)
                return dest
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
            async with client.stream(
                "GET",
                url,
                headers=_REQUEST_HEADERS,
                timeout=self._timeout,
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
        except httpx.TransportError as exc:
            raise _RetryableDownloadError(None) from exc

    @staticmethod
    async def _file_size(path: Path) -> int:
        anyio_path = anyio.Path(path)
        try:
            if not await anyio_path.exists():
                return -1
            return (await anyio_path.stat()).st_size
        except OSError:
            return -1

    @staticmethod
    async def _require_disk(parent: Path, expected_size: int) -> None:
        free = await _free_disk_bytes(parent)
        required = max(_MIN_FREE_BYTES, expected_size)
        if free < required:
            raise InsufficientDiskError(free_bytes=free, required_bytes=required)


# --------------------------------------------------------------------------- XML helpers


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _local_name(child.tag) == name and child.text is not None:
            return child.text.strip()
    return ""
