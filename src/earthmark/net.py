"""Shared async HTTP plumbing: one client policy, bounded retries, streaming I/O.

Every fetcher and source adapter goes through this module so timeout, retry and
download semantics cannot drift between them. Requests use ``httpx``; retries
use ``tenacity`` with exponential jitter, and downloads stream through
``aiofiles`` so a multi-gigabyte tile never sits in memory.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import aiofiles
import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping

    from tenacity import RetryCallState

logger = logging.getLogger(__name__)

USER_AGENT: Final = "earthmark/0.2 (public-data research)"
CHUNK_SIZE: Final = 1 << 20
RETRY_ATTEMPTS: Final = 4
DOWNLOAD_ATTEMPTS: Final = 6
CONNECT_TIMEOUT_S: Final = 30.0
RETRY_STATUS: Final = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """A request failed with a non-retryable status or an unreadable body."""


class RetryableStatusError(Exception):
    """Internal signal: the service returned a transient status code."""


class TruncatedDownloadError(Exception):
    """Internal signal: the received body did not match the expected size."""


class DownloadResult(NamedTuple):
    """Facts about a completed download."""

    path: Path
    size: int
    sha256: str
    resumed: bool


def make_client(
    *,
    headers: Mapping[str, str] | None = None,
    read_timeout: float = 300.0,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Build a client with the repository's redirect, timeout and UA policy."""
    merged = {"User-Agent": USER_AGENT, **(headers or {})}
    return httpx.AsyncClient(
        headers=merged,
        follow_redirects=True,
        timeout=httpx.Timeout(read_timeout, connect=CONNECT_TIMEOUT_S),
        **kwargs,
    )


def sha256_file(path: Path, *, chunk_size: int = CHUNK_SIZE) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


async def sha256_path(path: Path) -> str:
    """Hash a file on a worker thread."""
    return await asyncio.to_thread(sha256_file, path)


def _log_retry(state: RetryCallState) -> None:
    outcome = state.outcome
    error = outcome.exception() if outcome is not None else None
    logger.warning("retry %d: %s", state.attempt_number, error)


def _retrying(*, attempts: int) -> AsyncRetrying:
    return AsyncRetrying(
        stop=stop_after_attempt(max(1, attempts)),
        wait=wait_exponential_jitter(initial=1.0, max=32.0),
        retry=retry_if_exception_type(
            (httpx.TransportError, RetryableStatusError, TruncatedDownloadError)
        ),
        before_sleep=_log_retry,
        reraise=True,
    )


def _check_status(response: httpx.Response) -> None:
    if response.status_code in RETRY_STATUS:
        msg = f"HTTP {response.status_code} for {response.request.url}"
        raise RetryableStatusError(msg)
    response.raise_for_status()


async def _size(path: Path) -> int:
    try:
        return (await asyncio.to_thread(path.stat)).st_size
    except FileNotFoundError:
        return 0


async def request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    retries: int = RETRY_ATTEMPTS,
    read_timeout: float | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Issue a request, retrying transport errors and transient status codes."""
    async for attempt in _retrying(attempts=retries):
        with attempt:
            if read_timeout is None:
                response = await client.request(method, url, **kwargs)
            else:
                response = await client.request(method, url, timeout=read_timeout, **kwargs)
            _check_status(response)
            return response
    msg = f"unreachable: {url}"
    raise AssertionError(msg)


async def get_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    retries: int = RETRY_ATTEMPTS,
    read_timeout: float | None = None,
) -> tuple[bytes, str]:
    """Return ``(body, content_type)`` for one GET."""
    response = await request(
        client,
        "GET",
        url,
        params=params,
        headers=headers,
        retries=retries,
        read_timeout=read_timeout,
    )
    return response.content, str(response.headers.get("content-type", ""))


async def get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    retries: int = RETRY_ATTEMPTS,
    read_timeout: float | None = None,
) -> Any:
    """GET and decode a JSON document."""
    body, _ = await get_bytes(
        client,
        url,
        params=params,
        headers=headers,
        retries=retries,
        read_timeout=read_timeout,
    )
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        msg = f"{url}: response is not JSON ({exc.msg})"
        raise HttpError(msg) from exc


async def try_get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    retries: int = 2,
    read_timeout: float | None = 30.0,
) -> Any | None:
    """GET JSON, returning ``None`` for any HTTP or decoding failure."""
    try:
        return await get_json(
            client, url, params=params, retries=retries, read_timeout=read_timeout
        )
    except HttpError, httpx.HTTPError, ValueError:
        return None


async def download(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    retries: int = DOWNLOAD_ATTEMPTS,
    chunk_size: int = CHUNK_SIZE,
) -> DownloadResult:
    """Stream a URL to ``dest`` with resume, size checking and retries."""
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = await _size(dest)
    if existing and (expected_size is None or existing == expected_size):
        return DownloadResult(dest, existing, await sha256_path(dest), resumed=False)
    await asyncio.to_thread(dest.parent.mkdir, parents=True, exist_ok=True)
    async for attempt in _retrying(attempts=retries):
        with attempt:
            have = await _size(part)
            headers = {"Range": f"bytes={have}-"} if have else None
            async with client.stream("GET", url, headers=headers) as response:
                _check_status(response)
                if have and response.status_code != httpx.codes.PARTIAL_CONTENT:
                    have = 0
                    await asyncio.to_thread(part.unlink, missing_ok=True)
                mode = "ab" if have else "wb"
                async with aiofiles.open(part, mode) as handle:
                    async for block in response.aiter_bytes(chunk_size):
                        await handle.write(block)
            size = await _size(part)
            if expected_size is not None and size != expected_size:
                msg = f"{url}: expected {expected_size} bytes, got {size}"
                raise TruncatedDownloadError(msg)
            await asyncio.to_thread(part.replace, dest)
            return DownloadResult(dest, size, await sha256_path(dest), resumed=bool(have))
    msg = f"unreachable: {url}"
    raise AssertionError(msg)


async def gather_limited[T, R](
    items: Iterable[T], func: Callable[[T], Awaitable[R]], *, limit: int
) -> list[R]:
    """Await ``func`` over ``items`` with at most ``limit`` in flight."""
    semaphore = asyncio.Semaphore(max(1, limit))

    async def run(item: T) -> R:
        async with semaphore:
            return await func(item)

    return list(await asyncio.gather(*(run(item) for item in items)))


__all__ = [
    "CHUNK_SIZE",
    "DOWNLOAD_ATTEMPTS",
    "RETRY_ATTEMPTS",
    "RETRY_STATUS",
    "USER_AGENT",
    "DownloadResult",
    "HttpError",
    "RetryableStatusError",
    "TruncatedDownloadError",
    "download",
    "gather_limited",
    "get_bytes",
    "get_json",
    "make_client",
    "request",
    "sha256_file",
    "sha256_path",
    "try_get_json",
]
