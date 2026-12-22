"""Offline tests for the per-mirror Overpass circuit breaker."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from earthmark.pipeline import ingest as ingest_module


def _empty_features() -> dict[str, list[dict[str, object]]]:
    return {name: [] for name in ingest_module.VETO_LAYER_NAMES}


async def _call_try_mirrors(client: httpx.AsyncClient) -> bool:
    return await ingest_module._try_overpass_mirrors(
        client,
        query="[out:json];",
        features_by_layer=_empty_features(),
        site_id="breaker_site",
        timeout_s=1.0,
    )


def _failure_response(request: httpx.Request, failure_mode: str) -> httpx.Response:
    if failure_mode == "exception":
        msg = "mirror timed out"
        raise httpx.ReadTimeout(msg, request=request)
    if failure_mode == "status":
        return httpx.Response(503, text="unavailable")
    if failure_mode == "non_json":
        return httpx.Response(
            200,
            content=b"<html>overpass error page</html>",
            headers={"content-type": "text/html"},
        )
    if failure_mode == "non_dict":
        return httpx.Response(200, json=["unexpected"])
    return httpx.Response(200, json={"remark": "no elements"})


@pytest.mark.parametrize(
    "failure_mode",
    ["exception", "status", "non_json", "non_dict", "missing_elements"],
)
async def test_overpass_mirror_trips_after_two_failures_and_skips_during_cooldown(
    failure_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_module.reset_overpass_circuit_breaker()
    clock = [1000.0]
    monkeypatch.setattr(ingest_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    first, second = ingest_module.OVERPASS_URLS[0], ingest_module.OVERPASS_URLS[1]
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        attempts.append(url)
        if url == first:
            return _failure_response(request, failure_mode)
        if url == second:
            return httpx.Response(200, json={"elements": []})
        msg = f"unexpected mirror attempt: {url}"
        raise AssertionError(msg)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await _call_try_mirrors(client) is True
        assert await _call_try_mirrors(client) is True
        assert attempts == [first, second, first, second]

        attempts.clear()
        assert await _call_try_mirrors(client) is True
        assert attempts == [second]

        clock[0] += ingest_module.OVERPASS_MIRROR_COOLDOWN_S + 1.0
        attempts.clear()
        assert await _call_try_mirrors(client) is True
        assert attempts == [first, second]


async def test_overpass_mirror_success_resets_failure_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_module.reset_overpass_circuit_breaker()
    monkeypatch.setattr(ingest_module, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    first, second = ingest_module.OVERPASS_URLS[0], ingest_module.OVERPASS_URLS[1]
    url0_outcomes = iter([False, True, False, True])
    url0_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal url0_attempts
        url = str(request.url)
        if url == first:
            url0_attempts += 1
            if next(url0_outcomes):
                return httpx.Response(200, json={"elements": []})
            return httpx.Response(503, text="unavailable")
        if url == second:
            return httpx.Response(200, json={"elements": []})
        msg = f"unexpected mirror attempt: {url}"
        raise AssertionError(msg)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for _ in range(4):
            assert await _call_try_mirrors(client) is True
    assert url0_attempts == 4


async def test_all_mirrors_skipped_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    ingest_module.reset_overpass_circuit_breaker()
    monkeypatch.setattr(ingest_module, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(str(request.url))
        return httpx.Response(503, text="unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await _call_try_mirrors(client) is False
        assert await _call_try_mirrors(client) is False
        attempts.clear()
        assert await _call_try_mirrors(client) is False
    assert attempts == []


async def test_reset_overpass_circuit_breaker_clears_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_module.reset_overpass_circuit_breaker()
    monkeypatch.setattr(ingest_module, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    first, second = ingest_module.OVERPASS_URLS[0], ingest_module.OVERPASS_URLS[1]
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        attempts.append(url)
        if url == first:
            return httpx.Response(503, text="unavailable")
        if url == second:
            return httpx.Response(200, json={"elements": []})
        msg = f"unexpected mirror attempt: {url}"
        raise AssertionError(msg)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await _call_try_mirrors(client) is True
        assert await _call_try_mirrors(client) is True
        attempts.clear()
        assert await _call_try_mirrors(client) is True
        assert attempts == [second]

        ingest_module.reset_overpass_circuit_breaker()
        attempts.clear()
        assert await _call_try_mirrors(client) is True
        assert first in attempts
