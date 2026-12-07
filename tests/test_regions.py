from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import anyio
import httpx
import pytest

from earthmark.config import AoiConfig, RegionConfig
from earthmark.geo import bbox_around
from earthmark.regions import us_3dep
from earthmark.regions.us_3dep import (
    DEM_DATASET,
    LIDAR_DATASET,
    US3DEP,
    CoverageError,
    DownloadError,
    InsufficientDiskError,
    QueryError,
    UnknownAoiError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

CIRCLE_BBOX = (-111.2, 33.4, -111.0, 33.6)


@asynccontextmanager
async def client_for(
    handler: Callable[[httpx.Request], httpx.Response],
) -> AsyncGenerator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        yield client


def tnm_item(
    *,
    title: str = "USGS 1 Meter 12 x44y421 AZ_NorthCentral_B23",
    url: str = "https://rockyweb.usgs.gov/v1/download/dem_a.tif",
    bbox: tuple[float, float, float, float] = CIRCLE_BBOX,
    size: int = 1000,
    date: str = "2023-04-01",
) -> dict[str, Any]:
    return {
        "title": title,
        "downloadURL": url,
        "boundingBox": {
            "minX": bbox[0],
            "minY": bbox[1],
            "maxX": bbox[2],
            "maxY": bbox[3],
        },
        "sizeInBytes": size,
        "publicationDate": date,
        "sourceName": title,
    }


def make_region() -> RegionConfig:
    return RegionConfig(
        region="az",
        name="Arizona",
        state="ARIZONA",
        bounds=(-114.82, 31.33, -109.04, 37.00),
        aois={
            "center_aoi": AoiConfig(center=(33.0, -111.0), buffer_m=1000, role="test"),
            "bbox_aoi": AoiConfig(bbox=(-112.05, 34.10, -111.95, 34.20), role="train"),
        },
    )


# --------------------------------------------------------------------- TNM queries


async def test_query_dem_paginates_parses_and_dedupes() -> None:
    duplicate = "https://rockyweb.usgs.gov/v1/download/dem_b.tif"
    pages: dict[int, list[dict[str, Any]]] = {
        0: [
            tnm_item(url="https://rockyweb.usgs.gov/v1/download/dem_a.tif", size=111),
            tnm_item(
                url=duplicate,
                bbox=(-111.2, 33.4, -111.1, 33.5),
                title="USGS 1 Meter 12 x44y421 AZ_NorthCentral_B23",
            ),
        ],
        2: [
            tnm_item(url="https://rockyweb.usgs.gov/v1/download/dem_c.tif", size=333),
            tnm_item(url=duplicate),
        ],
    }
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        offset = int(params["offset"])
        return httpx.Response(200, json={"total": 3, "items": pages.get(offset, [])})

    async with client_for(handler) as client:
        tiles = await US3DEP(client=client).query_dem(CIRCLE_BBOX)

    assert [tile.tile_id for tile in tiles] == ["dem_a", "dem_b", "dem_c"]
    assert all(tile.project == "AZ_NorthCentral_B23" for tile in tiles)
    assert tiles[0].bbox == CIRCLE_BBOX
    assert tiles[0].size_bytes == 111
    assert tiles[0].publication_date == "2023-04-01"
    assert tiles[0].resolution_m == 1.0  # ruff: ignore[float-equality-comparison] -- exact tile resolution
    assert len(calls) == 2
    assert calls[0]["datasets"] == DEM_DATASET
    assert calls[0]["bbox"] == ",".join(f"{coord:.6f}" for coord in CIRCLE_BBOX)
    assert calls[0]["max"] == "1000"
    assert calls[0]["offset"] == "0"
    assert "start" not in calls[0]
    assert calls[1]["offset"] == "2"


async def test_query_lidar_parses_formats_and_project() -> None:
    items = [
        tnm_item(
            title="USGS Lidar Point Cloud AZ_MaricopaPinal_2020_B20 12SVC375645",
            url="https://rockyweb.usgs.gov/v1/download/cloud_a.laz",
        ),
        tnm_item(
            title="USGS Lidar Point Cloud AZ_Yavapai_2021_B21 12SVC375646",
            url="https://rockyweb.usgs.gov/v1/download/cloud_b.las",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert dict(request.url.params)["datasets"] == LIDAR_DATASET
        return httpx.Response(200, json={"total": 2, "items": items})

    async with client_for(handler) as client:
        tiles = await US3DEP(client=client).query_lidar(CIRCLE_BBOX)

    assert [tile.format for tile in tiles] == ["laz", "las"]
    assert [tile.project for tile in tiles] == [
        "AZ_MaricopaPinal_2020_B20",
        "AZ_Yavapai_2021_B21",
    ]


async def test_query_retries_transient_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        sleeps.append(seconds)

    monkeypatch.setattr(us_3dep, "_sleep", fake_sleep)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(429)
        if len(attempts) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"total": 1, "items": [tnm_item()]})

    async with client_for(handler) as client:
        tiles = await US3DEP(client=client).query_dem(CIRCLE_BBOX)

    assert len(tiles) == 1
    assert len(attempts) == 3
    assert sleeps == [1.0, 2.0]


async def test_query_empty_payload_raises_coverage_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"total": 0, "items": []})

    async with client_for(handler) as client:
        with pytest.raises(CoverageError) as info:
            await US3DEP(client=client).query_dem(CIRCLE_BBOX)

    assert info.value.bbox == CIRCLE_BBOX
    assert DEM_DATASET in str(info.value)


async def test_query_gives_up_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_sleep(seconds: float) -> None:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return None

    monkeypatch.setattr(us_3dep, "_sleep", fake_sleep)
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500)

    async with client_for(handler) as client:
        with pytest.raises(QueryError) as info:
            await US3DEP(client=client).query_dem(CIRCLE_BBOX)

    assert info.value.status == 500
    expected_attempts = len(us_3dep._RETRY_DELAYS) + 1
    assert len(calls) == expected_attempts


# --------------------------------------------------------------------- AOIs


async def test_aoi_tiles_center_and_bbox() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        url = (
            "https://rockyweb.usgs.gov/v1/download/cloud.laz"
            if params["datasets"] == LIDAR_DATASET
            else "https://rockyweb.usgs.gov/v1/download/dem_a.tif"
        )
        return httpx.Response(200, json={"total": 1, "items": [tnm_item(url=url)]})

    cfg = make_region()
    async with client_for(handler) as client:
        source = US3DEP(client=client)
        center_tiles = await source.aoi_tiles(cfg, "center_aoi", "dem")
        bbox_tiles = await source.aoi_tiles(cfg, "bbox_aoi", "lidar")

    assert len(center_tiles) == 1
    assert len(bbox_tiles) == 1
    center_bbox = tuple(float(part) for part in calls[0]["bbox"].split(","))
    assert center_bbox == pytest.approx(bbox_around(33.0, -111.0, 1000), abs=1e-6)
    assert calls[1]["bbox"] == ",".join(
        f"{coord:.6f}" for coord in (-112.05, 34.10, -111.95, 34.20)
    )
    assert calls[1]["datasets"] == LIDAR_DATASET


async def test_aoi_tiles_unknown_aoi() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        msg = "no request expected"
        raise AssertionError(msg)

    async with client_for(handler) as client:
        with pytest.raises(UnknownAoiError):
            await US3DEP(client=client).aoi_tiles(make_region(), "missing")


async def test_coverage_uses_totals_not_pagination() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        bbox = tuple(float(part) for part in params["bbox"].split(","))
        total = 7 if bbox == pytest.approx(bbox_around(33.0, -111.0, 1000), abs=1e-6) else 120
        return httpx.Response(200, json={"total": total, "items": []})

    async with client_for(handler) as client:
        counts = await US3DEP(client=client).coverage(make_region())

    assert counts == {"center_aoi": 7, "bbox_aoi": 120}
    assert len(calls) == 2
    assert all(call["max"] == "1" for call in calls)


# --------------------------------------------------------------------- S3 listing


def s3_page(prefixes: list[str], *, truncated: bool, token: str = "") -> str:
    xml_prefixes = "".join(
        f"<CommonPrefixes><Prefix>{name}/</Prefix></CommonPrefixes>" for name in prefixes
    )
    token_xml = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<Name>usgs-lidar-public</Name>"
        f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"
        f"{token_xml}{xml_prefixes}"
        "</ListBucketResult>"
    )


async def test_discover_projects_paginates_and_dedupes() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        if "continuation-token" not in params:
            return httpx.Response(
                200,
                text=s3_page(
                    ["AZ_Coconino_2019_B19", "AZ_NorthCentral_B23"],
                    truncated=True,
                    token="tok-1",
                ),
            )
        return httpx.Response(
            200,
            text=s3_page(
                ["AZ_NorthCentral_B23", "AZ_Yavapai_2021_B21", "NM_MiddleRioGrande_2021"],
                truncated=False,
            ),
        )

    async with client_for(handler) as client:
        projects = await US3DEP(client=client).discover_projects()

    assert projects == [
        "AZ_Coconino_2019_B19",
        "AZ_NorthCentral_B23",
        "AZ_Yavapai_2021_B21",
        "NM_MiddleRioGrande_2021",
    ]
    assert len(calls) == 2
    assert calls[0]["list-type"] == "2"
    assert calls[0]["delimiter"] == "/"
    assert calls[1]["continuation-token"] == "tok-1"


async def test_discover_projects_handles_s3_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403)

    async with client_for(handler) as client:
        with pytest.raises(QueryError) as info:
            await US3DEP(client=client).discover_projects()

    assert info.value.status == 403


# --------------------------------------------------------------------- downloads


async def test_download_streams_part_then_replaces(tmp_path: Path) -> None:
    payload = b"x" * 4096

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["user-agent"] == us_3dep.USER_AGENT
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    dest = tmp_path / "nested" / "dem.tif"
    async with client_for(handler) as client:
        result = await US3DEP(client=client).download(
            "https://rockyweb.usgs.gov/v1/download/dem.tif", dest, expected_size=len(payload)
        )

    assert result == dest
    assert dest.read_bytes() == payload
    assert not dest.with_name("dem.tif.part").exists()


async def test_download_skips_matching_existing_file(tmp_path: Path) -> None:
    dest = tmp_path / "dem.tif"
    dest.write_bytes(b"abc")

    def handler(request: httpx.Request) -> httpx.Response:
        msg = "completed file should not be re-downloaded"
        raise AssertionError(msg)

    async with client_for(handler) as client:
        result = await US3DEP(client=client).download(
            "https://rockyweb.usgs.gov/v1/download/dem.tif", dest, expected_size=3
        )

    assert result == dest
    assert dest.read_bytes() == b"abc"


async def test_download_size_mismatch_removes_part(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"abc", headers={"content-length": "3"})

    dest = tmp_path / "dem.tif"
    async with client_for(handler) as client:
        with pytest.raises(DownloadError) as info:
            await US3DEP(client=client).download(
                "https://rockyweb.usgs.gov/v1/download/dem.tif", dest, expected_size=10
            )

    assert "expected 10 bytes" in str(info.value)
    assert not dest.exists()
    assert not dest.with_name("dem.tif.part").exists()


async def test_download_retries_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        sleeps.append(seconds)

    monkeypatch.setattr(us_3dep, "_sleep", fake_sleep)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(500)
        if len(attempts) == 2:
            return httpx.Response(429)
        return httpx.Response(200, content=b"ok", headers={"content-length": "2"})

    dest = tmp_path / "dem.tif"
    async with client_for(handler) as client:
        await US3DEP(client=client).download("https://rockyweb.usgs.gov/v1/download/dem.tif", dest)

    assert dest.read_bytes() == b"ok"
    assert sleeps == [1.0, 2.0]


async def test_download_404_is_not_retried(tmp_path: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    dest = tmp_path / "missing.tif"
    async with client_for(handler) as client:
        with pytest.raises(DownloadError) as info:
            await US3DEP(client=client).download(
                "https://rockyweb.usgs.gov/v1/download/x.tif", dest
            )

    assert info.value.status == 404
    assert len(calls) == 1
    assert not dest.exists()
    assert not dest.with_name("missing.tif.part").exists()


async def test_download_checks_disk_before_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def tiny_disk(path: Path) -> int:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return 1024

    monkeypatch.setattr(us_3dep, "_free_disk_bytes", tiny_disk)
    requested: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(1)
        return httpx.Response(200, content=b"abc")

    async with client_for(handler) as client:
        with pytest.raises(InsufficientDiskError) as info:
            await US3DEP(client=client).download(
                "https://rockyweb.usgs.gov/v1/download/dem.tif",
                tmp_path / "dem.tif",
                expected_size=3,
            )

    assert info.value.required_bytes == us_3dep._MIN_FREE_BYTES
    assert requested == []


async def test_rockyweb_downloads_are_serialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = 0
    peak = 0

    async def fake_attempt(
        client: httpx.AsyncClient,
        url: str,
        part: Path,
        expected_size: int,
    ) -> tuple[int, int]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        await anyio.Path(part).write_bytes(b"ok")
        active -= 1
        return 2, 2

    def handler(request: httpx.Request) -> httpx.Response:
        msg = "transport should not be used"
        raise AssertionError(msg)

    async with client_for(handler) as client:
        source = US3DEP(client=client)
        monkeypatch.setattr(source, "_attempt_download", fake_attempt)
        await asyncio.gather(
            source.download("https://rockyweb.usgs.gov/v1/download/a.tif", tmp_path / "a.tif", 2),
            source.download("https://rockyweb.usgs.gov/v1/download/b.tif", tmp_path / "b.tif", 2),
        )

    assert peak == 1
    assert (tmp_path / "a.tif").read_bytes() == b"ok"
    assert (tmp_path / "b.tif").read_bytes() == b"ok"


async def test_non_rockyweb_downloads_can_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = 0
    peak = 0

    async def fake_attempt(
        client: httpx.AsyncClient,
        url: str,
        part: Path,
        expected_size: int,
    ) -> tuple[int, int]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        await anyio.Path(part).write_bytes(b"ok")
        active -= 1
        return 2, 2

    def handler(request: httpx.Request) -> httpx.Response:
        msg = "transport should not be used"
        raise AssertionError(msg)

    async with client_for(handler) as client:
        source = US3DEP(client=client)
        monkeypatch.setattr(source, "_attempt_download", fake_attempt)
        await asyncio.gather(
            source.download("https://tnmaccess.nationalmap.gov/a.tif", tmp_path / "a.tif", 2),
            source.download("https://tnmaccess.nationalmap.gov/b.tif", tmp_path / "b.tif", 2),
        )

    assert peak == 2
