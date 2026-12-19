"""Offline tests for Stage 0 source adapters: 3DEP, NAIP, vectors, and transfer."""

from __future__ import annotations

import json
import os
from io import BytesIO
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import anyio.lowlevel
import geopandas
import httpx
import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon

from earthmark.config import load_region_config
from earthmark.geo import bbox_around
from earthmark.sources import (
    ARCHAEOLOGICAL_BUILDING_VALUES,
    ARCHAEOLOGICAL_HISTORIC_VALUES,
    NON_VEHICULAR_HIGHWAY_TYPES,
    TRANSFER_SOURCES,
    US3DEP,
    VEHICULAR_HIGHWAY_TYPES,
    DownloadError,
    QueryError,
    TransferSource,
    VetoLayers,
    aoi_bbox,
    build_naip_export_url,
    build_overpass_query,
    enforce_cache_budget,
    fetch_naip_rgba,
    is_archaeological_building_tags,
    load_preserved_southwest_labels,
    load_veto_layers_from_dir,
    us_3dep,
)
from earthmark.sources.us_3dep import DEM_DATASET, LIDAR_DATASET

if TYPE_CHECKING:
    from pathlib import Path

TEST_BBOX: tuple[float, float, float, float] = (-111.2, 33.1, -111.1, 33.2)


def _item_payload(
    title: str,
    url: str,
    *,
    bbox: tuple[float, float, float, float] = TEST_BBOX,
    **extra: object,
) -> dict[str, object]:
    minx, miny, maxx, maxy = bbox
    payload: dict[str, object] = {
        "title": title,
        "downloadURL": url,
        "sizeInBytes": 512,
        "publicationDate": "2023-01-02",
        "boundingBox": {"minX": minx, "minY": miny, "maxX": maxx, "maxY": maxy},
    }
    payload.update(extra)
    return payload


# -------------------------------------------------------------------- 3DEP


async def test_us3dep_query_dem_paginates_and_dedupes() -> None:
    requests: list[httpx.Request] = []
    page_one = {
        "total": 4,
        "items": [
            _item_payload(
                "USGS 1m DEM AZ_NorthCentral_B23 tile_a",
                "https://example.org/tile_a.tif",
                sizeInBytes=1024,
            ),
            _item_payload(
                "USGS 1m DEM AZ_NorthCentral_B23 tile_b",
                "https://example.org/tile_b.tif",
                sizeInBytes="2048",
            ),
        ],
    }
    page_two = {
        "total": 4,
        "items": [
            _item_payload("duplicate tile_a", "https://example.org/tile_a.tif"),
            _item_payload(
                "USGS 1m DEM AZ_NorthCentral_B23 tile_c",
                "https://example.org/tile_c.tif",
                sizeInBytes=4096,
            ),
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path.endswith("/api/v1/products")
        assert request.url.params["datasets"] == DEM_DATASET
        if request.url.params["offset"] == "0":
            return httpx.Response(200, json=page_one)
        return httpx.Response(200, json=page_two)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tiles = await US3DEP(client=client).query_dem(TEST_BBOX, max_items=2)

    assert [tile.tile_id for tile in tiles] == ["tile_a", "tile_b", "tile_c"]
    assert [request.url.params["offset"] for request in requests] == ["0", "2"]
    assert {request.url.params["max"] for request in requests} == {"2"}
    first = tiles[0]
    assert first.bbox == TEST_BBOX
    assert first.project == "AZ_NorthCentral_B23"
    assert first.size_bytes == 1024
    assert first.publication_date == "2023-01-02"
    assert first.crs == "EPSG:4326"
    assert first.resolution_m == 1.0
    assert tiles[1].size_bytes == 2048
    assert tiles[2].size_bytes == 4096


async def test_us3dep_query_lidar_filters_ql1_laz_and_dedupes() -> None:
    payload = {
        "total": 5,
        "items": [
            _item_payload(
                "USGS LPC AZ_NorthCentral_B23 QL1 tile_a",
                "https://example.org/tile_a.laz",
            ),
            _item_payload(
                "USGS LPC AZ_NorthCentral_B23 QL2 tile_b",
                "https://example.org/tile_b.laz",
            ),
            _item_payload(
                "USGS LPC AZ_NorthCentral_B23 QL1 tile_c",
                "https://example.org/tile_c.las",
            ),
            _item_payload(
                "USGS LPC AZ_NorthCentral_B23 tile_d",
                "https://example.org/tile_d.laz",
            ),
            _item_payload(
                "duplicate tile_a",
                "https://example.org/tile_a.laz",
                qualityLevel="QL1",
            ),
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["datasets"] == LIDAR_DATASET
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = US3DEP(client=client)
        ql1_tiles = await source.query_lidar(TEST_BBOX)
        all_quality_tiles = await source.query_lidar(TEST_BBOX, quality_level=None)

    assert [tile.tile_id for tile in ql1_tiles] == ["tile_a", "tile_d"]
    assert [tile.tile_id for tile in all_quality_tiles] == ["tile_a", "tile_b", "tile_d"]
    assert all(tile.format == "laz" for tile in all_quality_tiles)
    assert ql1_tiles[0].quality_level == "QL1"
    assert not ql1_tiles[1].quality_level
    assert all_quality_tiles[1].quality_level == "QL2"


async def test_us3dep_retries_429_and_5xx_with_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)
        await anyio.lowlevel.checkpoint()

    monkeypatch.setattr(us_3dep, "_sleep", fake_sleep)
    statuses = iter([429, 503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status == 200:
            return httpx.Response(
                200,
                json={
                    "total": 1,
                    "items": [_item_payload("tile", "https://example.org/tile.tif")],
                },
            )
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tiles = await US3DEP(client=client).query_dem(TEST_BBOX)

    assert len(tiles) == 1
    assert delays == [1.0, 2.0]


async def test_us3dep_query_raises_query_error_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(QueryError) as exc_info:
            await US3DEP(client=client).query_dem(TEST_BBOX)

    assert exc_info.value.status == 404


async def test_us3dep_download_streams_atomically_and_reuses_cache(tmp_path: Path) -> None:
    data = b"laz-bytes" * 64
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=data, headers={"content-length": str(len(data))})

    destination = tmp_path / "nested" / "tile.laz"
    url = "https://example.org/tile.laz"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = US3DEP(client=client)
        result = await source.download(url, destination, expected_size=len(data))
        assert result == destination
        assert destination.read_bytes() == data
        assert not destination.with_name("tile.laz.part").exists()
        assert "earthmark" in requests[0].headers["user-agent"]
        assert await source.download(url, destination, expected_size=len(data)) == destination

    assert len(requests) == 1


async def test_us3dep_download_retries_429_and_cleans_up_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)
        await anyio.lowlevel.checkpoint()

    monkeypatch.setattr(us_3dep, "_sleep", fake_sleep)
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429)
        return httpx.Response(200, content=b"abc")

    url = "https://example.org/retry.laz"
    destination = tmp_path / "retry.laz"
    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
        await US3DEP(client=client).download(url, destination, expected_size=3)

    assert destination.read_bytes() == b"abc"
    assert delays == [1.0]
    assert attempts == 2
    assert not destination.with_name("retry.laz.part").exists()

    def truncated_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ab")

    truncated_destination = tmp_path / "truncated.laz"
    async with httpx.AsyncClient(transport=httpx.MockTransport(truncated_handler)) as client:
        with pytest.raises(DownloadError, match="expected 3 bytes"):
            await US3DEP(client=client).download(url, truncated_destination, expected_size=3)
    assert not truncated_destination.exists()
    assert not truncated_destination.with_name("truncated.laz.part").exists()

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    error_destination = tmp_path / "error.laz"
    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as client:
        with pytest.raises(DownloadError) as exc_info:
            await US3DEP(client=client).download(url, error_destination)
    assert exc_info.value.status == 404
    assert not error_destination.with_name("error.laz.part").exists()


def test_enforce_cache_budget_evicts_lru_and_ignores_parts(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    nested = cache / "nested"
    nested.mkdir(parents=True)
    files = {
        "old.bin": (100, 1_000.0),
        "mid.bin": (100, 2_000.0),
        "new.bin": (100, 3_000.0),
        "nested/newest.bin": (100, 4_000.0),
        "inflight.bin.part": (1_000, 500.0),
    }
    for name, (size, mtime) in files.items():
        path = cache / name
        path.write_bytes(b"x" * size)
        os.utime(path, (mtime, mtime))

    assert enforce_cache_budget(cache, 400) == []
    evicted = enforce_cache_budget(cache, 250)
    assert evicted == [cache / "old.bin", cache / "mid.bin"]
    assert not (cache / "old.bin").exists()
    assert not (cache / "mid.bin").exists()
    assert (cache / "new.bin").exists()
    assert (cache / "nested" / "newest.bin").exists()
    assert (cache / "inflight.bin.part").exists()
    assert enforce_cache_budget(tmp_path / "missing", 10) == []


def test_aoi_bbox_resolves_center_and_explicit_bbox() -> None:
    region = load_region_config("us_southwest")
    assert aoi_bbox(region.aoi("circlestone")) == bbox_around(33.4775, -111.1343, 1200.0)
    explicit = region.aoi("perry_mesa").bbox
    assert explicit is not None
    assert aoi_bbox(region.aoi("perry_mesa")) == explicit


# -------------------------------------------------------------------- NAIP


def test_build_naip_export_url_contains_projected_export_params() -> None:
    bounds = (400000.0, 3600000.0, 400512.0, 3600512.0)
    parsed = urlsplit(build_naip_export_url(bounds))
    assert parsed.scheme == "https"
    assert parsed.netloc == "imagery.nationalmap.gov"
    assert parsed.path == "/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
    params = parse_qs(parsed.query)
    assert params["bboxSR"] == ["32612"]
    assert params["imageSR"] == ["32612"]
    assert params["size"] == ["512,512"]
    assert params["format"] == ["png32"]
    assert params["bandIds"] == ["0,1,2,3"]
    assert params["f"] == ["image"]
    assert [float(part) for part in params["bbox"][0].split(",")] == list(bounds)

    custom = parse_qs(
        urlsplit(
            build_naip_export_url(
                bounds,
                epsg=4326,
                width=256,
                height=128,
                bands="0,1,2",
            )
        ).query
    )
    assert custom["bboxSR"] == ["4326"]
    assert custom["imageSR"] == ["4326"]
    assert custom["size"] == ["256,128"]
    assert custom["bandIds"] == ["0,1,2"]

    with pytest.raises(ValueError, match="positive"):
        build_naip_export_url(bounds, width=0)
    with pytest.raises(ValueError, match="increasing"):
        build_naip_export_url((2.0, 0.0, 1.0, 1.0))


@pytest.mark.parametrize(
    ("mode", "color", "expected_rgb", "expected_alpha"),
    [
        ("RGBA", (255, 0, 128, 64), (1.0, 0.0, 128 / 255.0), 64 / 255.0),
        ("RGB", (10, 20, 30), (10 / 255.0, 20 / 255.0, 30 / 255.0), 1.0),
        ("L", 128, (128 / 255.0, 128 / 255.0, 128 / 255.0), 1.0),
    ],
)
async def test_fetch_naip_rgba_decodes_modes(
    mode: str,
    color: Any,
    expected_rgb: tuple[float, float, float],
    expected_alpha: float,
) -> None:
    buffer = BytesIO()
    Image.new(mode, (4, 2), color).save(buffer, format="PNG")
    content = buffer.getvalue()
    bounds = (400000.0, 3600000.0, 400004.0, 3600002.0)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=content, headers={"content-type": "image/png"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rgba = await fetch_naip_rgba(bounds, width=4, height=2, client=client)

    assert rgba.shape == (4, 2, 4)
    assert rgba.dtype == np.float32
    assert float(rgba.min()) >= 0.0
    assert float(rgba.max()) <= 1.0
    for channel, expected in enumerate(expected_rgb):
        assert float(rgba[channel, 0, 0]) == pytest.approx(expected)
    assert float(rgba[3, 0, 0]) == pytest.approx(expected_alpha)

    sent = requests[0].url
    expected_url = httpx.URL(build_naip_export_url(bounds, width=4, height=2))
    assert sent.path == expected_url.path
    assert dict(sent.params) == dict(expected_url.params)
    assert "earthmark" in requests[0].headers["user-agent"]


async def test_fetch_naip_rgba_retries_transient_status_then_succeeds() -> None:
    buffer = BytesIO()
    Image.new("RGBA", (2, 2), (255, 0, 0, 255)).save(buffer, format="PNG")
    content = buffer.getvalue()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls <= 2:
            return httpx.Response(502)
        return httpx.Response(200, content=content, headers={"content-type": "image/png"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rgba = await fetch_naip_rgba(
            (0.0, 0.0, 1.0, 1.0),
            width=2,
            height=2,
            client=client,
            retry_backoff_s=0.0,
        )

    assert calls == 3
    assert rgba.shape == (4, 2, 2)


async def test_fetch_naip_rgba_does_not_retry_client_errors() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await fetch_naip_rgba(
                (0.0, 0.0, 1.0, 1.0),
                width=2,
                height=2,
                client=client,
                retry_backoff_s=0.0,
            )

    assert calls == 1


async def test_fetch_naip_rgba_raises_on_http_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await fetch_naip_rgba(
                (0.0, 0.0, 1.0, 1.0),
                width=2,
                height=2,
                client=client,
                max_attempts=3,
                retry_backoff_s=0.0,
            )

    assert calls == 3


# ----------------------------------------------------------------- vectors


def test_veto_layers_container_lookup_and_total() -> None:
    layers = VetoLayers(
        roads=[LineString([(0.0, 0.0), (1.0, 1.0)])],
        buildings=[Polygon([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)])],
        water=[Point(0.0, 0.0)],
    )
    assert layers.by_name("roads") == layers.roads
    assert layers.by_name("buildings") == layers.buildings
    assert layers.by_name("water") == layers.water
    assert layers.by_name("powerlines") == []
    assert layers.by_name("mines") == []
    with pytest.raises(KeyError, match="unknown veto layer"):
        layers.by_name("nope")


def test_build_overpass_query_uses_south_west_north_east_bbox() -> None:
    query = build_overpass_query((-112.0, 33.0, -111.0, 34.0), timeout_s=45)
    assert "[out:json][timeout:45];" in query
    assert "33.000000,-112.000000,34.000000,-111.000000" in query
    highway_pattern = "|".join(sorted(VEHICULAR_HIGHWAY_TYPES))
    assert f'way["highway"~"^({highway_pattern})$"]' in query
    assert NON_VEHICULAR_HIGHWAY_TYPES.isdisjoint(VEHICULAR_HIGHWAY_TYPES)
    for non_vehicular in ("footway", "track", "path", "steps"):
        assert non_vehicular not in query
    for token in (
        '["building"]',
        '["natural"="water"]',
        '["waterway"]',
        '["landuse"="reservoir"]',
        '["power"="line"]',
        '["power"="minor_line"]',
        '["landuse"="quarry"]',
        '["man_made"="mine"]',
        '["historic"="mine"]',
        "out geom;",
    ):
        assert token in query
    with pytest.raises(ValueError, match="increasing"):
        build_overpass_query((-111.0, 33.0, -112.0, 34.0))
    with pytest.raises(ValueError, match="positive"):
        build_overpass_query((-112.0, 33.0, -111.0, 34.0), timeout_s=0)


def test_load_veto_layers_from_dir_reprojects_supported_formats(tmp_path: Path) -> None:
    source_dir = tmp_path / "vectors"
    source_dir.mkdir()
    road_geometry = LineString([(-111.0, 33.0), (-110.99, 33.01)])
    roads = geopandas.GeoDataFrame({"name": ["r1"]}, geometry=[road_geometry], crs="EPSG:4326")
    roads.to_file(source_dir / "roads.geojson", driver="GeoJSON")

    parcel = Polygon([(-111.0, 33.0), (-111.0, 33.001), (-110.999, 33.001), (-111.0, 33.0)])
    buildings = geopandas.GeoDataFrame(
        {"name": ["b1", "missing"]},
        geometry=[parcel, None],
        crs="EPSG:4326",
    )
    buildings.to_file(source_dir / "buildings.gpkg", driver="GPKG", layer="buildings")

    water = geopandas.GeoDataFrame({"name": ["w1"]}, geometry=[parcel], crs="EPSG:4326")
    water.to_parquet(source_dir / "water.parquet")

    power = geopandas.GeoDataFrame(
        {"name": ["p1"]},
        geometry=[LineString([(-111.0, 33.0), (-110.995, 33.005)])],
        crs="EPSG:4326",
    )
    power.to_file(source_dir / "powerlines.geojson", driver="GeoJSON")

    mines = geopandas.GeoDataFrame({"name": ["m1"]}, geometry=[parcel], crs="EPSG:4326")
    mines.to_parquet(source_dir / "mines.parquet")
    (source_dir / "ignored.txt").write_text("ignored", encoding="utf-8")

    layers = load_veto_layers_from_dir(source_dir, target_crs="EPSG:32612")

    assert len(layers.roads) == 1
    assert len(layers.buildings) == 1
    assert len(layers.water) == 1
    assert len(layers.powerlines) == 1
    assert len(layers.mines) == 1

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    expected_minx, expected_miny = transformer.transform(-111.0, 33.0)
    expected_maxx, expected_maxy = transformer.transform(-110.99, 33.01)
    minx, miny, maxx, maxy = layers.roads[0].bounds
    assert minx > 100_000.0
    assert miny > 3_000_000.0
    assert (minx, miny) == pytest.approx((expected_minx, expected_miny))
    assert (maxx, maxy) == pytest.approx((expected_maxx, expected_maxy))


def test_load_veto_layers_from_dir_filters_non_vehicular_highways(tmp_path: Path) -> None:
    source_dir = tmp_path / "vectors"
    source_dir.mkdir()
    highway_values: list[object] = [
        "residential",
        "service",
        "primary",
        "footway",
        "path",
        "track",
        "steps",
        None,
        np.nan,
        "",
    ]
    roads = geopandas.GeoDataFrame(
        {"highway": highway_values},
        geometry=[LineString([(0.0, float(index)), (1.0, float(index))]) for index in range(10)],
        crs="EPSG:4326",
    )
    roads.to_parquet(source_dir / "roads.parquet")
    untagged = geopandas.GeoDataFrame(
        geometry=[LineString([(0.0, 100.0), (1.0, 100.0)])],
        crs="EPSG:4326",
    )
    untagged.to_file(source_dir / "roads_untagged.geojson", driver="GeoJSON")

    layers = load_veto_layers_from_dir(source_dir, target_crs="EPSG:4326")

    kept_rows = {round(float(geometry.bounds[1])) for geometry in layers.roads}
    assert kept_rows == {0, 1, 2, 7, 8, 9, 100}


def test_is_archaeological_building_tags_detects_ruins_and_historic_sites() -> None:
    assert tuple(sorted(ARCHAEOLOGICAL_BUILDING_VALUES)) == ("ruin", "ruins")
    assert tuple(sorted(ARCHAEOLOGICAL_HISTORIC_VALUES)) == (
        "archaeological_site",
        "fort",
        "heritage",
        "memorial",
        "monument",
        "ruins",
    )
    for tags in (
        {"building": "ruins"},
        {"building": "ruin"},
        {"building": " RUINS "},
        {"historic": "ruins"},
        {"building": "yes", "historic": "archaeological_site"},
        {"building": "yes", "historic": "fort"},
        {"building": "yes", "historic": "monument"},
        {"building": "yes", "historic": "memorial"},
        {"building": "yes", "historic": "heritage"},
        {"building": "yes", "ruins": "yes"},
        {"ruins": " YES "},
    ):
        assert is_archaeological_building_tags(tags), tags
    for tags in (
        {},
        {"building": "yes"},
        {"building": "residential"},
        {"building": "commercial"},
        {"building": "parking"},
        {"building": "yes", "tourism": "museum"},
        {"building": "yes", "amenity": "shelter"},
        {"building": None},
        {"historic": None, "ruins": None},
        {"building": np.nan, "historic": np.nan, "ruins": np.nan},
        {"building": 1},
        {"ruins": "no"},
    ):
        assert not is_archaeological_building_tags(tags), tags


def test_load_veto_layers_from_dir_filters_archaeological_buildings(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "vectors"
    source_dir.mkdir()
    records: list[dict[str, object]] = [
        {"building": "yes", "historic": None, "ruins": None, "tourism": None, "amenity": None},
        {
            "building": "residential",
            "historic": None,
            "ruins": None,
            "tourism": None,
            "amenity": None,
        },
        {"building": "ruin", "historic": None, "ruins": None, "tourism": None, "amenity": None},
        {"building": "ruins", "historic": None, "ruins": None, "tourism": None, "amenity": None},
        {"building": "yes", "historic": "ruins", "ruins": None, "tourism": None, "amenity": None},
        {
            "building": "yes",
            "historic": "archaeological_site",
            "ruins": None,
            "tourism": None,
            "amenity": None,
        },
        {"building": "yes", "historic": None, "ruins": "yes", "tourism": None, "amenity": None},
        {"building": None, "historic": "ruins", "ruins": None, "tourism": None, "amenity": None},
        {"building": np.nan, "historic": None, "ruins": None, "tourism": None, "amenity": None},
        {
            "building": "yes",
            "historic": None,
            "ruins": None,
            "tourism": "museum",
            "amenity": None,
        },
        {
            "building": "yes",
            "historic": None,
            "ruins": None,
            "tourism": None,
            "amenity": "shelter",
        },
    ]
    geometries = [
        Polygon([(0.0, float(index)), (0.0, index + 0.5), (0.5, index + 0.5), (0.5, float(index))])
        for index in range(len(records))
    ]
    buildings = geopandas.GeoDataFrame(records, geometry=geometries, crs="EPSG:4326")
    buildings.to_parquet(source_dir / "buildings.parquet")
    untagged = geopandas.GeoDataFrame(
        geometry=[Polygon([(0.0, 100.0), (0.0, 100.5), (0.5, 100.5), (0.5, 100.0)])],
        crs="EPSG:4326",
    )
    untagged.to_file(source_dir / "buildings_untagged.geojson", driver="GeoJSON")

    layers = load_veto_layers_from_dir(source_dir, target_crs="EPSG:4326")

    kept_rows = {round(float(geometry.bounds[1])) for geometry in layers.buildings}
    assert kept_rows == {0, 1, 8, 9, 10, 100}


# ---------------------------------------------------------------- transfer


def test_transfer_catalog_covers_open_multi_region_sources() -> None:
    assert set(TRANSFER_SOURCES) == {
        "adaf_ireland",
        "chactun_maya",
        "historic_england_aim_uk",
    }
    expected = {
        "adaf_ireland": ("Apache-2.0", "Ireland", "exact_masks"),
        "chactun_maya": ("CC BY 4.0", "Mexico", "exact_masks"),
        "historic_england_aim_uk": ("OGL", "United Kingdom", "public_external_weak"),
    }
    for key, (license_name, country, supervision) in expected.items():
        source = TRANSFER_SOURCES[key]
        assert isinstance(source, TransferSource)
        assert source.key == key
        assert source.license == license_name
        assert source.country == country
        assert source.supervision == supervision
        assert source.name
        assert source.region
        assert source.source_url.startswith("https://")
        assert source.license_url.startswith("https://")
        assert source.attribution


def test_load_preserved_southwest_labels_cleans_geometries_and_keeps_crs(
    tmp_path: Path,
) -> None:
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "valid", "crop": "c0"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-111.0, 33.0],
                            [-111.0, 33.01],
                            [-110.99, 33.01],
                            [-111.0, 33.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"name": "bowtie", "crop": "c1"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-111.0, 33.0],
                            [-110.99, 33.01],
                            [-110.99, 33.0],
                            [-111.0, 33.01],
                            [-111.0, 33.0],
                        ]
                    ],
                },
            },
            {"type": "Feature", "properties": {"name": "missing"}, "geometry": None},
            {
                "type": "Feature",
                "properties": {"name": "empty"},
                "geometry": {"type": "MultiPolygon", "coordinates": []},
            },
        ],
    }
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps(payload), encoding="utf-8")

    gdf = load_preserved_southwest_labels(path)

    assert list(gdf["name"]) == ["valid", "bowtie"]
    assert list(gdf["crop"]) == ["c0", "c1"]
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 4326
    assert bool(gdf.geometry.is_valid.all())
    assert not bool(gdf.geometry.is_empty.any())


def test_load_preserved_southwest_labels_preserves_projected_crs(tmp_path: Path) -> None:
    polygon = Polygon(
        [(500000.0, 3600000.0), (500000.0, 3600001.0), (500001.0, 3600001.0), (500000.0, 3600000.0)]
    )
    gdf = geopandas.GeoDataFrame({"name": ["projected"]}, geometry=[polygon], crs="EPSG:32612")
    path = tmp_path / "labels.gpkg"
    gdf.to_file(path, driver="GPKG")

    loaded = load_preserved_southwest_labels(path)

    assert len(loaded) == 1
    assert loaded.crs is not None
    assert loaded.crs.to_epsg() == 32612
