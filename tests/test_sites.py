"""Tests for the site registry: parsing, dedupe, validation, and privacy."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

import httpx
import pandas as pd
import pytest

from earthmark import sites as sites_mod
from earthmark.config import RegionConfig, load_region
from earthmark.sites import (
    SiteBuildReport,
    _canonical_type,  # ruff: ignore[import-private-name] -- testing the private helper
    _extract_wiki_titles,  # ruff: ignore[import-private-name] -- testing the private helper
    _fetch_instagram_posts,  # ruff: ignore[import-private-name] -- testing the private fetcher
    _InstagramPost,  # ruff: ignore[import-private-name] -- constructing private post records
    _parse_instagram_embed,  # ruff: ignore[import-private-name] -- testing the private parser
    _public_feature,  # ruff: ignore[import-private-name] -- testing the private projector
    build_sites,
    dedupe_sites,
    fetch_instagram,
    fetch_nrhp_sites,
    fetch_osm_sites,
    fetch_wikipedia_sites,
    import_csv,
    validate_sites,
)
from earthmark.types import Site

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

INSTAGRAM_JSON_EMBED = """
<html><head>
<meta property="og:image" content="https://cdn.example.test/og.jpg" />
</head><body>
<script type="application/json">
{"display_url":"https:\\/\\/cdn.example.test\\/display.jpg",
 "edge_media_to_caption":{"edges":[{"node":{"text":"Circlestone circular enclosure"}}]}}
</script>
</body></html>
"""

INSTAGRAM_HTML_EMBED = """
<div class="Caption"><a href="/lidar.america/">lidar.america</a>
Cane Spring Hilltop Ruins and rectangular compounds</div>
<img class="EmbeddedMediaImage" src="https://cdn.example.test/embed.jpg" />
"""


def make_site(
    site_id: str,
    name: str,
    lat: float,
    lon: float,
    *,
    source: str = "manual",
    sensitivity: Literal["public", "restricted"] = "public",
    verified: bool = False,
    aoi: str = "",
    notes: str = "",
) -> Site:
    return Site(
        site_id=site_id,
        name=name,
        region="az",
        lat=lat,
        lon=lon,
        type="unknown_structure",
        source=source,
        source_url="",
        sensitivity=sensitivity,
        verified=verified,
        notes=notes,
        aoi=aoi,
    )


@pytest.fixture
async def az_cfg() -> RegionConfig:
    return await load_region("az")


def install_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    def factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(sites_mod, "_async_client", factory)


# ---------------------------------------------------------------------------
# Instagram
# ---------------------------------------------------------------------------


def test_parse_instagram_json_embed() -> None:
    caption, image_url = _parse_instagram_embed(INSTAGRAM_JSON_EMBED, "DfkzugOnVS6")
    assert "circular enclosure" in caption
    assert image_url == "https://cdn.example.test/display.jpg"


def test_parse_instagram_html_fallback() -> None:
    caption, image_url = _parse_instagram_embed(INSTAGRAM_HTML_EMBED, "Df2N0lWleyq")
    assert "Cane Spring" in caption
    assert image_url == "https://cdn.example.test/embed.jpg"
    assert _canonical_type(caption) == "rectangular_compound"


def test_canonical_type_mapping() -> None:
    assert _canonical_type("pueblo") == "pueblo_room_block"
    assert _canonical_type("Hohokam mound") == "platform_mound"
    assert _canonical_type("Circlestone") == "circular_enclosure"
    assert _canonical_type("petroglyph panel") == "petroglyph_not_lidar_visible"


async def test_fetch_instagram_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sites_mod, "_IG_DELAY_S", 0.0)

    def handler(request: httpx.Request) -> httpx.Response:
        assert "DfkzugOnVS6" in str(request.url)
        return httpx.Response(200, text=INSTAGRAM_JSON_EMBED)

    install_transport(monkeypatch, handler)
    posts = await _fetch_instagram_posts(["DfkzugOnVS6"])
    assert len(posts) == 1
    post = posts[0]
    assert post.name == "Circlestone"
    assert post.lat == 33.4775  # ruff: ignore[float-equality-comparison] -- exact parsed coordinate
    assert post.lon == -111.1343  # ruff: ignore[float-equality-comparison] -- exact parsed coordinate
    assert post.post_type == "circular_enclosure"
    assert post.image_url == "https://cdn.example.test/display.jpg"

    sites = await fetch_instagram(["DfkzugOnVS6"])
    assert len(sites) == 1
    assert sites[0].site_id == "ig-dfkzugonvs6"
    assert sites[0].source == "instagram"
    assert sites[0].sensitivity == "public"


async def test_fetch_instagram_isolates_one_bad_post(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sites_mod, "_IG_DELAY_S", 0.0)

    def handler(request: httpx.Request) -> httpx.Response:
        if "DeletedPost" in str(request.url):
            return httpx.Response(404)
        return httpx.Response(200, text=INSTAGRAM_JSON_EMBED)

    install_transport(monkeypatch, handler)
    posts = await _fetch_instagram_posts(["DeletedPost", "DfkzugOnVS6"])
    assert [post.shortcode for post in posts] == ["DfkzugOnVS6"]


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------


async def test_fetch_wikipedia_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    category = {
        "batchcomplete": True,
        "query": {
            "pages": [
                {
                    "pageid": 1,
                    "title": "Casa Grande Ruins",
                    "coordinates": [{"lat": 32.99, "lon": -111.53}],
                },
                {"pageid": 2, "title": "Place Without Coordinates"},
            ]
        },
    }
    parse = {
        "parse": {
            "wikitext": "See [[Kinishba Ruins]] and [[Pueblo Grande Ruins|Pueblo Grande]]. "
            "[[File:Example.jpg]]"
        }
    }
    coordinates = {
        "query": {
            "pages": [
                {
                    "pageid": 101,
                    "title": "Kinishba Ruins",
                    "coordinates": [{"lat": 33.81, "lon": -110.05}],
                },
                {
                    "pageid": 102,
                    "title": "Pueblo Grande Ruins",
                    "coordinates": [{"lat": 33.44, "lon": -111.95}],
                },
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if params.get("generator") == "categorymembers":
            return httpx.Response(200, json=category)
        if params.get("action") == "parse":
            return httpx.Response(200, json=parse)
        if params.get("titles"):
            assert "Kinishba Ruins" in params.get("titles", "")
            return httpx.Response(200, json=coordinates)
        message = f"unexpected Wikipedia request: {request.url}"
        raise AssertionError(message)

    install_transport(monkeypatch, handler)
    sites = await fetch_wikipedia_sites()
    names = {site.name for site in sites}
    assert names == {"Casa Grande Ruins", "Kinishba Ruins", "Pueblo Grande Ruins"}
    assert all(site.source == "wikipedia" and site.verified for site in sites)
    assert all(site.region == "az" for site in sites)


def test_extract_wiki_titles_filters_namespaces() -> None:
    titles = _extract_wiki_titles("[[Kinishba Ruins]] [[File:Photo.jpg]] [[Category:Sites]]")
    assert titles == ["Kinishba Ruins"]


# ---------------------------------------------------------------------------
# NRHP
# ---------------------------------------------------------------------------


async def test_fetch_nrhp_paginates_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["where"] == "State='ARIZONA'"
        assert params["resultRecordCount"] == "2000"
        offset = int(params["resultOffset"])
        offsets.append(offset)
        if offset == 0:
            return httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "OBJECTID": 11,
                                "RESNAME": "Pueblo Grande Ruin",
                                "County": "Maricopa",
                                "ResType": "Site",
                                "NumCSite": 1,
                                "State": "ARIZONA",
                            },
                            "geometry": {"x": -111.95, "y": 33.44},
                        },
                        {
                            "attributes": {
                                "OBJECTID": 12,
                                "RESNAME": "Downtown Commercial Building",
                                "State": "ARIZONA",
                            },
                            "geometry": {"x": -112.07, "y": 33.45},
                        },
                    ],
                    "exceededTransferLimit": True,
                },
            )
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "attributes": {
                            "OBJECTID": 13,
                            "RESNAME": "Kinishba Ruin",
                            "County": "Gila",
                            "ResType": "Site",
                            "POINT_X": "-110.05",
                            "POINT_Y": "33.81",
                        }
                    }
                ],
                "exceededTransferLimit": False,
            },
        )

    install_transport(monkeypatch, handler)
    sites = await fetch_nrhp_sites("arizona")
    assert offsets == [0, 2]
    assert {site.name for site in sites} == {"Pueblo Grande Ruin", "Kinishba Ruin"}
    assert all(site.source == "nrhp" and not site.verified for site in sites)
    assert all(site.sensitivity == "public" for site in sites)
    pueblo = next(site for site in sites if site.name == "Pueblo Grande Ruin")
    assert "nrhp_locations" in pueblo.source_url
    assert "Maricopa County" in pueblo.notes
    assert "site 1" in pueblo.notes


# ---------------------------------------------------------------------------
# OpenStreetMap
# ---------------------------------------------------------------------------


async def test_fetch_osm_sites_parses_cached_records(tmp_path: Path) -> None:
    payload = [
        {
            "id": "osm:node/1",
            "lat": 33.47,
            "lon": -111.13,
            "name": "Circlestone",
            "tags": {"historic": "archaeological_site"},
        },
        {
            "id": "osm:way/2",
            "lat": 33.5,
            "lon": -111.5,
            "name": "",
            "tags": {
                "name": "Elden Pueblo",
                "historic": "archaeological_site",
                "archaeological_site": "settlement",
            },
        },
        {
            "id": "osm:node/4",
            "name": "Missing Coordinates",
            "tags": {},
        },
        {
            "id": "osm:node/5",
            "lat": 33.6,
            "lon": -111.6,
            "name": "",
            "tags": {"historic": "archaeological_site"},
        },
    ]
    path = tmp_path / "osm_arch_sites.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    sites = await fetch_osm_sites(path)
    assert [site.name for site in sites] == [
        "Circlestone",
        "Elden Pueblo",
        "OSM archaeological site node/5",
    ]
    assert all(site.source == "openstreetmap" for site in sites)
    assert all(site.verified is False for site in sites)
    assert sites[0].source_url == "https://www.openstreetmap.org/node/1"
    assert sites[1].type == "pueblo_room_block"
    assert "ODbL" in sites[0].notes

    assert await fetch_osm_sites(tmp_path / "absent.json") == []


# ---------------------------------------------------------------------------
# CSV import
# ---------------------------------------------------------------------------


async def test_import_csv_schema_and_aliases(tmp_path: Path) -> None:
    csv_path = tmp_path / "user_sites.csv"
    csv_path.write_text(
        "site_id,name,lat,lon,type,source,source_url,sensitivity,verified,notes\n"
        "pq-1,Pueblo Grande,33.44,-111.95,pueblo,azsite,https://example.test/pq,restricted,true,"
        "user visited\n"
        "bad-row,Broken Site,not-a-number,-111.0,unknown_structure,manual,,public,false,\n"
        ",No Id Site,33.50,-111.50,canal,manual,,public,no,\n",
        encoding="utf-8",
    )
    sites = await import_csv(csv_path, "az")
    assert len(sites) == 2
    first = sites[0]
    assert first.site_id == "pq-1"
    assert first.type == "pueblo_room_block"
    assert first.sensitivity == "restricted"
    assert first.verified is True
    assert sites[1].site_id == "manual-no-id-site"
    assert sites[1].type == "canal"


async def test_import_csv_requires_coordinate_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("site_id,name\n1,Missing Coordinates\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs name"):
        await import_csv(csv_path, "az")


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------


def test_dedupe_prefers_restricted_provenance() -> None:
    public = make_site("ig-1", "Circlestone", 33.4775, -111.1343, source="instagram")
    restricted = make_site(
        "manual-1",
        "Circlestone",
        33.47752,
        -111.13432,
        source="manual",
        sensitivity="restricted",
        verified=True,
        aoi="circlestone",
    )
    merged = dedupe_sites([public, restricted])
    assert len(merged) == 1
    assert merged[0].site_id == "manual-1"
    assert merged[0].sensitivity == "restricted"
    assert merged[0].verified is True


def test_dedupe_keeps_same_name_far_apart_and_merges_aoi() -> None:
    near_a = make_site("a", "Twin Site", 33.40, -111.00, source="wikipedia")
    near_b = make_site("b", "Twin Site", 33.4001, -111.0001, source="nrhp", aoi="phoenix")
    far = make_site("c", "Twin Site", 34.50, -111.00, source="nrhp")
    merged = dedupe_sites([near_a, near_b, far])
    assert {site.site_id for site in merged} == {"a", "c"}
    winner = next(site for site in merged if site.site_id == "a")
    assert winner.aoi == "phoenix"


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------


def test_public_feature_redacts_restricted() -> None:
    restricted = make_site(
        "seed-queen-valley",
        "Queen Valley",
        33.3065353,
        -111.2730014,
        source="seed",
        sensitivity="restricted",
        notes="exact at 33.3065353,-111.2730014",
        aoi="queen_valley",
    )
    feature = _public_feature(restricted)
    payload = json.dumps(feature)
    assert feature["geometry"] is None
    assert "33.3065353" not in payload
    assert "-111.2730014" not in payload
    assert "notes" not in feature["properties"]
    assert feature["properties"]["location_withheld"] is True


def test_public_feature_rounds_public_coordinates() -> None:
    public = make_site("p", "Public Site", 33.4775, -111.1343, source="wikipedia")
    feature = _public_feature(public)
    assert feature["geometry"]["coordinates"] == [-111.1, 33.5]
    assert not feature["properties"]["notes"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _valid_sites(count: int = 80) -> list[Site]:
    return [
        make_site(
            f"t-{index}",
            f"Test Site {index}",
            31.5 + (index % 10) * 0.2,
            -114.5 + (index // 10) * 0.3,
        )
        for index in range(count)
    ]


def test_validate_sites_accepts_quota_met_registry() -> None:
    assert validate_sites(_valid_sites(), "az") == []


def test_validate_sites_reports_structural_and_gate_errors() -> None:
    sites = [
        make_site("same", "Alpha", 33.0, -111.0),
        make_site("same", "Beta", 33.1, -111.1),
        make_site("outside", "Gamma", 40.0, -111.0),
        make_site("no-aoi", "Delta", 33.2, -111.2, aoi="nowhere"),
        make_site(
            "leaky",
            "Epsilon",
            33.3065353,
            -111.2730014,
            aoi="queen_valley",
            sensitivity="public",
        ),
    ]
    joined = "\n".join(validate_sites(sites, "az"))
    assert "duplicate site_id: same" in joined
    assert "outside Arizona bounds" in joined
    assert "unknown AOI 'nowhere'" in joined
    assert "is restricted but site is public" in joined
    assert "only 5 candidate sites" in joined


def test_validate_sites_flags_near_duplicates() -> None:
    sites = _valid_sites(80)
    sites.append(make_site("dup", sites[0].name, sites[0].lat + 0.0001, sites[0].lon))
    joined = "\n".join(validate_sites(sites, "az"))
    assert "near-duplicate sites" in joined


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


async def test_build_sites_writes_private_and_public(
    tmp_path: Path,
    az_cfg: RegionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_posts(  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        shortcodes: Sequence[str], *, seeds: Mapping[str, object] | None = None
    ) -> list[_InstagramPost]:
        return [
            _InstagramPost(
                shortcode="DfkzugOnVS6",
                caption="Circlestone, a circular stone enclosure",
                image_url="https://cdn.example.test/display.jpg",
                source_url="https://www.instagram.com/p/DfkzugOnVS6/embed/captioned/",
                post_type="circular_enclosure",
                name="Circlestone",
                lat=33.4775,
                lon=-111.1343,
            )
        ]

    async def fake_wiki() -> list[Site]:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return [
            make_site("wiki-100", "Kinishba Ruins", 33.81, -110.05, source="wikipedia"),
            make_site("wiki-101", "Pueblo Grande Ruins", 33.44, -111.95, source="wikipedia"),
        ]

    async def fake_nrhp(state: str = "ARIZONA") -> list[Site]:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return [make_site("nrhp-1", "Tuzigoot Pueblo", 34.77, -112.04, source="nrhp")]

    async def fake_osm(path: Path) -> list[Site]:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return [
            make_site("osm-1", "Snaketown", 33.18, -111.92, source="openstreetmap"),
            make_site("osm-ut", "Buckskin Gulch", 37.06, -111.99, source="openstreetmap"),
        ]

    monkeypatch.setattr(sites_mod, "_fetch_instagram_posts", fake_posts)
    monkeypatch.setattr(sites_mod, "fetch_wikipedia_sites", fake_wiki)
    monkeypatch.setattr(sites_mod, "fetch_nrhp_sites", fake_nrhp)
    monkeypatch.setattr(sites_mod, "fetch_osm_sites", fake_osm)

    report = await build_sites(az_cfg, tmp_path)
    assert isinstance(report, SiteBuildReport)
    assert report.count >= 6
    assert report.sites_path == tmp_path / "private" / "sites.parquet"
    assert report.sites_path.is_file()
    assert report.public_path.is_file()
    assert report.sources["seed"] == 3
    assert report.sources["nrhp"] == 1
    assert report.sources["openstreetmap"] == 1

    private = pd.read_parquet(report.sites_path)
    assert "queen_valley" in set(private["aoi"])
    assert "osm-ut" not in set(private["site_id"])
    queen = private[private["site_id"] == "seed-queen-valley"].iloc[0]
    assert queen["sensitivity"] == "restricted"
    assert queen["lat"] == pytest.approx(33.3065353)
    assert bool(queen["verified"]) is True
    circlestone_private = private[private["site_id"] == "seed-circlestone"].iloc[0]
    assert bool(circlestone_private["verified"]) is True
    assert circlestone_private["sensitivity"] == "public"

    public_text = report.public_path.read_text(encoding="utf-8")
    public = json.loads(public_text)
    restricted = [
        feature
        for feature in public["features"]
        if feature["properties"]["site_id"] == "seed-queen-valley"
    ]
    assert len(restricted) == 1
    assert restricted[0]["geometry"] is None
    assert "33.3065353" not in public_text
    assert "-111.2730014" not in public_text
    circlestone = next(
        feature
        for feature in public["features"]
        if feature["properties"]["site_id"] == "seed-circlestone"
    )
    assert circlestone["geometry"]["coordinates"] == [-111.1, 33.5]

    posts = pd.read_parquet(tmp_path / "reference" / "instagram_posts.parquet")
    assert list(posts["shortcode"]) == ["DfkzugOnVS6"]


async def test_build_sites_isolates_failing_source(
    tmp_path: Path,
    az_cfg: RegionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def empty_posts(  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        shortcodes: Sequence[str], *, seeds: Mapping[str, object] | None = None
    ) -> list[_InstagramPost]:
        return []

    async def broken_wiki() -> list[Site]:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        message = "wikipedia unavailable"
        raise RuntimeError(message)

    async def empty_nrhp(state: str = "ARIZONA") -> list[Site]:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return []

    monkeypatch.setattr(sites_mod, "_fetch_instagram_posts", empty_posts)
    monkeypatch.setattr(sites_mod, "fetch_wikipedia_sites", broken_wiki)
    monkeypatch.setattr(sites_mod, "fetch_nrhp_sites", empty_nrhp)

    report = await build_sites(az_cfg, tmp_path)
    assert report.count == 3
    assert report.sources == {"seed": 3}
    assert report.public_path.is_file()


def test_dedupe_merges_nearby_records_with_different_names() -> None:
    seed = make_site(
        "seed-cane",
        "Cane Spring Hilltop Ruins",
        33.546686,
        -111.049225,
        source="seed",
        verified=True,
    )
    instagram = make_site(
        "ig-cane",
        "Cane Spring compounds",
        33.546686,
        -111.049225,
        source="instagram",
    )
    merged = dedupe_sites([seed, instagram])
    assert len(merged) == 1
    winner = merged[0]
    assert winner.site_id == "seed-cane"
    assert winner.verified is True
