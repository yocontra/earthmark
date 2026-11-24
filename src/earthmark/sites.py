"""Site registry built from public references plus privacy-safe publication.

Sources, in priority order: manual imports (for example a licensed AZSITE
export), user-visited seed coordinates, the LiDAR America Instagram reference
posts, Wikipedia/Wikidata, and NPS NRHP points. Every source is isolated: one
failing source never aborts the registry build.

`build_sites` writes the full registry to `data/private/sites.parquet` and a
public GeoJSON view to `data/sites/sites_public.geojson`. In the public view a
restricted site is an empty-geometry record with its notes and links removed;
public sites carry coordinates rounded to 0.1 degrees.
"""

from __future__ import annotations

import asyncio
import csv
import html
import io
import json
import logging
import math
import re
import unicodedata
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

import anyio
import httpx
import pandas as pd
import yaml
from pydantic import ValidationError

from .config import CONFIG_DIR, RegionConfig
from .geo import bbox_around, haversine_m
from .types import Sensitivity, Site

logger = logging.getLogger(__name__)

USER_AGENT: Final = "earthmark/0.1 (research; LiDAR archaeology screening)"
_HTTP_TIMEOUT_S: Final = 30.0
_MAX_ATTEMPTS: Final = 4
_BACKOFF_START_S: Final = 1.0
_BACKOFF_CAP_S: Final = 16.0
_RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})

_IG_EMBED_URL: Final = "https://www.instagram.com/p/{shortcode}/embed/captioned/"
_IG_DELAY_S: Final = 2.0

_DEFAULT_REGION: Final = "az"
_DEDUPE_RADIUS_M: Final = 50.0
_AOI_ASSIGN_RADIUS_M: Final = 2_000.0
_MIN_CANDIDATE_SITES: Final = 80
_MIN_PRECISE_SITES: Final = 30
_MIN_WIKI_TITLE_CHARS: Final = 4
_LAT_LIMIT: Final = 90.0
_LON_LIMIT: Final = 180.0

_SITE_COLUMNS: Final = tuple(Site.model_fields)
_POST_COLUMNS: Final = (
    "shortcode",
    "caption",
    "image_url",
    "source_url",
    "type",
    "name",
    "lat",
    "lon",
)
_MANUAL_CSV_PATHS: Final = (
    "private/sites_import.csv",
    "private/user_sites.csv",
    "private/azsite.csv",
    "reference/manual_sites.csv",
)

_SOURCE_PRIORITY: Final = {
    "manual": 0,
    "seed": 1,
    "instagram": 2,
    "wikipedia": 3,
    "openstreetmap": 4,
    "nrhp": 5,
}

# Public NRHP point layer used for the national register locations.
_NRHP_LAYER_URL: Final = (
    "https://mapservices.nps.gov/arcgis/rest/services/cultural_resources/nrhp_locations/MapServer/0"
)
_NRHP_PAGE_SIZE: Final = 2_000
_NRHP_MAX_RECORDS: Final = 20_000
_OSM_REFERENCE: Final = Path("reference/osm_arch_sites.json")

_WIKI_API: Final = "https://en.wikipedia.org/w/api.php"
_WIKI_CATEGORY: Final = "Category:Archaeological_sites_in_Arizona"
_WIKI_LIST_PAGE: Final = "List_of_Ancestral_Puebloan_dwellings_in_Arizona"
_WIKI_BATCH: Final = 50

_NRHP_TERMS: Final = (
    "pueblo",
    "ruin",
    "site no",
    "mound",
    "cave",
    "compound",
    "fort",
    "canal",
    "petroglyph",
    "pictograph",
    "cliff",
    "house",
    "enclosure",
    "kiva",
    "hohokam",
    "ancestral",
    "archaeolog",
    "archeolog",
    "village",
    "platform",
    "terrace",
)

_TYPE_KEYWORDS: Final = (
    ("circular enclosure", "circular_enclosure"),
    ("circlestone", "circular_enclosure"),
    ("circle", "circular_enclosure"),
    ("ring", "circular_enclosure"),
    ("enclosure", "circular_enclosure"),
    ("compound", "rectangular_compound"),
    ("rectangular", "rectangular_compound"),
    ("room block", "pueblo_room_block"),
    ("pueblo", "pueblo_room_block"),
    ("platform mound", "platform_mound"),
    ("mound", "platform_mound"),
    ("check dam", "terrace_or_check_dam"),
    ("terrace", "terrace_or_check_dam"),
    ("canal", "canal"),
    ("irrigation", "canal"),
    ("hilltop", "hilltop_fort_or_wall"),
    ("fort", "hilltop_fort_or_wall"),
    ("wall", "hilltop_fort_or_wall"),
    ("cliff dwelling", "cliff_dwelling_not_lidar_visible"),
    ("petroglyph", "petroglyph_not_lidar_visible"),
    ("pictograph", "petroglyph_not_lidar_visible"),
)

_WIKI_STOP_TITLES: Final = frozenset(
    {
        "arizona",
        "pueblo",
        "puebloans",
        "ancestral puebloans",
        "united states",
        "southwestern united states",
        "new mexico",
        "colorado",
        "utah",
        "nevada",
        "california",
    }
)

_WIKI_LINK_RE: Final = re.compile(r"\[\[([^\]|#]+)")
_WIKI_BOLD_RE: Final = re.compile(r"'''([^']{3,80})'''")
_CAPTION_JSON_RE: Final = re.compile(
    r'"edge_media_to_caption"\s*:\s*\{\s*"edges"\s*:\s*\[\s*\{\s*"node"\s*:\s*'
    r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"',
    re.DOTALL,
)
_CAPTION_FIELD_RE: Final = re.compile(r'"caption"\s*:\s*"((?:[^"\\]|\\.)*)"')
_DISPLAY_URL_RE: Final = re.compile(r'"display_url"\s*:\s*"((?:[^"\\]|\\.)*)"')
_CAPTION_DIV_RE: Final = re.compile(
    r'<div[^>]*class="[^"]*\bCaption\b[^"]*"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)
_IMG_TAG_RE: Final = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_META_TAG_RE: Final = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_HTML_ATTR_RE: Final = re.compile(r"""([A-Za-z_:][\w:.-]*)\s*=\s*["']([^"']*)["']""")
_HTML_TAG_RE: Final = re.compile(r"<[^>]+>")
_BR_RE: Final = re.compile(r"<br\s*/?>", re.IGNORECASE)
_NAME_SPLIT_RE: Final = re.compile(r"[|.•]")


class SiteSourceError(RuntimeError):
    """A public site source could not be read."""


@dataclass(frozen=True, slots=True)
class SiteBuildReport:
    """Summary of one registry build."""

    count: int
    precise: int
    sources: dict[str, int]
    sites_path: Path
    public_path: Path


@dataclass(frozen=True, slots=True)
class _SeedPost:
    shortcode: str
    name: str
    lat: float
    lon: float
    site_type: str = "unknown_structure"


@dataclass(frozen=True, slots=True)
class _InstagramPost:
    shortcode: str
    caption: str
    image_url: str
    source_url: str
    post_type: str
    name: str
    lat: float | None
    lon: float | None

    def as_record(self) -> dict[str, Any]:
        return {
            "shortcode": self.shortcode,
            "caption": self.caption,
            "image_url": self.image_url,
            "source_url": self.source_url,
            "type": self.post_type,
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
        }


_DEFAULT_SEEDS: Final[Mapping[str, _SeedPost]] = {
    "DfkzugOnVS6": _SeedPost(
        shortcode="DfkzugOnVS6",
        name="Circlestone",
        lat=33.4775,
        lon=-111.1343,
        site_type="circular_enclosure",
    ),
    "Df2N0lWleyq": _SeedPost(
        shortcode="Df2N0lWleyq",
        name="Cane Spring Hilltop Ruins",
        lat=33.546686,
        lon=-111.049225,
        site_type="hilltop_fort_or_wall",
    ),
}


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------


def _msg(value: str) -> str:
    """Indirection that keeps exception messages out of raise statements."""
    return value


def _normalize_name(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", stripped.lower()))


def _slug(text: str, *, max_len: int = 60) -> str:
    slug = "-".join(_normalize_name(text).split())
    return slug[:max_len].strip("-") or "site"


def _display_name(key: str) -> str:
    return " ".join(part.capitalize() for part in key.replace("_", " ").split())


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            result = float(value)
        except ValueError:
            return None
    else:
        return None
    return result if math.isfinite(result) else None


def _is_precise(site: Site) -> bool:
    if not (math.isfinite(site.lat) and math.isfinite(site.lon)):
        return False
    return not (site.lat == 0.0 and site.lon == 0.0)


def _in_world(lat: float, lon: float) -> bool:
    return -_LAT_LIMIT <= lat <= _LAT_LIMIT and -_LON_LIMIT <= lon <= _LON_LIMIT


def _unique_id(base: str, seen: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in seen:
        candidate = f"{base}-{suffix}"
        suffix += 1
    seen.add(candidate)
    return candidate


@lru_cache(maxsize=1)
def _taxonomy() -> tuple[frozenset[str], Mapping[str, str]]:
    path = CONFIG_DIR / "taxonomy.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        msg = _msg("taxonomy.yaml must be a mapping")
        raise SiteSourceError(msg)
    canonical = frozenset(
        str(item) for item in (*data.get("canonical_types", ()), *data.get("non_target", ()))
    )
    aliases = {str(key).lower(): str(value) for key, value in data.get("aliases", {}).items()}
    return canonical, aliases


def _canonical_type(raw: str) -> str:
    text = _normalize_name(raw)
    if not text:
        return "unknown_structure"
    canonical, aliases = _taxonomy()
    compact = text.replace(" ", "_")
    if compact in canonical:
        return compact
    alias = aliases.get(text) or aliases.get(compact)
    if alias is not None:
        return alias
    for keyword, mapped in _TYPE_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}(?:s|es)?\b", text):
            return mapped
    return "unknown_structure"


def _state_region(state: str) -> str:
    mapping = {
        "ARIZONA": "az",
        "NEW MEXICO": "nm",
        "UTAH": "ut",
        "COLORADO": "co",
        "NEVADA": "nv",
        "CALIFORNIA": "ca",
    }
    return mapping.get(state.strip().upper(), state.strip().lower().replace(" ", "_"))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _async_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        timeout=httpx.Timeout(_HTTP_TIMEOUT_S, connect=15.0),
        follow_redirects=True,
    )


async def _request(
    client: httpx.AsyncClient,
    url: str,
    params: Mapping[str, Any] | None = None,
) -> httpx.Response:
    delay = _BACKOFF_START_S
    last_error: str = ""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = await client.get(url, params=params)
        except httpx.TransportError as exc:
            last_error = f"{url}: {exc}"
            if attempt == _MAX_ATTEMPTS - 1:
                msg = _msg(last_error)
                raise SiteSourceError(msg) from exc
            await asyncio.sleep(delay)
            delay = min(delay * 2, _BACKOFF_CAP_S)
            continue
        if response.status_code in _RETRY_STATUS and attempt < _MAX_ATTEMPTS - 1:
            await asyncio.sleep(delay)
            delay = min(delay * 2, _BACKOFF_CAP_S)
            continue
        if response.is_error:
            last_error = f"{url} returned HTTP {response.status_code}"
            msg = _msg(last_error)
            raise SiteSourceError(msg)
        return response
    msg = _msg(last_error or f"{url} could not be read")
    raise SiteSourceError(msg)


async def _get_text(
    client: httpx.AsyncClient,
    url: str,
    params: Mapping[str, Any] | None = None,
) -> str:
    response = await _request(client, url, params)
    return response.text


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    response = await _request(client, url, params)
    try:
        payload = response.json()
    except ValueError as exc:
        msg = _msg(f"{url} returned invalid JSON")
        raise SiteSourceError(msg) from exc
    if not isinstance(payload, dict):
        msg = _msg(f"{url} returned an unexpected JSON payload")
        raise SiteSourceError(msg)
    return payload


async def _isolated[T](name: str, work: Awaitable[list[T]]) -> list[T]:
    try:
        return await work
    except Exception as exc:  # noqa: BLE001 - one source must never abort the registry
        logger.warning("%s source failed: %s", name, exc)
        return []


# ---------------------------------------------------------------------------
# Instagram reference posts
# ---------------------------------------------------------------------------


def _decode_json_string(raw: str) -> str:
    try:
        value = json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw
    return value if isinstance(value, str) else raw


def _html_attrs(tag: str) -> dict[str, str]:
    return {key.lower(): html.unescape(value) for key, value in _HTML_ATTR_RE.findall(tag)}


def _strip_html(fragment: str) -> str:
    text = _BR_RE.sub("\n", fragment)
    text = _HTML_TAG_RE.sub(" ", text)
    return " ".join(html.unescape(text).split())


def _meta_content(text: str, prop: str) -> str:
    for match in _META_TAG_RE.finditer(text):
        attrs = _html_attrs(match.group(0))
        if attrs.get("property") == prop or attrs.get("name") == prop:
            return attrs.get("content", "")
    return ""


def _parse_instagram_embed(text: str, shortcode: str) -> tuple[str, str]:
    """Return `(caption, image_url)` from an Instagram embed/captioned page."""
    caption = ""
    match = _CAPTION_JSON_RE.search(text)
    if match is None:
        match = _CAPTION_FIELD_RE.search(text)
    if match is not None:
        caption = _decode_json_string(match.group(1))
    if not caption:
        div = _CAPTION_DIV_RE.search(text)
        if div is not None:
            caption = _strip_html(div.group(1))
    if not caption:
        caption = _meta_content(text, "og:description")

    image_url = ""
    display = _DISPLAY_URL_RE.search(text)
    if display is not None:
        image_url = _decode_json_string(display.group(1))
    if not image_url:
        image_url = _meta_content(text, "og:image")
    if not image_url:
        for tag in _IMG_TAG_RE.finditer(text):
            attrs = _html_attrs(tag.group(0))
            if "embeddedmedia" in attrs.get("class", "").lower().replace("_", ""):
                image_url = attrs.get("src", "")
                break

    caption = " ".join(caption.split())
    if not image_url and not caption:
        msg = _msg(f"Instagram embed {shortcode} contained neither caption nor image")
        raise SiteSourceError(msg)
    return caption, image_url


def _name_from_caption(caption: str, shortcode: str) -> str:
    first = caption.splitlines()[0] if caption else ""
    candidate = _NAME_SPLIT_RE.split(first, maxsplit=1)[0].strip()
    return candidate[:80] or f"Instagram post {shortcode}"


async def _fetch_instagram_posts(
    shortcodes: Sequence[str],
    *,
    seeds: Mapping[str, _SeedPost] | None = None,
) -> list[_InstagramPost]:
    known = dict(_DEFAULT_SEEDS if seeds is None else seeds)
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in shortcodes:
        shortcode = raw.strip()
        if shortcode and shortcode not in seen:
            seen.add(shortcode)
            ordered.append(shortcode)

    posts: list[_InstagramPost] = []
    failures = 0
    async with _async_client() as client:
        for index, shortcode in enumerate(ordered):
            if index > 0:
                await asyncio.sleep(_IG_DELAY_S)
            url = _IG_EMBED_URL.format(shortcode=shortcode)
            try:
                text = await _get_text(client, url)
                caption, image_url = _parse_instagram_embed(text, shortcode)
            except (httpx.HTTPError, SiteSourceError) as exc:
                failures += 1
                logger.warning("Instagram post %s failed: %s", shortcode, exc)
                continue
            seed = known.get(shortcode)
            post_type = _canonical_type(caption)
            if post_type == "unknown_structure" and seed is not None:
                post_type = seed.site_type
            posts.append(
                _InstagramPost(
                    shortcode=shortcode,
                    caption=caption,
                    image_url=image_url,
                    source_url=url,
                    post_type=post_type,
                    name=seed.name if seed is not None else _name_from_caption(caption, shortcode),
                    lat=seed.lat if seed is not None else None,
                    lon=seed.lon if seed is not None else None,
                )
            )

    if ordered and not posts and failures:
        msg = _msg(f"all {len(ordered)} Instagram embeds failed")
        raise SiteSourceError(msg)
    return posts


async def fetch_instagram(shortcodes: Sequence[str]) -> list[Site]:
    """Fetch Instagram reference posts and return sites with known coordinates."""
    posts = await _fetch_instagram_posts(shortcodes)
    sites: list[Site] = []
    for post in posts:
        site = _site_from_instagram(post)
        if site is not None:
            sites.append(site)
    return sites


def _site_from_instagram(post: _InstagramPost) -> Site | None:
    if post.lat is None or post.lon is None:
        return None
    notes = f"Reference post {post.shortcode}"
    if post.caption:
        notes = f"{notes}: {post.caption[:160]}"
    return Site(
        site_id=f"ig-{_slug(post.shortcode)}",
        name=post.name,
        region=_DEFAULT_REGION,
        lat=post.lat,
        lon=post.lon,
        type=post.post_type,
        source="instagram",
        source_url=post.source_url,
        sensitivity="public",
        verified=False,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------


def _wiki_query_params(**params: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {"format": "json", "formatversion": "2", "redirects": "1"}
    merged.update(params)
    return merged


def _payload_pages(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    query = payload.get("query")
    if not isinstance(query, Mapping):
        return []
    pages = query.get("pages")
    if isinstance(pages, Mapping):
        pages = list(pages.values())
    if not isinstance(pages, list):
        return []
    return [page for page in pages if isinstance(page, Mapping)]


def _wiki_site(page: Mapping[str, Any]) -> Site | None:
    title = page.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    coordinates = page.get("coordinates")
    if not isinstance(coordinates, list) or not coordinates:
        return None
    first = coordinates[0]
    if not isinstance(first, Mapping):
        return None
    lat = _to_float(first.get("lat"))
    lon = _to_float(first.get("lon"))
    if lat is None or lon is None:
        return None
    pageid = page.get("pageid")
    if isinstance(pageid, int):
        site_id = f"wiki-{pageid}"
        source_url = f"https://en.wikipedia.org/?curid={pageid}"
    else:
        site_id = f"wiki-{_slug(title)}"
        source_url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
    return Site(
        site_id=site_id,
        name=title.strip(),
        region=_DEFAULT_REGION,
        lat=lat,
        lon=lon,
        type=_canonical_type(title),
        source="wikipedia",
        source_url=source_url,
        sensitivity="public",
        verified=True,
        notes="Wikipedia page with published coordinates",
    )


async def _wiki_category_sites(client: httpx.AsyncClient) -> list[Site]:
    params: dict[str, Any] = _wiki_query_params(
        action="query",
        generator="categorymembers",
        gcmtitle=_WIKI_CATEGORY,
        gcmtype="page",
        gcmlimit="max",
        prop="coordinates",
        colimit="max",
    )
    sites: list[Site] = []
    for _ in range(10):
        payload = await _get_json(client, _WIKI_API, params)
        for page in _payload_pages(payload):
            site = _wiki_site(page)
            if site is not None:
                sites.append(site)
        cont = payload.get("continue")
        if not isinstance(cont, Mapping):
            break
        params.update({str(key): str(value) for key, value in cont.items()})
    return sites


def _wiki_title_ok(title: str) -> bool:
    cleaned = title.strip()
    if len(cleaned) < _MIN_WIKI_TITLE_CHARS or ":" in cleaned:
        return False
    lowered = cleaned.lower()
    return not (lowered in _WIKI_STOP_TITLES or lowered.startswith("list of"))


def _extract_wiki_titles(wikitext: str) -> list[str]:
    titles: list[str] = []
    seen: set[str] = set()
    for match in _WIKI_LINK_RE.finditer(wikitext):
        title = match.group(1).strip()
        if _wiki_title_ok(title) and title not in seen:
            seen.add(title)
            titles.append(title)
    for match in _WIKI_BOLD_RE.finditer(wikitext):
        title = match.group(1).strip()
        if _wiki_title_ok(title) and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


async def _wiki_list_sites(client: httpx.AsyncClient) -> list[Site]:
    payload = await _get_json(
        client,
        _WIKI_API,
        _wiki_query_params(action="parse", page=_WIKI_LIST_PAGE, prop="wikitext"),
    )
    parse = payload.get("parse")
    wikitext = parse.get("wikitext") if isinstance(parse, Mapping) else None
    if not isinstance(wikitext, str):
        return []
    titles = _extract_wiki_titles(wikitext)
    sites: list[Site] = []
    for start in range(0, len(titles), _WIKI_BATCH):
        batch = titles[start : start + _WIKI_BATCH]
        data = await _get_json(
            client,
            _WIKI_API,
            _wiki_query_params(
                action="query",
                titles="|".join(batch),
                prop="coordinates",
                colimit="max",
            ),
        )
        for page in _payload_pages(data):
            site = _wiki_site(page)
            if site is not None:
                sites.append(site)
    return sites


async def fetch_wikipedia_sites() -> list[Site]:
    """Return Arizona archaeological sites with coordinates from Wikipedia."""
    failures: list[str] = []
    sites: list[Site] = []
    async with _async_client() as client:
        try:
            sites.extend(await _wiki_category_sites(client))
        except (httpx.HTTPError, SiteSourceError) as exc:
            failures.append(f"category: {exc}")
            logger.warning("Wikipedia category query failed: %s", exc)
        try:
            sites.extend(await _wiki_list_sites(client))
        except (httpx.HTTPError, SiteSourceError) as exc:
            failures.append(f"list page: {exc}")
            logger.warning("Wikipedia list page query failed: %s", exc)
    if not sites and failures:
        msg = _msg("Wikipedia sources failed: " + "; ".join(failures))
        raise SiteSourceError(msg)

    by_id: dict[str, Site] = {}
    for site in sites:
        by_id.setdefault(site.site_id, site)
    return list(by_id.values())


# ---------------------------------------------------------------------------
# NRHP
# ---------------------------------------------------------------------------


def _is_archaeological_name(name: str) -> bool:
    lowered = name.lower()
    return any(term in lowered for term in _NRHP_TERMS)


def _nrhp_field(attrs: Mapping[str, Any], names: Sequence[str]) -> Any:
    lowered = {str(key).lower(): value for key, value in attrs.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value not in (None, ""):
            return value
    return None


def _nrhp_coords(feature: Mapping[str, Any]) -> tuple[float, float] | None:
    geometry = feature.get("geometry")
    if isinstance(geometry, Mapping):
        lon = _to_float(geometry.get("x"))
        lat = _to_float(geometry.get("y"))
        if lat is not None and lon is not None and _in_world(lat, lon):
            return lat, lon
    attrs = feature.get("attributes")
    if not isinstance(attrs, Mapping):
        return None
    for lat_keys, lon_keys in (
        (("Latitude", "LATITUDE", "lat"), ("Longitude", "LONGITUDE", "lon", "lng")),
        (("POINT_Y", "Y", "y"), ("POINT_X", "X", "x")),
    ):
        lat = _to_float(_nrhp_field(attrs, lat_keys))
        lon = _to_float(_nrhp_field(attrs, lon_keys))
        if lat is not None and lon is not None and _in_world(lat, lon):
            return lat, lon
    return None


def _nrhp_site(feature: Mapping[str, Any], seen: set[str]) -> Site | None:
    attrs = feature.get("attributes")
    if not isinstance(attrs, Mapping):
        return None
    name = _nrhp_field(
        attrs,
        ("RESNAME", "MultiName", "Resource_Name", "ResourceName", "NAME", "Site_Name"),
    )
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if not _is_archaeological_name(name):
        return None
    coords = _nrhp_coords(feature)
    if coords is None:
        return None
    lat, lon = coords

    object_id = _nrhp_field(attrs, ("OBJECTID", "ObjectID", "objectid"))
    reference = _nrhp_field(attrs, ("Reference_Number", "Ref_Num", "NRIS_Refnum", "Refnum"))
    county = _nrhp_field(attrs, ("County", "COUNTY"))
    category = _nrhp_field(attrs, ("ResType", "Resource_Type", "Category", "ResourceType"))
    csite = _nrhp_field(attrs, ("NumCSite", "CSite"))

    identifier = str(object_id) if object_id not in (None, "") else _slug(name)
    site_id = _unique_id(f"nrhp-{_slug(identifier)}", seen)

    notes: list[str] = ["NPS NRHP locations"]
    if reference not in (None, ""):
        notes.append(f"ref {reference}")
    if csite not in (None, ""):
        notes.append(f"site {csite}")
    if county not in (None, ""):
        notes.append(f"{county} County")
    if category not in (None, ""):
        notes.append(str(category))
    notes.append("not archaeology-verified")

    source_url = _NRHP_LAYER_URL
    if reference not in (None, ""):
        source_url = f"https://npgallery.nps.gov/AssetDetail/NRIS/{reference}"
    return Site(
        site_id=site_id,
        name=name,
        region=_state_region(_nrhp_field(attrs, ("State", "STATE")) or "ARIZONA"),
        lat=lat,
        lon=lon,
        type=_canonical_type(name),
        source="nrhp",
        source_url=source_url,
        sensitivity="public",
        verified=False,
        notes="; ".join(str(part) for part in notes),
    )


async def fetch_nrhp_sites(state: str = "ARIZONA") -> list[Site]:
    """Return archaeological NRHP points for a state via the public NPS service."""
    state_value = state.strip().upper().replace("'", "''")
    where = f"State='{state_value}'"
    url = f"{_NRHP_LAYER_URL}/query"
    sites: list[Site] = []
    seen: set[str] = set()
    offset = 0
    records = 0
    async with _async_client() as client:
        while records < _NRHP_MAX_RECORDS:
            params: dict[str, Any] = {
                "where": where,
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "json",
                "resultOffset": str(offset),
                "resultRecordCount": str(_NRHP_PAGE_SIZE),
            }
            payload = await _get_json(client, url, params)
            if "error" in payload:
                msg = _msg(f"NRHP service error: {payload['error']}")
                raise SiteSourceError(msg)
            features = payload.get("features")
            if not isinstance(features, list) or not features:
                break
            for feature in features:
                records += 1
                if not isinstance(feature, Mapping):
                    continue
                site = _nrhp_site(feature, seen)
                if site is not None:
                    sites.append(site)
            offset += len(features)
            exceeded = bool(payload.get("exceededTransferLimit", False))
            if not exceeded and len(features) < _NRHP_PAGE_SIZE:
                break
    logger.info("NRHP %s: %d records, %d archaeological points", state, records, len(sites))
    return sites


# ---------------------------------------------------------------------------
# OpenStreetMap archaeological sites
# ---------------------------------------------------------------------------


def _osm_url(raw_id: str) -> str:
    identifier = raw_id.removeprefix("osm:").strip("/")
    return f"https://www.openstreetmap.org/{identifier}"


def _osm_site(record: Mapping[str, Any], seen: set[str]) -> Site | None:
    raw_id = record.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    lat = _to_float(record.get("lat"))
    lon = _to_float(record.get("lon"))
    if lat is None or lon is None or not _in_world(lat, lon):
        return None
    raw_tags = record.get("tags")
    tags = (
        {str(key): str(value) for key, value in raw_tags.items()}
        if isinstance(raw_tags, Mapping)
        else {}
    )
    raw_name = record.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    if not name:
        name = tags.get("name", "").strip()
    if not name:
        name = f"OSM archaeological site {raw_id.removeprefix('osm:')}"
    site_kind = tags.get("archaeological_site", "")
    notes = ["OpenStreetMap (ODbL)", "historic=archaeological_site"]
    if site_kind:
        notes.append(f"site={site_kind}")
    if tags.get("wikidata"):
        notes.append(f"wikidata={tags['wikidata']}")
    return Site(
        site_id=_unique_id(f"osm-{_slug(raw_id.removeprefix('osm:'))}", seen),
        name=name,
        region=_DEFAULT_REGION,
        lat=lat,
        lon=lon,
        type=_canonical_type(" ".join((name, site_kind, tags.get("historic", "")))),
        source="openstreetmap",
        source_url=_osm_url(raw_id),
        sensitivity="public",
        verified=False,
        notes="; ".join(notes),
    )


async def fetch_osm_sites(path: Path) -> list[Site]:
    """Load the cached Overpass archaeological-site records (weak public source)."""
    target = anyio.Path(path)
    if not await target.is_file():
        return []
    text = await target.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        msg = _msg(f"{path} is not valid JSON")
        raise SiteSourceError(msg) from exc
    if not isinstance(payload, list):
        msg = _msg(f"{path} must contain a JSON list of OSM records")
        raise SiteSourceError(msg)
    sites: list[Site] = []
    seen: set[str] = set()
    for record in payload:
        if isinstance(record, Mapping):
            site = _osm_site(record, seen)
            if site is not None:
                sites.append(site)
    return sites


# ---------------------------------------------------------------------------
# Manual CSV import
# ---------------------------------------------------------------------------


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "t"}


def _parse_sensitivity(value: str) -> Sensitivity:
    restricted = value.strip().lower() in {"restricted", "private", "sensitive"}
    return "restricted" if restricted else "public"


def _csv_row_value(row: Mapping[str, str], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and value.strip():
            return value.strip()
    return ""


def _part(parts: Sequence[str], index: int) -> str:
    return parts[index] if index < len(parts) else ""


async def import_csv(path: Path, region: str) -> list[Site]:
    """Import sites from a CSV with the documented manual-import columns."""
    text = await anyio.Path(path).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    header = {name.strip().lower() for name in (reader.fieldnames or ()) if name}
    lat_keys = ("lat", "latitude", "y")
    lon_keys = ("lon", "lng", "longitude", "x")
    if (
        "name" not in header
        or not header.intersection(lat_keys)
        or not header.intersection(lon_keys)
    ):
        msg = _msg(f"{path} needs name, lat/latitude, and lon/longitude columns")
        raise ValueError(msg)

    sites: list[Site] = []
    seen_ids: set[str] = set()
    for line_number, raw_row in enumerate(reader, start=2):
        row = {
            (key.strip().lower() if key else ""): (value or "").strip()
            for key, value in raw_row.items()
            if key
        }
        name = row.get("name", "")
        lat = _to_float(row.get(lat_keys[0], "") or _csv_row_value(row, lat_keys))
        lon = _to_float(_csv_row_value(row, lon_keys))
        if not name or lat is None or lon is None:
            logger.warning("%s line %d skipped: missing name or coordinates", path, line_number)
            continue
        site_id = _unique_id(row.get("site_id") or f"manual-{_slug(name)}", seen_ids)
        source = row.get("source") or "manual"
        notes = row.get("notes", "")
        raw_type = row.get("type", "")
        sites.append(
            Site(
                site_id=site_id,
                name=name,
                region=region,
                lat=lat,
                lon=lon,
                type=_canonical_type(raw_type) if raw_type else "unknown_structure",
                source=source,
                source_url=row.get("source_url", ""),
                sensitivity=_parse_sensitivity(row.get("sensitivity", "")),
                verified=_truthy(row.get("verified", "")),
                notes=notes,
            )
        )
    return sites


# ---------------------------------------------------------------------------
# Dedupe and AOI assignment
# ---------------------------------------------------------------------------


def _provenance_rank(site: Site) -> tuple[int, int, int, str, str]:
    restricted = 0 if site.sensitivity == "restricted" else 1
    verified = 0 if site.verified else 1
    priority = _SOURCE_PRIORITY.get(site.source.strip().lower(), len(_SOURCE_PRIORITY))
    return (restricted, verified, priority, _normalize_name(site.name), site.site_id)


def _merge_cluster(winner: Site, others: Sequence[Site]) -> Site:
    updates: dict[str, Any] = {}
    if not winner.aoi:
        aoi = next((site.aoi for site in others if site.aoi), "")
        if aoi:
            updates["aoi"] = aoi
    if not winner.source_url:
        source_url = next((site.source_url for site in others if site.source_url), "")
        if source_url:
            updates["source_url"] = source_url
    if not winner.notes:
        notes = next((site.notes for site in others if site.notes), "")
        if notes:
            updates["notes"] = notes
    if not winner.verified and any(site.verified for site in others):
        updates["verified"] = True
    if winner.sensitivity != "restricted" and any(
        site.sensitivity == "restricted" for site in others
    ):
        updates["sensitivity"] = "restricted"
    return winner.model_copy(update=updates) if updates else winner


def dedupe_sites(sites: Sequence[Site]) -> list[Site]:
    """Merge records within 50 m, regardless of name.

    The same physical site is often registered under different names (for
    example a seed record and an Instagram caption are 0 m apart but distinct).
    Proximity therefore defines a duplicate; the normalized name is only a
    tie-break when provenance is otherwise equal. The surviving record is the
    most authoritative provenance: restricted data always wins to avoid leaking
    private coordinates, then verified ground truth, then manual > seed >
    Instagram > Wikipedia > NRHP.
    """
    if not sites:
        return []
    parent = list(range(len(sites)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left in range(len(sites)):
        for right in range(left + 1, len(sites)):
            distance = haversine_m(
                sites[left].lat, sites[left].lon, sites[right].lat, sites[right].lon
            )
            if distance <= _DEDUPE_RADIUS_M:
                union(left, right)

    clusters: dict[int, list[int]] = {}
    for index in range(len(sites)):
        clusters.setdefault(find(index), []).append(index)

    winners: dict[int, Site] = {}
    for members in clusters.values():
        best = min(members, key=lambda member: _provenance_rank(sites[member]))
        others = [sites[member] for member in members if member != best]
        winners[best] = _merge_cluster(sites[best], others)

    return [winners[index] for index in sorted(winners)]


def _aoi_extents(cfg: RegionConfig) -> dict[str, tuple[float, float, float, float]]:
    extents: dict[str, tuple[float, float, float, float]] = {}
    for name, aoi in cfg.aois.items():
        if aoi.center is not None:
            extents[name] = bbox_around(aoi.center[0], aoi.center[1], aoi.buffer_m)
        elif aoi.bbox is not None:
            extents[name] = aoi.bbox
    return extents


def _bbox_distance_m(
    lat: float,
    lon: float,
    bbox: tuple[float, float, float, float],
) -> float:
    minx, miny, maxx, maxy = bbox
    if minx <= lon <= maxx and miny <= lat <= maxy:
        return 0.0
    dlat = max(miny - lat, lat - maxy) * 111_320.0
    metres_per_deg = 111_320.0 * max(math.cos(math.radians(lat)), 1e-6)
    dlon = max(minx - lon, lon - maxx) * metres_per_deg
    return math.hypot(dlat, dlon)


def _assign_aoi(
    lat: float,
    lon: float,
    extents: Mapping[str, tuple[float, float, float, float]],
) -> str:
    best_name = ""
    best_distance = math.inf
    for name, extent in extents.items():
        distance = _bbox_distance_m(lat, lon, extent)
        if distance < best_distance:
            best_name, best_distance = name, distance
    return best_name if best_distance <= _AOI_ASSIGN_RADIUS_M else ""


def _site_in_bounds(site: Site, cfg: RegionConfig) -> bool:
    minx, miny, maxx, maxy = cfg.bounds
    return minx <= site.lon <= maxx and miny <= site.lat <= maxy


def _enrich_site(
    site: Site,
    cfg: RegionConfig,
    extents: Mapping[str, tuple[float, float, float, float]],
) -> Site:
    aoi = site.aoi or _assign_aoi(site.lat, site.lon, extents)
    sensitivity: Sensitivity = site.sensitivity
    aoi_cfg = cfg.aois.get(aoi) if aoi else None
    if aoi_cfg is not None and aoi_cfg.sensitivity == "restricted":
        sensitivity = "restricted"
    updates: dict[str, Any] = {}
    if aoi != site.aoi:
        updates["aoi"] = aoi
    if sensitivity != site.sensitivity:
        updates["sensitivity"] = sensitivity
    return site.model_copy(update=updates) if updates else site


def _seed_sites(
    cfg: RegionConfig,
    extents: Mapping[str, tuple[float, float, float, float]],
) -> list[Site]:
    sites: list[Site] = []
    for key, (lat, lon) in cfg.seed_coordinates.items():
        name = _display_name(key)
        aoi = _assign_aoi(lat, lon, extents)
        aoi_cfg = cfg.aois.get(aoi) if aoi else None
        restricted = aoi_cfg is not None and aoi_cfg.sensitivity == "restricted"
        verified = key in cfg.test_sites
        if verified and key == "queen_valley":
            notes = "User-visited ground truth; test fold 0"
        elif verified:
            notes = "Benchmark test site; test fold 0"
        else:
            notes = "Seed coordinate"
        sites.append(
            Site(
                site_id=f"seed-{_slug(key)}",
                name=name,
                region=cfg.region,
                lat=float(lat),
                lon=float(lon),
                type=_canonical_type(name),
                source="seed",
                sensitivity="restricted" if restricted else "public",
                verified=verified,
                notes=notes,
                aoi=aoi,
            )
        )
    return sites


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _load_region_config(region: str) -> RegionConfig | None:
    path = CONFIG_DIR / "regions" / f"{region}.yaml"
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return RegionConfig.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        logger.warning("region config %s unreadable: %s", path, exc)
        return None


def _site_errors(site: Site, region: str, cfg: RegionConfig | None) -> list[str]:
    errors: list[str] = []
    if not site.name.strip():
        errors.append(f"{site.site_id}: empty name")
    if not site.source.strip():
        errors.append(f"{site.site_id}: missing source provenance")
    if site.region != region:
        errors.append(f"{site.site_id}: region {site.region!r} != {region!r}")
    if not math.isfinite(site.lat) or not math.isfinite(site.lon):
        errors.append(f"{site.site_id}: non-finite coordinates")
    elif not _in_world(site.lat, site.lon):
        errors.append(f"{site.site_id}: coordinates outside the world")
    elif cfg is not None:
        minx, miny, maxx, maxy = cfg.bounds
        if not (minx <= site.lon <= maxx and miny <= site.lat <= maxy):
            errors.append(f"{site.site_id}: coordinates outside {cfg.name} bounds")
    if site.sensitivity not in {"public", "restricted"}:
        errors.append(f"{site.site_id}: invalid sensitivity {site.sensitivity!r}")
    if cfg is not None and site.aoi:
        aoi_cfg = cfg.aois.get(site.aoi)
        if aoi_cfg is None:
            errors.append(f"{site.site_id}: unknown AOI {site.aoi!r}")
        elif aoi_cfg.sensitivity == "restricted" and site.sensitivity != "restricted":
            errors.append(f"{site.site_id}: AOI {site.aoi!r} is restricted but site is public")
    return errors


def _structural_errors(
    sites: Sequence[Site],
    region: str,
    cfg: RegionConfig | None,
) -> list[str]:
    errors: list[str] = []
    if not sites:
        errors.append("no sites in registry")
    if cfg is None:
        errors.append(f"unknown region config for {region!r}")

    seen_ids: set[str] = set()
    for site in sites:
        if not site.site_id.strip():
            errors.append("site with empty site_id")
        elif site.site_id in seen_ids:
            errors.append(f"duplicate site_id: {site.site_id}")
        seen_ids.add(site.site_id)
        errors.extend(_site_errors(site, region, cfg))
    return errors


def _duplicate_errors(sites: Sequence[Site]) -> list[str]:
    errors: list[str] = []
    reported: set[tuple[str, str]] = set()
    for left_index, left in enumerate(sites):
        for right in sites[left_index + 1 :]:
            distance = haversine_m(left.lat, left.lon, right.lat, right.lon)
            if distance <= _DEDUPE_RADIUS_M:
                pair = (
                    (left.site_id, right.site_id)
                    if left.site_id <= right.site_id
                    else (right.site_id, left.site_id)
                )
                if pair not in reported:
                    reported.add(pair)
                    errors.append(
                        f"near-duplicate sites {left.site_id} and {right.site_id} "
                        f"({distance:.0f} m apart)"
                    )
    return errors


def _gate_errors(sites: Sequence[Site], cfg: RegionConfig | None) -> list[str]:
    if cfg is None:
        return []
    errors: list[str] = []
    precise = sum(1 for site in sites if _is_precise(site))
    if len(sites) < _MIN_CANDIDATE_SITES:
        errors.append(
            f"only {len(sites)} candidate sites; at least {_MIN_CANDIDATE_SITES} required"
        )
    if precise < _MIN_PRECISE_SITES:
        errors.append(f"only {precise} precise coordinates; at least {_MIN_PRECISE_SITES} required")
    return errors


def validate_sites(sites: Sequence[Site], region: str) -> list[str]:
    """Return validation errors; an empty list means the registry is valid.

    Besides structural checks this enforces the annotation-start gates: at
    least 80 candidate sites and 30 with precise coordinates.
    """
    cfg = _load_region_config(region)
    errors = _structural_errors(sites, region, cfg)
    errors.extend(_duplicate_errors(sites))
    errors.extend(_gate_errors(sites, cfg))
    return errors


# ---------------------------------------------------------------------------
# Public output
# ---------------------------------------------------------------------------


def _public_feature(site: Site) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "site_id": site.site_id,
        "name": site.name,
        "region": site.region,
        "type": site.type,
        "source": site.source,
        "sensitivity": site.sensitivity,
        "verified": site.verified,
        "aoi": site.aoi,
    }
    if site.sensitivity == "restricted":
        properties["location_withheld"] = True
        geometry: dict[str, Any] | None = None
    else:
        properties["source_url"] = site.source_url
        properties["notes"] = site.notes
        geometry = {
            "type": "Point",
            "coordinates": [round(site.lon, 1), round(site.lat, 1)],
        }
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def _public_collection(sites: Sequence[Site]) -> dict[str, Any]:
    return {
        "type": "FeatureCollection",
        "features": [_public_feature(site) for site in sites],
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _write_parquet(
    rows: Sequence[Mapping[str, Any]],
    dest: str,
    columns: Sequence[str],
) -> None:
    frame = pd.DataFrame([dict(row) for row in rows], columns=list(columns))
    frame.to_parquet(dest, index=False)


async def _write_text(path: Path, text: str) -> None:
    target = anyio.Path(path)
    await target.parent.mkdir(parents=True, exist_ok=True)
    await target.write_text(text, encoding="utf-8")


async def _load_shortcode_seeds(
    path: Path,
) -> tuple[list[str], dict[str, _SeedPost]]:
    seeds = dict(_DEFAULT_SEEDS)
    ordered = list(_DEFAULT_SEEDS)
    target = anyio.Path(path)
    if not await target.is_file():
        return ordered, seeds
    text = await target.read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(",")]
        shortcode = parts[0]
        if not shortcode:
            continue
        if shortcode not in ordered:
            ordered.append(shortcode)
        default = seeds.get(shortcode)
        name = _part(parts, 1) or (default.name if default else "")
        if not name:
            name = f"Instagram post {shortcode}"
        lat = _to_float(_part(parts, 2))
        lon = _to_float(_part(parts, 3))
        if lat is None and default is not None:
            lat = default.lat
        if lon is None and default is not None:
            lon = default.lon
        if lat is None or lon is None:
            continue
        type_raw = _part(parts, 4)
        site_type = (
            _canonical_type(type_raw)
            if type_raw
            else (default.site_type if default else _canonical_type(name))
        )
        seeds[shortcode] = _SeedPost(
            shortcode=shortcode,
            name=name,
            lat=lat,
            lon=lon,
            site_type=site_type,
        )
    return ordered, seeds


async def _load_manual_sites(out_dir: Path, region: str) -> list[Site]:
    for relative in _MANUAL_CSV_PATHS:
        candidate = out_dir / relative
        if await anyio.Path(candidate).is_file():
            logger.info("importing manual sites from %s", candidate)
            return await import_csv(candidate, region)
    return []


async def build_sites(cfg: RegionConfig, out_dir: Path) -> SiteBuildReport:
    """Build the registry from all sources and write private/public artifacts.

    `out_dir` is the data root, e.g. `project_path("data")`. Source failures are
    logged and skipped so the build always produces a usable registry.
    """
    extents = _aoi_extents(cfg)
    shortcodes, seeds = await _load_shortcode_seeds(out_dir / "reference" / "shortcodes.txt")

    ig_posts, wiki_sites, osm_sites, nrhp_sites, manual_sites = await asyncio.gather(
        _isolated("instagram", _fetch_instagram_posts(shortcodes, seeds=seeds)),
        _isolated("wikipedia", fetch_wikipedia_sites()),
        _isolated("openstreetmap", fetch_osm_sites(out_dir / _OSM_REFERENCE)),
        _isolated("nrhp", fetch_nrhp_sites(cfg.state)),
        _isolated("manual", _load_manual_sites(out_dir, cfg.region)),
    )
    logger.info(
        "sites fetched: instagram=%d wikipedia=%d openstreetmap=%d nrhp=%d manual=%d",
        len(ig_posts),
        len(wiki_sites),
        len(osm_sites),
        len(nrhp_sites),
        len(manual_sites),
    )

    combined: list[Site] = []
    for post in ig_posts:
        site = _site_from_instagram(post)
        if site is not None:
            combined.append(site)
    combined.extend(wiki_sites)
    combined.extend(osm_sites)
    combined.extend(nrhp_sites)
    combined.extend(manual_sites)
    combined.extend(_seed_sites(cfg, extents))

    enriched = [_enrich_site(site, cfg, extents) for site in combined]
    in_region = [site for site in enriched if _site_in_bounds(site, cfg)]
    dropped = len(enriched) - len(in_region)
    if dropped:
        logger.warning("dropped %d site records outside %s bounds", dropped, cfg.name)
    sites = sorted(dedupe_sites(in_region), key=lambda site: site.site_id)

    sites_path = out_dir / "private" / "sites.parquet"
    public_path = out_dir / "sites" / "sites_public.geojson"
    posts_path = out_dir / "reference" / "instagram_posts.parquet"

    await anyio.Path(sites_path.parent).mkdir(parents=True, exist_ok=True)
    await anyio.Path(public_path.parent).mkdir(parents=True, exist_ok=True)
    rows = [site.model_dump() for site in sites]
    await asyncio.to_thread(_write_parquet, rows, str(sites_path), _SITE_COLUMNS)

    if ig_posts:
        await anyio.Path(posts_path.parent).mkdir(parents=True, exist_ok=True)
        post_rows = [post.as_record() for post in ig_posts]
        await asyncio.to_thread(_write_parquet, post_rows, str(posts_path), _POST_COLUMNS)

    collection = _public_collection(sites)
    await _write_text(public_path, json.dumps(collection, indent=2, ensure_ascii=False))

    sources: dict[str, int] = {}
    for site in sites:
        sources[site.source] = sources.get(site.source, 0) + 1
    return SiteBuildReport(
        count=len(sites),
        precise=sum(1 for site in sites if _is_precise(site)),
        sources=dict(sorted(sources.items())),
        sites_path=sites_path,
        public_path=public_path,
    )


async def load_sites(path: Path) -> list[Site]:
    """Load the private site registry from Parquet into validated models."""
    frame = await asyncio.to_thread(pd.read_parquet, path)
    records = frame.to_dict(orient="records")
    return [Site.model_validate(record) for record in records]
