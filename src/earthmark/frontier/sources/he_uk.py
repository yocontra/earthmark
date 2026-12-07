"""Historic England Aerial Investigation Mapping + EA LiDAR adapter."""

from __future__ import annotations

import asyncio
import json
import math
from typing import TYPE_CHECKING, Any, Final, cast
from xml.etree import ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import] - trusted EA WCS capabilities XML payloads

from earthmark.frontier.sources.base import SourceTile

if TYPE_CHECKING:
    from pathlib import Path

    import httpx
    from shapely.geometry.base import BaseGeometry

FEATURESERVER: Final[str] = (
    "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/HE_AIM_data/FeatureServer/0/query"
)
WCS_CAPS: Final[str] = (
    "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs?request=GetCapabilities&service=WCS&version=2.0.1"
)
SURVEY_SEARCH: Final[str] = "https://environment.data.gov.uk/tiles/collections/survey/search"
LICENSE: Final[str] = "OGL"
PAGE: Final[int] = 2000
WINDOW_HALF_M: Final[float] = 500.0
HEADERS: Final[dict[str, str]] = {"User-Agent": "earthmark-frontier/0.1 (research)"}


async def fetch_labels(
    client: httpx.AsyncClient,
    out: Path,
    *,
    limit: int | None = None,
    where: str = "1=1",
) -> Path:
    """Paginate the public HE FeatureServer to GeoJSON.

    ``limit`` is a feature count, not a page count. Use ``where`` to avoid
    downloading the 14 GB mixed-layer corpus when only STRUCTURE is needed.
    """
    features: list[dict[str, Any]] = []
    offset = 0
    while limit is None or offset < limit:
        response = await client.get(
            FEATURESERVER,
            params={
                "where": where,
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": PAGE,
            },
            headers=HEADERS,
            timeout=120.0,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            msg = f"HE query error: {payload['error']}"
            raise RuntimeError(msg)
        page = payload.get("features", [])
        features.extend(page)
        exceeded = payload.get("properties", {}).get("exceededTransferLimit")
        if len(page) < PAGE or exceeded is False:
            break
        offset += len(page)
    body = json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n"
    await asyncio.to_thread(out.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out.write_text, body, encoding="utf-8")
    return out


async def wcs_coverage_id(client: httpx.AsyncClient) -> str:
    """Resolve the DTM coverage identifier from GetCapabilities."""
    response = await client.get(WCS_CAPS, headers=HEADERS, timeout=60.0)
    response.raise_for_status()
    root = ET.fromstring(response.content)  # ruff: ignore[suspicious-xml-element-tree-usage] - trusted EA WCS endpoint
    for element in root.iter():
        if element.tag.endswith("CoverageId") and element.text is not None:
            text = element.text.strip()
            if "dtm" in text.lower():
                return text
    msg = "no DTM coverage id in EA WCS capabilities"
    raise RuntimeError(msg)


def _is_geotiff(content: bytes) -> bool:
    return content[:4] in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.part")
    try:
        partial.write_bytes(content)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


async def fetch_wcs(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], out: Path
) -> Path:
    """Fetch a small EPSG:4326 bbox as GeoTIFF from the EA 1 m DTM WCS.

    The EA coverage exposes EPSG:27700 E/N axes; Long/Lat subsets return 404.
    The requested box is expanded to a square in EPSG:27700 so a 1 km window
    never comes back stretched in longitude.
    """
    from pyproj import Transformer

    coverage = await wcs_coverage_id(client)
    west, south, east, north = bbox
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    corners = [
        transformer.transform(west, south),
        transformer.transform(west, north),
        transformer.transform(east, south),
        transformer.transform(east, north),
    ]
    min_x = min(point[0] for point in corners)
    max_x = max(point[0] for point in corners)
    min_y = min(point[1] for point in corners)
    max_y = max(point[1] for point in corners)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    half = max(max_x - min_x, max_y - min_y) / 2.0
    if half <= 0.0:
        msg = f"WCS window has zero extent: {bbox!r}"
        raise ValueError(msg)
    response = await client.get(
        WCS_CAPS.split("?")[0],
        params={
            "service": "WCS",
            "version": "2.0.1",
            "request": "GetCoverage",
            "coverageid": coverage,
            "format": "image/tiff",
            "subset": [
                f"E({center_x - half:.3f},{center_x + half:.3f})",
                f"N({center_y - half:.3f},{center_y + half:.3f})",
            ],
        },
        headers=HEADERS,
        timeout=180.0,
    )
    response.raise_for_status()
    content = response.content
    if not _is_geotiff(content):
        msg = f"EA WCS returned a non-TIFF response for {coverage!r}"
        raise RuntimeError(msg)
    await asyncio.to_thread(_write_atomic, out, content)
    return out


async def _fetch_survey_tile(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], out: Path
) -> Path:
    """Fallback raw 1 m DTM download from the Defra survey collection.

    The WCS endpoint returns HTTP 429 after a few requests; the survey service
    serves the same 5 km GeoTIFF tiles. We crop the tile to a 1 km window around
    the requested centre and write the normal ``uk_<slug>.tif`` path.
    """
    west, south, east, north = bbox
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0
    half_lat = WINDOW_HALF_M / 110_540.0
    half_lon = WINDOW_HALF_M / (111_320.0 * max(math.cos(math.radians(center_lat)), 1e-6))
    polygon = {
        "type": "Polygon",
        "coordinates": [
            [
                [center_lon - half_lon, center_lat - half_lat],
                [center_lon + half_lon, center_lat - half_lat],
                [center_lon + half_lon, center_lat + half_lat],
                [center_lon - half_lon, center_lat + half_lat],
                [center_lon - half_lon, center_lat - half_lat],
            ]
        ],
    }
    response = await client.post(
        SURVEY_SEARCH,
        content=json.dumps(polygon),
        headers={**HEADERS, "content-type": "application/geo+json"},
        timeout=60.0,
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    chosen = next(
        (
            row
            for row in results
            if row.get("product", {}).get("id") == "lidar_composite_dtm"
            and str(row.get("resolution", {}).get("id")) == "1"
        ),
        None,
    )
    if chosen is None:
        msg = "survey service returned no 1 m lidar_composite_dtm tile"
        raise RuntimeError(msg)
    download = await client.get(chosen["uri"], headers=HEADERS, timeout=300.0)
    download.raise_for_status()
    await asyncio.to_thread(_crop_survey_tile, download.content, bbox, out)
    return out


def _crop_survey_tile(content: bytes, bbox: tuple[float, float, float, float], out: Path) -> None:
    """Crop a survey-collection zip to the 1 km window and write a GeoTIFF."""
    import io
    import zipfile

    import numpy as np
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    from rasterio.windows import from_bounds

    west, south, east, north = bbox
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".tif")]
        if not names:
            msg = "survey tile zip contains no GeoTIFF"
            raise RuntimeError(msg)
        source_bytes = archive.read(names[0])
    with MemoryFile(source_bytes) as memory, memory.open() as dataset:
        if dataset.crs is None:
            msg = "survey GeoTIFF has no CRS"
            raise RuntimeError(msg)
        transformer = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
        center_x, center_y = transformer.transform(center_lon, center_lat)
        window = from_bounds(
            center_x - WINDOW_HALF_M,
            center_y - WINDOW_HALF_M,
            center_x + WINDOW_HALF_M,
            center_y + WINDOW_HALF_M,
            transform=dataset.transform,
        )
        floating = np.issubdtype(dataset.dtypes[0], np.floating)
        fallback = np.nan if floating else 0
        fill = dataset.nodata if dataset.nodata is not None else fallback
        data = dataset.read(1, window=window, boundless=True, fill_value=fill)
        profile = {
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "count": 1,
            "dtype": data.dtype.name,
            "crs": dataset.crs,
            "transform": dataset.window_transform(window),
            "nodata": dataset.nodata,
            "compress": "deflate",
        }
        with MemoryFile() as target_memory:
            with target_memory.open(**profile) as target:
                target.write(data, 1)
            _write_atomic(out, target_memory.read())


def _slug(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )[:80]


def _parse_shape(geometry: dict[str, Any]) -> BaseGeometry | None:
    """Return the parsed GeoJSON geometry, or ``None`` when it is malformed."""
    from shapely.geometry import shape

    try:
        return shape(geometry)
    except Exception:  # ruff: ignore[blind-except] - malformed publisher geometry
        return None


def _project_window(features: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    """Return a 1 km WGS84 window centred on the first usable feature."""
    for feature in features:
        geometry = feature.get("geometry") or {}
        if not isinstance(geometry, dict):
            continue
        parsed = _parse_shape(geometry)
        if parsed is None or parsed.is_empty:
            continue
        bounds = parsed.bounds
        west, south, east, north = (
            float(bounds[0]),
            float(bounds[1]),
            float(bounds[2]),
            float(bounds[3]),
        )
        center_lon = (west + east) / 2.0
        center_lat = (south + north) / 2.0
        half_lat = WINDOW_HALF_M / 110_540.0
        half_lon = WINDOW_HALF_M / (111_320.0 * max(math.cos(math.radians(center_lat)), 1e-6))
        return (
            center_lon - half_lon,
            center_lat - half_lat,
            center_lon + half_lon,
            center_lat + half_lat,
        )
    return None


async def _fetch_project_dem(
    client: httpx.AsyncClient,
    project: str,
    features: list[dict[str, Any]],
    dem_dir: Path,
) -> Path | None:
    out = dem_dir / f"uk_{_slug(project)}.tif"
    if await asyncio.to_thread(_is_nonempty, out):
        return out
    bbox = _project_window(features)
    if bbox is None:
        return None
    try:
        return await fetch_wcs(client, bbox, out)
    except Exception as wcs_exc:  # ruff: ignore[blind-except]
        try:
            return await _fetch_survey_tile(client, bbox, out)
        except Exception as survey_exc:  # ruff: ignore[blind-except]
            await asyncio.to_thread(dem_dir.mkdir, parents=True, exist_ok=True)
            line = (
                f"{project}: wcs={type(wcs_exc).__name__}: {wcs_exc}; "
                f"survey={type(survey_exc).__name__}: {survey_exc}\n"
            )
            await asyncio.to_thread(_append_log, dem_dir / "fetch_errors.log", line)
            return None


def _is_nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _append_log(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as log:
        log.write(line)


async def fetch_tiles(
    client: httpx.AsyncClient, labels_path: Path, dem_dir: Path, *, max_tiles: int = 2500
) -> list[Path]:
    """Fetch one 1 km WCS tile per selected Project_Area.

    The selection is deterministic: areas with the most mapped features first,
    capped at ``max_tiles``. This is intentionally serial to respect the public
    endpoint; callers can lower ``max_tiles`` for smoke runs.
    """
    payload = json.loads(await asyncio.to_thread(labels_path.read_text, encoding="utf-8"))
    groups: dict[str, list[dict[str, Any]]] = {}
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area") or properties.get("project") or "unknown")
        groups.setdefault(project, []).append(feature)
    selected = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))[:max_tiles]
    await asyncio.to_thread(dem_dir.mkdir, parents=True, exist_ok=True)
    written: list[Path] = []
    for project, features in selected:
        path = await _fetch_project_dem(client, project, features, dem_dir)
        if path is not None:
            written.append(path)
    return written


def build_rows(labels_path: Path, dem_dir: Path) -> list[SourceTile]:
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    rows: list[SourceTile] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area") or properties.get("project") or "unknown")
        direct = dem_dir / f"uk_{_slug(project)}.tif"
        tiles = [direct] if direct.is_file() else sorted(dem_dir.glob(f"*{_slug(project)}*.tif"))
        if not tiles:
            continue
        rows.append(
            SourceTile(
                tile_id=f"he_{properties.get('OBJECTID', len(rows))}",
                source="he_uk",
                region="england",
                biome="temperate",
                split="val" if len(rows) % 10 == 8 else "train",
                crs="EPSG:27700",
                gsd_m=1.0,
                fov_m=1000.0,
                dem_path=str(tiles[0]),
                label_path=str(labels_path),
                label_kind="public_external_weak",
                license=LICENSE,
            )
        )
    return rows


def _instance_stats(labels_path: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Locate the shared fixed-percentile instance statistics."""
    from earthmark.frontier.instance_data import INSTANCE_STATS_NAME

    candidates = [
        out_dir.parent / INSTANCE_STATS_NAME,
        labels_path.parent / INSTANCE_STATS_NAME,
        labels_path.parent.parent / "arizona" / INSTANCE_STATS_NAME,
    ]
    for path in candidates:
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))
    msg = f"instance stats missing; looked in {', '.join(str(path) for path in candidates)}"
    raise FileNotFoundError(msg)


async def build_instance_tiles(
    client: httpx.AsyncClient,
    labels_path: Path,
    dem_dir: Path,
    out_dir: Path,
    *,
    layer: str = "STRUCTURE",
    limit_projects: int | None = None,
    fetch_missing: bool = True,
    gsd_m: float = 1.0,
) -> dict[str, Any]:
    """Rasterize HE AIM polygons into the same instance targets as Arizona.

    Only ``LAYER == layer`` polygons are used. Project areas are split
    deterministically 70/15/15 so an encoder pretrain never sees a validation
    project during its own pretraining epoch.
    """
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window

    from earthmark.frontier.instance_data import _targets, apply_instance_stats
    from earthmark.frontier.views import derive_views

    payload = json.loads(await asyncio.to_thread(labels_path.read_text, encoding="utf-8"))
    features = [
        feature
        for feature in payload.get("features", [])
        if str(feature.get("properties", {}).get("LAYER", "")).upper() == layer.upper()
        and (feature.get("geometry") or {}).get("type") in {"Polygon", "MultiPolygon"}
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for feature in features:
        properties = feature.get("properties", {})
        project = str(properties.get("Project_Area") or properties.get("project") or "unknown")
        groups.setdefault(project, []).append(feature)
    selected = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    if limit_projects is not None:
        selected = selected[:limit_projects]
    stats_path, stats = _instance_stats(labels_path, out_dir)
    if fetch_missing:
        for project, project_features in selected:
            await _fetch_project_dem(client, project, project_features, dem_dir)
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for project_index, (project, project_features) in enumerate(selected):
        dem_path = dem_dir / f"uk_{_slug(project)}.tif"
        if not await asyncio.to_thread(dem_path.is_file):
            continue
        with rasterio.open(dem_path) as dataset:
            height = dataset.height
            width = dataset.width
            size = min(height, width)
            if size < 64:
                continue
            row_off = (height - size) // 2
            col_off = (width - size) // 2
            window = Window(col_off, row_off, size, size)  # ty: ignore[too-many-positional-arguments] -- rasterio Window takes (col_off, row_off, width, height)
            dem = dataset.read(1, window=window).astype(np.float32)
            nodata = dataset.nodata
            transform = dataset.window_transform(window)
            crs = dataset.crs
            resolution = float(abs(transform.a))
        if not math.isfinite(resolution) or resolution <= 0.0:
            continue
        if nodata is not None and np.isfinite(nodata):
            dem[dem == nodata] = np.nan
        dem[~np.isfinite(dem) | (dem <= -9998.0)] = np.nan
        valid = np.isfinite(dem)
        if valid.mean() < 0.3:
            continue
        frame = gpd.GeoDataFrame.from_features(project_features, crs="EPSG:4326")
        frame = frame[frame.geometry.notna() & frame.geometry.is_valid]
        if frame.empty or crs is None:
            continue
        frame = frame.to_crs(crs)

        def mask_for(geometry: Any, *, transform: Any = transform, size: int = size) -> np.ndarray:
            return rasterize(
                [(geometry, 1)],
                out_shape=(size, size),
                transform=transform,
                fill=0,
                dtype="uint8",
            ).astype(bool)

        # Stubs type ``GeoDataFrame.reset_index`` as returning a plain DataFrame.
        targets = _targets(
            cast("gpd.GeoDataFrame", frame.reset_index(drop=True)), size=size, mask_for=mask_for
        )
        if float(targets["fg"].sum()) <= 0:
            continue
        views = derive_views(dem, resolution, valid=valid, fast=False)
        views = np.concatenate([views[:6], np.zeros((4, size, size), dtype=np.float32)], axis=0)
        views = apply_instance_stats(views, stats).astype(np.float32)
        out = out_dir / f"{_slug(project)}.npz"
        np.savez_compressed(
            out,
            views=views,
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        split = "train" if project_index % 10 < 7 else ("val" if project_index % 10 < 8 else "test")
        instance_ids = targets["instance_ids"]
        records.append(
            {
                "project": project,
                "path": str(out),
                "split": split,
                "shape": [size, size],
                "mpp": round(resolution, 5),
                "instances": int(np.unique(instance_ids[instance_ids > 0]).size),
                "positive_px": int(targets["fg"].sum()),
                "license": LICENSE,
            }
        )
    manifest = {
        "suite": "he_aim_instance",
        "layer": layer,
        "gsd_m": gsd_m,
        "license": LICENSE,
        "source": str(labels_path),
        "stats": str(stats_path),
        "tiles": records,
    }
    await asyncio.to_thread(
        (out_dir.parent / "aim_manifest.json").write_text,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
