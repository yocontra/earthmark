#!/usr/bin/env python3
"""Acquire USGS 3DEP lidar point clouds and build native-resolution terrain.

Unlike ``make_lidar_crops.py`` (which renders a resampled 1 m 3DEP DEM through
an ImageServer), this script downloads the raw QL1/QL2 LAZ tiles for the exact
annotation extent plus a buffer, builds a bare-earth DFM at 0.5 m from the
ground-classified returns with PDAL, and renders multi-azimuth hillshade and
local-relief products at that native spacing.

Stages are resumable and idempotent; every stage skips work already present
unless ``--force`` is given.

    python scripts/fetch_hires_lidar.py inventory --crops circlestone,cane_spring
    python scripts/fetch_hires_lidar.py fetch     --crops circlestone
    python scripts/fetch_hires_lidar.py terrain   --crops circlestone
    python scripts/fetch_hires_lidar.py render    --crops circlestone
    python scripts/fetch_hires_lidar.py compare   --crops circlestone
    python scripts/fetch_hires_lidar.py all       --crops circlestone

``--crops all`` processes every meta in ``data_hires/annotation_crops`` (the
full 60-crop set); the default is the six priority crops below.

Outputs
-------
runs/hires/source_audit/lidar/inventory.json|csv   AOI -> project/QL/tile audit
runs/hires/source_audit/lidar/manifest.json        downloaded tiles, sizes, sha256
runs/hires/source_audit/lidar/terrain.json         per-crop QA (class counts, valid fraction)
runs/hires/source_audit/lidar/compare.json         A/B metrics against the 1 m renders
data_hires/lidar_hi/_raw/<project>/<tile>.laz      raw tiles (deleted after QA by default)
data_hires/lidar_hi/<crop>/                        DEM/hillshade/LRM GeoTIFF + PNG + meta.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import math
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- PDAL is invoked as an external CLI
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from pyproj import Transformer
from scipy import ndimage

from earthmark.net import (
    HttpError,
    download,
    gather_limited,
    get_bytes,
    get_json,
    make_client,
    sha256_file,
    sha256_path,
    try_get_json,
)

type JsonDict = dict[str, Any]

ROOT = Path(__file__).resolve().parents[1]
CROPS_DIR = ROOT / "data_hires" / "annotation_crops"
LIDAR_DIR = ROOT / "data_hires" / "lidar_hi"
RAW_DIR = LIDAR_DIR / "_raw"
AUDIT_DIR = ROOT / "runs" / "hires" / "source_audit" / "lidar"
EXISTING_CROPS = ROOT / "data_hires" / "lidar_crops"

PRIORITY_CROPS = (
    "circlestone",
    "cane_spring",
    "queen_valley",
    "tuzigoot",
    "kinishba",
    "wupatki_s4",
)

METRIC_CRS = "EPSG:26912"  # matches data_hires/derived and the existing lidar crops
INVENTORY_CONCURRENCY = 4
BUFFER_M = 100.0
MEASUREMENT_RES_M = 0.5
PREVIEW_RES_M = 0.25
MAX_TOTAL_BYTES = 6_000_000_000  # operator cap for this agent's artifacts
MAX_TILE_BYTES = 900_000_000
USER_AGENT = "earthmark/0.2 (research; hires lidar acquisition)"
HILLSHADE_AZIMUTHS = (45, 135, 225, 315)
HILLSHADE_ALTITUDE_DEG = 35.0
HILLSHADE_VERT_EXAG = 2.0
LRM_SIGMA_M = 3.0
LRM_CLIP_M = 0.6
ROUGHNESS_SIGMA_M = 5.0
IDW_POWER = 2.0

PROVIDER = "USGS 3DEP Lidar Point Cloud / The National Map"
LICENSE = "Public domain (U.S. Government work)"
LICENSE_URL = "https://www.usgs.gov/centers/3d-elevation-program/about-3dep-products-services"

QL_WORKUNIT_INDEX = (
    "https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/8/query"
)
TNM_PRODUCTS = "https://tnmaccess.nationalmap.gov/api/v1/products"
LPC_QL_FIELDS = (
    "project,project_id,ql,spec,p_method,dem_gsd_meters,lpc_link,"
    "collect_start,collect_end,lpc_pub_date,workunit,lpc_category"
)
EPT_BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"


# --------------------------------------------------------------------------- io


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path, default: JsonDict | None = None) -> JsonDict:
    if not path.exists():
        return default or {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def query_url(base: str, params: dict[str, str]) -> str:
    """Render a parameterised URL for audit records."""
    return str(httpx.Request("GET", base, params=params).url)


async def http_json(
    client: httpx.AsyncClient, url: str, *, params: dict[str, str], retries: int = 4
) -> JsonDict:
    payload = await get_json(client, url, params=params, retries=retries, read_timeout=90.0)
    if not isinstance(payload, dict):
        msg = f"expected a JSON object from {url}"
        raise HttpError(msg)
    return payload


# ---------------------------------------------------------------- crop catalog


@dataclass
class Crop:
    name: str
    meta: JsonDict
    west: float
    south: float
    east: float
    north: float

    @property
    def extent_deg(self) -> tuple[float, float, float, float]:
        return (self.west, self.south, self.east, self.north)

    @property
    def buffered_deg(self) -> tuple[float, float, float, float]:
        lat = (self.south + self.north) / 2.0
        dlat = BUFFER_M / 111_320.0
        dlon = BUFFER_M / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
        return (self.west - dlon, self.south - dlat, self.east + dlon, self.north + dlat)

    @property
    def half_m(self) -> float:
        return float(self.meta.get("half_m", 60.0))


def load_crops(names: list[str] | None) -> list[Crop]:
    if names is None:
        names = list(PRIORITY_CROPS)
    elif names == ["all"]:
        names = sorted(path.stem for path in CROPS_DIR.glob("*.json"))
    crops = []
    for name in names:
        path = CROPS_DIR / f"{name}.json"
        if not path.exists():
            msg = f"unknown crop {name!r}: {path} missing"
            raise SystemExit(msg)
        meta = json.loads(path.read_text(encoding="utf-8"))
        crops.append(
            Crop(
                name=name,
                meta=meta,
                west=float(meta["west"]),
                south=float(meta["south"]),
                east=float(meta["east"]),
                north=float(meta["north"]),
            )
        )
    return crops


def utm_transformer() -> Transformer:
    return Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)


def project_extent(
    bounds_deg: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    tr = utm_transformer()
    west, south, east, north = bounds_deg
    xs, ys = [], []
    for lon, lat in ((west, south), (west, north), (east, south), (east, north)):
        x, y = tr.transform(lon, lat)
        xs.append(x)
        ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))


def snap_bounds(
    bounds: tuple[float, float, float, float], res: float
) -> tuple[float, float, int, int]:
    xmin, ymin, xmax, ymax = bounds
    sx = math.floor(xmin / res) * res
    sy = math.floor(ymin / res) * res
    width = math.ceil((xmax - sx) / res - 1e-9)
    height = math.ceil((ymax - sy) / res - 1e-9)
    return sx, sy, width, height


# -------------------------------------------------------------------- inventory


async def layer8_projects(
    client: httpx.AsyncClient, bounds_deg: tuple[float, float, float, float]
) -> tuple[list[JsonDict], str]:
    west, south, east, north = bounds_deg
    params = {
        "geometry": json.dumps(
            {
                "xmin": west,
                "ymin": south,
                "xmax": east,
                "ymax": north,
                "spatialReference": {"wkid": 4326},
            }
        ),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": LPC_QL_FIELDS,
        "returnGeometry": "false",
        "f": "json",
    }
    payload = await http_json(client, QL_WORKUNIT_INDEX, params=params)
    if "error" in payload:
        return [], f"arcgis error: {payload['error']}"
    projects = [feature["attributes"] for feature in payload.get("features", [])]
    return projects, query_url(QL_WORKUNIT_INDEX, params)


async def tnm_tiles(
    client: httpx.AsyncClient, bounds_deg: tuple[float, float, float, float]
) -> tuple[list[JsonDict], str]:
    bbox = ",".join(f"{value:.7f}" for value in bounds_deg)
    params = {
        "datasets": "Lidar Point Cloud (LPC)",
        "bbox": bbox,
        "prodFormats": "LAZ",
        "max": "200",
        "outputFormat": "JSON",
    }
    payload = await http_json(client, TNM_PRODUCTS, params=params)
    items = payload.get("items", [])
    return (items if isinstance(items, list) else []), query_url(TNM_PRODUCTS, params)


def item_project(item: JsonDict) -> str:
    url = str(item.get("downloadURL") or "")
    parts = url.split("/Projects/")
    if len(parts) == 2:
        return parts[1].split("/")[0]
    return ""


def selected_project(projects: list[JsonDict], tiles: list[JsonDict]) -> JsonDict | None:
    available = {item_project(item) for item in tiles}
    ranked = sorted(
        (p for p in projects if p.get("project") in available),
        key=lambda p: (
            0 if "1" in str(p.get("ql", "")) else 1,
            -(p.get("lpc_pub_date") or 0),
        ),
    )
    return ranked[0] if ranked else None


def tile_union_covers(
    tiles: list[JsonDict], bounds_deg: tuple[float, float, float, float], samples: int = 15
) -> tuple[float, list[list[float]]]:
    """Fraction of a grid of points inside at least one tile bbox."""
    west, south, east, north = bounds_deg
    boxes = [
        (
            item["boundingBox"]["minX"],
            item["boundingBox"]["minY"],
            item["boundingBox"]["maxX"],
            item["boundingBox"]["maxY"],
        )
        for item in tiles
    ]
    missing: list[list[float]] = []
    hits = total = 0
    for i in range(samples):
        for j in range(samples):
            x = west + (east - west) * (i + 0.5) / samples
            y = south + (north - south) * (j + 0.5) / samples
            total += 1
            if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes):
                hits += 1
            elif len(missing) < 20:
                missing.append([round(x, 6), round(y, 6)])
    return (hits / total if total else 0.0), missing


async def probe_ept(client: httpx.AsyncClient, project: JsonDict) -> JsonDict | None:
    """Look for the project in the USGS 3DEP AWS Open Data EPT mirror.

    ``rockyweb`` rate-limits bulk tile downloads (HTTP 429); the EPT mirror
    serves the same USGS point cloud and supports spatial subsets.
    """
    candidates = [
        f"{EPT_BASE}/{key}/ept.json"
        for key in (project.get("workunit"), project.get("project"))
        if key
    ]
    for url in dict.fromkeys(candidates):
        payload = await try_get_json(client, url, retries=1, read_timeout=30.0)
        if not isinstance(payload, dict):
            continue
        if "ept" not in payload and "hierarchyType" not in payload:
            continue
        srs = payload.get("srs") or {}
        return {
            "ept_url": url,
            "srs": srs.get("authority"),
            "horizontal": srs.get("horizontal"),
            "vertical": srs.get("vertical"),
            "points": payload.get("points"),
            "span": payload.get("span"),
            "bounds": payload.get("bounds"),
        }
    return None


async def cmd_inventory(client: httpx.AsyncClient, crops: list[Crop], *, force: bool) -> JsonDict:
    path = AUDIT_DIR / "inventory.json"
    inventory: JsonDict = read_json(path, {}) or {}

    async def inspect(crop: Crop) -> tuple[str, JsonDict] | None:
        if crop.name in inventory and not force:
            print(f"inventory: {crop.name} cached")
            return None
        buffered = crop.buffered_deg
        projects, ql_url = await layer8_projects(client, buffered)
        tiles, tnm_url = await tnm_tiles(client, buffered)
        for item in tiles:
            item["project"] = item_project(item)
        chosen = selected_project(projects, tiles)
        selected_tiles = (
            [item for item in tiles if item.get("project") == chosen["project"]]
            if chosen is not None
            else []
        )
        coverage, missing = tile_union_covers(selected_tiles, buffered)
        bytes_total = sum(int(item.get("sizeInBytes") or 0) for item in selected_tiles)
        ept = await probe_ept(client, chosen) if chosen is not None else None
        if not projects and not tiles:
            status = "no_lpc_coverage"
        elif chosen is None:
            status = "projects_without_laz_tiles"
        elif "1" not in str(chosen.get("ql", "")) and "2" in str(chosen.get("ql", "")):
            status = "ql2_only"
        else:
            status = "ql1"
        if chosen is not None and coverage < 0.999:
            status += "_partial_tile_coverage"
        print(
            f"inventory: {crop.name} -> {status} "
            f"{(chosen or {}).get('project', '-')} {(chosen or {}).get('ql', '-')} "
            f"tiles={len(selected_tiles)} {bytes_total / 1e6:.0f} MB"
        )
        return crop.name, {
            "aoi": crop.name,
            "annotation_extent_wgs84": list(crop.extent_deg),
            "buffered_extent_wgs84": list(buffered),
            "buffer_m": BUFFER_M,
            "status": status,
            "projects": projects,
            "selected_project": chosen,
            "ql": (chosen or {}).get("ql", ""),
            "dem_gsd_m": (chosen or {}).get("dem_gsd_meters"),
            "acquisition": {
                "start": _epoch_ms((chosen or {}).get("collect_start")),
                "end": _epoch_ms((chosen or {}).get("collect_end")),
                "published": _epoch_ms((chosen or {}).get("lpc_pub_date")),
            },
            "tile_coverage_fraction": round(coverage, 4),
            "missing_sample_points": missing,
            "tiles": [
                {
                    "title": item.get("title"),
                    "filename": (item.get("downloadURL") or "").rsplit("/", 1)[-1],
                    "url": item.get("downloadURL"),
                    "size_bytes": item.get("sizeInBytes"),
                    "publication_date": item.get("publicationDate"),
                    "bounding_box": item.get("boundingBox"),
                    "project": item.get("project"),
                    "format": item.get("format"),
                }
                for item in selected_tiles
            ],
            "all_tnm_tiles": [
                {
                    "title": item.get("title"),
                    "project": item.get("project"),
                    "filename": (item.get("downloadURL") or "").rsplit("/", 1)[-1],
                    "size_bytes": item.get("sizeInBytes"),
                }
                for item in tiles
            ],
            "selected_bytes": bytes_total,
            "workunit": (chosen or {}).get("workunit"),
            "ept": ept,
            "access": "ept" if ept is not None else ("laz_tiles" if selected_tiles else "none"),
            "queries": {"quality_level_index": ql_url, "tnm_products": tnm_url},
            "queried_at": now(),
        }

    entries = await gather_limited(crops, inspect, limit=INVENTORY_CONCURRENCY)
    for entry in entries:
        if entry is not None:
            inventory[entry[0]] = entry[1]
    write_json(path, inventory)
    _write_inventory_csv(inventory)
    return inventory


def _epoch_ms(value: object) -> str:
    if not value:
        return ""
    try:
        return datetime.fromtimestamp(int(value) / 1000.0, tz=UTC).strftime("%Y-%m-%d")  # ty: ignore[invalid-argument-type] -- JSON epoch may be int or numeric string
    except TypeError, ValueError, OSError:
        return ""


def _write_inventory_csv(inventory: JsonDict) -> None:
    path = AUDIT_DIR / "inventory.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "aoi",
        "status",
        "ql",
        "project",
        "spec",
        "p_method",
        "dem_gsd_m",
        "collect_start",
        "collect_end",
        "published",
        "n_tiles",
        "selected_MB",
        "tile_coverage_fraction",
        "buffered_extent_wgs84",
        "tile_filenames",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, entry in sorted(inventory.items()):
            project = entry.get("selected_project") or {}
            writer.writerow(
                {
                    "aoi": name,
                    "status": entry.get("status"),
                    "ql": entry.get("ql"),
                    "project": project.get("project", ""),
                    "spec": project.get("spec", ""),
                    "p_method": project.get("p_method", ""),
                    "dem_gsd_m": entry.get("dem_gsd_m") or "",
                    "collect_start": entry.get("acquisition", {}).get("start", ""),
                    "collect_end": entry.get("acquisition", {}).get("end", ""),
                    "published": entry.get("acquisition", {}).get("published", ""),
                    "n_tiles": len(entry.get("tiles", [])),
                    "selected_MB": round((entry.get("selected_bytes") or 0) / 1e6, 1),
                    "tile_coverage_fraction": entry.get("tile_coverage_fraction"),
                    "buffered_extent_wgs84": ",".join(
                        f"{v:.6f}" for v in entry.get("buffered_extent_wgs84", [])
                    ),
                    "tile_filenames": ";".join(t["filename"] for t in entry.get("tiles", [])),
                }
            )


# ------------------------------------------------------------------------ fetch


def _free_bytes() -> int:
    usage = shutil.disk_usage(ROOT)
    return usage.free


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


async def _download(
    client: httpx.AsyncClient, url: str, dest: Path, expected: int | None, retries: int = 6
) -> JsonDict:
    result = await download(client, url, dest, expected_size=expected, retries=retries)
    return {"bytes": result.size, "sha256": result.sha256, "resumed": result.resumed}


def transform_extent(
    bounds_deg: tuple[float, float, float, float], dst_crs: str
) -> tuple[float, float, float, float]:
    tr = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    west, south, east, north = bounds_deg
    xs, ys = [], []
    for lon, lat in ((west, south), (west, north), (east, south), (east, north)):
        x, y = tr.transform(lon, lat)
        xs.append(x)
        ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))


async def _fetch_ept_subset(crop: Crop, entry: JsonDict, dest: Path) -> JsonDict:
    """Materialise the AOI+100 m point subset from the 3DEP EPT mirror."""
    ept = entry["ept"]
    x0, y0, x1, y1 = transform_extent(crop.buffered_deg, "EPSG:3857")
    pipeline = [
        {
            "type": "readers.ept",
            "filename": ept["ept_url"],
            "bounds": f"([{x0}, {x1}], [{y0}, {y1}])",
        },
        {"type": "filters.reprojection", "out_srs": METRIC_CRS},
        {"type": "filters.stats", "dimensions": "Classification", "enumerate": "Classification"},
        {
            "type": "writers.las",
            "filename": str(dest),
            "forward": "all",
            "minor_version": 4,
            "compression": "laszip",
        },
    ]
    await asyncio.to_thread(dest.parent.mkdir, parents=True, exist_ok=True)
    metadata_path = dest.with_suffix(".metadata.json")
    try:
        await asyncio.to_thread(_run_pdal, pipeline, metadata_path)
    except RuntimeError:
        # Some PDAL builds lack LASzip; fall back to an uncompressed LAS.
        pipeline[-1] = {**pipeline[-1], "filename": dest.with_suffix(".las"), "compression": "none"}
        dest = dest.with_suffix(".las")
        await asyncio.to_thread(_run_pdal, pipeline, metadata_path)
    counts, points = await asyncio.to_thread(point_class_counts, [dest])
    return {
        "dest": dest,
        "bytes": (await asyncio.to_thread(dest.stat)).st_size,
        "sha256": await sha256_path(dest),
        "points": points,
        "class_counts": counts,
        "source": "AWS Open Data USGS 3DEP EPT subset",
        "ept_url": ept["ept_url"],
        "source_horizontal_crs": ept.get("horizontal"),
        "source_vertical": ept.get("vertical"),
        "extraction_bounds_3857": [x0, y0, x1, y1],
    }


async def cmd_fetch(
    client: httpx.AsyncClient,
    crops: list[Crop],
    *,
    force: bool,
    keep_raw: bool,
    workers: int = 1,
    prune: bool = True,
) -> JsonDict:
    inventory: JsonDict = read_json(AUDIT_DIR / "inventory.json", {}) or {}
    manifest_path = AUDIT_DIR / "manifest.json"
    manifest: JsonDict = (
        read_json(manifest_path, {"tiles": {}, "resources": {}, "updated_at": None}) or {}
    )
    manifest.setdefault("tiles", {})
    manifest.setdefault("resources", {})
    manifest.setdefault("updated_at", None)
    raw_index_path = AUDIT_DIR / "raw_index.json"
    raw_index: JsonDict = read_json(raw_index_path, {}) or {}

    planned = 0
    for crop in crops:
        entry = inventory.get(crop.name)
        if not entry:
            msg = f"run inventory first for {crop.name}"
            raise SystemExit(msg)
        if entry.get("ept"):
            if crop.name not in raw_index:
                planned += 120_000_000  # measured EPT subsets are far smaller
            continue
        for tile in entry.get("tiles", []):
            known = manifest["tiles"].get(tile["filename"])
            if not (known and known.get("status") == "complete"):
                planned += int(tile.get("size_bytes") or 0)
    existing = await asyncio.to_thread(_dir_bytes, RAW_DIR) + await asyncio.to_thread(
        _dir_bytes, LIDAR_DIR
    )
    projected = existing + planned
    print(f"fetch: existing lidar dirs {existing / 1e9:.2f} GB, planned +{planned / 1e9:.2f} GB")
    if projected > MAX_TOTAL_BYTES:
        msg = f"refusing: projected {projected / 1e9:.2f} GB > cap {MAX_TOTAL_BYTES / 1e9:.1f} GB"
        raise SystemExit(msg)
    if await asyncio.to_thread(_free_bytes) - planned < 5_000_000_000:
        msg = "refusing: less than 5 GB would remain free after download"
        raise SystemExit(msg)

    # EPT subsets first: one spatial query per AOI, a few seconds each.
    for crop in crops:
        entry = inventory[crop.name]
        if not entry.get("ept"):
            continue
        project = (entry.get("selected_project") or {}).get("project") or "unknown"
        known = raw_index.get(crop.name)
        known_path = ROOT / known["files"][0]["path"] if known else None
        if known_path is not None and not force and await asyncio.to_thread(known_path.is_file):
            print(f"fetch: {crop.name} EPT subset present")
            continue
        dest = RAW_DIR / project / f"{crop.name}_aoi_ept.laz"
        print(f"fetch: {crop.name} EPT subset from {entry['ept']['ept_url']}")
        result = await _fetch_ept_subset(crop, entry, dest)
        raw_index[crop.name] = {
            "access": "ept",
            "project": project,
            "ql": entry.get("ql"),
            "files": [
                {
                    "path": str(result["dest"].relative_to(ROOT)),
                    "sha256": result["sha256"],
                    "bytes": result["bytes"],
                    "source": result["ept_url"],
                }
            ],
            "points": result["points"],
            "class_counts": result["class_counts"],
            "source_horizontal_crs": result["source_horizontal_crs"],
            "source_vertical": result["source_vertical"],
            "extraction_bounds_3857": result["extraction_bounds_3857"],
            "created_at": now(),
        }
        manifest["resources"][result["ept_url"]] = {
            "provider": PROVIDER,
            "license": LICENSE,
            "license_url": LICENSE_URL,
            "points_in_project": entry["ept"].get("points"),
            "span": entry["ept"].get("span"),
            "source_horizontal_crs": result["source_horizontal_crs"],
            "vertical": result["source_vertical"],
            "subset_sha256": result["sha256"],
            "subset_bytes": result["bytes"],
            "fetched_at": now(),
        }
        write_json(raw_index_path, raw_index)
        write_json(manifest_path, {**manifest, "updated_at": now()})
        print(
            f"fetch: {crop.name} EPT subset {result['bytes'] / 1e6:.1f} MB "
            f"{result['points']} points"
        )

    # Gather LAZ tile work across all requested crops, then download concurrently.
    tile_specs: dict[str, list[JsonDict]] = {}
    tasks: list[JsonDict] = []
    for crop in crops:
        entry = inventory[crop.name]
        if entry.get("ept"):
            continue
        if not entry.get("tiles"):
            print(f"fetch: {crop.name} skipped ({entry.get('status')})")
            continue
        project = (entry.get("selected_project") or {}).get("project") or "unknown"
        specs = []
        for tile in entry.get("tiles", []):
            key = tile["filename"]
            expected = int(tile.get("size_bytes") or 0) or None
            if expected is not None and expected > MAX_TILE_BYTES:
                msg = f"refusing oversized tile {key}: {expected} bytes"
                raise SystemExit(msg)
            dest = RAW_DIR / project / key
            spec = {
                "crop": crop.name,
                "ql": entry.get("ql"),
                "project": project,
                "tile": tile,
                "dest": dest,
                "expected": expected,
            }
            known = manifest["tiles"].get(key, {})
            if not force and await asyncio.to_thread(dest.is_file):
                if known.get("status") != "complete" or not known.get("sha256"):
                    known.update(
                        {
                            "bytes": (await asyncio.to_thread(dest.stat)).st_size,
                            "sha256": await sha256_path(dest),
                            "status": "complete",
                            "url": tile["url"],
                            "project": project,
                            "ql": entry.get("ql"),
                            "downloaded_at": now(),
                        }
                    )
                    manifest["tiles"][key] = known
                print(f"fetch: {key} present")
            else:
                tasks.append(spec)
            specs.append(spec)
        tile_specs[crop.name] = specs

    if tasks:
        print(f"fetch: downloading {len(tasks)} tiles, {max(1, workers)} connection(s)")

        async def download_one(
            spec: JsonDict,
        ) -> tuple[JsonDict, JsonDict | None, Exception | None]:
            try:
                result = await _download(
                    client, spec["tile"]["url"], spec["dest"], spec["expected"]
                )
            except Exception as exc:  # ruff: ignore[blind-except] - one tile must not kill the run
                return spec, None, exc
            return spec, result, None

        failures: list[str] = []
        outcomes = await gather_limited(tasks, download_one, limit=max(1, workers))
        for spec, result, error in outcomes:
            if error is not None:
                failures.append(str(error))
                print(f"fetch: tile failed: {error}")
                continue
            if result is None:
                continue
            key = spec["tile"]["filename"]
            manifest["tiles"][key] = {
                "url": spec["tile"]["url"],
                "project": spec["project"],
                "ql": spec["ql"],
                "bytes": result["bytes"],
                "sha256": result["sha256"],
                "status": "complete",
                "resumed": result["resumed"],
                "downloaded_at": now(),
                "used_by": [spec["crop"]],
                "provider": PROVIDER,
                "license": LICENSE,
                "license_url": LICENSE_URL,
            }
            write_json(manifest_path, {**manifest, "updated_at": now()})
            print(f"fetch: {key} done {result['bytes'] / 1e6:.0f} MB")
        if failures:
            print(f"fetch: {len(failures)} tile(s) failed; re-run to resume")

    for crop_name, specs in tile_specs.items():
        if any(not manifest["tiles"].get(s["tile"]["filename"], {}).get("sha256") for s in specs):
            print(f"fetch: {crop_name} incomplete; re-run fetch to finish")
            continue
        files = []
        spec: JsonDict = {}
        for spec in specs:
            key = spec["tile"]["filename"]
            record = manifest["tiles"].get(key, {})
            if not record.get("sha256"):
                msg = f"missing manifest entry for {key}"
                raise RuntimeError(msg)
            record.setdefault("used_by", [])
            if crop_name not in record["used_by"]:
                record["used_by"].append(crop_name)
            manifest["tiles"][key] = record
            files.append(
                {
                    "path": str(spec["dest"].relative_to(ROOT)),
                    "sha256": record["sha256"],
                    "bytes": (await asyncio.to_thread(spec["dest"].stat)).st_size,
                    "source": spec["tile"]["url"],
                }
            )
        entry = inventory[crop_name]
        raw_index[crop_name] = {
            "access": "laz_tiles",
            "project": spec["project"],
            "ql": entry.get("ql"),
            "files": files,
            "created_at": now(),
        }
        write_json(raw_index_path, raw_index)

    manifest["updated_at"] = now()
    write_json(manifest_path, manifest)
    write_json(raw_index_path, raw_index)
    if keep_raw:
        print("fetch: raw tiles kept (--keep-raw)")
        return manifest
    if not prune:
        print("fetch: raw pruning deferred until terrain QA")
        return manifest

    # Delete raw point clouds for projects whose crops all have terrain QA recorded.
    terrain = read_json(AUDIT_DIR / "terrain.json", {}) or {}
    raw_index = read_json(raw_index_path, {}) or {}
    removed = await asyncio.to_thread(_prune_raw, terrain, raw_index)
    if removed:
        print(f"fetch: removed {removed / 1e9:.2f} GB of raw point clouds after QA")
    return manifest


def _prune_raw(terrain: JsonDict, raw_index: JsonDict) -> int:
    """Delete raw point clouds for projects whose crops all have terrain QA recorded."""
    project_crops: dict[str, set[str]] = {}
    for name, record in raw_index.items():
        project = record.get("project")
        if project:
            project_crops.setdefault(project, set()).add(name)
    done_projects = {
        project
        for project, names in project_crops.items()
        if all(terrain.get(name, {}).get("status") == "ok" for name in names)
    }
    removed = 0
    for project_dir in RAW_DIR.glob("*"):
        if project_dir.name not in done_projects:
            continue
        for tile_file in project_dir.glob("*"):
            removed += tile_file.stat().st_size
            tile_file.unlink()
        project_dir.rmdir()
    return removed


# ---------------------------------------------------------------------- terrain


def _pdal_json(pipeline: list[JsonDict]) -> str:
    return json.dumps({"pipeline": pipeline}, indent=1)


def _run_pdal(pipeline: list[JsonDict], metadata_out: Path) -> JsonDict:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as handle:
        handle.write(_pdal_json(pipeline))
        pipeline_path = Path(handle.name)
    pdal = shutil.which("pdal")
    if pdal is None:
        msg = "pdal not found on PATH"
        raise RuntimeError(msg)
    try:
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed pdal argv
            [pdal, "pipeline", str(pipeline_path), "--metadata", str(metadata_out)],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
        if result.returncode != 0:
            msg = f"pdal failed ({result.returncode}): {result.stderr[-3000:]}"
            raise RuntimeError(msg)
    finally:
        pipeline_path.unlink(missing_ok=True)
    return read_json(metadata_out, {}) or {}


def _count_pass(path: Path, bounds: str | None, klass: int | None) -> int:
    pipeline = [{"type": "readers.las", "filename": str(path)}]
    if bounds is not None:
        pipeline += [
            {"type": "filters.reprojection", "out_srs": METRIC_CRS},
            {"type": "filters.crop", "bounds": bounds},
        ]
    if klass is not None:
        pipeline.append({"type": "filters.range", "limits": f"Classification[{klass}:{klass}]"})
    pipeline += [
        {"type": "filters.stats", "dimensions": "Classification"},
        {"type": "writers.null"},
    ]
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        metadata_path = Path(handle.name)
    try:
        metadata = _run_pdal(pipeline, metadata_path)
    finally:
        metadata_path.unlink(missing_ok=True)
    for stage in metadata.get("stages", {}).values():
        for statistic in stage.get("statistic", []) if isinstance(stage, dict) else []:
            if statistic.get("name") == "Classification":
                return int(statistic.get("count", 0))
    return 0


def point_class_counts(paths: list[Path], bounds: str | None = None) -> tuple[dict[str, int], int]:
    """Ground class counts for the AOI (crop bounds), plus aggregated remainder."""
    per_class = dict.fromkeys((2, 8, 20), 0)
    total = 0
    for path in paths:
        total += _count_pass(path, bounds, None)
        for klass in per_class:
            per_class[klass] += _count_pass(path, bounds, klass)
    counts = {str(klass): count for klass, count in per_class.items() if count}
    remainder = total - sum(per_class.values())
    if remainder:
        counts["other"] = remainder
    return counts, total


def cmd_terrain(crops: list[Crop], *, force: bool, ground_classes: str) -> JsonDict:
    inventory: JsonDict = read_json(AUDIT_DIR / "inventory.json", {}) or {}
    qa_path = AUDIT_DIR / "terrain.json"
    qa_all: JsonDict = read_json(qa_path, {}) or {}
    raw_index: JsonDict = read_json(AUDIT_DIR / "raw_index.json", {}) or {}
    for crop in crops:
        entry = inventory.get(crop.name) or {}
        status = entry.get("status", "")
        raw = raw_index.get(crop.name) or {}
        if not raw.get("files"):
            reason = (
                f"no lidar source available ({status})"
                if not entry.get("tiles") and not entry.get("ept")
                else "raw point cloud not fetched"
            )
            qa_all[crop.name] = {
                "aoi": crop.name,
                "status": "skipped_no_source" if "no lidar" in reason else "skipped_not_fetched",
                "reason": reason,
                "inventory_status": status,
                "checked_at": now(),
            }
            write_json(qa_path, qa_all)
            print(f"terrain: {crop.name} skipped ({reason})")
            continue
        existing = qa_all.get(crop.name, {})
        if existing.get("status") == "ok" and not force:
            print(f"terrain: {crop.name} cached")
            continue

        project = raw["project"]
        tile_files = [ROOT / item["path"] for item in raw["files"]]
        missing = [str(path) for path in tile_files if not path.exists()]
        if missing:
            print(f"terrain: {crop.name} missing raw point clouds {missing}, run fetch")
            continue

        out_dir = LIDAR_DIR / crop.name
        out_dir.mkdir(parents=True, exist_ok=True)
        work = out_dir / "_work"
        work.mkdir(exist_ok=True)

        buffered_utm = project_extent(crop.buffered_deg)
        bx, by, bw, bh = snap_bounds(buffered_utm, MEASUREMENT_RES_M)
        display_utm = project_extent(crop.extent_deg)
        dx, dy, dw, dh = snap_bounds(display_utm, MEASUREMENT_RES_M)
        crop_bounds_str = (
            f"([{bx}, {bx + bw * MEASUREMENT_RES_M}], [{by}, {by + bh * MEASUREMENT_RES_M}])"
        )

        ql = entry.get("ql", "")
        area_m2 = bw * bh * MEASUREMENT_RES_M * MEASUREMENT_RES_M

        full_tif = work / "dem_0p5m_full.tif"
        preview_tif = work / "dem_0p25m_preview_full.tif"
        stats_meta = work / "pdal_metadata.json"

        classes = [int(c) for c in ground_classes.split("+") if c.strip()]
        las_readers = [{"type": "readers.las", "filename": str(path)} for path in tile_files]
        # 0.5 m DFM from the ground-classified returns.
        passes = [
            *las_readers,
            {"type": "filters.reprojection", "out_srs": METRIC_CRS},
            {
                "type": "filters.crop",
                "bounds": (
                    f"([{bx}, {bx + bw * MEASUREMENT_RES_M}], "
                    f"[{by}, {by + bh * MEASUREMENT_RES_M}])"
                ),
            },
            {
                "type": "filters.range",
                "limits": ",".join(f"Classification[{c}:{c}]" for c in classes),
            },
            {
                "type": "writers.gdal",
                "filename": str(full_tif),
                "resolution": MEASUREMENT_RES_M,
                "radius": 1.5,
                "power": IDW_POWER,
                "output_type": "idw",
                "origin_x": bx,
                "origin_y": by,
                "width": bw,
                "height": bh,
                "nodata": -9999.0,
                "data_type": "float32",
                "dimension": "Z",
                "window_size": 3,
                "gdaldriver": "GTiff",
                "gdalopts": "COMPRESS=DEFLATE,PREDICTOR=3,TILED=YES",
                "override_srs": METRIC_CRS,
            },
        ]
        print(f"terrain: {crop.name} {project} {ql} {len(tile_files)} files -> 0.5 m DFM")
        counts, total_points = point_class_counts(tile_files, crop_bounds_str)
        _run_pdal(passes, stats_meta)
        ground_points = sum(counts.get(str(c), 0) for c in classes)
        density = ground_points / area_m2 if area_m2 else 0.0
        nps = 1.0 / math.sqrt(density) if density > 0 else float("inf")

        with rasterio.open(full_tif) as ds:
            dem = ds.read(1).astype(np.float32)
            crs = str(ds.crs)
        dem[dem <= -9000] = np.nan
        valid_fraction = float(np.isfinite(dem).mean())
        row_off = round(
            (by + bh * MEASUREMENT_RES_M - (dy + dh * MEASUREMENT_RES_M)) / MEASUREMENT_RES_M
        )
        col_off = round((dx - bx) / MEASUREMENT_RES_M)
        core = dem[row_off : row_off + dh, col_off : col_off + dw]
        if core.shape != (dh, dw):
            msg = f"crop window {core.shape} != {(dh, dw)}"
            raise RuntimeError(msg)
        core_valid = float(np.isfinite(core).mean())
        # nodata inside AOI + 10 m
        pad = round(10.0 / MEASUREMENT_RES_M)
        inner = dem[
            max(row_off - pad, 0) : row_off + dh + pad,
            max(col_off - pad, 0) : col_off + dw + pad,
        ]
        aoi_padded_nodata = int(np.isnan(inner).sum())

        preview_enabled = density >= 6.0
        preview_reason = "" if preview_enabled else f"ground density {density:.2f} pts/m2 < 6"
        if preview_enabled:
            print(f"terrain: {crop.name} 0.25 m preview pass (density {density:.1f} pts/m2)")
            px, py, pw, ph = snap_bounds(buffered_utm, PREVIEW_RES_M)
            preview_pipeline = [
                *las_readers,
                {"type": "filters.reprojection", "out_srs": METRIC_CRS},
                {
                    "type": "filters.crop",
                    "bounds": (
                        f"([{px}, {px + pw * PREVIEW_RES_M}], [{py}, {py + ph * PREVIEW_RES_M}])"
                    ),
                },
                {
                    "type": "filters.range",
                    "limits": ",".join(f"Classification[{c}:{c}]" for c in classes),
                },
                {
                    "type": "writers.gdal",
                    "filename": str(preview_tif),
                    "resolution": PREVIEW_RES_M,
                    "radius": 0.8,
                    "power": IDW_POWER,
                    "output_type": "idw",
                    "origin_x": px,
                    "origin_y": py,
                    "width": pw,
                    "height": ph,
                    "nodata": -9999.0,
                    "data_type": "float32",
                    "dimension": "Z",
                    "window_size": 3,
                    "gdaldriver": "GTiff",
                    "gdalopts": "COMPRESS=DEFLATE,PREDICTOR=3,TILED=YES",
                    "override_srs": METRIC_CRS,
                },
            ]
            try:
                _run_pdal(preview_pipeline, work / "pdal_metadata_preview.json")
            except RuntimeError as exc:
                preview_enabled = False
                preview_reason = f"preview pass failed: {exc}"
        else:
            preview_tif.unlink(missing_ok=True)

        qa = {
            "aoi": crop.name,
            "status": "ok",
            "project": project,
            "ql": ql,
            "spec": (entry.get("selected_project") or {}).get("spec"),
            "p_method": (entry.get("selected_project") or {}).get("p_method"),
            "dem_gsd_m": entry.get("dem_gsd_m"),
            "ground_classes": classes,
            "ground_method": "class" + "+".join(str(c) for c in classes),
            "class_counts": counts,
            "total_points": total_points,
            "ground_points": ground_points,
            "area_m2": round(area_m2, 1),
            "ground_points_per_m2": round(density, 3),
            "nominal_point_spacing_m": round(nps, 3),
            "measurement_resolution_m": MEASUREMENT_RES_M,
            "preview_resolution_m": PREVIEW_RES_M if preview_enabled else None,
            "preview_enabled": preview_enabled,
            "preview_reason": preview_reason,
            "detail": "native"
            if (entry.get("dem_gsd_m") or 99) <= 0.5 + 1e-6
            else "interpolated_from_coarser",
            "valid_fraction_buffered": round(valid_fraction, 4),
            "valid_fraction_aoi": round(core_valid, 4),
            "nodata_pixels_aoi_plus_10m": aoi_padded_nodata,
            "dem_min_m": float(np.nanmin(dem)),
            "dem_max_m": float(np.nanmax(dem)),
            "crs": crs,
            "buffered_bounds_projected": [
                bx,
                by,
                bx + bw * MEASUREMENT_RES_M,
                by + bh * MEASUREMENT_RES_M,
            ],
            "display_bounds_projected": [
                dx,
                dy,
                dx + dw * MEASUREMENT_RES_M,
                dy + dh * MEASUREMENT_RES_M,
            ],
            "display_shape": [dh, dw],
            "grid_snap_max_m": MEASUREMENT_RES_M / 2,
            "idw_radius_m": 1.5,
            "idw_power": IDW_POWER,
            "tiles": [
                {
                    "filename": Path(item["path"]).name,
                    "sha256": item["sha256"],
                    "bytes": item["bytes"],
                    "source": item.get("source"),
                }
                for item in raw["files"]
            ],
            "access": raw.get("access"),
            "built_at": now(),
        }
        qa_all[crop.name] = qa
        write_json(qa_path, qa_all)
        print(
            f"terrain: {crop.name} ok valid={core_valid:.3f} nodata_aoi={aoi_padded_nodata} "
            f"nps={nps:.2f} m density={density:.2f}/m2"
        )
    return qa_all


# ----------------------------------------------------------------------- render


def _fill_nan(array: np.ndarray) -> np.ndarray:
    if np.isfinite(array).all():
        return array
    mask = ~np.isfinite(array)
    indices = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    # With return_distances=False and return_indices=True scipy always returns index arrays.
    return array[tuple(cast("tuple[np.ndarray, ...]", indices))]


def hillshade(
    dem: np.ndarray, res: float, azimuth: float, altitude: float, vert_exag: float
) -> np.ndarray:
    filled = _fill_nan(dem)
    gy, gx = np.gradient(filled * vert_exag, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    zenith = math.radians(90.0 - altitude)
    azim = math.radians(azimuth)
    shade = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(azim - aspect)
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def multi_hillshade(dem: np.ndarray, res: float) -> np.ndarray:
    layers = [
        hillshade(dem, res, az, HILLSHADE_ALTITUDE_DEG, HILLSHADE_VERT_EXAG)
        for az in HILLSHADE_AZIMUTHS
    ]
    return np.clip(np.mean(layers, axis=0), 0.0, 1.0).astype(np.float32)


def local_relief(dem: np.ndarray, res: float, sigma_m: float = LRM_SIGMA_M) -> np.ndarray:
    filled = _fill_nan(dem)
    sigma_px = max(sigma_m / res, 0.5)
    return (filled - ndimage.gaussian_filter(filled, sigma_px)).astype(np.float32)


def _lrm_display_limit(lrm: np.ndarray) -> float:
    """Per-crop symmetric display scale so a steep AOI does not saturate."""
    finite = np.abs(lrm[np.isfinite(lrm)])
    if finite.size == 0:
        return LRM_CLIP_M
    return float(min(1.5, max(0.4, np.percentile(finite, 95))))


def _stretch_png(
    array: np.ndarray,
    path: Path,
    size: int = 1024,
    low: float = 2.0,
    high: float = 98.0,
    limits: tuple[float, float] | None = None,
) -> None:
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        msg = f"all-nodata render for {path}"
        raise RuntimeError(msg)
    if limits is None:
        lo, hi = np.percentile(finite, [low, high])
    else:
        lo, hi = limits
    norm = np.clip((array - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    norm = np.where(np.isfinite(array), norm, 0.0)
    image = Image.fromarray((norm * 255.0).astype(np.uint8))
    image.resize((size, size), Image.Resampling.BILINEAR).save(path)


def _write_raster(
    path: Path, array: np.ndarray, transform: Affine, crs: str, dtype: str, nodata: float | None
) -> None:
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "predictor": 3 if dtype == "float32" else 1,
        "tiled": True,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(array.astype(dtype), 1)


def cmd_render(crops: list[Crop], *, force: bool) -> JsonDict:
    qa_all: JsonDict = read_json(AUDIT_DIR / "terrain.json", {}) or {}
    rendered: JsonDict = {}
    for crop in crops:
        qa = qa_all.get(crop.name, {})
        if qa.get("status") != "ok":
            print(f"render: {crop.name} skipped ({qa.get('status', 'no terrain')})")
            continue
        out_dir = LIDAR_DIR / crop.name
        meta_path = out_dir / "meta.json"
        if meta_path.exists() and not force:
            print(f"render: {crop.name} cached")
            rendered[crop.name] = read_json(meta_path, {})
            continue
        work = out_dir / "_work"
        full_tif = work / "dem_0p5m_full.tif"
        preview_tif = work / "dem_0p25m_preview_full.tif"
        dx, dy, dx2, dy2 = qa["display_bounds_projected"]
        res = MEASUREMENT_RES_M
        dw = round((dx2 - dx) / res)
        dh = round((dy2 - dy) / res)

        with rasterio.open(full_tif) as ds:
            fx0, fy0 = ds.bounds.left, ds.bounds.bottom
            col_off = round((dx - fx0) / res)
            row_off = round((fy0 + ds.height * res - (dy + dh * res)) / res)
            full_dem = ds.read(1).astype(np.float32)
        full_dem[full_dem <= -9000] = np.nan
        full_shade = multi_hillshade(full_dem, res)
        full_lrm = local_relief(full_dem, res, LRM_SIGMA_M)
        window = np.s_[row_off : row_off + dh, col_off : col_off + dw]
        dem = full_dem[window]
        shade = full_shade[window]
        lrm = np.where(np.isfinite(dem), full_lrm[window], np.nan)
        transform = Affine(res, 0.0, dx, 0.0, -res, dy + dh * res)
        lrm_limit = _lrm_display_limit(lrm)

        _write_raster(out_dir / "dem_0p5m.tif", dem, transform, METRIC_CRS, "float32", -9999.0)
        _write_raster(
            out_dir / "hillshade_multi_0p5m.tif",
            (shade * 255.0).round().astype(np.uint8),
            transform,
            METRIC_CRS,
            "uint8",
            None,
        )
        _write_raster(
            out_dir / "hillshade_az315_0p5m.tif",
            (
                hillshade(full_dem, res, 315, HILLSHADE_ALTITUDE_DEG, HILLSHADE_VERT_EXAG)[window]
                * 255.0
            )
            .round()
            .astype(np.uint8),
            transform,
            METRIC_CRS,
            "uint8",
            None,
        )
        _write_raster(out_dir / "lrm_0p5m.tif", lrm, transform, METRIC_CRS, "float32", np.nan)
        _stretch_png(dem, out_dir / "dem_0p5m.png")
        _stretch_png(shade, out_dir / "hillshade_multi_0p5m.png", low=1.0, high=99.0)
        _stretch_png(
            lrm,
            out_dir / "lrm_0p5m.png",
            limits=(-lrm_limit, lrm_limit),
        )

        files = {
            "dem_0p5m.tif": out_dir / "dem_0p5m.tif",
            "dem_0p5m.png": out_dir / "dem_0p5m.png",
            "hillshade_multi_0p5m.tif": out_dir / "hillshade_multi_0p5m.tif",
            "hillshade_multi_0p5m.png": out_dir / "hillshade_multi_0p5m.png",
            "hillshade_az315_0p5m.tif": out_dir / "hillshade_az315_0p5m.tif",
            "lrm_0p5m.tif": out_dir / "lrm_0p5m.tif",
            "lrm_0p5m.png": out_dir / "lrm_0p5m.png",
        }

        preview_meta: JsonDict = {"enabled": False, "reason": qa.get("preview_reason", "")}
        if qa.get("preview_enabled") and preview_tif.exists():
            pres = PREVIEW_RES_M
            _px, _py, _px2, _py2 = qa["buffered_bounds_projected"]
            # display extent on the 0.25 m grid
            pdx = math.floor(dx / pres) * pres
            pdy = math.floor(dy / pres) * pres
            pdw = round((dx2 - pdx) / pres)
            pdh = round((dy2 - pdy) / pres)
            with rasterio.open(preview_tif) as ds:
                fx0, fy0 = ds.bounds.left, ds.bounds.bottom
                c_off = round((pdx - fx0) / pres)
                r_off = round((fy0 + ds.height * pres - (pdy + pdh * pres)) / pres)
                full_pdem = ds.read(1).astype(np.float32)
            full_pdem[full_pdem <= -9000] = np.nan
            p_full_shade = multi_hillshade(full_pdem, pres)
            p_full_lrm = local_relief(full_pdem, pres, LRM_SIGMA_M)
            pwindow = np.s_[r_off : r_off + pdh, c_off : c_off + pdw]
            pdem = full_pdem[pwindow]
            ptransform = Affine(pres, 0.0, pdx, 0.0, -pres, pdy + pdh * pres)
            pshade = p_full_shade[pwindow]
            plrm = np.where(np.isfinite(pdem), p_full_lrm[pwindow], np.nan)
            plrm_limit = _lrm_display_limit(plrm)
            _write_raster(
                out_dir / "dem_0p25m_preview.tif", pdem, ptransform, METRIC_CRS, "float32", -9999.0
            )
            _write_raster(
                out_dir / "hillshade_multi_0p25m_preview.tif",
                (pshade * 255.0).round().astype(np.uint8),
                ptransform,
                METRIC_CRS,
                "uint8",
                None,
            )
            _write_raster(
                out_dir / "lrm_0p25m_preview.tif", plrm, ptransform, METRIC_CRS, "float32", np.nan
            )
            _stretch_png(pdem, out_dir / "dem_0p25m_preview.png")
            _stretch_png(pshade, out_dir / "hillshade_multi_0p25m_preview.png", low=1.0, high=99.0)
            _stretch_png(
                plrm,
                out_dir / "lrm_0p25m_preview.png",
                limits=(-plrm_limit, plrm_limit),
            )
            preview_meta = {
                "enabled": True,
                "resolution_m": pres,
                "label": "preview_only_not_a_measurement",
                "valid_fraction": round(float(np.isfinite(pdem).mean()), 4),
            }
            files.update(
                {
                    "dem_0p25m_preview.tif": out_dir / "dem_0p25m_preview.tif",
                    "dem_0p25m_preview.png": out_dir / "dem_0p25m_preview.png",
                    "hillshade_multi_0p25m_preview.tif": out_dir
                    / "hillshade_multi_0p25m_preview.tif",
                    "hillshade_multi_0p25m_preview.png": out_dir
                    / "hillshade_multi_0p25m_preview.png",
                    "lrm_0p25m_preview.tif": out_dir / "lrm_0p25m_preview.tif",
                    "lrm_0p25m_preview.png": out_dir / "lrm_0p25m_preview.png",
                }
            )

        inventory = read_json(AUDIT_DIR / "inventory.json", {}) or {}
        entry = inventory.get(crop.name, {})
        project = qa.get("project")
        file_meta: dict[str, dict[str, int | str]] = {
            name: {"bytes": path.stat().st_size} for name, path in files.items() if path.exists()
        }
        for name, path in files.items():
            if path.exists():
                file_meta[name]["sha256"] = sha256_file(path)
        meta: JsonDict = {
            "crop": crop.name,
            "generated_at": now(),
            "source": {
                "provider": PROVIDER,
                "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
                "project": project,
                "quality_level": qa.get("ql"),
                "specification": qa.get("spec"),
                "point_method": qa.get("p_method"),
                "dem_gsd_m": qa.get("dem_gsd_m"),
                "acquisition_start": entry.get("acquisition", {}).get("start"),
                "acquisition_end": entry.get("acquisition", {}).get("end"),
                "published": entry.get("acquisition", {}).get("published"),
                "lpc_project_url": (entry.get("selected_project") or {}).get("lpc_link"),
                "license": LICENSE,
                "license_url": LICENSE_URL,
                "license_note": "USGS 3DEP data are U.S. Government works, public domain.",
                "access_channel": (read_json(AUDIT_DIR / "raw_index.json", {}) or {})
                .get(crop.name, {})
                .get("access"),
                "ept_url": (entry.get("ept") or {}).get("ept_url"),
                "source_horizontal_crs": (
                    "EPSG:3857 (EPT native) reprojected to EPSG:26912"
                    if (entry.get("ept"))
                    else "UTM 12N metres in LAS header, reprojected to EPSG:26912"
                ),
                "vertical_datum": (entry.get("ept") or {}).get("vertical")
                or (
                    "NAVD88 height (not asserted by EPT srs; checked against the "
                    "3DEP 1 m DEM in compare.json)"
                ),
            },
            "tiles": qa.get("tiles", []),
            "annotation_extent_wgs84": list(crop.extent_deg),
            "buffered_extent_wgs84": list(crop.buffered_deg),
            "crs": METRIC_CRS,
            "bounds_projected": [dx, dy, dx2, dy2],
            "buffered_bounds_projected": qa.get("buffered_bounds_projected"),
            "extent_shift_from_annotation_m": round(
                math.hypot(
                    (dx + dx2) / 2
                    - (project_extent(crop.extent_deg)[0] + project_extent(crop.extent_deg)[2]) / 2,
                    (dy + dy2) / 2
                    - (project_extent(crop.extent_deg)[1] + project_extent(crop.extent_deg)[3]) / 2,
                ),
                3,
            ),
            "grid": {
                "measurement_resolution_m": MEASUREMENT_RES_M,
                "preview_resolution_m": PREVIEW_RES_M,
                "shape": [dh, dw],
                "native_pixel_count": dw * dh,
                "display_png_px": 1024,
                "display_upsample_factor": round(1024 / max(dw, 1), 2),
            },
            "point_stats": {
                "class_counts": qa.get("class_counts"),
                "ground_classes": qa.get("ground_classes"),
                "ground_method": qa.get("ground_method"),
                "total_points": qa.get("total_points"),
                "ground_points": qa.get("ground_points"),
                "ground_points_per_m2": qa.get("ground_points_per_m2"),
                "nominal_point_spacing_m": qa.get("nominal_point_spacing_m"),
            },
            "detail": qa.get("detail"),
            "quality": {
                "valid_fraction_aoi": qa.get("valid_fraction_aoi"),
                "valid_fraction_buffered": qa.get("valid_fraction_buffered"),
                "nodata_pixels_aoi_plus_10m": qa.get("nodata_pixels_aoi_plus_10m"),
                "dem_min_m": qa.get("dem_min_m"),
                "dem_max_m": qa.get("dem_max_m"),
            },
            "params": {
                "interpolation": "PDAL writers.gdal IDW",
                "idw_radius_m": qa.get("idw_radius_m"),
                "idw_power": qa.get("idw_power"),
                "hillshade_azimuths": list(HILLSHADE_AZIMUTHS),
                "hillshade_altitude_deg": HILLSHADE_ALTITUDE_DEG,
                "hillshade_vert_exag": HILLSHADE_VERT_EXAG,
                "lrm_sigma_m": LRM_SIGMA_M,
                "lrm_geotiff": "unclipped residual in metres",
                "lrm_png_limit_m": round(lrm_limit, 3),
                "lrm_png_limit_rule": "symmetric p95(|lrm|) clamped to [0.4, 1.5] m (display only)",
            },
            "preview": preview_meta,
            "files": file_meta,
        }
        write_json(meta_path, meta)
        rendered[crop.name] = meta
        print(f"render: {crop.name} ok {dw}x{dh} native px, {len(files)} files")
    return rendered


# ---------------------------------------------------------------------- compare


def _laplacian_var(image: np.ndarray) -> float:
    lap = ndimage.laplace(image.astype(np.float64))
    return float(lap.var())


def _load_gray(path: Path, size: int = 1024) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L")
        if gray.size != (size, size):
            gray = gray.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)


def _decode_dem(data: bytes) -> tuple[np.ndarray, str]:
    with rasterio.open(io.BytesIO(data)) as ds:
        array = ds.read(1).astype(np.float32)
        crs = str(ds.crs)
        nodata = ds.nodata
    if nodata is not None:
        array = np.where(array == nodata, np.nan, array)
    array[array <= -9000] = np.nan
    return array, crs


async def _fetch_3dep_1m(
    client: httpx.AsyncClient, crop: Crop, size: int
) -> tuple[np.ndarray, str]:
    """Native 1 m 3DEP DEM for the crop extent (fair A/B baseline)."""
    west, south, east, north = crop.extent_deg
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326",
        "imageSR": "26912",
        "size": f"{size},{size}",
        "format": "tiff",
        "pixelType": "F32",
        "f": "image",
    }
    data, _ = await get_bytes(
        client,
        "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage",
        params=params,
        retries=3,
        read_timeout=180.0,
    )
    return await asyncio.to_thread(_decode_dem, data)


def _roughness_band(array: np.ndarray, sigma_px: float) -> float:
    filled = _fill_nan(array)
    return float(np.nanstd(filled - ndimage.gaussian_filter(filled, sigma_px)))


def _write_ab_panel(panels: list[tuple[str, Path]], out: Path, tile: int = 512) -> None:
    from PIL import ImageDraw

    canvas = Image.new("RGB", (tile * len(panels), tile + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, path) in enumerate(panels):
        draw.text((index * tile + 6, 6), label, fill="black")
        if path.exists():
            with Image.open(path) as image:
                gray = image.convert("L").resize((tile, tile), Image.Resampling.BILINEAR)
            canvas.paste(gray.convert("RGB"), (index * tile, 24))
    canvas.save(out)


async def cmd_compare(
    client: httpx.AsyncClient, crops: list[Crop], *, force: bool = False
) -> JsonDict:
    qa_all: JsonDict = read_json(AUDIT_DIR / "terrain.json", {}) or {}
    results: JsonDict = read_json(AUDIT_DIR / "compare.json", {}) or {}
    for crop in crops:
        if crop.name in results and not force:
            print(f"compare: {crop.name} cached")
            continue
        qa = qa_all.get(crop.name, {})
        if qa.get("status") != "ok":
            results[crop.name] = {
                "status": qa.get("status", "no terrain"),
                "reason": qa.get("reason"),
            }
            continue
        new_dir = LIDAR_DIR / crop.name
        existing_png = EXISTING_CROPS / f"{crop.name}.png"
        entry: JsonDict = {"status": "ok"}
        entry["resolution"] = {
            "existing_source_dem_m": 1.0,
            "existing_png_effective_m_per_px": round(2 * crop.half_m / 1024.0, 4),
            "existing_native_samples_across": round(2 * crop.half_m / 1.0),
            "new_measurement_m": MEASUREMENT_RES_M,
            "new_preview_m": PREVIEW_RES_M if qa.get("preview_enabled") else None,
            "new_native_pixels": qa.get("display_shape", [0, 0])[0]
            * qa.get("display_shape", [0, 0])[1],
            "new_native_samples_across": qa.get("display_shape", [0, 0])[1],
            "nominal_point_spacing_m": qa.get("nominal_point_spacing_m"),
            "detail": qa.get("detail"),
        }
        if existing_png.exists():
            old = _load_gray(existing_png)
            new_lrm_png = new_dir / "lrm_0p5m.png"
            new_hs_png = new_dir / "hillshade_multi_0p5m.png"
            old_c = _laplacian_var(old[256:768, 256:768])
            entry["sharpness"] = {
                "metric": "variance of Laplacian on 8-bit display images (2-98% stretch)",
                "existing_lrm_full_png": _laplacian_var(old),
                "existing_lrm_center512": old_c,
            }
            if new_lrm_png.exists():
                new = _load_gray(new_lrm_png)
                entry["sharpness"].update(
                    {
                        "new_lrm_full_png": _laplacian_var(new),
                        "new_lrm_center512": _laplacian_var(new[256:768, 256:768]),
                        "ratio_center512_new_over_existing": round(
                            _laplacian_var(new[256:768, 256:768]) / max(old_c, 1e-9), 3
                        ),
                    }
                )
            if new_hs_png.exists():
                entry["sharpness"]["new_multi_hillshade_full_png"] = _laplacian_var(
                    _load_gray(new_hs_png)
                )
        else:
            entry["sharpness"] = {"status": "existing crop missing"}
        # physical roughness: std of residual after 3 m high-pass on the new 0.5 m DEM
        dem_path = new_dir / "dem_0p5m.tif"
        dem: np.ndarray | None = None
        if dem_path.exists():
            with rasterio.open(dem_path) as ds:
                dem = ds.read(1).astype(np.float32)
                dem[dem <= -9000] = np.nan
            filled = _fill_nan(dem)
            residual = filled - ndimage.gaussian_filter(
                filled, ROUGHNESS_SIGMA_M / MEASUREMENT_RES_M
            )
            entry["physical"] = {
                "dem_valid_fraction": round(float(np.isfinite(dem).mean()), 4),
                "highpass_5m_std_m": round(float(np.nanstd(residual)), 4),
                "highpass_5m_p95_abs_m": round(float(np.nanpercentile(np.abs(residual), 95)), 4),
                "hi_freq_0p5_to_1m_std_m": round(_roughness_band(dem, 1.0 / MEASUREMENT_RES_M), 4),
            }

        # Fair A/B: rebuild a proper 1 m DEM LRM (sigma in metres, native grid) and
        # compare elevation and detail bands, not display-noise variance.
        size_1m = max(round(2 * crop.half_m), 16)
        try:
            ref, ref_crs = await _fetch_3dep_1m(client, crop, size_1m)
        except (httpx.HTTPError, TimeoutError, RuntimeError, OSError) as exc:
            entry["one_m_reference"] = {"status": "fetch_failed", "error": str(exc)[:200]}
        else:
            ref_filled = _fill_nan(ref)
            ref_lrm = np.where(
                np.isfinite(ref), ref - ndimage.gaussian_filter(ref_filled, 3.0), np.nan
            )
            ref_limit = _lrm_display_limit(ref_lrm)
            ref_png = AUDIT_DIR / f"compare_1m_{crop.name}.png"
            _stretch_png(ref_lrm, ref_png, limits=(-ref_limit, ref_limit))
            ref_gray = _load_gray(ref_png)
            entry["one_m_reference"] = {
                "source": "3DEP elevation ImageServer, native 1 m grid, LRM sigma 3 m",
                "size_px": size_1m,
                "crs": ref_crs,
                "valid_fraction": round(float(np.isfinite(ref).mean()), 4),
                "lrm_png": str(ref_png.relative_to(ROOT)),
                "laplacian_full_png": _laplacian_var(ref_gray),
                "laplacian_center512": _laplacian_var(ref_gray[256:768, 256:768]),
                "highpass_5m_std_m": round(_roughness_band(ref, 5.0), 4),
                "hi_freq_0p5_to_1m_std_m": None,
            }
            if dem is not None:
                ours_1m: np.ndarray = np.asarray(
                    ndimage.zoom(_fill_nan(dem), size_1m / dem.shape[0], order=1)
                )
                ours_1m = ours_1m[:size_1m, :size_1m]
                ref_c = ref_filled[: ours_1m.shape[0], : ours_1m.shape[1]]
                valid = np.isfinite(ref_c)
                diff = ours_1m[valid] - ref_c[valid]
                if diff.size:
                    keep = np.abs(diff) <= 5.0
                    robust = diff[keep]
                    corr = float(np.corrcoef(ours_1m[valid][keep], ref_c[valid][keep])[0, 1])
                    entry["one_m_reference"].update(
                        {
                            "elevation_bias_m": round(float(robust.mean()), 4),
                            "elevation_mae_m": round(float(np.abs(robust).mean()), 4),
                            "elevation_p95_abs_m": round(
                                float(np.percentile(np.abs(robust), 95)), 4
                            ),
                            "elevation_correlation": round(corr, 5),
                            "diff_excluded_gt5m_pixels": int((~keep).sum()),
                            "diff_max_abs_m": round(float(np.abs(diff).max()), 3),
                        }
                    )
        panels: list[tuple[str, Path]] = [("existing lidar_crops (1 m)", existing_png)]
        ref_rel = (entry.get("one_m_reference") or {}).get("lrm_png")
        if ref_rel:
            panels.append(("fair 1 m DEM LRM", ROOT / ref_rel))
        panels.append(("new 0.5 m LRM", new_dir / "lrm_0p5m.png"))
        panel_path = AUDIT_DIR / f"ab_{crop.name}.png"
        _write_ab_panel(panels, panel_path)
        entry["ab_panel"] = str(panel_path.relative_to(ROOT))
        results[crop.name] = entry
        print(f"compare: {crop.name} {entry.get('sharpness', {})}")
    write_json(AUDIT_DIR / "compare.json", results)
    return results


# ------------------------------------------------------------------------- main


def parse_crops(value: str | None) -> list[str] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    return parts or None


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage", choices=["inventory", "fetch", "terrain", "render", "compare", "all"]
    )
    parser.add_argument(
        "--crops", default=None, help="comma list or 'all' (default: six priority crops)"
    )
    parser.add_argument("--force", action="store_true", help="redo work that already exists")
    parser.add_argument("--keep-raw", action="store_true", help="keep raw LAZ tiles after QA")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel tile connections (rockyweb throttles per connection; 2 is safe)",
    )
    parser.add_argument(
        "--ground-classes",
        default="2",
        help="ASPRS classes joined by '+', default '2' (2+8+20 when class 2 is sparse)",
    )
    args = parser.parse_args()

    await asyncio.to_thread(AUDIT_DIR.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(LIDAR_DIR.mkdir, parents=True, exist_ok=True)
    crops = load_crops(parse_crops(args.crops))
    print(f"{args.stage}: {len(crops)} crops: {', '.join(c.name for c in crops)}")

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:
        if args.stage in {"inventory", "all"}:
            await cmd_inventory(client, crops, force=args.force)
        if args.stage in {"fetch", "all"}:
            await cmd_fetch(
                client,
                crops,
                force=args.force,
                keep_raw=args.keep_raw,
                workers=args.workers,
                prune=args.stage != "all",
            )
        if args.stage in {"terrain", "all"}:
            await asyncio.to_thread(
                cmd_terrain, crops, force=args.force, ground_classes=args.ground_classes
            )
        if args.stage == "all" and not args.keep_raw:
            terrain_qa = read_json(AUDIT_DIR / "terrain.json", {}) or {}
            raw_index = read_json(AUDIT_DIR / "raw_index.json", {}) or {}
            removed = await asyncio.to_thread(_prune_raw, terrain_qa, raw_index)
            if removed:
                print(f"fetch: removed {removed / 1e9:.2f} GB of raw point clouds after QA")
        if args.stage in {"render", "all"}:
            await asyncio.to_thread(cmd_render, crops, force=args.force)
        if args.stage in {"compare", "all"}:
            await cmd_compare(client, crops, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
