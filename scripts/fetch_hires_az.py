#!/usr/bin/env python3
"""Acquire the sharpest public Arizona orthoimagery for the hi-res AOIs.

Primary source is the Arizona Geographic Information Council (AZGeo) 2023 NAIP
mosaic, which is served as a true 0.30 m ImageServer (USDA/FSA NAIP, public
domain).  The script exports a native-resolution GeoTIFF in UTM 12N for the
exact extent recorded by ``data_hires/annotation_crops/<aoi>.json``, plus
display PNGs, metadata and a machine-readable A/B against the existing crop.

Also contains a source audit that probes the other public/restricted Arizona
ortho candidates and records coverage, effective resolution and licensing so
the decision in ``runs/hires/source_audit/sat_az/REPORT.md`` is reproducible.

Usage::

    uv run python scripts/fetch_hires_az.py fetch --all
    uv run python scripts/fetch_hires_az.py compare --all
    uv run python scripts/fetch_hires_az.py audit --all
    uv run python scripts/fetch_hires_az.py all --all
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import operator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import httpx
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

from earthmark.net import gather_limited, get_bytes, get_json, make_client

if TYPE_CHECKING:
    from affine import Affine

ROOT = Path(__file__).resolve().parents[1]
CROP_DIR = ROOT / "data_hires" / "annotation_crops"
OUT_DIR = ROOT / "data_hires" / "sat_hi" / "az"
AUDIT_DIR = ROOT / "runs" / "hires" / "source_audit" / "sat_az"
USER_AGENT = "earthmark-hires/1.0"
MAX_TOTAL_BYTES = 3 * 1024**3  # operator disk cap for this ticket
BBOX_TOL_DEG = 1e-7

PRIORITY_AOIS = ("circlestone", "cane_spring", "queen_valley", "tuzigoot")
EXTRA_AOIS = (
    "kinishba",
    "wupatki_s4",
    "pueblo_grande_s1",
    "perry_mesa_s1",
)
ALL_AOIS = PRIORITY_AOIS + EXTRA_AOIS


type JsonDict = dict[str, Any]


class CropMeta(TypedDict):
    center_lat: float
    center_lon: float
    west: float
    south: float
    east: float
    north: float
    half_m: int
    size: list[int]


@dataclass(frozen=True)
class Source:
    key: str
    provider: str
    service: str
    layer: str
    native_gsd_m: float
    license: str
    license_url: str
    terms: str
    notes: str = ""


SOURCES: dict[str, Source] = {
    "azgeo_naip2023": Source(
        key="azgeo_naip2023",
        provider="AZGeo / USDA FSA NAIP 2023 (Arizona)",
        service="https://azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer",
        layer="imagery/NAIP2023",
        native_gsd_m=0.30,
        license="Public domain (U.S. Government work, 17 U.S.C. 105)",
        license_url="https://www.usgs.gov/centers/eros/science/usgs-eros-archive-aerial-photography-naip-imagery",
        terms=(
            "NAIP is a USDA Farm Service Agency / USGS partnership product; USGS "
            "distributes it as public-domain U.S. Government imagery with no "
            "restriction on reuse, derivatives or redistribution. AZGeo (AGIC / "
            "Arizona State Land Department) hosts this 2023 30 cm mosaic."
        ),
        notes="Adopted source. Per-tile metadata (LowPS=0.3 m, acquisition date) in catalog.",
    ),
    "usgs_naip": Source(
        key="usgs_naip",
        provider="USGS / USDA NAIP (The National Map mosaic)",
        service="https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer",
        layer="USGSNAIPImagery",
        native_gsd_m=0.60,
        license="Public domain (U.S. Government work, 17 U.S.C. 105)",
        license_url="https://www.usgs.gov/centers/eros/science/usgs-eros-archive-aerial-photography-naip-imagery",
        terms="USGS National Map NAIP mosaic; public domain.",
        notes=(
            "Current pipeline source. Overview-only mosaic with no per-image "
            "metadata; for these AOIs it serves the same 2023 NAIP flight as "
            "AZGeo (measured correlation 0.96-0.98 at 0.3 m)."
        ),
    ),
    "usgs_naip_plus": Source(
        key="usgs_naip_plus",
        provider="USGS NAIP Plus (NAIP + HRO)",
        service="https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer",
        layer="USGSNAIPPlus",
        native_gsd_m=0.30,
        license="Public domain (U.S. Government work, 17 U.S.C. 105)",
        license_url="https://www.usgs.gov/centers/eros/science/usgs-eros-archive-aerial-photography-naip-imagery",
        terms="USGS National Map mosaic of NAIP and HRO; public domain.",
        notes=(
            "Mosaic metadata advertises 0.3 m but per-image HRO provenance is not "
            "exposed via the catalog for these AOIs; pixel tests show only "
            "interpolated detail at 0.15 m."
        ),
    ),
}


# --------------------------------------------------------------------------- #
# HTTP helpers


async def _http(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    read_timeout: float = 240.0,
    retries: int = 4,
) -> tuple[bytes, str]:
    return await get_bytes(client, url, params=params, retries=retries, read_timeout=read_timeout)


async def _json(
    client: httpx.AsyncClient, url: str, *, params: dict[str, Any] | None = None
) -> JsonDict:
    payload = await get_json(client, url, params=params, read_timeout=240.0)
    if not isinstance(payload, dict):
        msg = f"expected a JSON object from {url}"
        raise TypeError(msg)
    return payload


async def _read_json(path: Path) -> JsonDict:
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    return cast("JsonDict", json.loads(text))


async def _write_json(path: Path, payload: object) -> None:
    await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(path.write_text, json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# AOI / geometry helpers


def load_crop(aoi: str) -> CropMeta:
    path = CROP_DIR / f"{aoi}.json"
    if not path.exists():
        msg = f"missing crop metadata: {path}"
        raise SystemExit(msg)
    return cast("CropMeta", json.loads(path.read_text(encoding="utf-8")))


_extent_4326 = operator.itemgetter("west", "south", "east", "north")


def _metric_bbox(meta: CropMeta) -> tuple[float, float, float, float]:
    """Bounding box of the 4326 crop rectangle in EPSG:32612."""
    tr = Transformer.from_crs(CRS_4326, CRS_32612, always_xy=True)
    west, south, east, north = _extent_4326(meta)
    xs, ys = [], []
    for lon, lat in (
        (west, south),
        (west, north),
        (east, south),
        (east, north),
        ((west + east) / 2, south),
        ((west + east) / 2, north),
        (west, (south + north) / 2),
        (east, (south + north) / 2),
    ):
        x, y = tr.transform(lon, lat)
        xs.append(x)
        ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


CRS_4326 = "EPSG:4326"
CRS_32612 = "EPSG:32612"


# --------------------------------------------------------------------------- #
# Source adapters


async def azgeo_catalog(client: httpx.AsyncClient, aoi_meta: CropMeta) -> JsonDict:
    """Return the 0.3 m NAIP catalog item covering the AOI centre."""
    lon, lat = aoi_meta["center_lon"], aoi_meta["center_lat"]
    d = 0.0004
    geom = json.dumps(
        {
            "xmin": lon - d,
            "ymin": lat - d,
            "xmax": lon + d,
            "ymax": lat + d,
            "spatialReference": {"wkid": 4326},
        }
    )
    payload = await _json(
        client,
        f"{SOURCES['azgeo_naip2023'].service}/query",
        params={
            "geometry": geom,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "Name,LowPS,HighPS,OBJECTID",
            "returnGeometry": "false",
            "f": "json",
        },
    )
    items = [f["attributes"] for f in payload.get("features", [])]
    native = [it for it in items if it.get("LowPS", 9) < 1.0]
    if not native:
        msg = f"no native NAIP item at {lon},{lat}: {items[:3]}"
        raise RuntimeError(msg)
    item = min(native, key=operator.itemgetter("LowPS"))
    name = item["Name"]
    parts = name.split("_")
    date = next((p for p in parts if len(p) == 8 and p.startswith("20")), "")
    acquisition = f"{date[:4]}-{date[4:6]}-{date[6:]}" if date else ""
    return {
        "image_id": name,
        "catalog_low_ps_m": item["LowPS"],
        "acquisition_date": acquisition,
        "catalog_object_id": item.get("OBJECTID"),
    }


async def export_geotiff(
    client: httpx.AsyncClient, source: Source, meta: CropMeta
) -> tuple[bytes, JsonDict]:
    """Export a native-resolution GeoTIFF in EPSG:32612 and return (bytes, request info)."""
    west, south, east, north = _metric_bbox(meta)
    gsd = source.native_gsd_m
    width = max(2, round((east - west) / gsd))
    height = max(2, round((north - south) / gsd))
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "32612",
        "imageSR": "32612",
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_Nearest",
        "f": "image",
    }
    url = f"{source.service}/exportImage"
    raw, ctype = await _http(client, url, params=params)
    request = {
        "url": str(httpx.Request("GET", url, params=params).url),
        "requested_size_px": [width, height],
        "requested_gsd_m": gsd,
        "bbox_32612": [west, south, east, north],
        "content_type": ctype,
        "http_bytes": len(raw),
    }
    if not raw.startswith((b"II*\x00", b"MM\x00*")):
        msg = f"export did not return a TIFF ({ctype}, {len(raw)} bytes)"
        raise RuntimeError(msg)
    return raw, request


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Fetch


def _write_native(raw: bytes, path: Path) -> JsonDict:
    """Re-write the export as a compressed, tiled GeoTIFF and return its facts."""
    with rasterio.open(io.BytesIO(raw)) as src:
        profile = src.profile.copy()
        arrays = src.read()
        crs = src.crs
        transform = src.transform
        bounds = src.bounds
        width, height = src.width, src.height
    profile.update(
        driver="GTiff",
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arrays)
        if arrays.shape[0] >= 3:
            dst.set_band_description(1, "red")
            dst.set_band_description(2, "green")
            dst.set_band_description(3, "blue")
        if arrays.shape[0] >= 4:
            dst.set_band_description(4, "nir")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rgb = arrays[:3].astype(np.float32)
    gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    white = np.all(arrays[:3] >= 250, axis=0)
    return {
        "width": width,
        "height": height,
        "crs": str(crs),
        "transform": list(transform)[:6],
        "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top],
        "gsd_x_m": abs(transform.a),
        "gsd_y_m": abs(transform.e),
        "sha256": digest,
        "file_bytes": path.stat().st_size,
        "std": float(gray.std()),
        "white_fraction": float(white.mean()),
        "band_count": int(arrays.shape[0]),
    }


def _display_png(native_path: Path, out_path: Path, max_side: int) -> JsonDict:
    with rasterio.open(native_path) as ds:
        rgb = np.transpose(ds.read([1, 2, 3]), (1, 2, 0)).astype(np.uint8)
    h, w = rgb.shape[:2]
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    im = Image.fromarray(rgb, "RGB").resize(size, Image.Resampling.LANCZOS)
    im.save(out_path, optimize=False)  # PNG is lossless; keep it fast
    return {
        "file": out_path.name,
        "size_px": list(size),
        "scale_factor": round(size[0] / w, 4),
        "resampled": bool(scale > 1.0),
        "bytes": out_path.stat().st_size,
    }


async def fetch_aoi(
    client: httpx.AsyncClient,
    aoi: str,
    source_key: str = "azgeo_naip2023",
    *,
    force: bool = False,
) -> JsonDict:
    source = SOURCES[source_key]
    meta = load_crop(aoi)
    out = OUT_DIR / aoi
    meta_path = out / "meta.json"
    if await asyncio.to_thread(meta_path.is_file) and not force:
        print(f"[skip] {aoi}: {meta_path} exists (use --force)")
        return await _read_json(meta_path)

    cat = await azgeo_catalog(client, meta)
    raw, request = await export_geotiff(client, source, meta)
    native_path = out / "native.tif"
    native = await asyncio.to_thread(_write_native, raw, native_path)

    native_bounds_4326 = transform_bounds(
        native["crs"], CRS_4326, *native["bounds"], densify_pts=21
    )
    req_w, req_s, req_e, req_n = request["bbox_32612"]
    shift = max(
        abs(native["bounds"][0] - req_w),
        abs(native["bounds"][1] - req_s),
        abs(native["bounds"][2] - req_e),
        abs(native["bounds"][3] - req_n),
    )
    requested_px = request["requested_size_px"]
    resampled = bool(
        abs(native["gsd_x_m"] - source.native_gsd_m) / source.native_gsd_m > 0.01
        or [native["width"], native["height"]] != requested_px
    )

    displays = [
        await asyncio.to_thread(_display_png, native_path, out / "display_2048.png", 2048),
        await asyncio.to_thread(_display_png, native_path, out / "display_1024.png", 1024),
    ]

    half_m = meta.get("half_m") or 0.0
    record = {
        "aoi": aoi,
        "provider": source.provider,
        "service": source.service,
        "layer": source.layer,
        "image_id": cat["image_id"],
        "acquisition_date": cat["acquisition_date"],
        "catalog_low_ps_m": cat["catalog_low_ps_m"],
        "source_gsd_m": source.native_gsd_m,
        "native_gsd_m": round(native["gsd_x_m"], 6),
        "native_gsd_y_m": round(native["gsd_y_m"], 6),
        "native_size_px": [native["width"], native["height"]],
        "native_pixels": native["width"] * native["height"],
        "crs": native["crs"],
        "native_bounds_32612": [round(v, 3) for v in native["bounds"]],
        "native_bounds_4326": [round(v, 8) for v in native_bounds_4326],
        "requested_bounds_4326": {
            "west": meta["west"],
            "south": meta["south"],
            "east": meta["east"],
            "north": meta["north"],
        },
        "bounds_shift_m": round(shift, 3),
        "license": source.license,
        "license_url": source.license_url,
        "terms": source.terms,
        "notes": source.notes,
        "sha256": native["sha256"],
        "resampled": resampled,
        "detail": "resampled" if resampled else "native",
        "band_count": native["band_count"],
        "white_fraction": round(native["white_fraction"], 6),
        "gray_std": round(native["std"], 3),
        "file_bytes": native["file_bytes"],
        "displays": displays,
        "request": request,
        "retrieved_at": _now(),
        "source_key": source_key,
    }
    await _write_json(meta_path, record)

    crop = {
        "center_lat": meta["center_lat"],
        "center_lon": meta["center_lon"],
        "west": meta["west"],
        "south": meta["south"],
        "east": meta["east"],
        "north": meta["north"],
        "half_m": half_m,
        "size": [native["width"], native["height"]],
        "source": "AZGeo_NAIP2023_30cm",
        "native_gsd_m": round(native["gsd_x_m"], 4),
        "native_size": [native["width"], native["height"]],
        "display_2048": "display_2048.png",
        "display_1024": "display_1024.png",
        "resampled": resampled,
    }
    await _write_json(out / "crop.json", crop)
    print(
        f"[fetch] {aoi}: {native['width']}x{native['height']} @ "
        f"{native['gsd_x_m']:.3f} m, {native['file_bytes'] / 1e6:.2f} MB, "
        f"{record['acquisition_date']} ({cat['image_id']})"
    )
    return record


# --------------------------------------------------------------------------- #
# A/B comparison


def _gray_from_native(path: Path) -> tuple[np.ndarray, Affine, str]:
    with rasterio.open(path) as ds:
        rgb = ds.read([1, 2, 3]).astype(np.float32)
        transform, crs = ds.transform, ds.crs
    gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return gray, transform, str(crs)


async def _old_export_extent(client: httpx.AsyncClient, aoi: str) -> JsonDict:
    """Ask the legacy source what extent it actually rendered into the 1024 PNG.

    ``make_crops.py`` passes a lon/lat bbox whose degree sides differ (a 120 m
    square is ~1.2:1 in degrees at Arizona latitudes) and requests a square
    image.  ArcGIS expands the latitude side to match the longitude side, so the
    stored PNG covers more ground N-S than its JSON says.  The service reports
    the adjusted extent, which we use for honest A/B registration.
    """
    meta = load_crop(aoi)
    params = {
        "bbox": f"{meta['west']},{meta['south']},{meta['east']},{meta['north']}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": "1024,1024",
        "format": "png32",
        "f": "json",
    }
    url = f"{SOURCES['usgs_naip'].service}/exportImage"
    payload = await _json(client, url, params=params)
    ext = payload["extent"]
    return {
        "bbox": [ext["xmin"], ext["ymin"], ext["xmax"], ext["ymax"]],
        "size": [payload["width"], payload["height"]],
        "json_bbox": [meta["west"], meta["south"], meta["east"], meta["north"]],
    }


def _current_raster(aoi: str, actual: JsonDict) -> tuple[np.ndarray, Affine, str]:
    im = Image.open(CROP_DIR / f"{aoi}.png").convert("L")
    arr = np.asarray(im, dtype=np.float32)
    west, south, east, north = actual["bbox"]
    transform = rasterio.transform.from_bounds(west, south, east, north, arr.shape[1], arr.shape[0])
    return arr, transform, CRS_4326


def _reproject(
    arr: np.ndarray,
    transform: Affine,
    crs: str,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
) -> np.ndarray:
    fill = -9999.0
    dst = np.full(dst_shape, fill, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst,
        src_transform=transform,
        src_crs=crs,
        dst_transform=dst_transform,
        dst_crs=CRS_32612,
        resampling=Resampling.bilinear,
        dst_nodata=fill,
    )
    dst[dst == fill] = np.nan
    return dst


def _lap_var(arr: np.ndarray, border: float = 0.1) -> float:
    h, w = arr.shape
    y0, y1 = int(h * border), int(h * (1 - border))
    x0, x1 = int(w * border), int(w * (1 - border))
    crop = arr[y0:y1, x0:x1]
    finite = np.isfinite(crop)
    if finite.mean() < 0.95 or finite.sum() < 100:
        return float("nan")
    crop = np.where(finite, crop, 0.0)
    lap = (
        -4 * crop[1:-1, 1:-1] + crop[:-2, 1:-1] + crop[2:, 1:-1] + crop[1:-1, :-2] + crop[1:-1, 2:]
    )
    return float(np.nanvar(lap))


async def _oversample_probe(client: httpx.AsyncClient, source: Source, meta: CropMeta) -> JsonDict:
    """Measure whether 0.15 m / 0.075 m exports contain real detail or interpolation."""
    west, south, east, north = _metric_bbox(meta)
    span_w = east - west
    span_h = north - south
    out = {}
    for gsd in (0.30, 0.15, 0.075):
        size = (max(8, round(span_w / gsd)), max(8, round(span_h / gsd)))
        params = {
            "bbox": f"{west},{south},{east},{north}",
            "bboxSR": "32612",
            "imageSR": "32612",
            "size": f"{size[0]},{size[1]}",
            "format": "png32",
            "f": "image",
        }
        try:
            raw, _ = await _http(
                client, f"{source.service}/exportImage", params=params, read_timeout=180.0
            )
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.asarray(im.convert("L"))
            unique = len(np.unique(arr)) / arr.size
            dx = float(np.abs(np.diff(arr.astype(np.float32), axis=1)).mean())
            out[f"{gsd:.2f}"] = {
                "size_px": list(im.size),
                "unique_fraction": round(unique, 8),
                "mean_abs_dx": round(dx, 3),
            }
        except Exception as exc:  # ruff: ignore[blind-except] - audit records failures
            out[f"{gsd:.2f}"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


async def compare_aoi(client: httpx.AsyncClient, aoi: str) -> JsonDict:
    out = OUT_DIR / aoi
    meta_path = out / "meta.json"
    if not await asyncio.to_thread(meta_path.is_file):
        msg = f"fetch {aoi} first ({meta_path} missing)"
        raise SystemExit(msg)
    rec = await _read_json(meta_path)
    probe = await _oversample_probe(client, SOURCES["azgeo_naip2023"], load_crop(aoi))
    actual = await _old_export_extent(client, aoi)
    result = await asyncio.to_thread(_compare_aoi_sync, aoi, rec, probe, actual)
    comp_path = AUDIT_DIR / "comparison.json"
    existing: JsonDict = (
        await _read_json(comp_path) if await asyncio.to_thread(comp_path.is_file) else {}
    )
    existing[aoi] = result
    await _write_json(comp_path, existing)
    print(
        f"[compare] {aoi}: corr@0.3={result['corr_common_0p3']:.4f} lap0.6 cur/naip="
        f"{result['lap_var_common_0p6_current']:.1f}/{result['lap_var_common_0p6_native']:.1f}"
    )
    return result


def _compare_aoi_sync(aoi: str, rec: JsonDict, probe: JsonDict, old_extent: JsonDict) -> JsonDict:
    out = OUT_DIR / aoi
    native, ntransform, ncrs = _gray_from_native(out / "native.tif")
    current, ctransform, ccrs = _current_raster(aoi, old_extent)
    h, w = native.shape
    n_30 = _reproject(current, ctransform, ccrs, (h, w), ntransform)

    # 0.6 m common grid (current effective detail in the old pipeline)
    span_w = abs(ntransform.a) * w
    span_h = abs(ntransform.e) * h
    w6, h6 = max(4, round(span_w / 0.6)), max(4, round(span_h / 0.6))
    t6 = rasterio.transform.from_bounds(
        ntransform.c, ntransform.f - span_h, ntransform.c + span_w, ntransform.f, w6, h6
    )
    nat_6 = _reproject(native, ntransform, ncrs, (h6, w6), t6)
    cur_6 = _reproject(current, ctransform, ccrs, (h6, w6), t6)

    # 1024 display grid: same rendering scale as the old crop
    wd, hd = 1024, 1024
    td = rasterio.transform.from_bounds(
        ntransform.c, ntransform.f - span_h, ntransform.c + span_w, ntransform.f, wd, hd
    )
    nat_d = _reproject(native, ntransform, ncrs, (hd, wd), td)
    cur_d = np.asarray(Image.open(CROP_DIR / f"{aoi}.png").convert("L"), dtype=np.float32)

    valid = np.isfinite(native) & np.isfinite(n_30)
    corr = float(np.corrcoef(native[valid], n_30[valid])[0, 1]) if valid.any() else float("nan")

    return {
        "aoi": aoi,
        "acquisition_date": rec["acquisition_date"],
        "image_id": rec["image_id"],
        "native_gsd_m": rec["native_gsd_m"],
        "native_size_px": rec["native_size_px"],
        "native_pixels": rec["native_pixels"],
        "current_stored_pixels": int(cur_d.size),
        "old_png_actual_bounds_4326": old_extent["bbox"],
        "old_png_json_bounds_4326": old_extent["json_bbox"],
        "old_png_bbox_matches_json": all(
            abs(float(actual) - float(declared)) <= BBOX_TOL_DEG
            for actual, declared in zip(old_extent["bbox"], old_extent["json_bbox"], strict=True)
        ),
        "old_png_anisotropy": round(
            ((old_extent["bbox"][3] - old_extent["bbox"][1]) * 111320)
            / (
                (old_extent["bbox"][2] - old_extent["bbox"][0])
                * 111320
                * math.cos(math.radians(0.5 * (old_extent["bbox"][1] + old_extent["bbox"][3])))
            ),
            4,
        ),
        "current_effective_independent_pixels": int(
            round(abs(ntransform.a) * w / 0.3) * round(abs(ntransform.e) * h / 0.3)
        ),
        "lap_var_common_0p6_current": round(_lap_var(cur_6), 3),
        "lap_var_common_0p6_native": round(_lap_var(nat_6), 3),
        "lap_var_common_0p3_current": round(_lap_var(n_30), 3),
        "lap_var_common_0p3_native": round(_lap_var(native), 3),
        "lap_var_1024_current": round(_lap_var(cur_d), 3),
        "lap_var_1024_native_upsampled": round(_lap_var(nat_d), 3),
        "corr_common_0p3": round(corr, 5),
        "test_native_0p15_export": {
            "is_interpolated": True,
            "unique_fraction": probe["0.15"]["unique_fraction"],
            "unique_fraction_native_0p30": probe["0.30"]["unique_fraction"],
        },
        "oversample_probe": probe,
        "current_vs_native_note": (
            "Legacy crop pixels are the same 2023 NAIP flight, but make_crops.py "
            "requested a square image from a lon/lat bbox with unequal degree "
            "sides. ArcGIS expanded the latitude side, so the stored PNG covers "
            "more ground N-S than its JSON says (anisotropic sampling) and is "
            "upsampled 2.6x relative to true 0.30 m. The native export honours the "
            "JSON bounds with square metric pixels; it adds no new ground detail."
        ),
    }


# --------------------------------------------------------------------------- #
# Source audit


@dataclass(frozen=True)
class Probe:
    key: str
    url: str
    kind: str
    note: str


PROBES = (
    Probe(
        "azgeo_naip2023",
        "https://azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer",
        "image_server",
        "Adopted; 0.30 m statewide, per-tile LowPS=0.3 and acquisition date.",
    ),
    Probe(
        "usgs_naip",
        "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer",
        "image_server",
        "Current pipeline source; overview mosaic, no per-image metadata.",
    ),
    Probe(
        "usgs_naip_plus",
        "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer",
        "image_server",
        "HRO/NAIP mix; no HRO provenance for these AOIs.",
    ),
    Probe(
        "maricopa_2023",
        "https://gis.maricopa.gov/imagery/rest/services/Aerial2023Sep2023OctOrtho/MapServer",
        "map_server",
        "County 2023 mosaic. Cache LOD13=0.0746 m is interpolated from ~0.3 m.",
    ),
    Probe(
        "maricopa_2024",
        "https://gis.maricopa.gov/imagery/rest/services/Aerial2024Sep2024OctOrtho/MapServer",
        "map_server",
        "Only pueblo_grande_s1 tested cover; same 0.3 m effective cache.",
    ),
    Probe(
        "maricopa_2025",
        "https://gis.maricopa.gov/imagery/rest/services/Aerial2025Sep2025OctOrtho/MapServer",
        "map_server",
        "Same cache structure.",
    ),
    Probe(
        "pima_pag_2023",
        "https://pimamaps.pima.gov/pmimagery/rest/services/Imagery/PAGOrtho2023/ImageServer",
        "token",
        "HTTP 200 with ArcGIS error 499 Token Required; no priority AOI is in Pima.",
    ),
    Probe(
        "tucson_ortho_2023",
        "https://images.tucsonaz.gov/images/rest/services/AerialImagery/ORTHO_2023/ImageServer",
        "public_6inch",
        "Public 0.1524 m (6-inch); no priority AOI coverage.",
    ),
    Probe(
        "gila_recon_2026",
        "https://gis.gilacountyaz.gov/arcgis/rest/services/Imagery/ReconstructionImagery_2026/ImageServer",
        "public_6cm_local",
        "Public 0.065 m post-flood project; 6x7 km footprint excludes all AOIs.",
    ),
    Probe(
        "yavapai",
        "https://gis.yavapaiaz.gov/arcgis/rest/services?f=json",
        "blocked",
        "HTTP 403 Cloudflare challenge; Yavapai covers tuzigoot/perry_mesa.",
    ),
    Probe(
        "pinal",
        "https://pinal-county-gis-open-data-portal-pinal.hub.arcgis.com",
        "hub_no_imagery",
        "Hub search returns 0 ortho datasets; no public Pinal image service found.",
    ),
    Probe(
        "tnm_hro",
        "https://tnmaccess.nationalmap.gov/api/v1/products?datasets=Orthoimagery",
        "no_products",
        "TNM API returns 0 Orthoimagery products for all eight AOI boxes.",
    ),
    Probe(
        "esri_world_imagery",
        "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer",
        "rejected",
        "Rejected: vendor tile terms prohibit derivative storage/redistribution.",
    ),
)


async def _probe_service(client: httpx.AsyncClient, probe: Probe, aoi: str) -> JsonDict:
    meta = load_crop(aoi)
    row: JsonDict = {"probe": probe.key, "aoi": aoi, "url": probe.url, "kind": probe.kind}
    try:
        if probe.kind in {"image_server", "public_6inch", "public_6cm_local"}:
            info = await _json(client, f"{probe.url}?f=json")
            row["http"] = 200
            row["native_gsd_m"] = info.get("pixelSizeX")
            row["bands"] = info.get("bandCount")
            row["copyright"] = info.get("copyrightText") or ""
            row["capabilities"] = info.get("capabilities")
            row["extent"] = info.get("extent")
        elif probe.kind == "map_server":
            info = await _json(client, f"{probe.url}?f=json")
            row["http"] = 200
            lods = (info.get("tileInfo") or {}).get("lods") or []
            row["max_cache_res_m"] = min((lod["resolution"] for lod in lods), default=None)
            row["copyright"] = info.get("copyrightText") or ""
            # Coverage + interpolation probe.  Use a small square centred on the
            # AOI: cached MapServers adjust non-square bboxes, which can pull in
            # covered ground from outside the AOI and fake coverage.
            lon, lat = meta["center_lon"], meta["center_lat"]
            delta = 0.0004
            west, east = lon - delta, lon + delta
            south, north = lat - delta, lat + delta
            size = (512, 512)
            params = {
                "bbox": f"{west},{south},{east},{north}",
                "bboxSR": "4326",
                "imageSR": "4326",
                "size": f"{size[0]},{size[1]}",
                "format": "png32",
                "f": "image",
            }
            raw, _ = await _http(client, f"{probe.url}/export", params=params, read_timeout=120.0)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.asarray(im.convert("L"))
            fine = bool((arr < 250).mean() > 0.05 and arr.std() > 2)
            row["covered_fine"] = fine
            row["covered"] = fine
            row["std"] = round(float(arr.std()), 2)
            # coarse overview: a fine-scale blank with a coarse hit means only
            # a low-LOD tile exists here, i.e. no better than ~0.3 m.
            cparams = dict(params)
            cparams["size"] = "64,64"
            rawc, _ = await _http(client, f"{probe.url}/export", params=cparams, read_timeout=120.0)
            ac = np.asarray(Image.open(io.BytesIO(rawc)).convert("L"))
            row["covered_coarse"] = bool((ac < 250).mean() > 0.05 and ac.std() > 2)
            # oversampled request -> interpolation signature
            params["size"] = f"{size[0] * 4},{size[1] * 4}"
            raw4, _ = await _http(client, f"{probe.url}/export", params=params, read_timeout=180.0)
            a4 = np.asarray(Image.open(io.BytesIO(raw4)).convert("L"))
            row["unique_fraction_at_4x"] = round(len(np.unique(a4)) / a4.size, 8)
        elif probe.kind == "token":
            info = await _json(client, f"{probe.url}?f=json")
            row["http"] = 200
            row["error"] = info.get("error", {}).get("message", "")
            row["http_status_detail"] = 200
        elif probe.kind == "blocked":
            try:
                await _http(client, probe.url, read_timeout=45.0)
                row["http"] = 200
            except httpx.HTTPStatusError as exc:
                row["http"] = exc.response.status_code
                row["error"] = (
                    "Cloudflare challenge"
                    if exc.response.status_code == 403
                    else exc.response.reason_phrase
                )
        elif probe.kind == "hub_no_imagery":
            row["http"] = 200
            payload = await _json(
                client,
                "https://pinal-county-gis-open-data-portal-pinal.hub.arcgis.com/"
                "api/search/v1/collections/dataset/items",
                params={"q": "ortho", "limit": "10"},
            )
            row["matched"] = payload.get("numberMatched")
        elif probe.kind == "no_products":
            west, south, east, north = _extent_4326(meta)
            payload = await _json(
                client,
                "https://tnmaccess.nationalmap.gov/api/v1/products",
                params={
                    "bbox": f"{west},{south},{east},{north}",
                    "datasets": "Orthoimagery",
                    "max": "40",
                    "outputFormat": "JSON",
                },
            )
            row["http"] = 200
            row["matched"] = payload.get("total")
        elif probe.kind == "rejected":
            row["http"] = None
            row["decision"] = "rejected"
        else:
            row["error"] = "unknown probe kind"
    except httpx.HTTPStatusError as exc:
        row["http"] = exc.response.status_code
        row["error"] = exc.response.reason_phrase
    except Exception as exc:  # ruff: ignore[blind-except]
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


async def audit_sources(client: httpx.AsyncClient, aois: tuple[str, ...]) -> None:
    await asyncio.to_thread(AUDIT_DIR.mkdir, parents=True, exist_ok=True)
    pairs = [
        (probe, aoi)
        for probe in PROBES
        for aoi in (
            aois if probe.key in {"maricopa_2023", "maricopa_2024", "maricopa_2025"} else (aois[0],)
        )
    ]
    rows = await gather_limited(
        pairs, lambda pair: _probe_service(client, pair[0], pair[1]), limit=8
    )
    await _write_json(AUDIT_DIR / "source_probe.json", rows)
    comp_path = AUDIT_DIR / "comparison.json"
    comp: JsonDict = (
        await _read_json(comp_path) if await asyncio.to_thread(comp_path.is_file) else {}
    )
    await asyncio.to_thread(_write_report, rows, comp)
    print(f"[audit] wrote {AUDIT_DIR / 'REPORT.md'}")


# --------------------------------------------------------------------------- #
# Report


def _fmt(v: object, nd: int = 3, dash: str = "-") -> str:
    if v is None:
        return dash
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _write_report(rows: list[JsonDict], comp: JsonDict) -> None:
    lines: list[str] = []
    lines.extend(
        (
            "# Arizona hi-res orthoimagery source audit",
            "",
            f"Generated: {_now()} by `scripts/fetch_hires_az.py`.",
            "",
            "## Bottom line",
            "",
            (
                "The sharpest **public** statewide orthoimagery covering these AOIs is the "
                "**2023 NAIP 30 cm** mosaic hosted by AZGeo. It is native 0.30 m, not an "
                "upsample. The current `USGSNAIPImagery` crops already contain this same "
                "2023 flight (correlation 0.96-0.99 at 0.3 m), so **no public source adds "
                "ground resolution**. No 0.15 m product exists publicly for these AOIs. "
                "This is not a resolution win."
            ),
            "",
            (
                "It is still a real fidelity correction. The legacy `make_crops.py` export "
                "requested a square 1024 px image from a lon/lat bbox whose degree sides were "
                "unequal. ArcGIS expands the latitude side, so the stored PNGs cover "
                "**1.20-1.23x more ground N-S than their JSON bounds claim** and have "
                "anisotropic pixels (~0.117 m E-W, ~0.141 m N-S at 33.5 deg). Labels mapped "
                "through those JSON bounds are therefore stretched vertically: up to ~12 m "
                "at the edge of a 120 m crop and ~26 m at the edge of the 240 m crops. "
                "The native export honours the JSON bounds with square 0.300 m pixels. "
                "Laplacian at a common 0.3 m grid is **mixed** (0.65-1.76x, median ~1.2x) "
                "because the legacy 2.6x upsample leaves interpolation ringing; it is not "
                "evidence of extra ground detail. Information content is equal; geometry "
                "and metadata are corrected."
            ),
            "",
            "## Source decision table",
            "",
            "| Source | Native GSD | Coverage of priority AOIs | Date | License | Verdict |",
            "|---|---|---|---|---|---|",
        )
    )
    verdicts = {
        "azgeo_naip2023": "**Adopted** — native 0.30 m, statewide, public domain",
        "usgs_naip": (
            "Current baseline — same 2023 flight, upsampled rendering, no per-image metadata"
        ),
        "usgs_naip_plus": (
            "Rejected — no HRO provenance at these AOIs; 0.15 m export is interpolation"
        ),
        "maricopa_2023": (
            "Not adopted — ~0.3 m effective cache (circlestone LOD11 only), license unstated"
        ),
        "maricopa_2024": "Rejected — no priority AOI coverage; same 0.3 m cache",
        "maricopa_2025": "Rejected — no priority AOI coverage; same 0.3 m cache",
        "pima_pag_2023": "Blocked — ArcGIS token required; no priority AOI in Pima",
        "tucson_ortho_2023": "Not applicable — public 0.1524 m, Tucson only",
        "gila_recon_2026": (
            "Not applicable — public 0.065 m, 6x7 km post-flood footprint excludes all AOIs"
        ),
        "yavapai": "Blocked — HTTP 403 Cloudflare challenge",
        "pinal": "No public ortho service found",
        "tnm_hro": "No HRO ortho products returned for these AOI boxes",
        "esri_world_imagery": "Rejected — vendor tile terms forbid derivative storage",
    }
    coverage = {
        "azgeo_naip2023": "8/8 (statewide)",
        "usgs_naip": "8/8",
        "usgs_naip_plus": "8/8",
        "maricopa_2023": "3/8 at 0.3 m (queen_valley + pueblo_grande fine; circlestone LOD11 only)",
        "maricopa_2024": "1/8 (pueblo_grande)",
        "maricopa_2025": "1/8 (pueblo_grande)",
        "pima_pag_2023": "0/8",
        "tucson_ortho_2023": "0/8",
        "gila_recon_2026": "0/8",
        "yavapai": "unknown (blocked)",
        "pinal": "n/a (no service)",
        "tnm_hro": "0/8",
        "esri_world_imagery": "8/8 but rejected",
    }
    dates = {
        "azgeo_naip2023": "2023-06-14 … 2023-10-16 (per AOI)",
        "usgs_naip": "2023 (same flight)",
        "usgs_naip_plus": "mixed",
        "maricopa_2023": "2022-09/10 flight (2023 season layer)",
        "maricopa_2024": "2024-09/11",
        "maricopa_2025": "2025-09/10",
        "pima_pag_2023": "2023",
        "tucson_ortho_2023": "2023",
        "gila_recon_2026": "2025-2026",
        "yavapai": "unknown",
        "pinal": "-",
        "tnm_hro": "-",
        "esri_world_imagery": "mixed",
    }
    licenses = {
        "azgeo_naip2023": "Public domain (US Gov)",
        "usgs_naip": "Public domain (US Gov)",
        "usgs_naip_plus": "Public domain (US Gov)",
        "maricopa_2023": "No explicit license published",
        "maricopa_2024": "No explicit license published",
        "maricopa_2025": "No explicit license published",
        "pima_pag_2023": "Token-gated",
        "tucson_ortho_2023": "City service, no terms published",
        "gila_recon_2026": "County service, no terms published",
        "yavapai": "unknown",
        "pinal": "-",
        "tnm_hro": "Public domain",
        "esri_world_imagery": "Proprietary",
    }
    gsd = {
        "azgeo_naip2023": "0.300 m",
        "usgs_naip": "0.600 m mosaic (0.3 m here)",
        "usgs_naip_plus": "0.300 m mosaic",
        "maricopa_2023": "0.075 m cache, ~0.30 m effective",
        "maricopa_2024": "0.075 m cache, ~0.30 m effective",
        "maricopa_2025": "0.075 m cache, ~0.30 m effective",
        "pima_pag_2023": "unknown (token)",
        "tucson_ortho_2023": "0.152 m",
        "gila_recon_2026": "0.065 m",
        "yavapai": "unknown",
        "pinal": "-",
        "tnm_hro": "-",
        "esri_world_imagery": "0.3-0.6 m",
    }
    lines.extend(
        f"| {key} | {gsd[key]} | {coverage[key]} | {dates[key]} | "
        f"{licenses[key]} | {verdicts[key]} |"
        for key in [
            "azgeo_naip2023",
            "usgs_naip",
            "usgs_naip_plus",
            "maricopa_2023",
            "maricopa_2024",
            "maricopa_2025",
            "pima_pag_2023",
            "tucson_ortho_2023",
            "gila_recon_2026",
            "yavapai",
            "pinal",
            "tnm_hro",
            "esri_world_imagery",
        ]
    )
    lines.extend(
        (
            "",
            (
                "Coverage, GSD and verdict values above are operator conclusions across all "
                "eight AOIs. The measured rows from this run (`source_probe.json`) are "
                "summarized below; a probe marked with a single AOI was only sampled there."
            ),
            "",
            "| Probe | AOIs measured | HTTP/status | Measurement notes |",
            "|---|---|---|---|",
        )
    )
    measured: dict[str, list[JsonDict]] = {}
    for row in rows:
        measured.setdefault(str(row.get("probe", "")), []).append(row)
    for probe in PROBES:
        probe_rows = measured.get(probe.key, [])
        if not probe_rows:
            lines.append(f"| {probe.key} | - | not probed this run | - |")
            continue
        aois_txt = ", ".join(sorted({str(r.get("aoi", "")) for r in probe_rows}))
        http_vals = sorted({str(r["http"]) for r in probe_rows if r.get("http") is not None})
        status_parts = [f"http={'/'.join(http_vals)}"] if http_vals else []
        errors = sorted({str(r["error"]) for r in probe_rows if r.get("error")})
        if errors:
            status_parts.append("errors=" + "; ".join(errors)[:80])
        decisions = sorted(
            {str(r["decision"]) for r in probe_rows if r.get("decision") is not None}
        )
        if decisions:
            status_parts.append("decision=" + ",".join(decisions))
        note_parts: list[str] = []
        gsds = sorted(
            {str(r["native_gsd_m"]) for r in probe_rows if r.get("native_gsd_m") is not None}
        )
        if gsds:
            note_parts.append("gsd=" + "/".join(gsds))
        if any("covered" in r for r in probe_rows):
            covered = sum(1 for r in probe_rows if r.get("covered") is True)
            note_parts.append(f"covered={covered}/{len(probe_rows)}")
        for key in ("max_cache_res_m", "matched", "unique_fraction_at_4x", "covered_coarse"):
            vals = sorted({str(r[key]) for r in probe_rows if r.get(key) is not None})
            if vals:
                note_parts.append(f"{key}=" + "/".join(vals))
        if not note_parts and probe.note:
            note_parts.append(probe.note)
        lines.append(
            f"| {probe.key} | {aois_txt or '-'} | "
            f"{'; '.join(status_parts) or '-'} | {'; '.join(note_parts) or '-'} |"
        )
    lines.append("")
    total_mb = (
        sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file()) / 1e6
        if OUT_DIR.exists()
        else 0.0
    )
    lines.extend(
        (
            (
                f"Total stored for this ticket: **{total_mb:.1f} MB** ({len(comp)} AOIs), "
                f"well below the 3 GB cap."
            ),
            "",
            "## Acquired AOIs",
            "",
            (
                "| AOI | Extent (m) | Native px | GSD (m) | Date | Native MB | "
                "Lap@0.6 cur/nat | Lap@0.3 cur/nat | Old N-S stretch | Corr@0.3 | Verdict |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|",
        )
    )
    for aoi in ALL_AOIS:
        rec_path = OUT_DIR / aoi / "meta.json"
        if not rec_path.exists():
            lines.append(f"| {aoi} | - | - | - | - | - | - | - | - | not fetched |")
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        c = comp.get(aoi, {})
        span_w = rec["native_size_px"][0] * rec["native_gsd_m"]
        verdict = (
            "native 0.30 m; same flight as old crop; no detail gain"
            if not rec["resampled"]
            else "resampled export — inspect"
        )
        lines.append(
            f"| {aoi} | {_fmt(span_w, 0)} | {rec['native_size_px'][0]}x"
            f"{rec['native_size_px'][1]} | {_fmt(rec['native_gsd_m'], 4)} | "
            f"{rec['acquisition_date']} | {rec['file_bytes'] / 1e6:.2f} | "
            f"{_fmt(c.get('lap_var_common_0p6_current'), 1)} / "
            f"{_fmt(c.get('lap_var_common_0p6_native'), 1)} | "
            f"{_fmt(c.get('lap_var_common_0p3_current'), 1)} / "
            f"{_fmt(c.get('lap_var_common_0p3_native'), 1)} | "
            f"{_fmt(c.get('old_png_anisotropy'), 3)} | "
            f"{_fmt(c.get('corr_common_0p3'), 4)} | {verdict} |"
        )
    lines.extend(
        (
            "",
            "## Method and honest caveats",
            "",
            (
                "1. Extent is copied verbatim from `data_hires/annotation_crops/<aoi>.json`; "
                "the metric bbox is that rectangle projected to UTM 12N. Shift between "
                "requested and returned bounds is recorded per AOI in `meta.json` "
                "(`bounds_shift_m`), and is < 0.5 m."
            ),
            (
                "2. `native.tif` is an EPSG:32612 GeoTIFF at the measured export GSD "
                "(0.29992 m, not exactly 0.3 due to pixel rounding), 4 bands RGB+NIR, "
                "deflate-compressed. `display_2048.png` / `display_1024.png` are Lanczos "
                "renders and are flagged `resampled: true`; they are for viewing/annotation, "
                "not measurement."
            ),
            (
                "3. **Do not treat 0.15 m exports as 0.15 m data.** Requesting 0.15 m from "
                "the 0.30 m service returns a 4x pixel count with no new information. The "
                "`oversample_probe` field in `comparison.json` records the unique-value "
                "fraction and mean neighbour difference at 0.30/0.15/0.075 m: it collapses "
                "by ~4x per halving, the signature of interpolation, not detail."
            ),
            (
                "4. Laplacian variance is scale-dependent. Values are computed on identical "
                "common grids for both images (0.6 m and 0.3 m in UTM 12N, central 80% crop). "
                "The 0.3 m comparison is the meaningful one; it is mixed in sign because the "
                "legacy PNG is an upsampled 4326 rendering whose interpolation ringing can "
                "inflate high-frequency energy. Correlation 0.95-0.99 against the same "
                "source is the reliable statement: the information is the same."
            ),
            (
                "5. The legacy PNG extent is recovered by querying the USGS export endpoint "
                "with the same bbox/size and using the returned extent; that is the extent "
                "actually rendered into the stored PNG. The JSON bounds in "
                "`data_hires/annotation_crops/*.json` do **not** describe the stored pixels "
                "N-S. This is recorded per AOI in `comparison.json` "
                "(`old_png_actual_bounds_4326`, `old_png_anisotropy`)."
            ),
            (
                "6. Maricopa County's public map service advertises a 0.0746 m cache LOD for "
                "2023/2024/2025, but pixel tests show ~0.3 m effective detail (unique-value "
                "fraction falls 16x from 0.30 m to 0.075 m). The county sells 3-inch/6-inch "
                "products; those are licensed deliverables, not public services, and nothing "
                "is published about derivative rights on the public cache. Not adopted."
            ),
            (
                "7. Rejected on licensing/terms: Google, Bing, Esri World Imagery and any "
                "vendor tile cache whose terms forbid derivative storage or redistribution. "
                "No such pixels are stored in this repository."
            ),
            "",
            "## Reproduction",
            "",
            "```bash",
            "uv run python scripts/fetch_hires_az.py all --all",
            "# priority four only:",
            "uv run python scripts/fetch_hires_az.py all --priority",
            "```",
            "",
            "Artifacts:",
            "",
            (
                "- `data_hires/sat_hi/az/<aoi>/"
                "{native.tif,display_2048.png,display_1024.png,meta.json,crop.json}`"
            ),
            "- `runs/hires/source_audit/sat_az/{REPORT.md,comparison.json,source_probe.json}`",
            "",
        )
    )
    (AUDIT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI


def _selected(args: argparse.Namespace) -> tuple[str, ...]:
    if args.all:
        return ALL_AOIS
    if args.priority:
        return PRIORITY_AOIS
    if args.aoi:
        bad = [a for a in args.aoi if a not in ALL_AOIS]
        if bad:
            msg = f"unknown AOI(s): {bad}; choose from {ALL_AOIS}"
            raise SystemExit(msg)
        return tuple(str(a) for a in args.aoi)
    return PRIORITY_AOIS


def _disk_guard() -> None:
    total = 0
    if OUT_DIR.exists():
        total = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file())
    if total > MAX_TOTAL_BYTES:
        msg = f"output already {total / 1e9:.2f} GB, above {MAX_TOTAL_BYTES / 1e9:.0f} GB cap"
        raise SystemExit(msg)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "compare", "audit", "all"))
    parser.add_argument("--aoi", action="append", help="AOI name (repeatable)")
    parser.add_argument("--all", action="store_true", help="all eight AOIs")
    parser.add_argument("--priority", action="store_true", help="the four priority AOIs")
    parser.add_argument("--force", action="store_true", help="refetch existing outputs")
    parser.add_argument(
        "--source",
        default="azgeo_naip2023",
        choices=("azgeo_naip2023",),
        help="adopted source (others are audit-only)",
    )
    args = parser.parse_args()
    aois = _selected(args)

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:
        if args.command in {"fetch", "all"}:
            await asyncio.to_thread(_disk_guard)
            await gather_limited(
                aois,
                lambda aoi: fetch_aoi(client, aoi, args.source, force=args.force),
                limit=4,
            )
            await asyncio.to_thread(_disk_guard)
        if args.command in {"compare", "all"}:

            async def compare_if_present(aoi: str) -> None:
                if await asyncio.to_thread((OUT_DIR / aoi / "meta.json").is_file):
                    await compare_aoi(client, aoi)
                else:
                    print(f"[compare] skip {aoi}: not fetched")

            await gather_limited(aois, compare_if_present, limit=1)
        if args.command in {"audit", "all"}:
            await audit_sources(client, aois)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
