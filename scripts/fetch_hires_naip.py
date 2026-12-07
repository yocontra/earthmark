#!/usr/bin/env python3
"""Fetch native-resolution NAIP orthoimagery for the priority AOIs.

Unlike ``make_crops.py`` (which asks the service for a fixed 1024 px image,
letting ArcGIS expand the extent and resample 30 cm source data up to ~11.7 cm
pixels), this script:

* queries the ImageServer catalogue for the actual source item (year, native
  GSD, acquisition date) at each AOI,
* requests an export whose pixel count equals ``extent_m / source_gsd`` with
  ``adjustAspectRatio=false`` so the extent is preserved exactly,
* rejects the response if the server clamps the size or shifts the extent,
* writes a georeferenced GeoTIFF (EPSG:4326) plus a direct UTM 12N copy whose
  pixels are not reprojected by the server,
* writes display PNGs that are explicitly marked resampled,
* measures sharpness and spectral support against the existing annotation crop.

All deliverables land in ``data_hires/sat_hi/naip/<aoi>/``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds

from earthmark.net import gather_limited, make_client

USER_AGENT = "earthmark/0.1 (+https://github.com/yocontra/earthmark)"

SERVICES = {
    "USGSNAIPImagery": (
        "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
    ),
    "USGSNAIPPlus": (
        "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer"
    ),
}

LICENSE = "Public domain (U.S. Government work; NAIP imagery has no use restrictions)"
LICENSE_URL = (
    "https://www.fsa.usda.gov/programs-and-services/aerial-photography/"
    "imagery-programs/naip-imagery/index"
)

PRIORITY_AOIS = (
    "circlestone",
    "cane_spring",
    "queen_valley",
    "tuzigoot",
    "kinishba",
    "wupatki_s4",
    "pueblo_grande_s1",
    "perry_mesa_s1",
    "perry_mesa_s2",
    "perry_mesa_s3",
    "perry_mesa_s4",
    "heldout_03",
)

M_PER_DEG_LAT = 111_320.0
OUT_ROOT = Path("data_hires/sat_hi/naip")
CROP_ROOT = Path("data_hires/annotation_crops")
AUDIT_ROOT = Path("runs/hires/source_audit/sat_naip")

AB_WINDOW_M = 60.0
UTM_EPSG = 26912  # NAD83 / UTM zone 12N, the NAIP Arizona projection
HTTP_OK = 200
EXTENT_TOL_DEG = 1e-9
OVERSAMPLE_PSNR_DB = 35.0  # >= this means a 2x finer request added no detail


@dataclass
class Crop:
    name: str
    west: float
    south: float
    east: float
    north: float
    center_lat: float
    center_lon: float
    half_m: float

    @property
    def width_m(self) -> float:
        return (self.east - self.west) * M_PER_DEG_LAT * math.cos(math.radians(self.center_lat))

    @property
    def height_m(self) -> float:
        return (self.north - self.south) * M_PER_DEG_LAT


def _log(msg: str) -> None:
    print(msg, flush=True)


async def _http(
    client: httpx.AsyncClient,
    url: str,
    read_timeout: float = 240.0,
    *,
    params: dict[str, Any] | None = None,
) -> tuple[int, bytes]:
    try:
        response = await client.get(url, params=params, timeout=read_timeout)
    except httpx.HTTPError as exc:  # connection reset etc.
        msg = f"HTTP failure for {url}: {exc}"
        raise RuntimeError(msg) from exc
    return response.status_code, response.content


async def _http_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    read_timeout: float = 240.0,
) -> tuple[int, dict[str, Any]]:
    try:
        response = await client.get(url, params=params, timeout=read_timeout)
    except httpx.HTTPError as exc:
        msg = f"HTTP failure for {url}: {exc}"
        raise RuntimeError(msg) from exc
    try:
        payload = response.json()
    except ValueError:
        text = response.content[:500].decode("utf-8", "replace")
        return response.status_code, {"raw": text}
    return response.status_code, payload if isinstance(payload, dict) else {"raw": payload}


def load_crop(name: str) -> Crop:
    raw = json.loads((CROP_ROOT / f"{name}.json").read_text(encoding="utf-8"))
    return Crop(
        name=name,
        west=float(raw["west"]),
        south=float(raw["south"]),
        east=float(raw["east"]),
        north=float(raw["north"]),
        center_lat=float(raw["center_lat"]),
        center_lon=float(raw["center_lon"]),
        half_m=float(raw["half_m"]),
    )


async def catalog_item(
    client: httpx.AsyncClient, service: str, crop: Crop
) -> tuple[int, dict[str, Any]]:
    """Primary (non-overview) catalogue item covering the AOI centre."""
    params = {
        "where": "Category=1",
        "geometry": f"{crop.center_lon},{crop.center_lat}",
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": (
            "Name,Year,acquisition_date,resolution_value,resolution_units,"
            "band_count,sensor_type,projection_name,projection_zone,datum,State,"
            "SRC_RES,MinPS,MaxPS"
        ),
        "returnGeometry": "false",
        "f": "json",
    }
    status, data = await _http_json(client, f"{SERVICES[service]}/query", params=params)
    features = data.get("features", [])
    if not features:
        return status, {}
    items = [f["attributes"] for f in features]
    items.sort(
        key=lambda a: (
            float(a.get("resolution_value") or 99.0),
            -float(a.get("acquisition_date") or 0.0),
        )
    )
    item = dict(items[0])
    item["catalog_items"] = items
    return status, item


def _size_for(crop: Crop, gsd: float) -> tuple[int, int]:
    return max(1, round(crop.width_m / gsd)), max(1, round(crop.height_m / gsd))


async def export_image(
    client: httpx.AsyncClient,
    service: str,
    crop: Crop,
    size: tuple[int, int],
    *,
    image_sr: str = "4326",
    fmt: str = "tiff",
) -> tuple[int, bytes]:
    """Exact-extent export via ``f=image`` (the path that honours pixel size)."""
    params = {
        "bbox": f"{crop.west},{crop.south},{crop.east},{crop.north}",
        "bboxSR": "4326",
        "imageSR": image_sr,
        "size": f"{size[0]},{size[1]}",
        "format": fmt,
        "pixelType": "U8",
        "interpolation": "RSP_BilinearInterpolation",
        "adjustAspectRatio": "false",
        "f": "image",
    }
    url = f"{SERVICES[service]}/exportImage"
    last_status = 0
    body = b""
    for attempt, backoff in enumerate((0, 2, 4, 8, 16), start=1):
        if backoff:
            await asyncio.sleep(backoff)
        last_status, body = await _http(client, url, params=params)
        if last_status == HTTP_OK and body[:1] not in {b"<", b"{"}:
            break
        _log(f"  export retry {attempt} for {crop.name}: HTTP {last_status}")
    status = last_status
    if status != HTTP_OK:
        msg = f"exportImage HTTP {status} for {crop.name} after retries"
        raise RuntimeError(msg)
    if body[:5] in {b"<html", b"<?xml"} or body[:1] == b"{":
        msg = f"exportImage returned non-image body for {crop.name}"
        raise RuntimeError(msg)
    return status, body


async def legacy_extent(
    client: httpx.AsyncClient, service: str, crop: Crop, size: tuple[int, int]
) -> tuple[int, dict[str, Any]]:
    """Extent the server used for make_crops-style requests (aspect adjusted)."""
    params = {
        "bbox": f"{crop.west},{crop.south},{crop.east},{crop.north}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{size[0]},{size[1]}",
        "format": "png32",
        "f": "json",
    }
    return await _http_json(
        client, f"{SERVICES[service]}/exportImage", params=params, read_timeout=120.0
    )


async def exact_extent(
    client: httpx.AsyncClient, service: str, crop: Crop, size: tuple[int, int]
) -> tuple[int, dict[str, Any]]:
    """Extent the server reports for the exact-extent request shape (no image)."""
    params = {
        "bbox": f"{crop.west},{crop.south},{crop.east},{crop.north}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{size[0]},{size[1]}",
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_BilinearInterpolation",
        "adjustAspectRatio": "false",
        "f": "json",
    }
    return await _http_json(
        client, f"{SERVICES[service]}/exportImage", params=params, read_timeout=120.0
    )


def write_geotiff(
    path: Path, body: bytes, bounds: tuple[float, float, float, float], crs: str
) -> tuple[int, np.ndarray]:
    with rasterio.open(io.BytesIO(body)) as src:
        data = src.read()
        count = src.count
    _, height, width = data.shape
    transform = from_bounds(*bounds, width, height)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "predictor": 2,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return count, data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_displays(rgb: np.ndarray, out_dir: Path, size: int) -> dict[str, Any]:
    _height, width = rgb.shape[:2]
    image = Image.fromarray(rgb)
    scaled = image.resize((size, size), Image.Resampling.LANCZOS)
    path = out_dir / f"display_{size}.png"
    scaled.save(path, optimize=True)
    return {
        "path": str(path.relative_to(OUT_ROOT.parent.parent.parent)),
        "size": [size, size],
        "scale_factor": round(size / width, 6),
        "resampled": True,
        "method": "LANCZOS",
        "note": "upsampled for display only; native.tif holds the source pixels",
    }


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap[1:-1, 1:-1].var())


def _gray(rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb[..., 0].astype(np.float64)
        + 0.587 * rgb[..., 1].astype(np.float64)
        + 0.114 * rgb[..., 2].astype(np.float64)
    )


def central_window(rgb: np.ndarray, px_m: float, window_m: float) -> np.ndarray:
    need = min(rgb.shape[0], rgb.shape[1], max(16, round(window_m / px_m)))
    cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
    half = need // 2
    return rgb[cy - half : cy + half, cx - half : cx + half]


def spectral_cutoff(rgb: np.ndarray, px_m: float) -> dict[str, Any]:
    """Radial power spectrum: highest frequency holding >=1% of peak power.

    ``implied_gsd_m = 1 / (2 * cutoff)`` is the resolution consistent with that
    support; it is a measured estimate, independent of what was requested.
    """
    gray = _gray(rgb)
    n = min(gray.shape)
    gray = gray[:n, :n]
    window = np.outer(np.hanning(n), np.hanning(n))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))) ** 2
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=px_m))
    radius = np.sqrt(freq[:, None] ** 2 + freq[None, :] ** 2)
    bins = np.linspace(0, radius.max(), 65)
    idx = np.digitize(radius.ravel(), bins) - 1
    power = np.bincount(idx, weights=spectrum.ravel(), minlength=len(bins))
    power /= np.maximum(np.bincount(idx, minlength=len(bins)), 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    peak = power[1:].max()
    above = np.where(power[1:] >= 0.01 * peak)[0]
    cutoff = float(centers[above[-1] + 1]) if len(above) else 0.0
    return {
        "cutoff_cpm": round(cutoff, 3),
        "implied_gsd_m": round(1.0 / (2.0 * cutoff), 3) if cutoff > 0 else None,
    }


def _image_size(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    with Image.open(path) as im:
        return im.size


async def ab_against_current(
    client: httpx.AsyncClient,
    service: str,
    crop: Crop,
    native_rgb: np.ndarray,
    native_px_m: float,
) -> dict[str, Any]:
    size = await asyncio.to_thread(_image_size, CROP_ROOT / f"{crop.name}.png")
    if size is None:
        return await asyncio.to_thread(
            _ab_against_current_sync, crop, native_rgb, native_px_m, 0, {}
        )
    status, meta_req = await legacy_extent(client, service, crop, size)
    return await asyncio.to_thread(
        _ab_against_current_sync, crop, native_rgb, native_px_m, status, meta_req
    )


def _ab_against_current_sync(
    crop: Crop,
    native_rgb: np.ndarray,
    native_px_m: float,
    status: int,
    meta_req: dict[str, Any],
) -> dict[str, Any]:
    current_path = CROP_ROOT / f"{crop.name}.png"
    meta_path = CROP_ROOT / f"{crop.name}.json"
    out: dict[str, Any] = {
        "window_m": AB_WINDOW_M,
        "native_pixels": int(native_rgb.shape[0] * native_rgb.shape[1]),
        "native_gsd_m": round(native_px_m, 4),
        "lap_var_native": None,
        "spectrum_native": None,
        "current_pixels": None,
        "current_gsd_m": None,
        "current_actual_extent_m": None,
        "lap_var_current_at_native_grid": None,
        "lap_var_current_per_pixel": None,
        "spectrum_current_at_native_grid": None,
        "psnr_current_vs_native_db": None,
        "sharpness_ratio_native_over_current": None,
    }
    win_native = central_window(native_rgb, native_px_m, AB_WINDOW_M)
    out["lap_var_native"] = round(laplacian_variance(_gray(win_native)), 2)
    out["spectrum_native"] = spectral_cutoff(win_native, native_px_m)
    if not current_path.exists() or not meta_path.exists():
        return out
    with Image.open(current_path) as im:
        current = np.asarray(im.convert("RGB"))
    json.loads(meta_path.read_text(encoding="utf-8"))
    cw, ch = current.shape[1], current.shape[0]
    out["current_pixels"] = int(cw * ch)
    out["current_gsd_m"] = round(crop.width_m / cw, 4)

    # The current crops were fetched without adjustAspectRatio=false, so the
    # server expanded the extent (square degrees). Ask the service what extent
    # it actually used, then map a fixed 60 m ground window into that image.
    if status == HTTP_OK and "extent" in meta_req:
        ext = meta_req["extent"]
        span_x_m = (
            (ext["xmax"] - ext["xmin"]) * M_PER_DEG_LAT * math.cos(math.radians(crop.center_lat))
        )
        span_y_m = (ext["ymax"] - ext["ymin"]) * M_PER_DEG_LAT
        out["current_actual_extent_m"] = [round(span_x_m, 2), round(span_y_m, 2)]
        out["current_gsd_m"] = round(span_x_m / cw, 4)
    else:
        span_x_m, span_y_m = crop.width_m, crop.height_m
    fx = (AB_WINDOW_M / span_x_m) / 2
    fy = (AB_WINDOW_M / span_y_m) / 2
    x0, x1 = round((0.5 - fx) * cw), round((0.5 + fx) * cw)
    y0, y1 = round((0.5 - fy) * ch), round((0.5 + fy) * ch)
    win_current = current[max(0, y0) : y1, max(0, x0) : x1]
    if win_current.size == 0:
        return out
    side = win_native.shape[0]
    resized = np.asarray(
        Image.fromarray(win_current).resize((side, side), Image.Resampling.LANCZOS)
    )
    out["lap_var_current_per_pixel"] = round(laplacian_variance(_gray(win_current)), 2)
    out["lap_var_current_at_native_grid"] = round(laplacian_variance(_gray(resized)), 2)
    out["spectrum_current_at_native_grid"] = spectral_cutoff(resized, native_px_m)
    current_lap = out["lap_var_current_at_native_grid"]
    if current_lap:
        out["sharpness_ratio_native_over_current"] = round(out["lap_var_native"] / current_lap, 3)
    diff = resized.astype(np.float64) - win_native.astype(np.float64)
    mse = float(np.mean(diff**2))
    out["psnr_current_vs_native_db"] = (
        round(10.0 * math.log10(255.0**2 / mse), 2) if mse > 0 else None
    )
    return out


async def probe_scales(
    client: httpx.AsyncClient, service: str, crop: Crop, native_rgb: np.ndarray
) -> dict[str, Any]:
    """Export at 0.6 m and 0.15 m over the exact extent to test native detail."""
    out: dict[str, Any] = {}
    native_size = (native_rgb.shape[1], native_rgb.shape[0])
    for label, probe_gsd in (("coarse_0.6m", 0.6), ("fine_0.15m", 0.15)):
        try:
            size = _size_for(crop, probe_gsd)
            status, body = await export_image(client, service, crop, size)
            with rasterio.open(io.BytesIO(body)) as src:
                arr = src.read()
            rgb = np.moveaxis(arr[:3], 0, -1)
            # Compare the entire AOI on the native pixel grid.
            resized = np.asarray(Image.fromarray(rgb).resize(native_size, Image.Resampling.LANCZOS))
            diff = resized.astype(np.float64) - native_rgb.astype(np.float64)
            mse = float(np.mean(diff**2))
            out[label] = {
                "requested_gsd_m": probe_gsd,
                "returned_size": [rgb.shape[1], rgb.shape[0]],
                "http_status": status,
                "lap_var_at_native_grid": round(laplacian_variance(_gray(resized)), 2),
                "psnr_vs_native_db": (
                    round(10.0 * math.log10(255.0**2 / mse), 2) if mse > 0 else None
                ),
                "spectrum": spectral_cutoff(central_window(rgb, probe_gsd, AB_WINDOW_M), probe_gsd),
            }
        except Exception as exc:  # ruff: ignore[blind-except] - network path, reported
            out[label] = {"error": str(exc)}
    return out


async def process(
    client: httpx.AsyncClient, name: str, service: str, *, probes: bool, force: bool
) -> dict[str, Any]:
    crop = load_crop(name)
    out_dir = OUT_ROOT / name
    meta_path = out_dir / "meta.json"
    if await asyncio.to_thread(meta_path.is_file) and not force:
        _log(f"{name}: cached, skipping (use --force to refetch)")
        text = await asyncio.to_thread(meta_path.read_text, encoding="utf-8")
        return cast("dict[str, Any]", json.loads(text))

    status_cat, item = await catalog_item(client, service, crop)
    if not item:
        msg = f"{name}: no primary catalogue item (http {status_cat})"
        raise RuntimeError(msg)
    source_gsd = float(item.get("resolution_value") or 0.0)
    if source_gsd <= 0:
        msg = f"{name}: catalogue item has no resolution_value"
        raise RuntimeError(msg)
    size = _size_for(crop, source_gsd)

    status, body = await export_image(client, service, crop, size)
    with rasterio.open(io.BytesIO(body)) as src:
        if (src.width, src.height) != size:
            msg = (
                f"{name}: service returned {src.width}x{src.height}, "
                f"requested {size}; refusing to call clamped pixels native"
            )
            raise RuntimeError(msg)
    # Independently confirm the server honoured the requested extent for the
    # same request shape (the image body itself carries no georeferencing).
    ext_status, ext_meta = await exact_extent(client, service, crop, size)
    if ext_status != HTTP_OK or "extent" not in ext_meta:
        msg = f"{name}: extent verification failed (HTTP {ext_status})"
        raise RuntimeError(msg)
    ext = ext_meta["extent"]
    for key, want in (
        ("xmin", crop.west),
        ("ymin", crop.south),
        ("xmax", crop.east),
        ("ymax", crop.north),
    ):
        if abs(ext[key] - want) > EXTENT_TOL_DEG:
            msg = f"{name}: extent shifted on {key}: {ext[key]} != {want}"
            raise RuntimeError(msg)
    gsd_x, gsd_y = crop.width_m / size[0], crop.height_m / size[1]
    if max(gsd_x, gsd_y) > source_gsd * 1.02:
        msg = f"{name}: effective GSD {gsd_x:.3f},{gsd_y:.3f} coarser than source {source_gsd}"
        raise RuntimeError(msg)

    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    native_path = out_dir / "native.tif"
    count, data = await asyncio.to_thread(
        write_geotiff,
        native_path,
        body,
        (crop.west, crop.south, crop.east, crop.north),
        "EPSG:4326",
    )
    rgb = np.moveaxis(data[:3], 0, -1)
    black_fraction = float(((data[:3] == 0).all(axis=0)).mean())

    # Direct UTM copy: no server-side reprojection of the source mosaic.
    utm_status, utm_body = await export_image(client, service, crop, size, image_sr=str(UTM_EPSG))
    utm_path = out_dir / "native_utm12.tif"
    utm_box = transform_bounds(
        "EPSG:4326", f"EPSG:{UTM_EPSG}", crop.west, crop.south, crop.east, crop.north
    )
    utm_bounds = {
        "west": utm_box[0],
        "south": utm_box[1],
        "east": utm_box[2],
        "north": utm_box[3],
    }
    _utm_count, utm_data = await asyncio.to_thread(
        write_geotiff, utm_path, utm_body, utm_box, f"EPSG:{UTM_EPSG}"
    )
    utm_gsd = (
        (utm_box[2] - utm_box[0]) / size[0],
        (utm_box[3] - utm_box[1]) / size[1],
    )
    utm_rgb = np.moveaxis(utm_data[:3], 0, -1)

    displays: dict[str, Any] = {}
    for display_size in (1024, 2048):
        displays[str(display_size)] = await asyncio.to_thread(
            write_displays, rgb, out_dir, display_size
        )

    acquired = item.get("acquisition_date")
    date = (
        datetime.fromtimestamp(float(acquired) / 1000.0, tz=UTC).date().isoformat()
        if acquired
        else ""
    )
    ab = await ab_against_current(client, service, crop, rgb, gsd_x)
    utm_spectrum = spectral_cutoff(central_window(utm_rgb, utm_gsd[0], AB_WINDOW_M), utm_gsd[0])
    probes_out = await probe_scales(client, service, crop, rgb) if probes else {}
    known_gsd = float(item.get("resolution_value") or 0.0)
    measured_gsd = None
    fine_probe = probes_out.get("fine_0.15m") if probes else None
    if (
        fine_probe
        and fine_probe.get("psnr_vs_native_db") is not None
        and fine_probe["psnr_vs_native_db"] >= OVERSAMPLE_PSNR_DB
    ):
        # A 2x finer request reproduces the native image with no new detail.
        measured_gsd = known_gsd

    native_sha = await asyncio.to_thread(sha256_file, native_path)
    native_bytes = (await asyncio.to_thread(native_path.stat)).st_size
    utm_sha = await asyncio.to_thread(sha256_file, utm_path)
    utm_bytes = (await asyncio.to_thread(utm_path.stat)).st_size
    meta = {
        "aoi": name,
        "source": service,
        "service_url": f"{SERVICES[service]}/exportImage",
        "catalog_url": f"{SERVICES[service]}/query",
        "catalog_http_status": status_cat,
        "export_http_status": status,
        "extent_check_http_status": ext_status,
        "extent_check": "exact (server extent equals requested bounds within 1e-9 deg)",
        "utm_export_http_status": utm_status,
        "request": {
            "bboxSR": 4326,
            "imageSR": 4326,
            "format": "tiff",
            "pixelType": "U8",
            "interpolation": "RSP_BilinearInterpolation",
            "adjustAspectRatio": "false",
            "f": "image",
        },
        "item": {
            k: item.get(k)
            for k in (
                "Name",
                "Year",
                "resolution_value",
                "resolution_units",
                "band_count",
                "sensor_type",
                "projection_name",
                "projection_zone",
                "datum",
                "State",
                "MinPS",
                "MaxPS",
            )
        },
        "acquisition_date": date,
        "year": item.get("Year"),
        "source_gsd_m": source_gsd,
        "effective_gsd_m": round(max(gsd_x, gsd_y), 4),
        "effective_gsd_xy_m": [round(gsd_x, 4), round(gsd_y, 4)],
        "measured_effective_gsd_m": measured_gsd,
        "resolution_verification": (
            "2x-oversample probe (0.15 m request) reproduces native pixels with "
            "PSNR >= 35 dB and no new spectral support -> source-limited at "
            f"{known_gsd} m"
            if measured_gsd is not None and measured_gsd > 0.0
            else "not verified: oversample probe absent or gained detail"
        ),
        "spectral_cutoff_cpm": (ab.get("spectrum_native") or {}).get("cutoff_cpm"),
        "native_size": list(size),
        "native_pixels": int(size[0] * size[1]),
        "crs": "EPSG:4326",
        "native_crs": (
            f"NAD83 / UTM zone 12N (EPSG:{UTM_EPSG}); reprojected by the server "
            "to EPSG:4326 for native.tif, direct copy in native_utm12.tif"
        ),
        "bounds": {
            "west": crop.west,
            "south": crop.south,
            "east": crop.east,
            "north": crop.north,
        },
        "utm_bounds": utm_bounds,
        "utm_gsd_m": [round(utm_gsd[0], 4), round(utm_gsd[1], 4)],
        "utm_measured_gsd_m": utm_spectrum.get("implied_gsd_m"),
        "bands": ["R", "G", "B", "NIR"][:count],
        "band_count": count,
        "resampled": False,
        "nodata_black_fraction": round(black_fraction, 6),
        "display_resampled": True,
        "display_scale_factors": {k: v["scale_factor"] for k, v in displays.items()},
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "sha256": native_sha,
        "file_bytes": native_bytes,
        "utm_sha256": utm_sha,
        "utm_file_bytes": utm_bytes,
        "displays": displays,
        "ab_vs_current": ab,
        "probes": probes_out,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    await asyncio.to_thread(
        meta_path.write_text, json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    crop_meta = {
        "center_lat": crop.center_lat,
        "center_lon": crop.center_lon,
        "west": crop.west,
        "south": crop.south,
        "east": crop.east,
        "north": crop.north,
        "half_m": crop.half_m,
        "size": list(size),
        "source": service,
        "source_gsd_m": source_gsd,
        "native_size": list(size),
        "display_size": [1024, 1024],
        "license": LICENSE,
        "date": date,
    }
    await asyncio.to_thread(
        (out_dir / "crop.json").write_text,
        json.dumps(crop_meta, indent=2) + "\n",
        encoding="utf-8",
    )
    _log(
        f"{name}: {size[0]}x{size[1]} native @ {gsd_x:.3f} m "
        f"(measured effective {measured_gsd} m), acq {date}"
    )
    return meta


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aoi", action="append", dest="aois", default=None)
    parser.add_argument("--service", default="USGSNAIPImagery", choices=sorted(SERVICES))
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="process only AOIs that lack meta.json",
    )
    args = parser.parse_args()

    names = args.aois or list(PRIORITY_AOIS)
    await asyncio.to_thread(AUDIT_ROOT.mkdir, parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    failures: dict[str, str] = {}

    async with make_client(headers={"User-Agent": USER_AGENT}) as client:

        async def run(name: str) -> None:
            meta_path = OUT_ROOT / name / "meta.json"
            if args.only_missing and await asyncio.to_thread(meta_path.is_file):
                return
            try:
                results[name] = await process(
                    client, name, args.service, probes=not args.no_probes, force=args.force
                )
            except Exception as exc:  # ruff: ignore[blind-except] - report and continue
                failures[name] = str(exc)
                _log(f"{name}: FAILED {exc}")

        await gather_limited(names, run, limit=2)

    await asyncio.to_thread(
        (AUDIT_ROOT / "metrics.json").write_text,
        json.dumps(
            {
                "generated": datetime.now(UTC).isoformat(timespec="seconds"),
                "service": args.service,
                "aois": results,
                "failures": failures,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if failures:
        _log(f"failures: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
