#!/usr/bin/env python
# ruff: file-ignore[suspicious-url-open-usage]
"""Triage native-tile candidates with real NAIP imagery."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.io import MemoryFile  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.views import derive_views, resize_views  # ruff: ignore[module-import-not-at-top-of-file]
from train_site_detector import _model  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]

DEM = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NAIP = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
MODEL = ROOT / "runs/osm_sites/site_detector.pt"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
CANDIDATES = ROOT / "runs/statewide"


def _fetch(service: str, params: dict[str, str], *, timeout: int = 120) -> bytes:
    url = f"{service}?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "earthmark/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = bytes(response.read())
            if data[:1] == b"{":
                msg = f"{service} returned JSON: {data[:200]!r}"
                raise ValueError(msg)  # ruff: ignore[raise-within-try]
            return data  # ruff: ignore[try-consider-else]
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last = exc
            time.sleep(min(10, 1 + attempt))
    assert last is not None
    raise last


def _fetch_tiff(service: str, bbox: tuple[float, float, float, float], *, pixel: str) -> np.ndarray:
    west, south, east, north = bbox
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326",
        "imageSR": "32612",
        "size": "512,512",
        "format": "tiff",
        "pixelType": pixel,
        "adjustAspectRatio": "false",
        "f": "image",
    }
    data = _fetch(service, params)
    with MemoryFile(data) as memory, memory.open() as dataset:
        return dataset.read().astype(np.float32)


def _bbox_around(lon: float, lat: float, half_m: float) -> tuple[float, float, float, float]:
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


DEDUPE_SCALE = 2000


def _dedupe_key(lon: float, lat: float) -> tuple[int, int]:
    return (round(lat * DEDUPE_SCALE), round(lon * DEDUPE_SCALE))


def _select_candidates(
    candidates: list[dict[str, Any]], *, top: int
) -> list[tuple[dict[str, Any], float, float]]:
    selected: list[tuple[dict[str, Any], float, float]] = []
    seen: set[tuple[int, int]] = set()
    ordered = sorted(candidates, key=lambda row: -float(row["probability"]))
    for candidate in ordered[:top]:
        lon0, lat0, lon1, lat1 = [float(v) for v in candidate["bbox_lonlat"]]
        lon, lat = (lon0 + lon1) / 2, (lat0 + lat1) / 2
        key = _dedupe_key(lon, lat)
        if key in seen:
            continue
        seen.add(key)
        selected.append((candidate, lon, lat))
    return selected


def triage_views(
    bbox: tuple[float, float, float, float], stats: dict[str, object]
) -> tuple[np.ndarray, float, float]:
    """Build the 10-channel triage tensor and its field metrics."""
    dem = _fetch_tiff(DEM, bbox, pixel="F32")[0]
    dem[~np.isfinite(dem)] = float(np.nanmedian(dem))
    terrain = derive_views(dem, 300.0 / 512.0, fast=False)
    naip = _fetch_tiff(NAIP, bbox, pixel="U8")
    if naip.shape[0] == 3:
        naip = np.concatenate([naip, naip.mean(axis=0, keepdims=True)], axis=0)
    orientation, ndvi = _field_metrics(naip[:4])
    naip = naip[:4] / 255.0
    views = np.concatenate([resize_views(terrain[:6], 384), resize_views(naip, 384)], axis=0)
    return apply_instance_stats(views, stats), orientation, ndvi


def _field_metrics(naip: np.ndarray) -> tuple[float, float]:
    """Return (row-periodicity contrast, mean NDVI) from a NAIP patch."""
    gray = naip[:3].astype(np.float32).mean(axis=0)
    gray -= gray.mean()
    gray /= float(gray.std() + 1e-6)
    window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    power = np.fft.fftshift(np.abs(np.fft.fft2(gray * window)))
    height, width = power.shape
    cy, cx = height // 2, width // 2
    yy, xx = np.indices(power.shape)
    freq_y = (yy - cy) / height
    freq_x = (xx - cx) / width
    radius = np.sqrt(freq_x**2 + freq_y**2)
    angle = np.degrees(np.arctan2(freq_y, freq_x)) % 180.0
    band = (radius >= 0.03) & (radius <= 0.35)
    bins = []
    for index in range(18):
        mask = band & (angle >= index * 10) & (angle < (index + 1) * 10)
        bins.append(float(power[mask].mean()))
    values = np.asarray(bins)
    contrast = float(values.max() / (values.mean() + 1e-9))
    red, nir = naip[0].astype(np.float32), naip[3].astype(np.float32)
    ndvi = float(((nir - red) / (nir + red + 1e-6)).mean())
    return contrast, ndvi


def _view(
    bbox: tuple[float, float, float, float],
    *,
    device: torch.device,
    model: torch.nn.Module,
    stats: dict[str, object],
) -> tuple[float, list[float], float, float]:
    views, orientation, ndvi = triage_views(bbox, stats)
    tensor = torch.from_numpy(views[None].astype(np.float32)).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probability = float(torch.softmax(logits[:, :2], dim=1)[0, 1].cpu())
        bbox_out = torch.sigmoid(logits[0, 2:]).cpu().numpy().tolist()
    return probability, [float(v) for v in bbox_out], orientation, ndvi


def triage_tile(
    candidates: list[dict[str, Any]],
    *,
    tile: str,
    top: int,
    device: torch.device,
    model: torch.nn.Module,
    stats: dict[str, object],
    min_probability: float,
    max_orientation: float,
) -> list[dict[str, Any]]:
    """Triage one tile's top candidates with the shared dedupe/output contract."""
    records: list[dict[str, Any]] = []
    for candidate, lon, lat in _select_candidates(candidates, top=top):
        try:
            probability, box, orientation, ndvi = _view(
                _bbox_around(lon, lat, 150.0),
                device=device,
                model=model,
                stats=stats,
            )
        except Exception as exc:  # ruff: ignore[blind-except]
            records.append(
                {
                    "tile": tile,
                    "error": type(exc).__name__,
                    "center_lon": lon,
                    "center_lat": lat,
                }
            )
            continue
        rejected = probability < min_probability or orientation > max_orientation
        records.append(
            {
                "tile": tile,
                "source_probability": float(candidate["probability"]),
                "naip_probability": round(probability, 6),
                "naip_bbox": box,
                "orientation_contrast": round(orientation, 4),
                "ndvi": round(ndvi, 4),
                "center_lon": lon,
                "center_lat": lat,
                "bbox_lonlat": candidate["bbox_lonlat"],
                "field_rejected": bool(rejected),
            }
        )
        print(f"{tile} {candidate['probability']:.4f}->{probability:.4f} {lon:.5f},{lat:.5f}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/statewide/triage.json")
    parser.add_argument("--min-probability", type=float, default=0.9)
    parser.add_argument("--max-orientation", type=float, default=1.8)
    args = parser.parse_args()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = _model().to(device)
    checkpoint = torch.load(MODEL, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records: list[dict[str, Any]] = []
    for path in sorted(CANDIDATES.glob("az_tile_*.json")):
        candidates = json.loads(path.read_text(encoding="utf-8"))
        records.extend(
            triage_tile(
                candidates,
                tile=path.stem,
                top=args.top,
                device=device,
                model=model,
                stats=stats,
                min_probability=args.min_probability,
                max_orientation=args.max_orientation,
            )
        )
    records.sort(key=lambda row: -float(row.get("naip_probability", -1.0)))
    args.out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} -> {args.out}")


if __name__ == "__main__":
    main()
