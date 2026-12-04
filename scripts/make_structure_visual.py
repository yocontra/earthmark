#!/usr/bin/env python3
"""Render structure-focused lidar layers for the labeling harness.

The bare-earth DEM is the right surface for terrain, but it deliberately
removes non-ground returns -- including low masonry walls.  For *visual*
labeling we therefore combine:

* a hillshade of the bare-earth DEM (context), and
* a high-pass filter of the lidar intensity of ground returns (wall edges).

The intensity channel is what makes the low, dry-laid stone courses visible on
sites like ``heldout_03`` where a ground-only DEM has almost no wall relief.

Outputs, per crop::

    data_hires/lidar_hi/<crop>/structure_0p25m_preview.png
    data_hires/lidar_hi/<crop>/structure_0p25m_preview.tif
    meta.json: structure_visual {method, resolution_m, inputs, ranges}

The PNG is exactly the annotation extent at 1024 px, so it registers with the
satellite crop and existing labels.  It is a display product; measurements
continue to use ``dem_0p25m`` / ``dem_0p5m``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
LIDAR_DIR = ROOT / "data_hires" / "lidar_hi"
RAW_DIR = LIDAR_DIR / "_raw"
RES = 0.25
MEDIAN_PX = 3
EDGE_SIGMA_M = 0.75
EDGE_WEIGHT = 0.65
PNG_SIZE = 1024


def _raw_laz(crop: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"*/{crop}_aoi_ept.laz"))
    if not matches:
        msg = f"no raw EPT lidar cache for {crop}"
        raise FileNotFoundError(msg)
    return matches[0]


def _run_pdal(stages: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump({"pipeline": stages}, handle)
        path = Path(handle.name)
    try:
        subprocess.run(  # noqa: S603
            ["pdal", "pipeline", str(path)],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr[-4000:]) from exc
    finally:
        path.unlink(missing_ok=True)


def _raster(path: Path, *, nodata: float = -9999.0) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(path) as ds:
        array = ds.read(1).astype(np.float32)
        transform = ds.transform
    array[array <= nodata + 1.0] = np.nan
    return array, transform


def _stretch(array: np.ndarray, *, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    finite = array[np.isfinite(array)]
    if not finite.size:
        msg = "all-nodata raster"
        raise RuntimeError(msg)
    lo, hi = np.percentile(finite, [low, high])
    return np.clip((array - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _hillshade(dem: np.ndarray, res: float) -> np.ndarray:
    filled = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    gy, gx = np.gradient(filled, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    zenith = np.radians(90.0 - 35.0)
    azimuth = np.radians(315.0)
    shade = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def render(crop: str) -> dict[str, Any]:
    out_dir = LIDAR_DIR / crop
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dx, dy, dx2, dy2 = (float(v) for v in meta["bounds_projected"])
    width = round((dx2 - dx) / RES)
    height = round((dy2 - dy) / RES)
    stage = out_dir / f"_structure_{crop}"
    stage.mkdir(exist_ok=True)
    surface_tif = stage / "surface.tif"
    intensity_tif = stage / "intensity.tif"
    raw = _raw_laz(crop)
    bounds = f"([{dx},{dx2}],[{dy},{dy2}])"
    common = {
        "resolution": RES,
        "origin_x": dx,
        "origin_y": dy,
        "width": width,
        "height": height,
        "nodata": -9999.0,
    }
    _run_pdal(
        [
            {"type": "readers.las", "filename": str(raw)},
            {"type": "filters.crop", "bounds": bounds},
            {
                "type": "writers.gdal",
                "filename": str(surface_tif),
                "radius": 0.8,
                "power": 2.0,
                "output_type": "idw",
                "dimension": "Z",
                **common,
            },
        ]
    )
    _run_pdal(
        [
            {"type": "readers.las", "filename": str(raw)},
            {"type": "filters.crop", "bounds": bounds},
            {"type": "filters.range", "limits": "Classification[2:2]"},
            {
                "type": "writers.gdal",
                "filename": str(intensity_tif),
                "radius": 0.8,
                "power": 2.0,
                "output_type": "mean",
                "dimension": "Intensity",
                **common,
            },
        ]
    )
    surface, _transform = _raster(surface_tif)
    intensity, _ = _raster(intensity_tif)
    if surface.shape != (height, width) or intensity.shape != (height, width):
        msg = f"unexpected raster shape {surface.shape} / {intensity.shape}"
        raise RuntimeError(msg)

    # Smooth single-pulse noise without erasing 0.6--1 m wall courses.
    surface = ndimage.median_filter(
        np.where(np.isfinite(surface), surface, np.nanmedian(surface)), MEDIAN_PX
    )
    intensity = ndimage.median_filter(
        np.where(np.isfinite(intensity), intensity, np.nanmedian(intensity)), MEDIAN_PX
    )
    edges = intensity - ndimage.gaussian_filter(intensity, EDGE_SIGMA_M / RES)
    edges = _stretch(edges, low=1.0, high=99.0)

    shade_path = out_dir / "hillshade_multi_0p25m_preview.tif"
    if shade_path.is_file():
        shade, _ = _raster(shade_path)
        if shade.shape != surface.shape:
            shade = np.array(
                Image.fromarray(shade).resize(
                    (surface.shape[1], surface.shape[0]), Image.Resampling.BILINEAR
                )
            )
        shade = shade.astype(np.float32)
    else:
        shade = _hillshade(surface, RES) * 255.0
    shade = _stretch(shade, low=1.0, high=99.0)
    combined = np.clip((1.0 - EDGE_WEIGHT) * shade + EDGE_WEIGHT * edges, 0.0, 1.0)
    image = Image.fromarray((combined * 255.0).astype(np.uint8))
    image.resize((PNG_SIZE, PNG_SIZE), Image.Resampling.LANCZOS).save(
        out_dir / "structure_0p25m_preview.png", optimize=True
    )

    info = {
        "method": "lidar ground intensity high-pass + bare-earth multi-hillshade",
        "resolution_m": RES,
        "edge_sigma_m": EDGE_SIGMA_M,
        "edge_weight": EDGE_WEIGHT,
        "median_px": MEDIAN_PX,
        "surface_interpolation": "PDAL writers.gdal IDW all returns",
        "intensity_interpolation": "PDAL writers.gdal mean, class 2",
        "extent": [dx, dy, dx2, dy2],
        "shape": [height, width],
        "display_px": PNG_SIZE,
        "source_raw": str(raw.relative_to(ROOT)),
        "display_only": True,
    }
    meta["structure_visual"] = info
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"crop": crop, **info}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", nargs="+", help="crop names, or 'all'")
    args = parser.parse_args()
    crops = args.crops
    if crops == ["all"]:
        crops = sorted(
            p.name for p in LIDAR_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")
        )
    for crop in crops:
        try:
            info = render(crop)
            print(json.dumps(info, indent=2))
        except Exception as exc:  # noqa: BLE001 - batch continues on unavailable sources
            print(f"skip {crop}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
