#!/usr/bin/env python3
"""Render the structure-focused lidar layer used by the labeling harness.

A bare-earth DEM is the right surface for terrain, but it deliberately removes
non-ground returns, including low masonry walls.  The structure layer therefore
builds a 0.10 m surface from **all returns** and renders a local-relief residual
(0.5 m high-pass).  This preserves 0.6--1 m wall courses, which disappear in a
ground-only DEM or a bank of coarse hillshades.

The display image is placed in legacy annotation-crop pixel space (the vertical
stretch used by older labels) so that existing AI/human polygons and the
satellite image register without moving.  The native GeoTIFF is not warped;
this is display-only.

Outputs, per crop::

    data_hires/lidar_hi/<crop>/structure_0p1m_preview.png
    data_hires/lidar_hi/<crop>/structure_legacy.png
    meta.json: structure_visual {...}

The measurement surfaces remain ``dem_0p25m`` / ``dem_0p5m``.
"""

from __future__ import annotations

import argparse
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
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
RES = 0.10
MEDIAN_PX = 3
RELIEF_SIGMA_M = 0.5
MAX_HAG_M = 3.0
PNG_SIZE = 1024
STRETCH = (1.0, 99.0)
NODATA = -9999.0


def _raw_laz(crop: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"*/{crop}_aoi_ept.laz"))
    if not matches:
        msg = f"no raw EPT lidar cache for {crop}"
        raise FileNotFoundError(msg)
    return matches[0]


def _run_pdal(stages: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as handle:
        json.dump({"pipeline": stages}, handle)
        path = Path(handle.name)
    try:
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            ["pdal", "pipeline", str(path)],  # ruff: ignore[start-process-with-partial-path]
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr[-4000:]) from exc
    finally:
        path.unlink(missing_ok=True)


def _stretch(array: np.ndarray, *, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    finite = array[np.isfinite(array)]
    if not finite.size:
        msg = "all-nodata raster"
        raise RuntimeError(msg)
    lo, hi = np.percentile(finite, [low, high])
    return np.clip((array - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _legacy_align(image: Image.Image, out_dir: Path) -> Image.Image:
    """Place the display image in the legacy annotation-crop pixel space."""
    manifest = out_dir / "lrm_legacy.json"
    if not manifest.is_file():
        return image
    data = json.loads(manifest.read_text(encoding="utf-8"))
    target_height = int(data["target_height_px"])
    top = int(data["top_px"])
    canvas = Image.new("L", (PNG_SIZE, PNG_SIZE), 32)
    canvas.paste(image.resize((PNG_SIZE, target_height), Image.Resampling.LANCZOS), (0, top))
    return canvas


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
    raw = _raw_laz(crop)
    ground_dem = out_dir / "dem_0p25m.tif"
    if not ground_dem.is_file():
        ground_dem = out_dir / "dem_0p25m_preview.tif"
    if not ground_dem.is_file():
        msg = f"ground DEM missing for {crop}: {ground_dem}"
        raise FileNotFoundError(msg)
    bounds = f"([{dx},{dx2}],[{dy},{dy2}])"
    _run_pdal(
        [
            {"type": "readers.las", "filename": str(raw)},
            {"type": "filters.reprojection", "out_srs": "EPSG:26912"},
            {"type": "filters.crop", "bounds": bounds},
            {"type": "filters.hag_dem", "raster": str(ground_dem)},
            {"type": "filters.range", "limits": f"HeightAboveGround[-1:{MAX_HAG_M}]"},
            {
                "type": "writers.gdal",
                "filename": str(surface_tif),
                "resolution": RES,
                "radius": 0.45,
                "power": 2.0,
                "output_type": "idw",
                "origin_x": dx,
                "origin_y": dy,
                "width": width,
                "height": height,
                "nodata": NODATA,
                "dimension": "Z",
            },
        ]
    )
    with rasterio.open(surface_tif) as ds:
        surface = ds.read(1).astype(np.float32)
    surface[surface <= NODATA + 1.0] = np.nan
    if surface.shape != (height, width):
        msg = f"unexpected raster shape {surface.shape} != {(height, width)}"
        raise RuntimeError(msg)

    filled = np.where(np.isfinite(surface), surface, np.nanmedian(surface))
    filled = ndimage.median_filter(filled, MEDIAN_PX)
    relief = filled - ndimage.gaussian_filter(filled, RELIEF_SIGMA_M / RES)
    normalized = _stretch(relief, low=STRETCH[0], high=STRETCH[1])
    native = Image.fromarray((normalized * 255.0).astype(np.uint8))
    native.resize((PNG_SIZE, PNG_SIZE), Image.Resampling.LANCZOS).save(
        out_dir / "structure_0p1m_preview.png", optimize=True
    )
    legacy = _legacy_align(native, out_dir)
    legacy.save(out_dir / "structure_legacy.png", optimize=True)

    info = {
        "method": "0.10 m low-structure surface local relief (vegetation filtered)",
        "resolution_m": RES,
        "median_px": MEDIAN_PX,
        "relief_sigma_m": RELIEF_SIGMA_M,
        "max_height_above_ground_m": MAX_HAG_M,
        "returns": "all",
        "stretch_percentiles": list(STRETCH),
        "surface_interpolation": "PDAL writers.gdal IDW, HAG-filtered all returns",
        "extent": [dx, dy, dx2, dy2],
        "shape": [height, width],
        "display_px": PNG_SIZE,
        "legacy_aligned": (out_dir / "lrm_legacy.json").is_file(),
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
        except Exception as exc:  # ruff: ignore[blind-except] - batch continues on unavailable sources
            print(f"skip {crop}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
