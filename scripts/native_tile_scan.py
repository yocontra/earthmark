#!/usr/bin/env python
# ruff: file-ignore[suspicious-subprocess-import, subprocess-without-shell-equals-true]
"""Native-resolution scan of a 1 m DEM tile, one window at a time."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import rasterio  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from pyproj import Transformer  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.enums import Resampling  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.warp import transform_bounds  # ruff: ignore[module-import-not-at-top-of-file]
from rasterio.windows import Window  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.instance_data import apply_instance_stats  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.views import derive_views, resize_views  # ruff: ignore[module-import-not-at-top-of-file]
from train_site_detector import _model  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]

MODEL = ROOT / "runs/osm_sites/site_detector.pt"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
CACHE = Path(os.environ.get("EARTHMARK_TILE_CACHE", ROOT / "runs/statewide/cache"))
NAIP_SERVICE = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
NAIP_SIZE = 1024


def _has_tiff_magic(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(4) in {b"II*\x00", b"MM\x00*"}


def _crop_geo(dataset: rasterio.DatasetReader, window: Window) -> tuple[float, float, float, float]:
    transform = dataset.window_transform(window)
    left, top = transform * (0, 0)
    right, bottom = transform * (window.width, window.height)
    transformer = Transformer.from_crs(dataset.crs, "EPSG:4326", always_xy=True)
    lon0, lat1 = transformer.transform(left, top)
    lon1, lat0 = transformer.transform(right, bottom)
    return float(lon0), float(lat0), float(lon1), float(lat1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--stride", type=int, default=300)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--skip-naip", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{args.name}.tif"
    if path.is_file() and not _has_tiff_magic(path):
        path.unlink(missing_ok=True)
    if not path.is_file():
        import shutil
        import subprocess

        curl = shutil.which("curl")
        if curl is None:
            msg = "curl is required"
            raise RuntimeError(msg)
        print(f"downloading {args.url}")
        path.unlink(missing_ok=True)

        def _curl(extra: list[str]) -> int:
            return subprocess.run(  # ty: ignore[no-matching-overload, unsound-return]
                [
                    curl,
                    "-L",
                    "--fail",
                    "--retry",
                    "20",
                    "--retry-all-errors",
                    "--retry-delay",
                    "3",
                    *extra,
                    "-o",
                    str(path),
                    args.url,
                ],
                check=False,
            ).returncode

        code = _curl([])
        if code != 0 or not path.is_file() or not _has_tiff_magic(path):
            path.unlink(missing_ok=True)
            msg = f"download failed or returned non-TIFF (curl exit {code})"
            raise RuntimeError(msg)
    print("opened", path, path.stat().st_size / 1e6, "MB")
    naip_path = CACHE / f"{args.name}_naip.tif"
    if not args.skip_naip and not naip_path.is_file():
        import urllib.parse

        with rasterio.open(path) as dataset:
            west, south, east, north = transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)
        params = {
            "bbox": f"{west},{south},{east},{north}",
            "bboxSR": "4326",
            "imageSR": "32612",
            "size": f"{NAIP_SIZE},{NAIP_SIZE}",
            "format": "tiff",
            "pixelType": "U8",
            "interpolation": "RSP_Bilinear",
            "adjustAspectRatio": "false",
            "f": "image",
        }
        naip_url = f"{NAIP_SERVICE}?{urllib.parse.urlencode(params)}"
        print("fetching NAIP", flush=True)
        import shutil
        import subprocess

        curl = shutil.which("curl")
        if curl is None:
            msg = "curl is required"
            raise RuntimeError(msg)

        def _naip_curl(extra: list[str]) -> int:
            return subprocess.run(
                [
                    curl,
                    "-L",
                    "--fail",
                    "--retry",
                    "3",
                    "--retry-all-errors",
                    "--retry-delay",
                    "1",
                    "--connect-timeout",
                    "30",
                    *extra,
                    "-o",
                    str(naip_path),
                    naip_url,
                ],
                check=False,
            ).returncode

        code = _naip_curl([])
        if (
            code != 0
            or not naip_path.is_file()
            or not naip_path.read_bytes()[:4].startswith((b"II*\x00", b"MM\x00*"))
        ):
            print(f"NAIP unavailable (curl {code}); continuing with zero NAIP", flush=True)
            naip_path.unlink(missing_ok=True)
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _model().to(device)
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = []
    started = time.time()
    count = 0
    with rasterio.open(path) as dataset:
        naip_ds = None if args.skip_naip or not naip_path.is_file() else rasterio.open(naip_path)
        for y in range(0, dataset.height - args.window + 1, args.stride):
            for x in range(0, dataset.width - args.window + 1, args.stride):
                dem = dataset.read(
                    1,
                    window=Window(x, y, args.window, args.window),  # ty: ignore[too-many-positional-arguments]
                ).astype(np.float32)
                if not np.isfinite(dem).any():
                    continue
                nan_mask = ~np.isfinite(dem)
                dem[nan_mask] = float(np.nanmedian(dem))
                terrain = derive_views(dem, 1.0, fast=False)
                if naip_ds is None:
                    naip = np.zeros((4, 384, 384), dtype=np.float32)
                else:
                    nx = round(x / dataset.width * naip_ds.width)
                    ny = round(y / dataset.height * naip_ds.height)
                    nw = max(2, round(args.window / dataset.width * naip_ds.width))
                    nh = max(2, round(args.window / dataset.height * naip_ds.height))
                    naip = naip_ds.read(
                        out_shape=(naip_ds.count, 384, 384),
                        window=Window(nx, ny, nw, nh),  # ty: ignore[too-many-positional-arguments]
                        resampling=Resampling.bilinear,
                    ).astype(np.float32)
                    if naip.shape[0] == 3:
                        naip = np.concatenate([naip, naip.mean(axis=0, keepdims=True)], axis=0)
                    naip = np.clip(naip[:4] / 255.0, 0, 1)
                views = np.concatenate([resize_views(terrain[:6], 384), naip], axis=0)
                views = apply_instance_stats(views, stats)
                tensor = torch.from_numpy(views[None].astype(np.float32)).to(device)
                with torch.no_grad():
                    logits = model(tensor)
                    probability = float(torch.softmax(logits[:, :2], dim=1)[0, 1].cpu())
                count += 1
                if probability >= args.threshold:
                    bbox = torch.sigmoid(logits[0, 2:]).cpu().numpy()
                    lon0, lat0, lon1, lat1 = _crop_geo(
                        dataset,
                        Window(x, y, args.window, args.window),  # ty: ignore[too-many-positional-arguments]
                    )
                    bx0, by0, bx1, by1 = [float(v) for v in bbox]
                    records.append(
                        {
                            "name": args.name,
                            "probability": probability,
                            "window": [x, y],
                            "bbox_lonlat": [
                                lon0 + bx0 * (lon1 - lon0),
                                lat1 - by1 * (lat1 - lat0),
                                lon0 + bx1 * (lon1 - lon0),
                                lat1 - by0 * (lat1 - lat0),
                            ],
                        }
                    )
                if count % 100 == 0:
                    elapsed = time.time() - started
                    print(
                        f"{count} windows {elapsed:.1f}s {count / max(elapsed, 1e-6):.2f}/s "
                        f"hits={len(records)}",
                        flush=True,
                    )
    out = ROOT / "runs/statewide" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"done {count} windows {time.time() - started:.1f}s hits={len(records)} -> {out}")


if __name__ == "__main__":
    main()
