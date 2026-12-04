"""Render aligned LiDAR previews from each annotation crop's terrain raster.

Native ``lidar_hi`` previews are already registered. This script fills the
remaining crops from ``derived/<crop>/hillshade_315.tif`` by cropping the DEM
window to the annotation bounds. Crops with only a same-extent legacy preview
are copied verbatim. Output: ``data_hires/lidar_registered/<crop>.png``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
OUT: Final[Path] = ROOT / "data_hires" / "lidar_registered"
ANNOTATION_DIR: Final[Path] = ROOT / "data_hires" / "annotation_crops"
DERIVED_DIR: Final[Path] = ROOT / "data_hires" / "derived"
LEGACY_DIR: Final[Path] = ROOT / "data_hires" / "lidar_crops"
SIZE: Final[int] = 1024
EXTENT_KEYS: Final[tuple[str, ...]] = ("west", "south", "east", "north", "half_m")


def _render_derived(
    crop: str,
    meta: dict[str, object],
    transformer: Transformer,
) -> np.ndarray | None:
    source = DERIVED_DIR / crop / "hillshade_315.tif"
    if not source.is_file():
        return None
    bounds = [float(meta[key]) for key in ("west", "south", "east", "north")]
    xs, ys = transformer.transform([bounds[0], bounds[2]], [bounds[1], bounds[3]])
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)
    with rasterio.open(source) as dataset:
        window = from_bounds(left, bottom, right, top, transform=dataset.transform)
        window = window.round_offsets().round_lengths()
        array = dataset.read(1, window=window)
    if array.size == 0:
        return None
    finite = array[np.isfinite(array)]
    if not finite.size:
        return None
    low, high = np.percentile(finite, [2.0, 98.0])
    if high <= low:
        high = low + 1.0
    image = np.clip((array - low) / (high - low) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def _legacy_same_extent(crop: str, meta: dict[str, object]) -> Path | None:
    png = LEGACY_DIR / f"{crop}.png"
    sidecar = LEGACY_DIR / f"{crop}.json"
    if not png.is_file() or not sidecar.is_file():
        return None
    old = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(old, dict):
        return None
    if all(old.get(key) == meta.get(key) for key in EXTENT_KEYS):
        return png
    return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    written = 0
    for meta_path in sorted(ANNOTATION_DIR.glob("*.json")):
        crop = meta_path.stem
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            continue
        # The 1 m render is generated against the current annotation bounds;
        # prefer it when present. Derived hillshades can predate a recenter.
        legacy = _legacy_same_extent(crop, meta)
        if legacy is not None:
            shutil.copy2(legacy, OUT / f"{crop}.png")
            written += 1
            continue
        image = _render_derived(crop, meta, transformer)
        if image is not None:
            cv2.imwrite(str(OUT / f"{crop}.png"), image)
            written += 1
    print(f"wrote {written} registered LiDAR previews to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
