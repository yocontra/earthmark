#!/usr/bin/env python3
"""Render aligned terrain previews for annotation crops and label their source.

Native ``lidar_hi`` previews are already registered. This script fills the
remaining crops from ``derived/<crop>/hillshade_315.tif`` by cropping the DEM
window to the annotation bounds. Crops with only a same-extent legacy preview
are copied verbatim. Output: ``data_hires/lidar_registered/<crop>.png`` plus a
``<crop>.json`` sidecar for every written preview with ``kind`` (``"lidar"`` or
``"dem_relief"``), ``source``, and ``native_resolution_m``.

The sidecar keeps the labeler honest: when crop metadata or the derived terrain
manifest marks DEM/no-lidar terrain, ``kind`` is ``"dem_relief"`` (10 m native
resolution unless recorded), so the view is labeled as 3DEP DEM terrain rather
than lidar. Otherwise the rendered source is treated as lidar at its raster
resolution.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Final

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
KIND_DEM: Final[str] = "dem_relief"
KIND_LIDAR: Final[str] = "lidar"
DEM_MARKERS: Final[tuple[str, ...]] = (
    "dem_relief",
    "dem relief",
    "3dep dem",
    "3dep elevation",
    "elevation imageserver",
    "dem fallback",
    "no lidar",
    "no-lidar",
    "no point cloud",
)
LIDAR_MARKERS: Final[tuple[str, ...]] = ("lidar",)

type JsonDict = dict[str, Any]


def _load_json(path: Path) -> JsonDict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _positive_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0.0 else None


def _explicit_kind(payload: JsonDict) -> str | None:
    for key in ("lidar", "is_lidar", "has_lidar", "has_point_cloud"):
        value = payload.get(key)
        if isinstance(value, bool):
            return KIND_LIDAR if value else KIND_DEM
    if (
        payload.get("no_lidar") is True
        or payload.get("no_point_cloud") is True
        or payload.get("dem_relief") is True
    ):
        return KIND_DEM
    if payload.get("dem") is True:
        return KIND_DEM
    dem_source = payload.get("dem_source")
    if isinstance(dem_source, str) and dem_source.strip():
        return KIND_DEM
    lidar_source = payload.get("lidar_source")
    if isinstance(lidar_source, str) and lidar_source.strip():
        return KIND_LIDAR
    for key in (
        "kind",
        "terrain_kind",
        "source_kind",
        "terrain_source",
        "terrain_type",
        "source",
        "terrain",
        "lidar_source",
        "dem_source",
    ):
        value = payload.get(key)
        if not isinstance(value, str):
            continue
        text = value.strip().lower()
        if not text:
            continue
        if (
            any(marker in text for marker in DEM_MARKERS)
            or text in {"dem", "dem_terrain", "3dep", "usgs 3dep"}
            or text.startswith("dem_")
        ):
            return KIND_DEM
        if any(marker in text for marker in LIDAR_MARKERS):
            return KIND_LIDAR
    return None


def _manifest_kind(manifest: JsonDict) -> str | None:
    lidar_inputs = manifest.get("lidar_inputs")
    if isinstance(lidar_inputs, list):
        return KIND_LIDAR if lidar_inputs else KIND_DEM
    explicit = _explicit_kind(manifest)
    if explicit is not None:
        return explicit
    ground = manifest.get("ground")
    if isinstance(ground, dict) and ground:
        return KIND_LIDAR
    source_dem = manifest.get("source_dem")
    if isinstance(source_dem, str) and source_dem:
        return KIND_LIDAR if source_dem.lower().endswith((".laz", ".las")) else KIND_DEM
    return None


def _terrain_kind(
    meta: JsonDict,
    legacy_meta: JsonDict | None,
    manifest: JsonDict | None,
) -> str:
    for payload in (meta, legacy_meta):
        if payload is not None:
            kind = _explicit_kind(payload)
            if kind is not None:
                return kind
    if manifest is not None:
        kind = _manifest_kind(manifest)
        if kind is not None:
            return kind
    return KIND_LIDAR


def _native_resolution(
    meta: JsonDict,
    legacy_meta: JsonDict | None,
    manifest: JsonDict | None,
    kind: str,
    *,
    raster_resolution: float | None,
) -> float:
    for payload in (meta, legacy_meta, manifest):
        if payload is not None:
            recorded = _positive_float(payload.get("native_resolution_m"))
            if recorded is not None:
                return recorded
    if kind == KIND_DEM:
        return 10.0
    if raster_resolution is not None:
        number = _positive_float(raster_resolution)
        if number is not None:
            return number
    if manifest is not None:
        for key in ("resolution_m", "measurement_resolution_m"):
            number = _positive_float(manifest.get(key))
            if number is not None:
                return number
    for payload in (meta, legacy_meta):
        if payload is not None:
            number = _positive_float(payload.get("resolution_m"))
            if number is not None:
                return number
    return 1.0


def _source_string(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_sidecar(out_path: Path, *, kind: str, source: str, native_resolution_m: float) -> None:
    out_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "kind": kind,
                "source": source,
                "native_resolution_m": native_resolution_m,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _render_derived(
    crop: str,
    meta: dict[str, Any],
    transformer: Transformer,
) -> tuple[np.ndarray, float] | None:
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
        resolution = float(abs(dataset.transform.a))
    if array.size == 0:
        return None
    finite = array[np.isfinite(array)]
    if not finite.size:
        return None
    low, high = np.percentile(finite, [2.0, 98.0])
    if high <= low:
        high = low + 1.0
    image = np.clip((array - low) / (high - low) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), resolution


def _legacy_same_extent(crop: str, meta: dict[str, Any]) -> Path | None:
    png = LEGACY_DIR / f"{crop}.png"
    sidecar = LEGACY_DIR / f"{crop}.json"
    if not png.is_file() or not sidecar.is_file():
        return None
    old = _load_json(sidecar)
    if old is None:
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
        meta = _load_json(meta_path)
        if meta is None:
            continue
        manifest = _load_json(DERIVED_DIR / crop / "manifest.json")
        # The 1 m render is generated against the current annotation bounds;
        # prefer it when present. Derived hillshades can predate a recenter.
        legacy = _legacy_same_extent(crop, meta)
        if legacy is not None:
            out_path = OUT / f"{crop}.png"
            shutil.copy2(legacy, out_path)
            legacy_meta = _load_json(legacy.with_suffix(".json"))
            kind = _terrain_kind(meta, legacy_meta, manifest)
            native = _native_resolution(
                meta,
                legacy_meta,
                manifest,
                kind,
                raster_resolution=None,
            )
            _write_sidecar(
                out_path,
                kind=kind,
                source=_source_string(legacy),
                native_resolution_m=native,
            )
            written += 1
            continue
        rendered = _render_derived(crop, meta, transformer)
        if rendered is not None:
            image, raster_resolution = rendered
            out_path = OUT / f"{crop}.png"
            cv2.imwrite(str(out_path), image)
            kind = _terrain_kind(meta, None, manifest)
            native = _native_resolution(
                meta,
                None,
                manifest,
                kind,
                raster_resolution=raster_resolution,
            )
            _write_sidecar(
                out_path,
                kind=kind,
                source=_source_string(DERIVED_DIR / crop / "hillshade_315.tif"),
                native_resolution_m=native,
            )
            written += 1
    print(f"wrote {written} registered terrain previews to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
