"""Chactún exact-mask supervision (CC BY 4.0).

Only the public Figshare artifacts are downloaded. The masks are 480x480 8-bit
rasters; the lidar archive supplies the visualisation tiles used as DEM proxies.
This is the primary exact-mask corpus, not Arizona evaluation data.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import zipfile
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import rasterio

from .base import SourceTile, sha256_file

DOI: Final[str] = "10.6084/m9.figshare.22202395"
MASKS_URL: Final[str] = "https://ndownloader.figshare.com/files/39460471"
LIDAR_URL: Final[str] = "https://ndownloader.figshare.com/files/39460468"
MASKS_NAME: Final[str] = "Chactun_ML_ready_masks.zip"
LIDAR_NAME: Final[str] = "Chactun_ML_ready_lidar.zip"
MASKS_BYTES: Final[int] = 4_708_369
LIDAR_BYTES: Final[int] = 1_127_853_461
LICENSE: Final[str] = "CC BY 4.0"
TILE_RE: Final[re.Pattern[str]] = re.compile(r"tile_(\d+)_mask_(building|platform|aguada)\.tif$")
CHUNK: Final[int] = 1 << 20


def _download(url: str, path: Path, expected: int) -> Path:
    if path.is_file() and path.stat().st_size == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as response:
        response.raise_for_status()
        digest = hashlib.sha256()
        with tmp.open("wb") as handle:
            for chunk in response.iter_bytes(CHUNK):
                handle.write(chunk)
                digest.update(chunk)
    size = tmp.stat().st_size
    if size != expected:
        tmp.unlink(missing_ok=True)
        msg = f"{url}: expected {expected} bytes, got {size}"
        raise RuntimeError(msg)
    tmp.replace(path)
    return path


async def download(root: Path) -> dict[str, Path]:
    """Download both public archives concurrently and return local paths."""
    mask_path = root / "raw" / "chactun" / MASKS_NAME
    lidar_path = root / "raw" / "chactun" / LIDAR_NAME

    def _mask() -> Path:
        return _download(MASKS_URL, mask_path, MASKS_BYTES)

    def _lidar() -> Path:
        return _download(LIDAR_URL, lidar_path, LIDAR_BYTES)

    return {
        "masks": await asyncio.to_thread(_mask),
        "lidar": await asyncio.to_thread(_lidar),
    }


def extract(paths: dict[str, Path], root: Path) -> dict[str, Path]:
    """Extract archives under ``raw/chactun`` idempotently."""
    out: dict[str, Path] = {}
    for name, archive in paths.items():
        target = root / "raw" / "chactun" / name
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        out[name] = target
    return out


def _first_tif(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


def _read_mask_union(tile_id: str, masks_root: Path) -> tuple[Path | None, int]:
    paths: list[Path] = []
    for kind in ("building", "platform", "aguada"):
        matches = sorted(masks_root.rglob(f"tile_{tile_id}_mask_{kind}.tif"))
        if matches:
            paths.append(matches[0])
    if not paths:
        return None, 0
    total = 0
    for path in paths:
        with rasterio.open(path) as ds:
            total += int((ds.read(1) > 0).sum())
    return paths[0], total


def build_rows(root: Path) -> list[SourceTile]:
    """Discover extracted Chactún tiles and return manifest rows.

    Each row points at the building mask as the canonical label; the dataset
    combines sibling platform and aguada masks from the same tile.
    """
    base = root / "raw" / "chactun"
    masks_root = base / "masks"
    lidar_root = base / "lidar"
    if not masks_root.exists():
        msg = f"Chactún masks not extracted under {masks_root}"
        raise FileNotFoundError(msg)
    mask_files = sorted(masks_root.rglob("tile_*_mask_building.tif"))
    if not mask_files:
        msg = f"no Chactún building masks under {masks_root}"
        raise FileNotFoundError(msg)

    lidar_candidates = sorted(lidar_root.rglob("*.tif")) if lidar_root.exists() else []
    rows: list[SourceTile] = []
    for mask_path in mask_files:
        match = TILE_RE.search(mask_path.name)
        if match is None:
            continue
        tile_id, _ = match.groups()
        lidar_match = next((path for path in lidar_candidates if f"tile_{tile_id}" in path.name), None)
        if lidar_match is None:
            lidar_match = next((path for path in lidar_candidates if f"tile_{tile_id}" in str(path)), None)
        if lidar_match is None:
            continue
        with rasterio.open(mask_path) as ds:
            height, width = ds.height, ds.width
            res = float(abs(ds.transform.a)) if ds.transform.a else 0.5
        with rasterio.open(lidar_match) as ds:
            lidar_res = float(abs(ds.transform.a)) if ds.transform.a else 0.5
        split = "test" if int(tile_id) % 10 == 9 else "val" if int(tile_id) % 10 == 8 else "train"
        rows.append(
            SourceTile(
                tile_id=f"chactun_{tile_id}",
                source="chactun",
                region="chactun",
                biome="tropical_forest",
                split=split,
                crs="local",
                gsd_m=0.5,
                fov_m=float(width) * 0.5,
                dem_path=str(lidar_match),
                label_path=str(mask_path),
                label_kind="public_external_mask",
                license=LICENSE,
                sha256=sha256_file(lidar_match),
                cached=True,
                meta={
                    "doi": DOI,
                    "mask_height": height,
                    "mask_width": width,
                    "label_platform": str(mask_path.with_name(mask_path.name.replace("building", "platform"))),
                    "label_aguada": str(mask_path.with_name(mask_path.name.replace("building", "aguada"))),
                },
            )
        )
    if not rows:
        msg = "Chactún masks exist but no matching lidar visualisations were found"
        raise RuntimeError(msg)
    return rows


def load_label(path: Path, *, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Read one Chactún mask, optionally resizing to ``shape``."""
    with rasterio.open(path) as ds:
        mask = ds.read(1)
    if shape is not None and mask.shape != shape:
        import cv2  # noqa: PLC0415

        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    # Chactún masks use 0 for the positive structure and 255 for background.
    return (mask == 0).astype(np.float32)


def inspect(root: Path) -> dict[str, Any]:
    """Return source state without downloading."""
    base = root / "raw" / "chactun"
    return {
        "doi": DOI,
        "masks_archive": str(base / MASKS_NAME),
        "masks_archive_bytes": (base / MASKS_NAME).stat().st_size
        if (base / MASKS_NAME).is_file()
        else 0,
        "lidar_archive": str(base / LIDAR_NAME),
        "lidar_archive_bytes": (base / LIDAR_NAME).stat().st_size
        if (base / LIDAR_NAME).is_file()
        else 0,
        "mask_tiles": len(list((base / "masks").rglob("tile_*_mask_building.tif")))
        if (base / "masks").exists()
        else 0,
        "lidar_tiles": len(list((base / "lidar").rglob("*.tif")))
        if (base / "lidar").exists()
        else 0,
    }
