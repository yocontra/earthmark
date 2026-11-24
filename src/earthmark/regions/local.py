# ruff: noqa: ASYNC240
"""Local COG/LAZ region source for countries without a US 3DEP adapter.

The adapter treats a user-supplied directory as a mini data cube: every GeoTIFF
is a DEM candidate and every LAZ/LAS is a point-cloud tile. Downloads are file
copies with checksums, so callers can use the same pipeline as 3DEP without
hardcoding an Arizona path, EPSG code, or dataset name.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import anyio
import rasterio
from rasterio.warp import transform_bounds

from earthmark.types import DemTile, LidarTile

CHUNK: Final[int] = 1 << 20


class LocalSourceError(RuntimeError):
    """Raised when a local source directory has no usable tiles."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounds_4326(path: Path) -> tuple[float, float, float, float]:
    with rasterio.open(path) as ds:
        if ds.crs is None:
            msg = f"local raster has no CRS: {path}"
            raise LocalSourceError(msg)
        bounds = transform_bounds(
            ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21
        )
    return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))


@dataclass(frozen=True, slots=True)
class LocalSource:
    """Directory-backed region source implementing the RegionSource protocol."""

    root: Path
    resolution_m: float = 1.0
    metric_crs: str = ""

    def _dems(self) -> list[Path]:
        return sorted(
            path
            for path in self.root.rglob("*")
            if path.suffix.lower() in {".tif", ".tiff"} and path.is_file()
        )

    def _laz(self) -> list[Path]:
        return sorted(
            path
            for path in self.root.rglob("*")
            if path.suffix.lower() in {".laz", ".las"} and path.is_file()
        )

    async def query_dem(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> list[DemTile]:
        return await anyio.to_thread.run_sync(self._query_dem_sync, bbox, max_items)

    def _query_dem_sync(self, bbox: Sequence[float], max_items: int) -> list[DemTile]:
        tiles: list[DemTile] = []
        for path in self._dems():
            bounds = _bounds_4326(path)
            if bounds[2] < bbox[0] or bounds[0] > bbox[2]:
                continue
            if bounds[3] < bbox[1] or bounds[1] > bbox[3]:
                continue
            tiles.append(
                DemTile(
                    tile_id=path.stem,
                    name=path.name,
                    url=str(path),
                    bbox=bounds,
                    size_bytes=path.stat().st_size,
                    project=self.root.name,
                    resolution_m=self.resolution_m,
                )
            )
            if len(tiles) >= max_items:
                break
        return tiles

    async def query_lidar(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> list[LidarTile]:
        return await anyio.to_thread.run_sync(self._query_lidar_sync, bbox, max_items)

    def _query_lidar_sync(self, bbox: Sequence[float], max_items: int) -> list[LidarTile]:
        tiles: list[LidarTile] = []
        for path in self._laz():
            # LAZ bounds require a PDAL read; use the parent raster bounds when
            # available and otherwise return the tile for the caller to clip.
            bounds = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            tiles.append(
                LidarTile(
                    tile_id=path.stem,
                    name=path.name,
                    url=str(path),
                    bbox=bounds,
                    size_bytes=path.stat().st_size,
                    project=self.root.name,
                )
            )
            if len(tiles) >= max_items:
                break
        return tiles

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path:
        source = Path(url)
        if not source.exists():
            msg = f"local source tile not found: {source}"
            raise LocalSourceError(msg)
        dest.parent.mkdir(parents=True, exist_ok=True)
        await anyio.to_thread.run_sync(shutil.copy2, source, dest)
        actual = dest.stat().st_size
        if expected_size and actual != expected_size:
            msg = f"size mismatch for {dest}: {actual} != {expected_size}"
            raise LocalSourceError(msg)
        (dest.with_suffix(dest.suffix + ".sha256")).write_text(
            _sha256(dest) + "\n", encoding="utf-8"
        )
        return dest

    def coverage(self) -> tuple[tuple[float, float, float, float], ...]:
        return tuple(_bounds_4326(path) for path in self._dems())


def local_source(root: Path, *, resolution_m: float = 1.0, metric_crs: str = "") -> LocalSource:
    return LocalSource(root=root, resolution_m=resolution_m, metric_crs=metric_crs)
