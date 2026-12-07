# ruff: file-ignore[blocking-path-method-in-async-function]
"""Hi-res data preflight, QL1 lidar fetch, and terrain orchestration.

The rules here are deliberately strict: a sample AOI must have QL1-quality
point density (>=8 points/m^2 inferred from the LAS header) and the union of
downloaded 1 km tiles must contain the AOI plus its 200 m clip. Training AOIs
that fail preflight are dropped, never silently replaced with 1 m DEMs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, cast

import anyio
import httpx
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from earthmark.geo import bbox_around
from earthmark.hires import HIRES_RESOLUTION_M, aoi_bbox, metric_crs_for, project_geometry
from earthmark.regions.us_3dep import US3DEP
from earthmark.terrain import TerrainError, TerrainResult, build_terrain, validate_terrain
from earthmark.types import LidarTile

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

    from earthmark.config import RegionConfig

LOGGER = logging.getLogger(__name__)

SAMPLE_CLIP_M: Final[float] = 200.0
COVERAGE_TOLERANCE_M: Final[float] = 1.0
QL1_MIN_DENSITY: Final[float] = 8.0
QL2_MIN_DENSITY: Final[float] = 2.0
BACKOFF_S: Final[tuple[float, ...]] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
BROWSER_UA: Final[str] = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
HTTP_OK: Final[int] = 200
HTTP_RETRY: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
LAS_HEADER_BYTES: Final[int] = 375
LAS_LEGACY_COUNT_OFFSET: Final[int] = 107
LAS_14_COUNT_OFFSET: Final[int] = 247
LAS_14_HEADER_MIN: Final[int] = 255
CHUNK_SIZE: Final[int] = 1 << 20
SAMPLE_MIN_TILES: Final[int] = 4


class PreflightError(RuntimeError):
    """Raised when an AOI cannot satisfy the QL1/coverage contract."""


@dataclass(frozen=True, slots=True)
class TileProbe:
    tile_id: str
    url: str
    bbox: tuple[float, float, float, float]
    size_bytes: int
    project: str
    point_count: int | None
    density_per_m2: float | None
    quality_level: str
    sha256: str = ""


@dataclass(frozen=True, slots=True)
class AoiPreflight:
    aoi: str
    role: str
    bbox: tuple[float, float, float, float]
    clip_bbox: tuple[float, float, float, float]
    tile_count: int
    total_bytes: int
    project: str
    quality_level: str
    coverage_ok: bool
    coverage_missing_m2: float
    density_per_m2: float | None
    tiles: tuple[TileProbe, ...]
    passed: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "aoi": self.aoi,
            "role": self.role,
            "bbox": list(self.bbox),
            "clip_bbox": list(self.clip_bbox),
            "tile_count": self.tile_count,
            "total_bytes": self.total_bytes,
            "project": self.project,
            "quality_level": self.quality_level,
            "coverage_ok": self.coverage_ok,
            "coverage_missing_m2": self.coverage_missing_m2,
            "density_per_m2": self.density_per_m2,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "tiles": [
                {
                    "tile_id": tile.tile_id,
                    "url": tile.url,
                    "bbox": list(tile.bbox),
                    "size_bytes": tile.size_bytes,
                    "project": tile.project,
                    "point_count": tile.point_count,
                    "density_per_m2": tile.density_per_m2,
                    "quality_level": tile.quality_level,
                    "sha256": tile.sha256,
                }
                for tile in self.tiles
            ],
        }


def aoi_clip_bbox(
    cfg: RegionConfig,
    aoi: str,
    *,
    clip_m: float = SAMPLE_CLIP_M,
) -> tuple[float, float, float, float]:
    bbox = aoi_bbox(cfg, aoi)
    lat = (bbox[1] + bbox[3]) / 2.0
    lon = (bbox[0] + bbox[2]) / 2.0
    expanded = aoi_bbox(cfg, aoi)
    if cfg.aois[aoi].center is not None:
        return bbox_around(lat, lon, float(cfg.aois[aoi].buffer_m) + clip_m)
    return expanded


def _tile_area_m2(tile: LidarTile, crs: str) -> float:
    geometry = project_geometry(box(*tile.bbox), crs)
    return float(geometry.area)


def _coverage_polygon(tiles: Sequence[LidarTile], crs: str) -> BaseGeometry:
    return cast(
        "BaseGeometry", unary_union([project_geometry(box(*tile.bbox), crs) for tile in tiles])
    )


def _las_counts(payload: bytes) -> tuple[int | None, tuple[float, float, float, float] | None]:
    if len(payload) < LAS_HEADER_BYTES or payload[:4] != b"LASF":
        return None, None
    legacy = struct.unpack_from("<I", payload, LAS_LEGACY_COUNT_OFFSET)[0]
    modern = (
        struct.unpack_from("<Q", payload, LAS_14_COUNT_OFFSET)[0]
        if len(payload) >= LAS_14_HEADER_MIN
        else 0
    )
    count = int(modern or legacy)
    try:
        scale = struct.unpack_from("<3d", payload, 131)
        offset = struct.unpack_from("<3d", payload, 155)
        mins = struct.unpack_from("<3d", payload, 179)
        maxs = struct.unpack_from("<3d", payload, 203)
    except struct.error:
        return count, None
    bounds = (
        offset[0] + scale[0] * mins[0],
        offset[1] + scale[1] * mins[1],
        offset[0] + scale[0] * maxs[0],
        offset[1] + scale[1] * maxs[1],
    )
    return count, bounds


async def _probe_tile(client: httpx.AsyncClient, tile: LidarTile, crs: str) -> TileProbe:
    point_count: int | None = None
    try:
        response = await client.get(
            tile.url,
            headers={"Range": f"bytes=0-{LAS_HEADER_BYTES - 1}", "User-Agent": BROWSER_UA},
        )
        if response.status_code in {200, 206}:
            point_count, _bounds = _las_counts(response.content)
    except httpx.HTTPError as exc:
        LOGGER.debug("header probe failed for %s: %s", tile.url, exc)
    area = _tile_area_m2(tile, crs)
    density = (
        (float(point_count) / area)
        if point_count is not None and point_count > 0 and area > 0
        else None
    )
    if density is None:
        quality = "unknown"
    elif density >= QL1_MIN_DENSITY:
        quality = "QL1"
    elif density >= QL2_MIN_DENSITY:
        quality = "QL2"
    else:
        quality = "below_QL2"
    return TileProbe(
        tile_id=tile.tile_id,
        url=tile.url,
        bbox=tile.bbox,
        size_bytes=tile.size_bytes,
        project=tile.project,
        point_count=point_count,
        density_per_m2=density,
        quality_level=quality,
    )


async def preflight_region(
    cfg: RegionConfig,
    *,
    out_dir: Path,
    clip_m: float = SAMPLE_CLIP_M,
    max_concurrent_probes: int = 4,
) -> dict[str, object]:
    """Query TNM for every sample/training AOI and verify QL1 coverage."""
    source = US3DEP()
    report: dict[str, object] = {
        "created_at": datetime.now(UTC).isoformat(),
        "clip_m": clip_m,
        "aois": {},
        "passed": True,
        "sample_blocked": [],
        "train_dropped": [],
    }
    semaphore = asyncio.Semaphore(max_concurrent_probes)
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=httpx.Timeout(60.0), headers={"User-Agent": BROWSER_UA}
    ) as client:

        async def probe(tile: LidarTile, crs: str) -> TileProbe:
            async with semaphore:
                return await _probe_tile(client, tile, crs)

        for name, aoi in cfg.aois.items():
            if aoi.role in {"city_test", "negative_control"}:
                continue
            bbox = aoi_bbox(cfg, name)
            clip_bbox = aoi_clip_bbox(cfg, name, clip_m=clip_m)
            tiles = await source.query_lidar(clip_bbox)
            lat = (bbox[1] + bbox[3]) / 2.0
            lon = (bbox[0] + bbox[2]) / 2.0
            crs = metric_crs_for(cfg, lon, lat)
            probes = await asyncio.gather(*(probe(tile, crs) for tile in tiles))
            coverage_ok = False
            missing_area = 0.0
            if tiles:
                coverage = _coverage_polygon(tiles, crs)
                target = project_geometry(box(*clip_bbox), crs)
                missing = target.difference(coverage)
                missing_area = float(missing.area) if not missing.is_empty else 0.0
                coverage_ok = bool(coverage.buffer(COVERAGE_TOLERANCE_M).covers(target))
            densities = [p.density_per_m2 for p in probes if p.density_per_m2 is not None]
            mean_density = float(np.mean(densities)) if densities else None
            quality = (
                "QL1"
                if mean_density is not None and mean_density >= QL1_MIN_DENSITY
                else (
                    "QL2"
                    if mean_density is not None and mean_density >= QL2_MIN_DENSITY
                    else "below_QL2"
                )
            )
            reasons: list[str] = []
            if not tiles:
                reasons.append("no intersecting LPC tiles")
            if not coverage_ok:
                reasons.append("tile union does not cover AOI + clip")
            if quality != "QL1":
                reasons.append(f"point density {mean_density} is not QL1")
            if aoi.role == "sample" and len(tiles) < SAMPLE_MIN_TILES:
                reasons.append(f"sample AOI has only {len(tiles)} tiles")
            passed = not reasons
            entry = AoiPreflight(
                aoi=name,
                role=aoi.role,
                bbox=bbox,
                clip_bbox=clip_bbox,
                tile_count=len(tiles),
                total_bytes=sum(tile.size_bytes for tile in tiles),
                project=",".join(sorted({tile.project for tile in tiles if tile.project})),
                quality_level=quality,
                coverage_ok=coverage_ok,
                coverage_missing_m2=missing_area,
                density_per_m2=mean_density,
                tiles=tuple(probes),
                passed=passed,
                reasons=tuple(reasons),
            )
            report["aois"][name] = entry.to_dict()  # type: ignore[index]
            if aoi.role == "sample" and not passed:
                report["passed"] = False
                report["sample_blocked"].append(name)  # type: ignore[union-attr]
            if aoi.role == "train" and not passed:
                report["train_dropped"].append(name)  # type: ignore[union-attr]
                LOGGER.warning("training AOI %s failed preflight: %s", name, entry.reasons)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "preflight.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _download_tile(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    expected_size: int,
    *,
    timeout_s: float = 1800.0,
) -> Path:
    """Stream one LAZ with 1/2/4/8/16/32 s backoff and size/hash verification."""
    if dest.exists() and (not expected_size or dest.stat().st_size == expected_size):
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    last_error = ""
    for attempt, delay in enumerate((*BACKOFF_S, 32.0), start=1):
        try:
            async with client.stream(
                "GET",
                url,
                headers={"User-Agent": BROWSER_UA},
                timeout=httpx.Timeout(timeout_s, connect=60.0),
            ) as response:
                if response.status_code in HTTP_RETRY:
                    status_msg = f"retryable status {response.status_code}"
                    raise httpx.HTTPStatusError(
                        status_msg,
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                downloaded = 0
                digest = hashlib.sha256()
                handle = await anyio.open_file(part, "wb")
                async with handle:
                    async for chunk in response.aiter_bytes(CHUNK_SIZE):
                        await handle.write(chunk)
                        digest.update(chunk)
                        downloaded += len(chunk)
                if expected_size and downloaded != expected_size:
                    msg = f"size mismatch: {downloaded} != {expected_size}"
                    raise httpx.ReadError(msg)
                part.replace(dest)
                digest_value = digest.hexdigest()
                dest.with_suffix(dest.suffix + ".sha256").write_text(
                    digest_value + "\n", encoding="utf-8"
                )
                return dest
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            last_error = str(exc)
            LOGGER.warning(
                "download attempt %d/%d failed for %s: %s", attempt, len(BACKOFF_S) + 1, url, exc
            )
            await anyio.sleep(delay)
    part.unlink(missing_ok=True)
    msg = f"download failed after retries for {url}: {last_error}"
    raise PreflightError(msg)


async def fetch_aoi_lidar(
    cfg: RegionConfig,
    aoi: str,
    *,
    out_dir: Path,
    clip_m: float = SAMPLE_CLIP_M,
    max_tiles: int = 64,
) -> Path:
    """Download every tile intersecting the AOI + clip and verify full coverage."""
    if aoi not in cfg.aois:
        msg = f"unknown AOI {aoi}"
        raise PreflightError(msg)
    bbox = aoi_clip_bbox(cfg, aoi, clip_m=clip_m)
    source = US3DEP()
    tiles = await source.query_lidar(bbox)
    if len(tiles) > max_tiles:
        msg = f"{aoi} needs {len(tiles)} tiles, above max_tiles={max_tiles}"
        raise PreflightError(msg)
    target_dir = out_dir / aoi
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "lidar_manifest.json"
    manifest: dict[str, object] = {
        "aoi": aoi,
        "bbox": list(bbox),
        "clip_m": clip_m,
        "created_at": datetime.now(UTC).isoformat(),
        "tiles": [],
    }
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=httpx.Timeout(60.0), headers={"User-Agent": BROWSER_UA}
    ) as client:
        for tile in tiles:
            dest = target_dir / f"{tile.tile_id}.laz"
            await _download_tile(client, tile.url, dest, tile.size_bytes)
            digest = _sha256_file(dest)
            manifest["tiles"].append(  # type: ignore[union-attr]
                {
                    "tile_id": tile.tile_id,
                    "url": tile.url,
                    "size_bytes": dest.stat().st_size,
                    "sha256": digest,
                    "bbox": list(tile.bbox),
                    "project": tile.project,
                }
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    center = cfg.aois[aoi].center
    lat = center[0] if center else (bbox[1] + bbox[3]) / 2
    lon = center[1] if center else (bbox[0] + bbox[2]) / 2
    crs = metric_crs_for(cfg, lon, lat)
    coverage = _coverage_polygon(
        [
            LidarTile(
                tile_id=str(item["tile_id"]),
                name=str(item["tile_id"]),
                url="",
                bbox=tuple(item["bbox"]),  # type: ignore[arg-type]
            )
            for item in manifest["tiles"]  # type: ignore[union-attr]
        ],
        crs,
    )
    if not coverage.buffer(COVERAGE_TOLERANCE_M).covers(project_geometry(box(*bbox), crs)):
        msg = f"downloaded tile union does not cover {aoi} + {clip_m} m clip"
        raise PreflightError(msg)
    return manifest_path


def lidar_paths_for(aoi: str, *, out_dir: Path) -> list[Path]:
    root = out_dir / aoi
    return sorted(root.glob("*.laz"))


async def build_aoi_terrain(
    cfg: RegionConfig,
    aoi: str,
    *,
    data_root: Path,
    resolution_m: float = HIRES_RESOLUTION_M,
    sample_polygon_wgs84: str | None = None,
) -> TerrainResult:
    """Build a terrain stack from downloaded LAZ (0.5 m) or a clipped 3DEP DEM (1 m)."""
    if resolution_m < 1.0:
        paths = lidar_paths_for(aoi, out_dir=data_root / "raw")
        if not paths:
            msg = f"no LAZ tiles for {aoi}; run `earthmark hires fetch` first"
            raise PreflightError(msg)
        # The terrain builder clips nothing; PDAL writes the full tile union.
        out = data_root / "derived" / aoi
        result = await build_terrain(
            paths[0],
            out,
            aoi,
            resolution_m=resolution_m,
            lidar_paths=paths,
            sample_polygon_wgs84=sample_polygon_wgs84,
        )
    else:
        from earthmark.fetch import clip_dem, select_dem_for_aoi

        dem = await select_dem_for_aoi(cfg, aoi, data_root / "raw")
        source = data_root / "derived" / aoi / "source_dem.tif"
        source.parent.mkdir(parents=True, exist_ok=True)
        await clip_dem(dem, aoi_bbox(cfg, aoi), source)
        result = await build_terrain(source, source.parent, aoi, resolution_m=resolution_m)
    errors = await validate_terrain(result.out_dir)
    if errors:
        msg = f"terrain validation failed for {aoi}: {errors[:3]}"
        raise TerrainError(msg)
    return result


def preflight_summary(report: dict[str, object]) -> str:
    aois = report.get("aois")
    lines = []
    if not isinstance(aois, dict):
        return "no preflight AOIs"
    for name, entry in aois.items():
        # Preflight report entries are JSON objects written by this module.
        record = cast("dict[str, object]", entry)
        lines.append(
            f"{name}: role={record['role']} tiles={record['tile_count']} "
            f"density={record['density_per_m2']} quality={record['quality_level']} "
            f"coverage={record['coverage_ok']} passed={record['passed']}"
        )
    return "\n".join(lines)
