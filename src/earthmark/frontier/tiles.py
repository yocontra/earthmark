"""Build annotation-aligned Arizona and public-LiDAR Ireland training tiles."""

from __future__ import annotations

import asyncio
import json
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

import geopandas as gpd
import httpx
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from shapely.geometry import Point

from earthmark.frontier.crops import build_crop_views, crop_meta, geometry_mask
from earthmark.frontier.views import VIEW_NAMES, derive_chactun_views

if TYPE_CHECKING:
    from pathlib import Path

CROP_SIZE: Final[int] = 1024
IRELAND_IMAGE: Final[str] = (
    "https://gsi.geodata.gov.ie/imagehost/rest/services/Lidar/"
    "IE_GSI_LiDAR_DTM_HS_GSI_Phase2_1m_IE26_ITM_MH_TIFF/ImageServer"
)
IRELAND_IDENTIFY: Final[str] = f"{IRELAND_IMAGE}/identify"
IRELAND_EXPORT: Final[str] = f"{IRELAND_IMAGE}/exportImage"
IRELAND_EXTENT: Final[tuple[float, float, float, float]] = (512000.0, 694000.0, 604000.0, 768000.0)
IRELAND_POINT_BUFFER_M: Final[float] = 25.0
IRELAND_TILE_M: Final[float] = 256.0
IRELAND_TILE_PX: Final[int] = 256
IRELAND_SELECT: Final[int] = 20
MIN_TILES: Final[int] = 4
MIN_VALID_FRACTION: Final[float] = 0.50
HOLDOUT_FRACTION: Final[float] = 0.30


def build_arizona_tiles(
    *,
    root: Path,
    labels_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Rasterize every authorized human crop on annotation-aligned views."""
    if not labels_path.is_file():
        msg = f"Arizona human labels missing: {labels_path}"
        raise FileNotFoundError(msg)
    if "sample_frozen" in labels_path.name.lower():
        msg = "frozen sample polygons are evaluation-only and cannot build training tiles"
        raise ValueError(msg)
    frame = gpd.read_file(labels_path, layer="features", engine="pyogrio")
    if frame.empty:
        msg = f"Arizona labels are empty: {labels_path}"
        raise ValueError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for crop, group in frame.groupby("crop"):
        crop_name = str(crop)
        meta = crop_meta(root, crop_name)
        if not meta:
            msg = f"annotation metadata missing for Arizona crop {crop_name!r}"
            raise FileNotFoundError(msg)
        views, view_meta = build_crop_views(root, crop_name, out_px=CROP_SIZE)
        mask = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.uint8)
        for _, row in group.iterrows():
            mask |= geometry_mask(row.geometry, meta, size=CROP_SIZE)
        if not mask.any():
            msg = f"no labeled pixels rasterized for {crop_name!r}"
            raise ValueError(msg)
        out = out_dir / f"{crop_name}.npz"
        np.savez_compressed(
            out,
            views=views[: len(VIEW_NAMES)].astype(np.float32),
            mask=mask.astype(np.float32),
        )
        records.append(
            {
                "crop": crop_name,
                "path": str(out),
                "features": len(group),
                "positive_px": int(mask.sum()),
                "source": view_meta["source"],
                "source_kind": view_meta["source_kind"],
                "resolution_m": round(float(view_meta["resolution_m"]), 4),
            }
        )
    summary = {
        "protocol": "human-masks-training-only",
        "labels": str(labels_path),
        "tiles": len(records),
        "records": records,
        "total_positive_px": sum(record["positive_px"] for record in records),
    }
    (out_dir.parent / "tiles_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


async def _identify_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    point: dict[str, Any],
) -> dict[str, Any] | None:
    x = float(point["x"])
    y = float(point["y"])
    async with semaphore:
        try:
            response = await client.get(
                IRELAND_IDENTIFY,
                params={
                    "geometry": f"{x},{y}",
                    "geometryType": "esriGeometryPoint",
                    "sr": 2157,
                    "f": "json",
                },
                timeout=30.0,
            )
            payload = response.json()
        except httpx.HTTPError, ValueError:
            return None
    value = payload.get("value")
    if value in {None, "NoData"}:
        return None
    return point


def _ireland_points(labels_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    points: list[dict[str, Any]] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        try:
            x = float(properties["ITM_E"])
            y = float(properties["ITM_N"])
        except KeyError, TypeError, ValueError:
            continue
        if not (
            IRELAND_EXTENT[0] <= x <= IRELAND_EXTENT[2]
            and IRELAND_EXTENT[1] <= y <= IRELAND_EXTENT[3]
        ):
            continue
        points.append(
            {
                "x": x,
                "y": y,
                "smr": str(properties.get("SMRS", properties.get("OBJECTID", len(points)))),
            }
        )
    return points


async def _scan_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(32)
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            *[_identify_one(client, semaphore, point) for point in points]
        )
    return [point for point in results if point is not None]


def _group_ireland(points: list[dict[str, Any]]) -> dict[tuple[int, int], list[dict[str, Any]]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        key = (math.floor(point["x"] / IRELAND_TILE_M), math.floor(point["y"] / IRELAND_TILE_M))
        groups[key].append(point)
    return groups


def _tile_bbox(key: tuple[int, int]) -> tuple[float, float, float, float]:
    west = key[0] * IRELAND_TILE_M
    south = key[1] * IRELAND_TILE_M
    return (west, south, west + IRELAND_TILE_M, south + IRELAND_TILE_M)


async def _fetch_ireland_tile(
    client: httpx.AsyncClient,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, float]:
    response = await client.get(
        IRELAND_EXPORT,
        params={
            "bbox": ",".join(str(value) for value in bbox),
            "bboxSR": 2157,
            "imageSR": 2157,
            "size": f"{IRELAND_TILE_PX},{IRELAND_TILE_PX}",
            "format": "tiff",
            "interpolation": "RSP_NearestNeighbor",
            "f": "image",
        },
        timeout=120.0,
    )
    response.raise_for_status()
    with MemoryFile(response.content) as memory, memory.open() as dataset:
        data = dataset.read(1).astype(np.float32)
        resolution = float(abs(dataset.transform.a))
    return data, resolution


def _ireland_mask(
    points: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
) -> np.ndarray:
    west, south, east, north = bbox
    transform = rasterio.transform.from_bounds(
        west, south, east, north, IRELAND_TILE_PX, IRELAND_TILE_PX
    )
    shapes = []
    for point in points:
        geometry = Point(float(point["x"]), float(point["y"])).buffer(IRELAND_POINT_BUFFER_M)
        shapes.append((geometry, 1))
    return rasterize(
        shapes,
        out_shape=(IRELAND_TILE_PX, IRELAND_TILE_PX),
        transform=transform,
        fill=0,
        dtype="uint8",
    )


async def build_ireland_tiles(
    *,
    root: Path,
    labels_path: Path,
    out_dir: Path,
    select: int = IRELAND_SELECT,
) -> dict[str, Any]:
    """Fetch public 1 m GSI DTM around valid SMR points and write weak tiles."""
    if not await asyncio.to_thread(labels_path.is_file):
        msg = f"Ireland SMR labels missing: {labels_path}"
        raise FileNotFoundError(msg)
    points = _ireland_points(labels_path)
    if not points:
        msg = "no SMR points with ITM coordinates in the service extent"
        raise ValueError(msg)
    valid = await _scan_points(points)
    if len(valid) < MIN_TILES:
        msg = f"only {len(valid)} SMR points have GSI LiDAR coverage"
        raise RuntimeError(msg)
    groups = _group_ireland(valid)
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    async with httpx.AsyncClient() as client:
        for key, group in ordered:
            if len(written) >= select:
                break
            bbox = _tile_bbox(key)
            data, resolution = await _fetch_ireland_tile(client, bbox)
            valid_fraction = float((data > 0).mean())
            if valid_fraction < MIN_VALID_FRACTION:
                continue
            mask = _ireland_mask(group, bbox)
            if not mask.any():
                continue
            normalized = np.clip(data / 255.0, 0.0, 1.0).astype(np.float32)
            normalized[data <= 0] = 0.0
            views = derive_chactun_views(
                np.stack([normalized, normalized, normalized]),
                resolution,
            )
            index = len(written)
            tile_id = f"ie_{index:02d}"
            out = out_dir / f"{tile_id}.npz"
            await asyncio.to_thread(
                np.savez_compressed,
                out,
                views=views.astype(np.float32),
                mask=mask.astype(np.float32),
            )
            written.append(
                {
                    "tile_id": tile_id,
                    "path": str(out),
                    "bbox": list(bbox),
                    "resolution_m": resolution,
                    "valid_fraction": round(valid_fraction, 4),
                    "smr_points": [point["smr"] for point in group],
                    "positive_px": int(mask.sum()),
                }
            )
    if len(written) < MIN_TILES:
        unresolved = root / "data" / "frontier" / "raw" / "ireland" / "unresolved_sources.json"
        await asyncio.to_thread(
            unresolved.write_text,
            json.dumps(
                {
                    "ireland": f"only {len(written)} valid 1 m LiDAR tiles",
                    "valid_points": len(valid),
                    "tiles": written,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        msg = f"only {len(written)} valid Ireland 1 m LiDAR tiles"
        raise RuntimeError(msg)
    holdout_count = (
        max(MIN_TILES, round(len(written) * HOLDOUT_FRACTION)) if len(written) > MIN_TILES else 1
    )
    split = {
        "protocol": "tile-holdout",
        "tiles": written,
        "train": [row["tile_id"] for row in written[:-holdout_count]],
        "holdout": [row["tile_id"] for row in written[-holdout_count:]],
        "note": "GSI 1 m DTM plus buffered SMR points; weak public labels only.",
    }
    await asyncio.to_thread(
        (out_dir.parent / "split.json").write_text,
        json.dumps(split, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "tiles": len(written),
        "train": len(split["train"]),
        "holdout": len(split["holdout"]),
        "valid_smr_points": len(valid),
        "records": written,
        "views": list(VIEW_NAMES),
    }
