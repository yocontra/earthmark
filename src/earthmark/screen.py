"""Statewide coarse-to-fine screening with an idempotent resume manifest.

Each 10 km tile is screened at ``stride_coarse`` (50 m by default, never finer
than 20 m statewide), and the 5 m pass only runs inside a 250 m buffer around
the strongest coarse candidates. A tile's results are written immediately
(per-tile GeoJSON + coarse probability grid) and journaled in a manifest keyed
by tile id, stack size, and stack mtime, so an interrupted run resumes without
recomputing finished tiles. Input stacks are never deleted; only in-memory
intermediates are large enough to matter for the pilot.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

import numpy as np
from rasterio.transform import Affine

from earthmark.config import RegionConfig, project_path
from earthmark.infer import (
    MIN_VALID_FRACTION,
    NMS_RADIUS_M,
    finalise_candidates,
    lonlat_to_pixel,
    read_candidates,
    read_stack,
    score_candidates_with_unet,
    valid_fraction,
    write_candidates,
    write_prob_grid,
)
from earthmark.jsonio import write_json
from earthmark.model import (
    PATCH_THRESHOLD,
    UNET_LOW_THRESHOLD,
    ContextUNet,
    PatchClassifier,
    load_checkpoint_models,
    predict_patch_grid,
    resolve_device,
)

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from earthmark.types import Candidate

LOGGER = logging.getLogger(__name__)

MIN_COARSE_STRIDE: Final = 20
MIN_FINE_STRIDE: Final = 2
MIN_CROP_PX: Final = 2
REFINE_BUFFER_M: Final = 250.0
COARSE_THRESHOLD: Final = 0.3
MAX_REFINE_PER_TILE: Final = 25
MANIFEST_VERSION: Final = 1
MAX_STATEWIDE_CANDIDATES: Final = 10_000
GB: Final = 1_000_000_000


class ScreenError(RuntimeError):
    """Raised when a screen configuration or workspace is unusable."""


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def _safe_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
    return cleaned or "tile"


def _checkpoint_fingerprint(path: Path) -> dict[str, object]:
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path), "size": None, "mtime": None}
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime": float(stat.st_mtime),
    }


def _run_fingerprint(
    cfg: RegionConfig,
    *,
    patch_ckpt: Path,
    unet_ckpt: Path,
    stride_coarse: int,
    stride_fine: int,
    threshold: float,
    coarse_threshold: float,
    unet_min: float,
    max_refine: int,
) -> dict[str, object]:
    return {
        "region": cfg.region,
        "stride_coarse": stride_coarse,
        "stride_fine": stride_fine,
        "threshold": float(threshold),
        "coarse_threshold": float(coarse_threshold),
        "unet_min": float(unet_min),
        "max_refine": int(max_refine),
        "model_run_id": f"{patch_ckpt.parent.name}+{unet_ckpt.parent.name}",
        "checkpoints": {
            "patch": _checkpoint_fingerprint(patch_ckpt),
            "unet": _checkpoint_fingerprint(unet_ckpt),
        },
    }


def _load_manifest(
    path: Path,
    *,
    cfg: RegionConfig,
    stride_coarse: int,
    stride_fine: int,
    run_fingerprint: dict[str, object],
) -> dict[str, object]:
    if path.exists():
        try:
            parsed: object = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            manifest = {str(key): value for key, value in parsed.items()}
            if (
                manifest.get("version") == MANIFEST_VERSION
                and manifest.get("region") == cfg.region
                and manifest.get("stride_coarse") == stride_coarse
                and manifest.get("stride_fine") == stride_fine
                and manifest.get("run_fingerprint") == run_fingerprint
            ):
                tiles = manifest.get("tiles")
                if not isinstance(tiles, dict):
                    manifest["tiles"] = {}
                return manifest
            LOGGER.warning("screen manifest %s does not match this run; starting fresh", path)
    return {
        "version": MANIFEST_VERSION,
        "region": cfg.region,
        "stride_coarse": stride_coarse,
        "stride_fine": stride_fine,
        "run_fingerprint": run_fingerprint,
        "created_at": datetime.now(UTC).isoformat(),
        "tiles": {},
    }


def discover_tiles(root: Path) -> list[Path]:
    """Find every ``<tile>/stack.tif`` under a derived terrain root."""
    if not root.exists():
        msg = f"derived terrain root does not exist: {root}"
        raise ScreenError(msg)
    direct = root / "stack.tif"
    if direct.is_file():
        return [direct]
    return sorted(path for path in root.glob("*/stack.tif") if path.is_file())


def _crop_around(
    stack: np.ndarray,
    transform: Affine,
    *,
    row: int,
    col: int,
    radius_px: int,
) -> tuple[np.ndarray, Affine]:
    height, width = stack.shape[1], stack.shape[2]
    row0 = max(0, row - radius_px)
    row1 = min(height, row + radius_px + 1)
    col0 = max(0, col - radius_px)
    col1 = min(width, col + radius_px + 1)
    crop = np.ascontiguousarray(stack[:, row0:row1, col0:col1])
    crop_transform = transform @ Affine.translation(col0, row0)
    return crop, crop_transform


def _refine_candidates(
    stack: np.ndarray,
    transform: Affine,
    crs: str,
    resolution_m: float,
    coarse: list[Candidate],
    *,
    patch: PatchClassifier,
    stride_fine: int,
    threshold: float,
    max_refine: int,
    model_run_id: str,
    tile_id: str,
    device: torch.device,
) -> tuple[list[Candidate], int]:
    selected = sorted(coarse, key=lambda cand: cand.score, reverse=True)[:max_refine]
    refined: list[Candidate] = []
    windows = 0
    radius_px = max(1, round(REFINE_BUFFER_M / max(resolution_m, 1e-6)))
    for cand in selected:
        row, col = lonlat_to_pixel(transform, crs, cand.lon, cand.lat)
        crop, crop_transform = _crop_around(stack, transform, row=row, col=col, radius_px=radius_px)
        if crop.shape[1] < MIN_CROP_PX or crop.shape[2] < MIN_CROP_PX:
            continue
        fine_grid, fine = predict_patch_grid(
            patch,
            crop,
            stride=stride_fine,
            threshold=threshold,
            device=device,
            resolution_m=resolution_m,
            transform=crop_transform,
            crs=crs,
            aoi=tile_id,
            model_run_id=model_run_id,
        )
        windows += int(fine_grid.size)
        refined.extend(fine)
    if not refined:
        refined = [cand.model_copy(update={"source": "coarse_grid"}) for cand in selected]
    return refined, windows


def _process_tile(
    stack_path: Path,
    *,
    patch: PatchClassifier,
    unet: ContextUNet,
    device: torch.device,
    stride_coarse: int,
    stride_fine: int,
    threshold: float,
    coarse_threshold: float,
    unet_min: float,
    max_refine: int,
    model_run_id: str,
    tiles_dir: Path,
    grids_dir: Path,
) -> tuple[tuple[Candidate, ...], int, int, float, str]:
    started = time.perf_counter()
    tile_id = stack_path.parent.name
    stack, transform, crs, resolution = read_stack(stack_path)
    stack = stack[: max(patch.in_channels, unet.in_channels)]
    if valid_fraction(stack) < MIN_VALID_FRACTION:
        return (), 0, 0, time.perf_counter() - started, "skipped_nodata"

    coarse_grid, coarse = predict_patch_grid(
        patch,
        stack,
        stride=stride_coarse,
        threshold=coarse_threshold,
        device=device,
        resolution_m=resolution,
        transform=transform,
        crs=crs,
        aoi=tile_id,
        model_run_id=model_run_id,
    )
    grid_path = grids_dir / f"{_safe_name(tile_id)}_coarse_prob.tif"
    write_prob_grid(
        coarse_grid,
        grid_path,
        transform=transform,
        crs=crs,
        resolution_m=resolution,
        stride=stride_coarse,
    )
    refined, fine_windows = _refine_candidates(
        stack,
        transform,
        crs,
        resolution,
        coarse,
        patch=patch,
        stride_fine=stride_fine,
        threshold=threshold,
        max_refine=max_refine,
        model_run_id=model_run_id,
        tile_id=tile_id,
        device=device,
    )
    scored = score_candidates_with_unet(
        refined,
        stack,
        unet=unet,
        transform=transform,
        crs=crs,
        device=device,
        unet_min=unet_min,
    )
    finalists = finalise_candidates(scored, aoi=tile_id)
    write_candidates(finalists, tiles_dir / f"{_safe_name(tile_id)}.geojson")
    elapsed = time.perf_counter() - started
    LOGGER.info(
        "tile %s: coarse=%d refined=%d final=%d windows=%d elapsed=%.1fs",
        tile_id,
        len(coarse),
        len(refined),
        len(finalists),
        int(coarse_grid.size) + fine_windows,
        elapsed,
    )
    return tuple(finalists), int(coarse_grid.size), fine_windows, elapsed, "done"


def _tile_fingerprint(stack_path: Path) -> tuple[int, float]:
    stat = stack_path.stat()
    return int(stat.st_size), float(stat.st_mtime)


def _entry_is_current(entry: object, *, stack_path: Path, tile_file: Path) -> bool:
    if not isinstance(entry, dict) or entry.get("status") != "done":
        return False
    if not tile_file.exists():
        return False
    size, mtime = _tile_fingerprint(stack_path)
    return entry.get("stack_size") == size and entry.get("stack_mtime") == mtime


def _collect_tile_candidates(
    manifest: dict[str, object], *, tiles: list[Path], tiles_dir: Path
) -> list[Candidate]:
    entries = manifest.get("tiles")
    if not isinstance(entries, dict):
        return []
    collected: list[Candidate] = []
    for stack_path in tiles:
        tile_id = stack_path.parent.name
        entry = entries.get(tile_id)
        if not isinstance(entry, dict) or entry.get("status") != "done":
            continue
        tile_file = tiles_dir / f"{_safe_name(tile_id)}.geojson"
        if not tile_file.exists():
            LOGGER.warning("missing tile result %s; skipping in merge", tile_file)
            continue
        collected.extend(read_candidates(tile_file))
    return collected


def _screen_sync(
    cfg: RegionConfig,
    *,
    patch_ckpt: Path,
    unet_ckpt: Path,
    stride_coarse: int,
    stride_fine: int,
    out: Path,
    derived_dir: Path | None,
    max_tiles: int | None,
    device: torch.device | str | None,
    threshold: float,
    coarse_threshold: float,
    unet_min: float,
    max_refine: int,
    min_free_gb: float,
) -> Path:
    if stride_coarse < MIN_COARSE_STRIDE:
        msg = (
            f"statewide coarse stride {stride_coarse} m is too fine; "
            f"minimum is {MIN_COARSE_STRIDE} m (5 m is only used in refine buffers)"
        )
        raise ScreenError(msg)
    if stride_fine < MIN_FINE_STRIDE:
        msg = f"fine stride {stride_fine} m is too fine; minimum is {MIN_FINE_STRIDE} m"
        raise ScreenError(msg)
    if stride_fine >= stride_coarse:
        msg = "fine stride must be smaller than coarse stride"
        raise ScreenError(msg)
    if max_refine < 1:
        msg = "max_refine must be >= 1"
        raise ScreenError(msg)
    free_gb = shutil.disk_usage(_existing_ancestor(out)).free / GB
    if free_gb < min_free_gb:
        msg = f"only {free_gb:.1f} GB free; need {min_free_gb:.1f} GB before screening"
        raise ScreenError(msg)

    root = derived_dir if derived_dir is not None else project_path("data/derived")
    tiles = discover_tiles(root)
    if not tiles:
        msg = (
            f"no terrain stacks under {root}; build them with `earthmark terrain` "
            "or point --derived at a prepared tile cache"
        )
        raise ScreenError(msg)

    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out.with_name(out.stem + "_manifest.json")
    tiles_dir = out.parent / "tiles"
    grids_dir = out.parent / "grids"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)
    run_fingerprint = _run_fingerprint(
        cfg,
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        stride_coarse=stride_coarse,
        stride_fine=stride_fine,
        threshold=threshold,
        coarse_threshold=coarse_threshold,
        unet_min=unet_min,
        max_refine=max_refine,
    )
    manifest = _load_manifest(
        manifest_path,
        cfg=cfg,
        stride_coarse=stride_coarse,
        stride_fine=stride_fine,
        run_fingerprint=run_fingerprint,
    )
    entries_raw = manifest.get("tiles")
    entries: dict[str, object] = (
        {str(key): value for key, value in entries_raw.items()}
        if isinstance(entries_raw, dict)
        else {}
    )
    manifest["tiles"] = entries

    device_obj = resolve_device(device)
    patch, unet = load_checkpoint_models(
        patch_ckpt,
        unet_ckpt,
        device_obj,
        fallback_channels=6,
    )
    model_run_id = f"{patch_ckpt.parent.name}+{unet_ckpt.parent.name}"
    LOGGER.info(
        "screening %d tiles on %s (coarse=%d m fine=%d m)",
        len(tiles),
        device_obj,
        stride_coarse,
        stride_fine,
    )

    started = time.perf_counter()
    processed = 0
    skipped = 0
    failed = 0
    for stack_path in tiles:
        tile_id = stack_path.parent.name
        tile_file = tiles_dir / f"{_safe_name(tile_id)}.geojson"
        if _entry_is_current(entries.get(tile_id), stack_path=stack_path, tile_file=tile_file):
            continue
        if max_tiles is not None and processed >= max_tiles:
            break
        try:
            finalists, coarse_windows, fine_windows, elapsed, status = _process_tile(
                stack_path,
                patch=patch,
                unet=unet,
                device=device_obj,
                stride_coarse=stride_coarse,
                stride_fine=stride_fine,
                threshold=threshold,
                coarse_threshold=coarse_threshold,
                unet_min=unet_min,
                max_refine=max_refine,
                model_run_id=model_run_id,
                tiles_dir=tiles_dir,
                grids_dir=grids_dir,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.exception("tile %s failed", tile_id)
            size, mtime = _tile_fingerprint(stack_path)
            entries[tile_id] = {
                "status": "error",
                "message": str(exc),
                "stack_size": size,
                "stack_mtime": mtime,
            }
            write_json(manifest_path, manifest)
            failed += 1
            processed += 1
            continue
        size, mtime = _tile_fingerprint(stack_path)
        windows_total = coarse_windows + fine_windows
        entry: dict[str, object] = {
            "status": status,
            "stack_size": size,
            "stack_mtime": mtime,
            "candidates": len(finalists),
            "windows_coarse": coarse_windows,
            "windows_fine": fine_windows,
            "elapsed_s": elapsed,
            "windows_per_second": windows_total / elapsed if elapsed > 0 else 0.0,
            "candidates_per_minute": len(finalists) * 60.0 / elapsed if elapsed > 0 else 0.0,
            "tile_file": str(tile_file),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        entries[tile_id] = entry
        manifest["updated_at"] = datetime.now(UTC).isoformat()
        write_json(manifest_path, manifest)
        processed += 1
        if status == "skipped_nodata":
            skipped += 1
    total_elapsed = time.perf_counter() - started

    collected = _collect_tile_candidates(manifest, tiles=tiles, tiles_dir=tiles_dir)
    finalists = finalise_candidates(collected, aoi=cfg.region, radius_m=NMS_RADIUS_M)
    if len(finalists) > MAX_STATEWIDE_CANDIDATES:
        LOGGER.warning(
            "statewide candidate count %d exceeds the review cap %d; raise the threshold",
            len(finalists),
            MAX_STATEWIDE_CANDIDATES,
        )
    write_candidates(finalists, out)
    summary = {
        "region": cfg.region,
        "out": str(out),
        "tiles_total": len(tiles),
        "tiles_processed_this_run": processed,
        "tiles_skipped_nodata": skipped,
        "tiles_failed": failed,
        "candidates": len(finalists),
        "stride_coarse": stride_coarse,
        "stride_fine": stride_fine,
        "refine_buffer_m": REFINE_BUFFER_M,
        "threshold": threshold,
        "coarse_threshold": coarse_threshold,
        "unet_min": unet_min,
        "model_run_id": model_run_id,
        "device": str(device_obj),
        "elapsed_s": total_elapsed,
        "tiles_per_hour": (processed / total_elapsed * 3600.0) if total_elapsed > 0 else 0.0,
        "created_at": datetime.now(UTC).isoformat(),
    }
    write_json(out.with_name(out.stem + "_summary.json"), summary)
    LOGGER.info(
        "screen complete: %d candidates from %d tiles in %.1fs",
        len(finalists),
        len(tiles),
        total_elapsed,
    )
    return out


async def screen_region(
    cfg: RegionConfig,
    *,
    patch_ckpt: Path,
    unet_ckpt: Path,
    stride_coarse: int = 50,
    stride_fine: int = 5,
    out: Path,
    derived_dir: Path | None = None,
    max_tiles: int | None = None,
    device: torch.device | str | None = None,
    threshold: float = PATCH_THRESHOLD,
    coarse_threshold: float = COARSE_THRESHOLD,
    unet_min: float = UNET_LOW_THRESHOLD,
    max_refine: int = MAX_REFINE_PER_TILE,
    min_free_gb: float = 10.0,
) -> Path:
    """Screen prepared terrain tiles coarse-to-fine and merge ranked candidates.

    The 5 m pass runs only in 250 m buffers around the top coarse candidates, so
    a statewide run never evaluates a 5 m grid. Re-running resumes from the
    manifest and skips tiles whose stack fingerprint is unchanged.
    """
    return await asyncio.to_thread(
        _screen_sync,
        cfg,
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        stride_coarse=stride_coarse,
        stride_fine=stride_fine,
        out=out,
        derived_dir=derived_dir,
        max_tiles=max_tiles,
        device=device,
        threshold=threshold,
        coarse_threshold=coarse_threshold,
        unet_min=unet_min,
        max_refine=max_refine,
        min_free_gb=min_free_gb,
    )
