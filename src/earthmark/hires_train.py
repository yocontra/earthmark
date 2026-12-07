# ruff: file-ignore[blocking-path-method-in-async-function]
"""Hi-res training and threshold selection.

Training is strict about folds: sample/held-out features never enter a train
shard, and a missing fold-1 set is an error rather than a silent random split.
Thresholds are selected on fold 1 by mean per-feature mask IoU subject to the
candidate-density cap, then frozen for every evaluator.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import geopandas as gpd
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import wkt

from earthmark.hires import (
    Thresholds,
    aoi_area_km2,
    aoi_bbox,
    bbox_metrics,
    metric_crs_for,
    write_thresholds,
)
from earthmark.hires_eval import _checkpoints
from earthmark.infer import predict_unet_aoi, read_stack, segment_components
from earthmark.labels import _sha256_frame
from earthmark.model import load_patch, load_unet, resolve_device
from earthmark.train import train_all

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

    from earthmark.config import RegionConfig, TrainConfig

LOGGER = logging.getLogger(__name__)

MASK_THRESHOLDS: Final[tuple[float, ...]] = tuple(round(0.20 + 0.05 * i, 2) for i in range(13))
SCORE_THRESHOLDS: Final[tuple[float, ...]] = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))
DEFAULT_MASK: Final[float] = 0.5
DEFAULT_PATCH: Final[float] = 0.5
DEFAULT_SCORE: Final[float] = 0.5
DEFAULT_UNET_MIN: Final[float] = 0.3
MAX_DENSITY_PER_KM2: Final[float] = 1.0


class TrainGateError(RuntimeError):
    """Raised when the hi-res training contract cannot be met."""


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def train_hires(
    cfg: RegionConfig,
    train_cfg: TrainConfig,
    *,
    run_dir: Path,
    patches_dir: Path,
    chips_dir: Path,
    labels_gpkg: Path,
    device: str | None = None,
    pretrained: bool = True,
    init_patch: Path | None = None,
    init_unet: Path | None = None,
) -> dict[str, object]:
    """Train both stages, stage checkpoints in ``run_dir/{patch,unet}``, freeze thresholds."""
    run_dir.mkdir(parents=True, exist_ok=True)
    report = await train_all(
        train_cfg,
        patches_dir=patches_dir,
        chips_dir=chips_dir,
        out_dir=run_dir.parent,
        device=device,
        pretrained=pretrained,
        strict_folds=True,
        init_patch=init_patch,
        init_unet=init_unet,
        run_id=run_dir.name,
    )
    patch_target = run_dir / "patch" / "best.pt"
    unet_target = run_dir / "unet" / "best.pt"
    patch_target.parent.mkdir(parents=True, exist_ok=True)
    unet_target.parent.mkdir(parents=True, exist_ok=True)
    if report.patch_ckpt != patch_target:
        shutil.copy2(report.patch_ckpt, patch_target)
        shutil.rmtree(report.patch_ckpt.parent, ignore_errors=True)
    if report.unet_ckpt != unet_target:
        shutil.copy2(report.unet_ckpt, unet_target)
        shutil.rmtree(report.unet_ckpt.parent, ignore_errors=True)
    thresholds = select_thresholds(
        cfg,
        run_dir,
        data_root=Path(cfg.data_root),
        labels_gpkg=labels_gpkg,
        device=device,
        stride_m=128.0,
    )
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "run_id": run_dir.name,
        "git_sha": _git_sha(),
        "config_hash": _sha256_file(Path("configs/train_az_hires.yaml"))
        if Path("configs/train_az_hires.yaml").exists()
        else "",
        "label_sha256": _sha256_frame(
            cast(
                "gpd.GeoDataFrame",
                gpd.read_file(labels_gpkg, layer="features", engine="pyogrio"),
            )
        ),
        "seed": train_cfg.seed,
        "device": str(device or "auto"),
        "ssl_enabled": train_cfg.ssl.enabled,
        "patch_encoder": train_cfg.patch.encoder,
        "unet_encoder": train_cfg.unet.encoder,
        "thresholds_sha256": thresholds.sha256,
        "metrics": report.metrics,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _git_sha() -> str:
    import subprocess  # ruff: ignore[suspicious-subprocess-import] -- reads the local git HEAD with a fixed argv

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # ruff: ignore[start-process-with-partial-path]
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _validation_references(labels_gpkg: Path) -> dict[str, BaseGeometry]:
    frame = gpd.read_file(labels_gpkg, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    refs: dict[str, BaseGeometry] = {}
    for _, row in frame.iterrows():
        if int(row.get("split", -1)) != 1:
            continue
        refs[str(row["feature_id"])] = wkt.loads(row.geometry.wkt)
    return refs


def _mean_feature_iou(
    candidates: list[BaseGeometry],
    references: dict[str, BaseGeometry],
    metric_crs: str,
) -> tuple[float, int]:
    if not candidates or not references:
        return 0.0, 0
    names = list(references)
    ious = np.zeros((len(names), len(candidates)), dtype=np.float64)
    for row, name in enumerate(names):
        for col, candidate in enumerate(candidates):
            ious[row, col] = bbox_metrics(
                candidate, references[name], metric_crs=metric_crs
            ).polygon_iou
    rows, cols = linear_sum_assignment(-ious)
    matched = [(row, col) for row, col in zip(rows, cols, strict=True) if ious[row, col] > 0.0]
    if not matched:
        return 0.0, 0
    return float(np.mean([ious[row, col] for row, col in matched])), len(matched)


def select_thresholds(
    cfg: RegionConfig,
    run_dir: Path,
    *,
    data_root: Path,
    labels_gpkg: Path,
    device: str | None = None,
    stride_m: float = 128.0,
) -> Thresholds:
    """Grid-search mask/score thresholds on fold 1; density <= 1/km2."""
    references = _validation_references(labels_gpkg)
    if not references:
        thresholds = Thresholds(
            patch=DEFAULT_PATCH,
            mask=DEFAULT_MASK,
            unet_min=DEFAULT_UNET_MIN,
            score=DEFAULT_SCORE,
            objective="unselected (no fold-1 validation polygons)",
            fold=-1,
            n=0,
            created_at=datetime.now(UTC).isoformat(),
        )
        write_thresholds(run_dir, thresholds)
        LOGGER.warning("no fold-1 labels; thresholds are unselected defaults")
        return thresholds
    patch_ckpt, unet_ckpt = _checkpoints(run_dir)
    device_obj = resolve_device(device)
    from earthmark.infer import _checkpoint_config

    patch_config = _checkpoint_config(patch_ckpt).get("patch", {})
    unet_section = _checkpoint_config(unet_ckpt).get("unet", {})
    unet_size = (
        int(cast("int", unet_section.get("size", 1024))) if isinstance(unet_section, dict) else 1024
    )
    from earthmark.infer import _checkpoint_channels

    patch_encoder = (
        str(patch_config.get("encoder", "resnet18"))
        if isinstance(patch_config, dict)
        else "resnet18"
    )
    unet_encoder = (
        str(unet_section.get("encoder", "efficientnet-b0"))
        if isinstance(unet_section, dict)
        else "efficientnet-b0"
    )
    patch_model = load_patch(
        patch_ckpt,
        device_obj,
        encoder=patch_encoder,
        in_channels=_checkpoint_channels(patch_ckpt, fallback=6),
    )
    unet_model = load_unet(
        unet_ckpt,
        device_obj,
        encoder=unet_encoder,
        in_channels=_checkpoint_channels(unet_ckpt, fallback=6),
    )
    validation_aois = [name for name, aoi in cfg.aois.items() if aoi.role == "validation"]
    if not validation_aois:
        msg = "no validation AOIs configured"
        raise TrainGateError(msg)
    aoi = validation_aois[0]
    path = data_root / "derived" / aoi / "stack_az315.tif"
    if not path.exists():
        path = data_root / "derived" / aoi / "stack.tif"
    stack, transform, crs, resolution = read_stack(path)
    probability = predict_unet_aoi(
        unet_model,
        [stack],
        device=device_obj,
        window_px=unet_size,
        stride_m=stride_m,
        resolution_m=resolution,
        flip=True,
    )
    bbox = aoi_bbox(cfg, aoi)
    references = {
        name: geometry
        for name, geometry in references.items()
        if bbox[0] <= geometry.representative_point().x <= bbox[2]
        and bbox[1] <= geometry.representative_point().y <= bbox[3]
    }
    if not references:
        msg = f"no validation polygons inside {aoi}"
        raise TrainGateError(msg)
    best: tuple[float, Thresholds] | None = None
    area = aoi_area_km2(cfg, aoi)
    metric_crs = metric_crs_for(cfg, -111.0, 34.0)
    for mask in MASK_THRESHOLDS:
        for score in SCORE_THRESHOLDS:
            thresholds = Thresholds(
                patch=DEFAULT_PATCH,
                mask=mask,
                unet_min=DEFAULT_UNET_MIN,
                score=score,
                objective="fold-1 mean per-feature IoU",
                fold=1,
                n=len(references),
            )
            candidates = segment_components(
                probability,
                transform=transform,
                crs=crs,
                resolution_m=resolution,
                thresholds=thresholds,
                patch_model=patch_model,
                stack=stack,
                device=device_obj,
            )
            density = len(candidates) / area if area > 0 else float("inf")
            if density > MAX_DENSITY_PER_KM2:
                continue
            geometries = [wkt.loads(candidate.geometry_wkt) for candidate in candidates]
            mean_iou, matched = _mean_feature_iou(geometries, references, metric_crs)
            if matched == 0:
                continue
            objective = mean_iou
            if best is None or objective > best[0]:
                best = (objective, thresholds)
    if best is None:
        msg = "no threshold combination produced a valid fold-1 candidate set"
        raise TrainGateError(msg)
    thresholds = best[1]
    frozen = Thresholds(
        patch=thresholds.patch,
        mask=thresholds.mask,
        unet_min=thresholds.unet_min,
        score=thresholds.score,
        objective=f"{thresholds.objective} (best {best[0]:.4f})",
        fold=1,
        n=thresholds.n,
        created_at=datetime.now(UTC).isoformat(),
    )
    write_thresholds(run_dir, frozen)
    return frozen
