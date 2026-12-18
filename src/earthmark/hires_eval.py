"""Hi-res gate evaluation: sample, city, negative controls, held-out.

Every function reads the frozen thresholds and checkpoints, runs AOI-first mask
inference, and writes a JSON artifact with the exact n, density, and CI used by
the acceptance table. The evaluators never train on sample or held-out labels.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from shapely import wkt
from shapely.geometry import Point, box

from earthmark.hires import (
    CITY_MAX_DENSITY_PER_KM2,
    CITY_TOP20_MAX_PLAUSIBLE,
    GLOBAL_BBOX_PASS_FRACTION,
    GLOBAL_FEW_SHOT_MIN_RECALL,
    GLOBAL_MAX_FP_PER_KM2,
    GLOBAL_ZERO_SHOT_MIN_RECALL,
    HELDOUT_BBOX_CENTER_MAX_M,
    HELDOUT_BBOX_CORNER_MAX_M,
    HELDOUT_BBOX_PASS_FRACTION,
    HELDOUT_MAX_FP_PER_KM2,
    HELDOUT_MIN_FEATURES,
    HELDOUT_MIN_SITE_RECALL,
    HELDOUT_MIN_SITES,
    NEGATIVE_MAX_FP_PER_KM2,
    NEGATIVE_MIN_AOIS,
    SAMPLE_FEATURES,
    SAMPLE_MAX_DENSITY_PER_KM2,
    HiresError,
    Thresholds,
    aoi_area_km2,
    aoi_bbox,
    bbox_metrics,
    metric_crs_for,
    prepare_stack,
    read_thresholds,
    score_sample,
    stack_paths,
)
from earthmark.infer import predict_unet_aoi, read_stack, segment_components, write_candidates
from earthmark.model import load_patch, load_unet, resolve_device

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import torch
    from shapely.geometry.base import BaseGeometry

    from earthmark.config import RegionConfig
    from earthmark.types import Candidate

LOGGER = logging.getLogger(__name__)

CITY_MASK_BUFFER_M: Final[float] = 500.0
MIN_ANALYZABLE_FRACTION: Final[float] = 0.5
CITY_REVIEW_TOP_N: Final[int] = 20
BOOTSTRAP_DRAWS: Final[int] = 1000
CI_ALPHA: Final[float] = 0.05
PERCENT_LOW: Final[float] = 2.5
PERCENT_HIGH: Final[float] = 97.5


class EvalGateError(RuntimeError):
    """Raised when a gate artifact cannot be produced."""


@dataclass(frozen=True, slots=True)
class AoiCandidates:
    aoi: str
    candidates: tuple[Candidate, ...]
    area_km2: float
    probability_path: Path

    @property
    def density_per_km2(self) -> float:
        return len(self.candidates) / self.area_km2 if self.area_km2 > 0 else 0.0


def _load_frame(path: Path) -> gpd.GeoDataFrame:
    frame = gpd.read_file(path, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    return cast("gpd.GeoDataFrame", frame.to_crs("EPSG:4326"))


def _checkpoints(run_dir: Path) -> tuple[Path, Path]:
    patch = run_dir / "patch" / "best.pt"
    unet = run_dir / "unet" / "best.pt"
    if patch.exists() and unet.exists():
        return patch, unet
    candidates = [
        (
            run_dir / f"{run_dir.name}_patch" / "best.pt",
            run_dir / f"{run_dir.name}_unet" / "best.pt",
        ),
        (run_dir / "az_patch_fold0" / "best.pt", run_dir / "az_unet_fold0" / "best.pt"),
    ]
    for patch_path, unet_path in candidates:
        if patch_path.exists() and unet_path.exists():
            return patch_path, unet_path
    msg = f"no patch/U-Net checkpoints under {run_dir}"
    raise EvalGateError(msg)


def verify_frozen_labels(path: Path) -> gpd.GeoDataFrame:
    """Load a frozen label GeoPackage and verify its recorded content hash.

    ``labels.freeze_label_subset`` stores the digest of the feature records in
    the ``sha256`` column. Evaluators must reject a missing, missing-column, or
    modified frozen label file instead of silently scoring new geometry.
    """
    if not path.exists():
        msg = f"frozen labels not found: {path}"
        raise HiresError(msg)
    frame = _load_frame(path)
    if "sha256" not in frame.columns:
        msg = f"frozen labels missing sha256 column: {path}"
        raise HiresError(msg)
    stored = {
        str(value).strip()
        for value in frame["sha256"].tolist()
        if not pd.isna(value) and str(value).strip()
    }
    if not stored:
        msg = f"frozen labels missing recorded sha256 value: {path}"
        raise HiresError(msg)
    if len(stored) != 1:
        msg = f"frozen labels rows have inconsistent sha256 values: {path}"
        raise HiresError(msg)
    recorded = stored.pop()
    from earthmark.labels import _sha256_frame

    recomputed = _sha256_frame(frame)
    if recorded != recomputed:
        msg = f"frozen label hash mismatch: {path} recorded={recorded} recomputed={recomputed}"
        raise HiresError(msg)
    return frame


def _resolve_device(device: str | None) -> torch.device:
    return resolve_device(device)


def infer_aoi_candidates(
    cfg: RegionConfig,
    aoi: str,
    *,
    run_dir: Path,
    data_root: Path,
    resolution: float,
    thresholds: Thresholds,
    stride_m: float = 128.0,
    device: str | None = None,
    unet_window_px: int = 1024,
) -> AoiCandidates:
    """Run U-Net-first segmentation and write one candidate GeoPackage."""
    patch_ckpt, unet_ckpt = _checkpoints(run_dir)
    device_obj = _resolve_device(device)
    from earthmark.infer import _checkpoint_channels, _checkpoint_config

    patch_config = _checkpoint_config(patch_ckpt).get("patch", {})
    unet_config = _checkpoint_config(unet_ckpt).get("unet", {})
    if isinstance(unet_config, dict) and unet_config.get("size"):
        unet_window_px = int(cast("int", unet_config.get("size", unet_window_px)))
    patch_encoder = (
        str(patch_config.get("encoder", "resnet18"))
        if isinstance(patch_config, dict)
        else "resnet18"
    )
    unet_encoder = (
        str(unet_config.get("encoder", "efficientnet-b0"))
        if isinstance(unet_config, dict)
        else "efficientnet-b0"
    )
    patch = load_patch(
        patch_ckpt,
        device_obj,
        encoder=patch_encoder,
        in_channels=_checkpoint_channels(patch_ckpt, fallback=6),
    )
    unet = load_unet(
        unet_ckpt,
        device_obj,
        encoder=unet_encoder,
        in_channels=_checkpoint_channels(unet_ckpt, fallback=6),
    )
    paths = stack_paths(cfg, aoi, data_root=data_root, resolution=resolution)
    stack, transform, crs, actual_resolution = read_stack(paths[0])
    stack = prepare_stack(stack)
    stacks = [stack, *(prepare_stack(read_stack(path)[0]) for path in paths[1:])]
    probability = predict_unet_aoi(
        unet,
        stacks,
        device=device_obj,
        window_px=unet_window_px,
        stride_m=stride_m,
        resolution_m=actual_resolution,
        flip=len(stacks) == 1,
    )
    from earthmark.model import rank_candidates

    candidates = segment_components(
        probability,
        transform=transform,
        crs=crs,
        resolution_m=actual_resolution,
        thresholds=thresholds,
        patch_model=patch,
        stack=stack,
        device=device_obj,
    )
    ranked = rank_candidates(list(candidates))
    candidates = [
        candidate.model_copy(update={"aoi": aoi, "candidate_id": f"{aoi}-{index:05d}"})
        for index, candidate in enumerate(ranked)
    ]
    out = run_dir / "candidates" / f"{aoi}.gpkg"
    write_candidates(candidates, out)
    prob_path = run_dir / "candidates" / f"{aoi}_unet_prob.tif"
    import rasterio

    prob_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        prob_path,
        "w",
        driver="GTiff",
        height=probability.shape[0],
        width=probability.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-1.0,
        compress="deflate",
    ) as dataset:
        dataset.write(probability.astype("float32"), 1)
    return AoiCandidates(
        aoi=aoi,
        candidates=tuple(candidates),
        area_km2=aoi_area_km2(cfg, aoi),
        probability_path=prob_path,
    )


def _candidate_polygon(candidate: Candidate) -> BaseGeometry:
    if candidate.geometry_wkt:
        return cast("BaseGeometry", wkt.loads(candidate.geometry_wkt))
    return cast("BaseGeometry", Point(candidate.lon, candidate.lat).buffer(0.0001))


def _sample_references(
    frame: gpd.GeoDataFrame,
) -> dict[str, BaseGeometry]:
    references: dict[str, BaseGeometry] = {}
    for _, row in frame.iterrows():
        name = str(row.get("feature_id", ""))
        if name in SAMPLE_FEATURES:
            references[name] = wkt.loads(row.geometry.wkt)
    return references


def _sample_aoi_for(name: str) -> str:
    if name.startswith("cane_spring"):
        return "cane_spring"
    return name


def sample_evaluation(
    cfg: RegionConfig,
    run_dir: Path,
    *,
    data_root: Path,
    resolution: float = 1.0,
    label_gpkg: Path | None = None,
    artifact: str = "sample.json",
    stride_m: float = 128.0,
    device: str | None = None,
    unet_window_px: int = 1024,
) -> dict[str, object]:
    """Score the four sample features with one-to-one bbox assignment."""
    labels = label_gpkg or (data_root / "labels" / "sample_frozen.gpkg")
    frame = verify_frozen_labels(labels)
    thresholds = read_thresholds(run_dir)
    references = _sample_references(frame)
    per_aoi: dict[str, AoiCandidates] = {}
    for name in references:
        aoi = _sample_aoi_for(name)
        if aoi not in cfg.aois:
            msg = f"sample feature {name} has no AOI {aoi}"
            raise EvalGateError(msg)
        if aoi in per_aoi:
            continue
        per_aoi[aoi] = infer_aoi_candidates(
            cfg,
            aoi,
            run_dir=run_dir,
            data_root=data_root,
            resolution=resolution,
            thresholds=thresholds,
            stride_m=stride_m,
            device=device,
            unet_window_px=unet_window_px,
        )
    candidates = [candidate for entry in per_aoi.values() for candidate in entry.candidates]
    centroid = next(iter(references.values())).centroid
    metric_crs = metric_crs_for(cfg, centroid.x, centroid.y)
    area = sum(entry.area_km2 for entry in per_aoi.values())
    report = score_sample(
        references,
        candidates,
        metric_crs=metric_crs,
        aoi_area_km2=area,
        center_max_m=10.0 if resolution >= 1.0 else 5.0,
    )
    payload: dict[str, object] = {
        "created_at": datetime.now(UTC).isoformat(),
        "resolution_m": resolution,
        "label_gpkg": str(labels),
        "thresholds": thresholds.to_dict(),
        "thresholds_sha256": thresholds.sha256,
        "aoi_density_per_km2": {name: entry.density_per_km2 for name, entry in per_aoi.items()},
        "missing_features": [name for name in SAMPLE_FEATURES if name not in references],
        **report.to_dict(),
    }
    # Per-AOI density gate: no single AOI may exceed 1 candidate/km2.
    payload["aoi_density_gate"] = all(
        entry.density_per_km2 <= SAMPLE_MAX_DENSITY_PER_KM2 for entry in per_aoi.values()
    )
    payload["passes"] = bool(
        report.passes and payload["aoi_density_gate"] and not payload["missing_features"]
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / artifact).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _poisson_upper(count: int, area_km2: float, *, alpha: float = CI_ALPHA) -> float:
    """One-sided Poisson upper bound on FP/km2."""
    if area_km2 <= 0.0:
        return math.inf
    upper_count = float(stats.chi2.ppf(1.0 - alpha, 2 * (count + 1)) / 2.0)
    return upper_count / area_km2


def city_evaluation(
    cfg: RegionConfig,
    run_dir: Path,
    *,
    data_root: Path,
    device: str | None = None,
    unet_window_px: int = 1024,
    stride_m: float = 512.0,
) -> dict[str, object]:
    """Screen city test AOIs with authoritative known-site masking."""
    thresholds = read_thresholds(run_dir)
    sites_path = data_root.parent / "data" / "private" / "sites.parquet"
    city_aois = [name for name, aoi in cfg.aois.items() if aoi.role == "city_test"]
    if not city_aois:
        msg = "no city_test AOIs configured"
        raise EvalGateError(msg)
    known_points: list[Point] = []
    if sites_path.exists():
        frame = pd.read_parquet(sites_path)
        known_points = [
            Point(float(lon), float(lat))
            for lon, lat in zip(
                cast("Iterable[float]", frame.get("lon", [])),
                cast("Iterable[float]", frame.get("lat", [])),
                strict=False,
            )
        ]
    results: dict[str, dict[str, object]] = {}
    for aoi in city_aois:
        entry = infer_aoi_candidates(
            cfg,
            aoi,
            run_dir=run_dir,
            data_root=data_root,
            resolution=1.0,
            thresholds=thresholds,
            stride_m=stride_m,
            device=device,
            unet_window_px=unet_window_px,
        )
        bbox = aoi_bbox(cfg, aoi)
        total_area = aoi_area_km2(cfg, aoi)
        masked_area = total_area
        candidates = list(entry.candidates)
        if known_points:
            from earthmark.hires import project_geometry

            metric_crs = metric_crs_for(cfg, (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            buffered = [
                project_geometry(point, metric_crs).buffer(CITY_MASK_BUFFER_M)
                for point in known_points
            ]
            # Mask only candidates within the buffer, and reduce analyzable area.
            candidate_geoms = [
                project_geometry(wkt.loads(candidate.geometry_wkt), metric_crs)
                for candidate in candidates
            ]
            keep = [
                not any(geometry.intersects(mask) for mask in buffered)
                for geometry in candidate_geoms
            ]
            candidates = [candidate for candidate, ok in zip(candidates, keep, strict=True) if ok]
            aoi_geom = project_geometry(box(*bbox), metric_crs)
            masked = aoi_geom
            for mask in buffered:
                masked = masked.difference(mask)
            masked_area = float(masked.area / 1_000_000.0)
        density = len(candidates) / masked_area if masked_area > 0 else math.inf
        analyzable_fraction = masked_area / total_area if total_area > 0 else 0.0
        top = sorted(candidates, key=lambda c: c.score, reverse=True)[:CITY_REVIEW_TOP_N]
        review_rows = [
            {
                "aoi": aoi,
                "candidate_id": candidate.candidate_id,
                "score": candidate.score,
                "plausible_archaeological": "",
                "evidence": "",
                "reviewer_1": "",
                "reviewer_2": "",
                "adjudication": "",
                "minutes": "",
            }
            for candidate in top
        ]
        review_path = run_dir / "review" / f"{aoi}_top20.csv"
        review_path.parent.mkdir(parents=True, exist_ok=True)
        if review_path.exists():
            review_rows = pd.read_csv(review_path).to_dict("records")
        else:
            pd.DataFrame(review_rows).to_csv(review_path, index=False)
        plausible = sum(
            1 for row in review_rows if str(row["plausible_archaeological"]).lower() == "yes"
        )
        review_complete = bool(
            review_rows
            and all(
                str(row["plausible_archaeological"]).lower() in {"yes", "no"}
                and str(row["reviewer_1"])
                and str(row["reviewer_2"])
                for row in review_rows
            )
        )
        passed = (
            density <= CITY_MAX_DENSITY_PER_KM2
            and analyzable_fraction >= MIN_ANALYZABLE_FRACTION
            and review_complete
            and plausible <= CITY_TOP20_MAX_PLAUSIBLE
        )
        results[aoi] = {
            "candidates": len(candidates),
            "density_per_km2": density,
            "total_area_km2": total_area,
            "analyzable_area_km2": masked_area,
            "analyzable_fraction": analyzable_fraction,
            "top20": review_rows,
            "top20_plausible": plausible,
            "top20_review_complete": review_complete,
            "review_csv": str(review_path),
            "passes": passed,
        }
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "cities": results,
        "passes": all(bool(entry["passes"]) for entry in results.values()),
        "note": "top-20 plausibility is blank until two reviewers adjudicate",
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "city.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def negative_evaluation(
    cfg: RegionConfig,
    run_dir: Path,
    *,
    data_root: Path,
    device: str | None = None,
) -> dict[str, object]:
    """Measure false positives on eval-only negative-control AOIs."""
    thresholds = read_thresholds(run_dir)
    controls = [name for name, aoi in cfg.aois.items() if aoi.role == "negative_control"]
    if len(controls) < NEGATIVE_MIN_AOIS:
        msg = f"only {len(controls)} negative-control AOIs; minimum {NEGATIVE_MIN_AOIS}"
        raise EvalGateError(msg)
    total_candidates = 0
    total_area = 0.0
    per_aoi: dict[str, object] = {}
    for aoi in controls:
        entry = infer_aoi_candidates(
            cfg,
            aoi,
            run_dir=run_dir,
            data_root=data_root,
            resolution=1.0,
            thresholds=thresholds,
            stride_m=512.0,
            device=device,
        )
        total_candidates += len(entry.candidates)
        total_area += entry.area_km2
        per_aoi[aoi] = {
            "candidates": len(entry.candidates),
            "area_km2": entry.area_km2,
            "density_per_km2": entry.density_per_km2,
        }
    density = total_candidates / total_area if total_area > 0 else math.inf
    upper = _poisson_upper(total_candidates, total_area)
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "aois": per_aoi,
        "candidate_count": total_candidates,
        "area_km2": total_area,
        "fp_per_km2": density,
        "fp_per_km2_upper_95": upper,
        "passes": upper <= NEGATIVE_MAX_FP_PER_KM2,
    }
    (run_dir / "negative_controls.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _references_in_aois(
    cfg: RegionConfig,
    frame: gpd.GeoDataFrame,
    aois: Sequence[str],
) -> dict[str, BaseGeometry]:
    """Keep only reference features whose representative point lies in ``aois``."""
    refs: dict[str, BaseGeometry] = {}
    for _, row in frame.iterrows():
        point = row.geometry.representative_point()
        for aoi in aois:
            bbox = aoi_bbox(cfg, aoi)
            if bbox[0] <= point.x <= bbox[2] and bbox[1] <= point.y <= bbox[3]:
                refs[str(row["feature_id"])] = cast("BaseGeometry", wkt.loads(row.geometry.wkt))
                break
    return refs


def _site_key(feature_id: str, frame: gpd.GeoDataFrame) -> str:
    rows = frame.loc[frame["feature_id"].astype(str) == feature_id, "site_id"]
    return str(rows.iloc[0]) if len(rows) else feature_id


def heldout_evaluation(
    cfg: RegionConfig,
    run_dir: Path,
    *,
    data_root: Path,
    device: str | None = None,
) -> dict[str, object]:
    """One frozen held-out evaluation with site-cluster bootstrap."""
    labels = data_root / "labels" / "heldout_frozen.gpkg"
    frame = verify_frozen_labels(labels)
    thresholds = read_thresholds(run_dir)
    pilot = len(frame) < HELDOUT_MIN_FEATURES or frame["site_id"].nunique() < HELDOUT_MIN_SITES
    # Heldout AOIs are the configured AOIs whose role is heldout; each must
    # contain only heldout features.
    held_aois = [name for name, aoi in cfg.aois.items() if aoi.role == "heldout"]
    if not held_aois:
        msg = "no heldout AOIs configured"
        raise EvalGateError(msg)
    references = _references_in_aois(cfg, frame, held_aois)
    candidates: list[Candidate] = []
    area = 0.0
    for aoi in held_aois:
        entry = infer_aoi_candidates(
            cfg,
            aoi,
            run_dir=run_dir,
            data_root=data_root,
            resolution=1.0,
            thresholds=thresholds,
            stride_m=512.0,
            device=device,
        )
        candidates.extend(entry.candidates)
        area += entry.area_km2
    centroid = next(iter(references.values())).centroid if references else None
    metric_crs = (
        metric_crs_for(cfg, centroid.x, centroid.y) if centroid is not None else "EPSG:4326"
    )
    # One-to-one IoU assignment.
    names = list(references)
    ious = np.zeros((len(names), len(candidates)), dtype=np.float64)
    for row, name in enumerate(names):
        ref = references[name]
        for col, candidate in enumerate(candidates):
            ious[row, col] = bbox_metrics(
                _candidate_polygon(candidate), ref, metric_crs=metric_crs
            ).polygon_iou
    rows, cols = linear_sum_assignment(-ious)
    matches: dict[str, tuple[str, float, bool]] = {}
    for row, col in zip(rows, cols, strict=True):
        if ious[row, col] <= 0.0:
            continue
        name = names[row]
        candidate = candidates[col]
        metrics = bbox_metrics(
            _candidate_polygon(candidate),
            references[name],
            metric_crs=metric_crs,
        )
        matches[name] = (
            candidate.candidate_id,
            metrics.center_error_m,
            metrics.center_error_m <= HELDOUT_BBOX_CENTER_MAX_M
            and metrics.max_corner_error_m <= HELDOUT_BBOX_CORNER_MAX_M,
        )
    site_totals: dict[str, list[bool]] = {}
    for name in names:
        site = _site_key(name, frame)
        site_totals.setdefault(site, []).append(name in matches)
    site_recall = float(np.mean([any(values) for values in site_totals.values()]))
    bbox_pass = float(np.mean([value[2] for value in matches.values()])) if matches else 0.0
    fp = max(0, len(candidates) - len(matches))
    fp_density = fp / area if area > 0 else math.inf
    rng = np.random.default_rng(42)
    cluster_names = list(site_totals)
    bootstrap: list[float] = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample_names = rng.choice(cluster_names, size=len(cluster_names), replace=True)
        bootstrap.append(float(np.mean([any(site_totals[name]) for name in sample_names])))
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "features": len(frame),
        "sites": len(site_totals),
        "pilot": pilot,
        "matched_features": len(matches),
        "site_recall": site_recall,
        "site_recall_ci95": [
            float(np.percentile(bootstrap, PERCENT_LOW)),
            float(np.percentile(bootstrap, PERCENT_HIGH)),
        ],
        "bbox_pass_fraction": bbox_pass,
        "candidates": len(candidates),
        "area_km2": area,
        "fp_per_km2": fp_density,
        "passes": bool(
            not pilot
            and site_recall >= HELDOUT_MIN_SITE_RECALL
            and fp_density <= HELDOUT_MAX_FP_PER_KM2
            and bbox_pass >= HELDOUT_BBOX_PASS_FRACTION
        ),
        "matches": {
            name: {
                "candidate_id": value[0],
                "center_error_m": value[1],
                "bbox_pass": value[2],
            }
            for name, value in matches.items()
        },
    }
    (run_dir / "heldout.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


async def cross_region_evaluation(
    run_dir: Path,
    *,
    regions: Sequence[str] = ("mx_maya", "us_co", "us_ak"),
) -> dict[str, object]:
    """Diagnostic zero-shot audit for Mexico/Colorado/Alaska.

    References are restricted to features inside heldout AOIs. Zero-shot recall,
    bbox pass fraction, and FP density are compared with the GLOBAL_* gates.
    The transfer gate itself requires 20-shot fine-tune labels, which are not
    present, so each region remains failed and ``passes`` is always false.
    """
    from earthmark.config import load_region

    results: dict[str, object] = {}
    for region in regions:
        cfg = await load_region(region)
        data_root = Path(cfg.data_root)
        labels = data_root / "labels" / "heldout_frozen.gpkg"
        held_aois = [name for name, aoi in cfg.aois.items() if aoi.role == "heldout"]
        frame = verify_frozen_labels(labels) if labels.exists() else None
        missing_stacks: list[str] = []
        for name in held_aois:
            try:
                stack_paths(cfg, name, data_root=data_root, resolution=cfg.resolution_m)
            except HiresError:
                missing_stacks.append(name)
        if frame is None or missing_stacks:
            results[region] = {
                "blocked": True,
                "reason": "missing regional heldout labels or terrain",
                "labels": str(labels),
                "missing_stacks": missing_stacks,
            }
            continue

        thresholds = read_thresholds(run_dir)
        references = _references_in_aois(cfg, frame, held_aois)
        if not references:
            results[region] = {
                "blocked": True,
                "reason": "no heldout reference features inside heldout AOIs",
                "labels": str(labels),
                "missing_stacks": [],
            }
            continue
        candidates: list[Candidate] = []
        area = 0.0
        for aoi in held_aois:
            entry = infer_aoi_candidates(
                cfg,
                aoi,
                run_dir=run_dir,
                data_root=data_root,
                resolution=cfg.resolution_m,
                thresholds=thresholds,
                stride_m=512.0,
            )
            candidates.extend(entry.candidates)
            area += entry.area_km2
        centroid = next(iter(references.values())).centroid
        metric_crs = metric_crs_for(cfg, centroid.x, centroid.y)
        names = list(references)
        ious = np.zeros((len(names), len(candidates)), dtype=np.float64)
        for row, name in enumerate(names):
            for col, candidate in enumerate(candidates):
                ious[row, col] = bbox_metrics(
                    _candidate_polygon(candidate), references[name], metric_crs=metric_crs
                ).polygon_iou
        rows, cols = linear_sum_assignment(-ious)
        matched = [(row, col) for row, col in zip(rows, cols, strict=True) if ious[row, col] > 0.0]
        bbox_passes = 0
        for row, col in matched:
            metrics = bbox_metrics(
                _candidate_polygon(candidates[col]),
                references[names[row]],
                metric_crs=metric_crs,
            )
            if (
                metrics.center_error_m <= HELDOUT_BBOX_CENTER_MAX_M
                and metrics.max_corner_error_m <= HELDOUT_BBOX_CORNER_MAX_M
            ):
                bbox_passes += 1
        zero_shot_recall = len(matched) / max(len(names), 1)
        bbox_pass_fraction = bbox_passes / len(matched) if matched else 0.0
        fp = max(0, len(candidates) - len(matched))
        fp_density = fp / area if area > 0 else math.inf
        zero_shot_passes = (
            zero_shot_recall >= GLOBAL_ZERO_SHOT_MIN_RECALL
            and bbox_pass_fraction >= GLOBAL_BBOX_PASS_FRACTION
            and fp_density <= GLOBAL_MAX_FP_PER_KM2
        )
        results[region] = {
            "blocked": False,
            "features": len(names),
            "matches": len(matched),
            "candidates": len(candidates),
            "area_km2": area,
            "zero_shot_recall": zero_shot_recall,
            "bbox_pass_fraction": bbox_pass_fraction,
            "fp_per_km2": fp_density,
            "zero_shot_passes": zero_shot_passes,
            "few_shot_supported": False,
            "few_shot_recall": None,
            "few_shot_min_recall": GLOBAL_FEW_SHOT_MIN_RECALL,
            "few_shot_passes": False,
            "passes": False,
        }
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "regions": results,
        "passes": False,
        "note": (
            "zero-shot diagnostics use GLOBAL_* gates; 20-shot fine-tune labels are "
            "absent, so the cross-region transfer gate fails"
        ),
    }
    run_dir.mkdir(parents=True, exist_ok=True)  # ruff: ignore[blocking-path-method-in-async-function]
    (run_dir / "cross_region.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
