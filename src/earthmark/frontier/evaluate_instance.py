"""Independent Arizona evaluation using decoded instance masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np

from .crops import geometry_mask, geometry_mask_bounds, projected_bounds
from .evaluate import _bootstrap_ci, _crop_meta
from .instance_eval import (
    best_instance,
    center_distance_m,
    load_instance_tile,
    load_model,
    mask_iou,
    predict_instances,
)
from .instance_model import DEFAULT_THRESHOLDS

MATCH_IOU = 0.30
SAMPLE_IOU = 0.50
SAMPLE_CENTER_M = 10.0


def _instance_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        msg = f"instance manifest missing: {path}"
        raise FileNotFoundError(msg)
    return json.loads(path.read_text(encoding="utf-8"))


def _predict(
    model_path: Path,
    views: np.ndarray,
    *,
    device: str | None,
) -> list[np.ndarray]:
    thresholds = dict(DEFAULT_THRESHOLDS)
    sibling = model_path.parent / "instance_thresholds.json"
    if sibling.is_file():
        thresholds.update(json.loads(sibling.read_text(encoding="utf-8")))
    model = load_model(model_path, device=device)
    runtime_device = device or str(next(model.parameters()).device)
    return predict_instances(
        model,
        views,
        device=runtime_device,
        fg_threshold=float(thresholds["fg"]),
        peak_threshold=float(thresholds["peak"]),
        min_distance=round(float(thresholds["min_distance"])),
    )


def _geometry_area(geometry: Any) -> float:
    return float(geometry.area) if geometry.is_valid else float(geometry.buffer(0).area)


def _oracle_instances(instance_ids: np.ndarray) -> list[np.ndarray]:
    return [
        instance_ids == label
        for label in np.unique(instance_ids)
        if int(label) > 0 and int((instance_ids == label).sum()) > 0
    ]


def greedy_match_instances(
    references: list[np.ndarray],
    instances: list[np.ndarray],
    *,
    iou_threshold: float = MATCH_IOU,
) -> tuple[list[float], int]:
    """Match predicted instances to reference masks 1-to-1 by highest IoU."""
    ref_ious = [0.0] * len(references)
    if not references or not instances:
        return ref_ious, 0
    pairs: list[tuple[float, int, int, int]] = []
    pred_areas = [int(instance.sum()) for instance in instances]
    for ref_idx, reference in enumerate(references):
        for pred_idx, instance in enumerate(instances):
            iou = mask_iou(reference, instance)
            if iou >= iou_threshold:
                pairs.append((iou, pred_areas[pred_idx], ref_idx, pred_idx))
    pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    matched_refs: set[int] = set()
    matched_preds: set[int] = set()
    for iou, _, ref_idx, pred_idx in pairs:
        if ref_idx in matched_refs or pred_idx in matched_preds:
            continue
        matched_refs.add(ref_idx)
        matched_preds.add(pred_idx)
        ref_ious[ref_idx] = iou
    return ref_ious, len(matched_refs)


def evaluate_arizona_instance_cv(
    *,
    root: Path,
    run_dir: Path,
    device: str | None = None,
    oracle: bool = False,
    loo: bool = False,
    min_area_m2: float = 5.0,
) -> dict[str, Any]:
    split_path = root / "data" / "frontier" / "raw" / "arizona" / "split.json"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    tile_dir = root / "data" / "frontier" / "raw" / "arizona" / "instance_tiles"
    manifest = _instance_manifest(tile_dir.parent / "instance_manifest.json")
    sample_meta = {row["crop"]: row for row in manifest.get("samples", [])}

    human_path = root / "data_hires" / "labels" / "human.gpkg"
    human = gpd.read_file(human_path, layer="features", engine="pyogrio")
    human_all_count = len(human)
    human_area = human.to_crs(26912).area
    human = human.loc[human_area >= float(min_area_m2)].copy()
    labels_by_crop = {str(crop): group for crop, group in human.groupby("crop")}
    human_ious: list[float] = []
    matched = 0
    predicted = 0
    fp_area_km2 = 0.0
    area_km2 = 0.0
    fold_reports: list[dict[str, Any]] = []
    model_paths: list[Path] = []
    for fold in split.get("folds", []):
        fold_id = int(fold["fold"])
        fold_ious: list[float] = []
        fold_predictions: list[str] = []
        fold_matched = 0
        fold_predicted = 0
        for crop in fold["holdout"]:
            crop_name = str(crop)
            if crop_name not in labels_by_crop:
                labels_by_crop[crop_name] = human.iloc[0:0]
            tile_path = tile_dir / f"{crop_name}.npz"
            tile = load_instance_tile(tile_path)
            views = np.asarray(tile["views"], dtype=np.float32)
            if loo:
                model_path = run_dir / f"localizer_arizona_instance_loo_{crop_name}" / "best.pt"
            else:
                model_path = run_dir / f"localizer_arizona_instance_fold{fold_id}" / "best.pt"
            if not oracle and not model_path.is_file():
                raise FileNotFoundError(model_path)
            if not oracle:
                model_paths.append(model_path)
                fold_predictions.append(str(model_path))
            instances = (
                _oracle_instances(np.asarray(tile["instance_ids"]))
                if oracle
                else _predict(model_path, views, device=device)
            )
            meta = _crop_meta(root, crop_name)
            size = views.shape[-1]
            references = [
                geometry_mask(row.geometry, meta, size=size) > 0
                for _, row in labels_by_crop[crop_name].iterrows()
            ]
            reference_union = np.zeros((size, size), dtype=bool)
            for reference in references:
                reference_union |= reference
            crop_ious, crop_matched = greedy_match_instances(
                references,
                instances,
                iou_threshold=MATCH_IOU,
            )
            human_ious.extend(crop_ious)
            fold_ious.extend(crop_ious)
            matched += crop_matched
            fold_matched += crop_matched
            predicted += len(instances)
            fold_predicted += len(instances)
            predicted_union = np.zeros_like(reference_union, dtype=bool)
            for instance in instances:
                predicted_union |= instance
            west, south, east, north = projected_bounds(meta)
            area = (east - west) * (north - south) / 1_000_000.0
            mpp = ((east - west) + (north - south)) / (2.0 * size)
            fp_area_km2 += (
                float(np.logical_and(predicted_union, ~reference_union).sum())
                * mpp
                * mpp
                / 1_000_000.0
            )
            area_km2 += area
        fold_reports.append(
            {
                "fold": fold_id,
                "holdout": list(fold["holdout"]),
                "recall_iou30": float(np.mean([v >= MATCH_IOU for v in fold_ious]))
                if fold_ious
                else float("nan"),
                "matched_instances": fold_matched,
                "predicted_instances": fold_predicted,
                "models": fold_predictions,
            }
        )

    sample_path = root / "data_hires" / "labels" / "sample_frozen.gpkg"
    sample = gpd.read_file(sample_path, layer="features", engine="pyogrio")
    sample_model = run_dir / "localizer_arizona_instance_all" / "best.pt"
    if not oracle and not sample_model.is_file():
        raise FileNotFoundError(sample_model)
    sample_records: list[dict[str, Any]] = []
    cached: dict[str, tuple[list[np.ndarray], float, int]] = {}
    for _, row in sample.iterrows():
        crop = str(row.get("site_id", row.get("feature_id", "")))
        meta = sample_meta.get(crop)
        if meta is None:
            continue
        if crop not in cached:
            tile = load_instance_tile(Path(meta["path"]))
            views = np.asarray(tile["views"], dtype=np.float32)
            instances = (
                _oracle_instances(np.asarray(tile["instance_ids"]))
                if oracle
                else _predict(sample_model, views, device=device)
            )
            width = max(
                meta["bounds"][2] - meta["bounds"][0],
                meta["bounds"][3] - meta["bounds"][1],
            )
            size = int(views.shape[-1])
            cached[crop] = (instances, float(width / size), size)
        instances, mpp, size = cached[crop]
        bounds = tuple(float(value) for value in meta["bounds"])
        reference = geometry_mask_bounds(row.geometry, bounds, size=size) > 0
        iou, best = best_instance(reference, instances)
        centre = center_distance_m(reference, best, mpp=mpp)
        sample_records.append(
            {
                "feature_id": str(row.get("feature_id", "")),
                "crop": crop,
                "iou": iou,
                "centre_m": centre,
                "instances": len(instances),
                "passed": iou >= SAMPLE_IOU and centre <= SAMPLE_CENTER_M,
            }
        )

    recall = (
        float(np.mean([value >= MATCH_IOU for value in human_ious]))
        if human_ious
        else float("nan")
    )
    report = {
        "suite": "arizona",
        "protocol": "fixed-gsd-instance-leave-one-crop-out" if loo else "fixed-gsd-instance-three-fold",
        "oracle": oracle,
        "loo": loo,
        "folds": fold_reports,
        "sample_count": len(sample_records),
        "sample_iou_mean": (
            float(np.mean([row["iou"] for row in sample_records]))
            if sample_records
            else float("nan")
        ),
        "sample_passed": int(sum(row["passed"] for row in sample_records)),
        "sample_records": sample_records,
        "human_count": len(human_ious),
        "human_count_all": human_all_count,
        "min_area_m2": float(min_area_m2),
        "valid_93_count": int((human.to_crs(26912).area >= 0.25).sum()),
        "human_iou_mean": float(np.mean(human_ious)) if human_ious else float("nan"),
        "recall_iou30": recall,
        "precision_proxy": matched / max(predicted, 1),
        "matched_instances": matched,
        "predicted_instances": predicted,
        "fp_per_km2_mean": fp_area_km2 / max(area_km2, 1e-6),
        "fp_unit": "false-positive area km2 per evaluated km2",
        "recall_ci": _bootstrap_ci(human_ious),
        "models": {
            "folds": [str(path) for path in model_paths],
            "sample": str(sample_model),
        },
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "arizona_instance_independent.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
