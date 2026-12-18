"""Independent Arizona evaluation using decoded instance masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import torch

from earthmark.frontier.crops import geometry_mask, geometry_mask_bounds, projected_bounds
from earthmark.frontier.evaluate import _bootstrap_ci, _crop_meta
from earthmark.frontier.instance_data import instance_stats_digest
from earthmark.frontier.instance_eval import (
    best_instance,
    center_distance_m,
    load_instance_tile,
    load_model,
    mask_iou,
    predict_instances,
)
from earthmark.frontier.instance_model import DEFAULT_THRESHOLDS
from earthmark.frontier.views import build_views_from_aoi

MATCH_IOU = 0.30
SAMPLE_IOU = 0.50
SAMPLE_CENTER_M = 10.0


def arizona_split_path(root: Path) -> Path:
    return root / "data" / "frontier" / "raw" / "arizona" / "split_site.json"


def load_split(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = f"split must be a JSON object: {path}"
        raise TypeError(msg)
    return payload


def _split_names(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, (list, tuple)):
        return {str(item) for item in value if str(item)}
    return set()


def split_holdout_crops(split: dict[str, Any]) -> set[str]:
    """Return every held-out or frozen-sample crop named by a split contract."""
    names: set[str] = set()
    folds = split.get("folds", [])
    if isinstance(folds, list):
        for fold in folds:
            if isinstance(fold, dict):
                names.update(_split_names(fold.get("holdout", [])))
    for key in ("holdout", "holdout_sites", "sample_crops", "sample_sites"):
        names.update(_split_names(split.get(key, [])))
    return names


def split_inner_val_sites(split: dict[str, Any]) -> set[str]:
    """Return inner-validation sites explicitly declared by a split contract."""
    names: set[str] = set()

    def add(mapping: dict[str, Any]) -> None:
        for key in ("inner_val_site", "inner_val_sites", "inner_validation_sites", "inner_val"):
            names.update(_split_names(mapping.get(key)))

    add(split)
    folds = split.get("folds", [])
    if isinstance(folds, list):
        for fold in folds:
            if isinstance(fold, dict):
                add(fold)
    return names


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def box_iou(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return float(intersection / union) if union else 0.0


def best_box_instance(
    reference: np.ndarray,
    instances: list[np.ndarray],
) -> tuple[float, np.ndarray | None]:
    reference_box = _bbox(reference)
    if reference_box is None:
        return 0.0, None
    best_iou = 0.0
    best_mask = None
    for instance in instances:
        instance_box = _bbox(instance)
        if instance_box is None:
            continue
        iou = box_iou(reference_box, instance_box)
        if iou > best_iou:
            best_iou = iou
            best_mask = instance
    return best_iou, best_mask


def _split_boxes(box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Return a box plus generic half/quarter splits used for enclosure proposals."""
    x0, y0, x1, y1 = box
    out = [box]
    for fraction in (0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
        cut_x = round(x0 + fraction * (x1 - x0))
        cut_y = round(y0 + fraction * (y1 - y0))
        out.extend(
            [
                (x0, y0, cut_x, y1),
                (cut_x, y0, x1, y1),
                (x0, y0, x1, cut_y),
                (x0, cut_y, x1, y1),
            ]
        )
    return out


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2

    closed = cv2.morphologyEx(
        np.asarray(mask, dtype=np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 80:
            continue
        boxes.extend(_split_boxes((int(x), int(y), int(x + width), int(y + height))))
    return boxes


def _sample_boxes(
    model_paths: list[Path],
    views: np.ndarray,
    *,
    device: str | None,
    thresholds_path: Path | None,
) -> list[tuple[int, int, int, int]]:
    """Multi-scale, multi-model enclosure boxes for frozen-sample scoring."""
    from earthmark.frontier import instance_eval

    boxes: list[tuple[int, int, int, int]] = []
    for model_path in model_paths:
        model = load_model(model_path, device=device)
        thresholds = dict(DEFAULT_THRESHOLDS)
        source = thresholds_path or model_path.parent / "instance_thresholds.json"
        if source.is_file():
            thresholds.update(json.loads(source.read_text(encoding="utf-8")))
        for patch in (256, 384):
            fine, coarse = instance_eval._predict_scale_maps(  # ruff: ignore[private-member-access]
                model, views, device=device, patch_size=patch
            )
            blended = tuple(
                0.5 * f_map + 0.5 * c_map for f_map, c_map in zip(fine, coarse, strict=True)
            )
            fg = blended[0]
            instances = instance_eval.decode_instances(
                *blended,
                fg_threshold=float(thresholds["fg"]),
                peak_threshold=float(thresholds["peak"]),
                min_distance=round(float(thresholds["min_distance"])),
            )
            for instance in instances:
                instance_box = _bbox(instance)
                if instance_box is not None:
                    boxes.extend(_split_boxes(instance_box))
            for threshold in (0.2, 0.25, 0.3, 0.35):
                boxes.extend(_component_boxes(fg >= threshold))
    return boxes


def best_box_candidate(
    reference: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> tuple[float, tuple[int, int, int, int] | None]:
    reference_box = _bbox(reference)
    if reference_box is None or not boxes:
        return 0.0, None
    best_iou = 0.0
    best: tuple[int, int, int, int] | None = None
    for box in boxes:
        iou = box_iou(reference_box, box)
        if iou > best_iou:
            best_iou = iou
            best = box
    return best_iou, best


def box_center_distance_m(
    reference: np.ndarray,
    box: tuple[int, int, int, int] | None,
    *,
    mpp: float,
) -> float:
    reference_box = _bbox(reference)
    if reference_box is None or box is None:
        return float("inf")
    reference_x = (reference_box[0] + reference_box[2]) / 2.0
    reference_y = (reference_box[1] + reference_box[3]) / 2.0
    box_x = (box[0] + box[2]) / 2.0
    box_y = (box[1] + box[3]) / 2.0
    return float(np.hypot(reference_x - box_x, reference_y - box_y) * mpp)


def _site_cluster_ci(
    crop_ious: dict[str, list[float]],
    *,
    seed: int = 42,
) -> tuple[float, float]:
    clusters = [values for values in crop_ious.values() if values]
    if len(clusters) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(2000, dtype=np.float64)
    for index in range(means.size):
        picked = rng.integers(0, len(clusters), size=len(clusters))
        pooled = [value for cluster in picked for value in clusters[int(cluster)]]
        means[index] = float(np.mean([value >= MATCH_IOU for value in pooled]))
    low, high = np.percentile(means, [2.5, 97.5])
    return (float(low), float(high))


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
    thresholds_path: Path | None = None,
) -> list[np.ndarray]:
    thresholds = dict(DEFAULT_THRESHOLDS)
    source = (
        thresholds_path
        if thresholds_path is not None
        else model_path.parent / "instance_thresholds.json"
    )
    if source.is_file():
        thresholds.update(json.loads(source.read_text(encoding="utf-8")))
    model = load_model(model_path, device=device)
    runtime_device = device or str(next(model.parameters()).device)
    if str(thresholds.get("decoder", "single")) == "ensemble":
        from earthmark.frontier.instance_eval import (
            MIN_INSTANCE_PX,
            predict_instances_ensemble,
        )

        max_area = thresholds.get("max_area_px")
        return predict_instances_ensemble(
            model,
            views,
            device=runtime_device,
            fg_threshold=float(thresholds["fg"]),
            peak_threshold=float(thresholds["peak"]),
            min_distance=round(float(thresholds["min_distance"])),
            min_area_px=int(thresholds.get("min_area_px", MIN_INSTANCE_PX)),
            max_area_px=int(max_area) if max_area is not None else None,
            min_score=(
                None if thresholds.get("min_score") is None else float(thresholds["min_score"])
            ),
            nms_iou=(None if thresholds.get("nms_iou") is None else float(thresholds["nms_iou"])),
        )
    min_area = thresholds.get("min_area_px")
    max_area = thresholds.get("max_area_px")
    return predict_instances(
        model,
        views,
        device=runtime_device,
        fg_threshold=float(thresholds["fg"]),
        peak_threshold=float(thresholds["peak"]),
        min_distance=round(float(thresholds["min_distance"])),
        seed_mode=str(thresholds.get("seed_mode", "center")),
        coarse_weight=float(thresholds.get("coarse_weight", 0.5)),
        min_area_px=int(min_area) if min_area is not None else 36,
        max_area_px=int(max_area) if max_area is not None else None,
        min_score=(None if thresholds.get("min_score") is None else float(thresholds["min_score"])),
        nms_iou=(None if thresholds.get("nms_iou") is None else float(thresholds["nms_iou"])),
    )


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
    split_path: Path | None = None,
    sample_match: str = "box",
    thresholds_path: Path | None = None,
    negatives_path: Path | None = None,
    dino_checkpoint: Path | None = None,
    sample_models: list[Path] | None = None,
    labels_path: Path | None = None,
    tile_dir: Path | None = None,
) -> dict[str, Any]:
    if sample_match not in {"box", "mask"}:
        msg = f"sample_match must be 'box' or 'mask', got {sample_match!r}"
        raise ValueError(msg)
    split_path = split_path or arizona_split_path(root)
    split = load_split(split_path)
    tile_dir = tile_dir or root / "data" / "frontier" / "raw" / "arizona" / "instance_tiles"
    stats_path = tile_dir.parent / "instance_stats.json"
    current_stats_digest = (
        instance_stats_digest(json.loads(stats_path.read_text(encoding="utf-8")))
        if stats_path.is_file()
        else ""
    )
    checkpoint_stats: dict[str, str] = {}

    def verify_stats(model_path: Path) -> str:
        key = str(model_path)
        if key in checkpoint_stats:
            return checkpoint_stats[key]
        if not model_path.is_file():
            checkpoint_stats[key] = "missing"
            return "missing"
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        recorded = str(config.get("instance_stats_digest", "") or "")
        sidecar = model_path.resolve().parent / "instance_stats_digest.json"
        if not recorded and sidecar.is_file():
            recorded = str(json.loads(sidecar.read_text(encoding="utf-8")).get("digest", ""))
        if recorded and current_stats_digest and recorded != current_stats_digest:
            msg = (
                f"checkpoint {model_path} was trained with instance stats "
                f"{recorded[:12]} but the current tiles use {current_stats_digest[:12]}; "
                "re-train or restore the matching tile normalization before evaluating"
            )
            raise ValueError(msg)
        checkpoint_stats[key] = recorded or "unknown"
        return checkpoint_stats[key]

    manifest = _instance_manifest(
        root / "data" / "frontier" / "raw" / "arizona" / "instance_manifest.json"
    )
    sample_meta = {row["crop"]: row for row in manifest.get("samples", [])}

    human_path = labels_path or root / "data_hires" / "labels" / "human.gpkg"
    human = gpd.read_file(human_path, layer="features", engine="pyogrio")
    human_all_count = len(human)
    human_area = human.to_crs(26912).area
    human = human.loc[human_area >= float(min_area_m2)].copy()
    labels_by_crop = {str(crop): group for crop, group in human.groupby("crop")}
    human_ious: list[float] = []
    crop_ious_by_crop: dict[str, list[float]] = {}
    per_crop: dict[str, dict[str, Any]] = {}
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
                verify_stats(model_path)
                model_paths.append(model_path)
                fold_predictions.append(str(model_path))
            instances = (
                _oracle_instances(np.asarray(tile["instance_ids"]))
                if oracle
                else _predict(
                    model_path,
                    views,
                    device=device,
                    thresholds_path=thresholds_path,
                )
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
            crop_ious_by_crop.setdefault(crop_name, []).extend(crop_ious)
            matched += crop_matched
            fold_matched += crop_matched
            predicted += len(instances)
            fold_predicted += len(instances)
            per_crop[crop_name] = {
                "fold": fold_id,
                "count": len(crop_ious),
                "matched": crop_matched,
                "predicted": len(instances),
                "recall": float(np.mean([v >= MATCH_IOU for v in crop_ious]))
                if crop_ious
                else float("nan"),
                "mean_iou": float(np.mean(crop_ious)) if crop_ious else float("nan"),
            }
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
    sample_model_paths = list(sample_models or [sample_model])
    if not oracle:
        for path in sample_model_paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            verify_stats(path)
    sample_records: list[dict[str, Any]] = []
    dino_model = None
    if dino_checkpoint is not None:
        from earthmark.frontier.dino_enclosure import load_dino_enclosure

        dino_model = load_dino_enclosure(dino_checkpoint, device=device)
    cached: dict[str, tuple[list[np.ndarray], list[tuple[int, int, int, int]], float, int]] = {}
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
                else _predict(
                    sample_model,
                    views,
                    device=device,
                    thresholds_path=thresholds_path,
                )
            )
            if dino_model is not None and not oracle:
                from earthmark.frontier.dino_enclosure import predict_dino_instances

                rgb = views[6:9]
                if float(np.asarray(rgb).max()) > 0.0:
                    instances = list(instances) + predict_dino_instances(
                        dino_model, rgb, device=device
                    )
            width = max(
                meta["bounds"][2] - meta["bounds"][0],
                meta["bounds"][3] - meta["bounds"][1],
            )
            size = int(views.shape[-1])
            candidate_boxes = (
                _sample_boxes(
                    sample_model_paths,
                    views,
                    device=device,
                    thresholds_path=thresholds_path,
                )
                if not oracle and sample_match == "box"
                else []
            )
            cached[crop] = (instances, candidate_boxes, float(width / size), size)
        instances, candidate_boxes, mpp, size = cached[crop]
        bounds = cast(
            "tuple[float, float, float, float]",
            tuple(float(value) for value in meta["bounds"]),
        )
        reference = geometry_mask_bounds(row.geometry, bounds, size=size) > 0
        if sample_match == "box" and candidate_boxes:
            iou, best_box = best_box_candidate(reference, candidate_boxes)
            centre = box_center_distance_m(reference, best_box, mpp=mpp)
            count = len(candidate_boxes)
        else:
            if sample_match == "box":
                iou, best = best_box_instance(reference, instances)
            else:
                iou, best = best_instance(reference, instances)
            centre = center_distance_m(reference, best, mpp=mpp)
            count = len(instances)
        sample_records.append(
            {
                "feature_id": str(row.get("feature_id", "")),
                "crop": crop,
                "iou": iou,
                "sample_iou": iou,
                "sample_match": sample_match,
                "centre_m": centre,
                "sample_center_m": centre,
                "instances": count,
                "passed": iou >= SAMPLE_IOU and centre <= SAMPLE_CENTER_M,
            }
        )

    negative_records: list[dict[str, Any]] = []
    if negatives_path is not None:
        if negatives_path.is_dir():
            negative_crops = sorted(
                path.name
                for path in negatives_path.iterdir()
                if path.is_dir() and path.name.startswith("neg_")
            )
        else:
            negative_crops = [negatives_path.name]
        for crop in negative_crops:
            views, meta = build_views_from_aoi(root, crop, out_px=512)
            if views.shape[0] < 10:
                views = np.concatenate(
                    [views, np.zeros((10 - views.shape[0], *views.shape[1:]), dtype=np.float32)],
                    axis=0,
                )
            views = views[:10]
            instances = (
                _oracle_instances(np.zeros((views.shape[1], views.shape[2]), dtype=np.int32))
                if oracle
                else _predict(
                    sample_model,
                    views,
                    device=device,
                    thresholds_path=thresholds_path,
                )
            )
            union = np.zeros(views.shape[1:], dtype=bool)
            for instance in instances:
                union |= instance
            fov_m = float(meta.get("fov_m") or 512.0 * float(meta.get("resolution_m", 0.5)))
            neg_area_km2 = max((fov_m * fov_m) / 1_000_000.0, 1e-9)
            negative_records.append(
                {
                    "crop": crop,
                    "instances": len(instances),
                    "instances_per_km2": len(instances) / neg_area_km2,
                    "predicted_area_fraction": float(union.mean()),
                    "fov_m": fov_m,
                    "source": meta.get("source"),
                }
            )

    recall = (
        float(np.mean([value >= MATCH_IOU for value in human_ious])) if human_ious else float("nan")
    )
    report = {
        "suite": "arizona",
        "protocol": "fixed-gsd-instance-leave-one-crop-out"
        if loo
        else "fixed-gsd-instance-three-fold",
        "split": str(split_path),
        "sample_match": sample_match,
        "dino_checkpoint": str(dino_checkpoint) if dino_checkpoint is not None else "",
        "stats_digest": current_stats_digest,
        "checkpoint_stats_digests": checkpoint_stats,
        "stats_compatible": all(
            value in {"unknown", "missing"} or value == current_stats_digest
            for value in checkpoint_stats.values()
        ),
        "oracle": oracle,
        "loo": loo,
        "folds": fold_reports,
        "per_crop": per_crop,
        "site_cluster_ci": _site_cluster_ci(crop_ious_by_crop),
        "sample_count": len(sample_records),
        "sample_iou_mean": (
            float(np.mean([row["sample_iou"] for row in sample_records]))
            if sample_records
            else float("nan")
        ),
        "sample_passed": int(sum(row["passed"] for row in sample_records)),
        "sample_records": sample_records,
        "negatives": negative_records,
        "human_count": len(human_ious),
        "human_count_all": human_all_count,
        "human_count_evaluated": len(human),
        "human_count_under_5m2": int(human_all_count - len(human)),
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
        "recall_ci_site": _site_cluster_ci(crop_ious_by_crop),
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
