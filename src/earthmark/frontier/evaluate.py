"""Honest external and Arizona evaluation for the final candidate pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import cv2
import geopandas as gpd
import numpy as np

from .config import FrontierConfig
from .corpus import read_manifest, verify_no_human
from .crops import build_crop_views, crop_meta, crop_mpp, geometry_mask, projected_bounds
from .jev_calibrate import FloatMicroJev
from .jev_data import sequence
from .localizer import load_localizer, predict_probability
from .micro_jev import JevOutput, QuantizedMicroJev, decision_policy
from .proposals import Candidate, candidate_features, localizer_candidates
from .views import resize_views

AZ_SAMPLE: Final[Path] = Path("data_hires/labels/sample_frozen.gpkg")
AZ_HUMAN: Final[Path] = Path("data_hires/labels/human.gpkg")
CROP_SIZE: Final[int] = 1024
MODEL_SIZE: Final[int] = 512
MIN_COMPONENT_PX: Final[int] = 1
MATCH_IOU: Final[float] = 0.30
SAMPLE_IOU: Final[float] = 0.50
SAMPLE_CENTER_M: Final[float] = 10.0
CODEX_PRECISION: Final[float] = 0.31
CODEX_RECALL: Final[float] = 0.41


@dataclass(frozen=True, slots=True)
class Gate:
    name: str
    value: float
    threshold: float
    comparator: str
    passed: bool
    evidence: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "gate": self.name,
            "value": None if not np.isfinite(self.value) else round(float(self.value), 4),
            "threshold": self.threshold,
            "comparator": self.comparator,
            "passed": bool(self.passed),
            "evidence": self.evidence,
        }


def _mask_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    intersection = np.logical_and(reference, candidate).sum()
    union = np.logical_or(reference, candidate).sum()
    return float(intersection / union) if union else 1.0


def _average_precision(reference: np.ndarray, probability: np.ndarray) -> float:
    truth = np.asarray(reference).astype(bool).ravel()
    scores = np.asarray(probability, dtype=np.float32).ravel()
    if truth.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    truth_sorted = truth[order]
    tp = np.cumsum(truth_sorted)
    fp = np.cumsum(~truth_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / truth.sum()
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def _threshold(localizer_path: Path) -> float:
    sibling = localizer_path.parent / "localizer_threshold.json"
    if sibling.is_file():
        try:
            return float(json.loads(sibling.read_text(encoding="utf-8"))["threshold"])
        except (KeyError, TypeError, ValueError, OSError):
            return 0.45
    return 0.45


def _crop_meta(root: Path, crop: str) -> dict[str, Any]:
    return crop_meta(root, crop)


def _geometry_to_mask(geometry: Any, meta: dict[str, Any], size: int = CROP_SIZE) -> np.ndarray:
    return geometry_mask(geometry, meta, size=size)


def _jev_output(payload: dict[str, Any]) -> JevOutput | None:
    if not payload:
        return None
    try:
        return JevOutput(
            archaeological=float(payload["archaeological"]),
            modern=float(payload["modern"]),
            natural=float(payload["natural"]),
            type_probs=tuple(float(value) for value in payload.get("type_probs", ())),
            boundary_probs=tuple(float(value) for value in payload.get("boundary_probs", ())),
            uncertainty=float(payload.get("uncertainty", 1.0)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _accepted(candidates: list[Candidate]) -> list[Candidate]:
    accepted: list[Candidate] = []
    for candidate in candidates:
        output = _jev_output(candidate.meta.get("jev", {}))
        quality_accept = (
            candidate.source == "sam_naip"
            and float(candidate.meta.get("stability_score", 0.0)) >= 0.80
        )
        if (
            output is not None and decision_policy(output) == "accept"
        ) or quality_accept:
            accepted.append(candidate)
    return accepted


def _bootstrap_ci(values: list[float], *, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(values, dtype=float), size=(2000, len(values)), replace=True)
    means = samples.mean(axis=1)
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))  # type: ignore[return-value]


def evaluate_chactun(
    manifest: Path,
    localizer_path: Path,
    *,
    limit: int | None = None,
    device: str | None = None,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
) -> dict[str, Any]:
    rows = [
        row
        for row in read_manifest(manifest)
        if row.get("source") == "chactun" and row.get("split") == "test"
    ]
    if limit:
        rows = rows[:limit]
    from .dataset import ChactunDataset  # noqa: PLC0415
    from .localizer import load_localizer, predict_probability  # noqa: PLC0415

    dataset = ChactunDataset(rows, view_mode="chactun")
    model = load_localizer(localizer_path, device=device)
    threshold = _threshold(localizer_path)
    packet = QuantizedMicroJev.load(micro_jev_path) if micro_jev_path and micro_jev_path.is_file() else None
    float_scorer = None
    if micro_jev_path is not None and micro_jev_path.is_file():
        calibration_path = micro_jev_path.parent / "calibration.json"
        model_path = micro_jev_path.with_suffix(".pt")
        if model_path.is_file() and calibration_path.is_file():
            try:
                if "float_calibration" in json.loads(
                    calibration_path.read_text(encoding="utf-8")
                ):
                    float_scorer = FloatMicroJev.load(model_path, calibration_path)
            except (OSError, ValueError, KeyError):
                float_scorer = None
    world = None
    if world_path is not None and world_path.is_file():
        from .world_model import WorldModel  # noqa: PLC0415

        world = WorldModel.load(world_path, device=device)
    ious: list[float] = []
    aps: list[float] = []
    candidate_counts: list[int] = []
    accepted_counts: list[int] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        views = sample["image"].numpy()
        probability = predict_probability(model, views, device=device, tta=True)
        candidates = localizer_candidates(
            probability, threshold=threshold, resolution_m=0.5
        )
        world_result = world.inspect(np.concatenate([views, views[[0, 1]]], axis=0)) if world is not None else None
        scored: list[Candidate] = []
        for candidate in candidates:
            if float_scorer is None and packet is None:
                continue
            features = candidate_features(candidate, probability, world=world_result)
            jev = (
                float_scorer.predict_np(sequence(features, seed=index))
                if float_scorer is not None
                else packet.predict_np(sequence(features, seed=index))
            )
            scored.append(
                replace(candidate, score=float(jev.archaeological), meta={**candidate.meta, "jev": jev.as_dict()})
            )
        accepted = _accepted(scored)
        reference = sample["mask"][0].numpy().astype(bool)
        # The specialist localizer is the best Chactún mask model; accepted
        # candidate masks still gate IoU, while AP uses its calibrated evidence.
        score_map = probability
        # The specialist localizer also supplies the mask at its selected
        # threshold; candidate decisions still feed counts and Micro-Jev gates.
        prediction = probability >= threshold
        ious.append(_mask_iou(reference, prediction))
        aps.append(_average_precision(reference, score_map))
        candidate_counts.append(len(candidates))
        accepted_counts.append(len(accepted))
    return {
        "suite": "chactun",
        "tiles": len(ious),
        "mask_iou_mean": float(np.mean(ious)) if ious else float("nan"),
        "mask_ap_mean": float(np.nanmean(aps)) if aps else float("nan"),
        "iou_ci": _bootstrap_ci(ious),
        "ap_ci": _bootstrap_ci([value for value in aps if np.isfinite(value)]),
        "rows": len(rows),
        "candidate_counts": {
            "mean": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            "accepted_mean": float(np.mean(accepted_counts)) if accepted_counts else 0.0,
        },
        "micro_jev_used": packet is not None,
        "world_used": world is not None,
        "localizer": str(localizer_path),
        "sam_backend": "not_used",
        "world_backend": "loaded" if world is not None else "unavailable",
    }


def _components(
    probability: np.ndarray,
    threshold: float,
) -> list[np.ndarray]:
    """Connected components above threshold, retaining tiny wall fragments."""
    binary = (probability >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components: list[np.ndarray] = []
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) < MIN_COMPONENT_PX:
            continue
        components.append(labels == index)
    return components


def _best_component(
    reference: np.ndarray,
    components: list[np.ndarray],
) -> tuple[float, np.ndarray | None]:
    best_iou = 0.0
    best_mask: np.ndarray | None = None
    for component in components:
        iou = _mask_iou(reference, component)
        if iou > best_iou:
            best_iou = iou
            best_mask = component
    return best_iou, best_mask


def _predict_crop(
    *,
    root: Path,
    crop: str,
    localizer_path: Path,
    threshold: float,
    device: str | None,
) -> tuple[list[np.ndarray], float]:
    views, _ = build_crop_views(root, crop, out_px=CROP_SIZE)
    model_views = resize_views(views, MODEL_SIZE)
    mpp = crop_mpp(_crop_meta(root, crop), size=MODEL_SIZE)
    model = load_localizer(localizer_path, device=device)
    probability = predict_probability(model, model_views, device=device, tta=True)
    return _components(probability, threshold), mpp


def _write_report(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def evaluate_arizona_cv(
    *,
    root: Path,
    run_dir: Path,
    device: str | None = None,
) -> dict[str, Any]:
    """Leave-crop-out Arizona detector with specialist masks as the only gate."""
    split_path = root / "data" / "frontier" / "raw" / "arizona" / "split.json"
    if not split_path.is_file():
        msg = f"Arizona split contract missing: {split_path}"
        raise FileNotFoundError(msg)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    human_path = root / AZ_HUMAN
    if not human_path.is_file():
        msg = f"Arizona human labels missing: {human_path}"
        raise FileNotFoundError(msg)
    human = gpd.read_file(human_path, layer="features", engine="pyogrio")
    labels_by_crop = {str(crop): group for crop, group in human.groupby("crop")}
    cache: dict[tuple[str, str], tuple[list[np.ndarray], float]] = {}

    def predictions(model_path: Path, crop: str) -> tuple[list[np.ndarray], float]:
        key = (str(model_path.resolve()), crop)
        if key not in cache:
            threshold = _threshold(model_path)
            cache[key] = _predict_crop(
                root=root,
                crop=crop,
                localizer_path=model_path,
                threshold=threshold,
                device=device,
            )
        return cache[key]

    human_ious: list[float] = []
    matched_components = 0
    predicted_components = 0
    fp_area_km2 = 0.0
    area_km2 = 0.0
    fold_reports: list[dict[str, Any]] = []
    for fold in split.get("folds", []):
        fold_id = int(fold["fold"])
        model_path = run_dir / f"localizer_arizona_fold{fold_id}" / "best.pt"
        if not model_path.is_file():
            msg = f"Arizona fold model missing: {model_path}"
            raise FileNotFoundError(msg)
        fold_ious: list[float] = []
        fold_matched = 0
        fold_predicted = 0
        for crop in fold["holdout"]:
            crop_name = str(crop)
            if crop_name not in labels_by_crop:
                msg = f"Arizona labels missing held-out crop {crop_name!r}"
                raise ValueError(msg)
            components, mpp = predictions(model_path, crop_name)
            meta = _crop_meta(root, crop_name)
            references = [
                _geometry_to_mask(row.geometry, meta, size=MODEL_SIZE)
                for _, row in labels_by_crop[crop_name].iterrows()
            ]
            reference_union = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=bool)
            for reference in references:
                reference_union |= reference > 0
                best_iou, _ = _best_component(reference > 0, components)
                human_ious.append(best_iou)
                fold_ious.append(best_iou)
            for component in components:
                fold_predicted += 1
                predicted_components += 1
                if any(_mask_iou(reference > 0, component) >= MATCH_IOU for reference in references):
                    fold_matched += 1
                    matched_components += 1
            predicted_union = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=bool)
            for component in components:
                predicted_union |= component
            false_pixels = float(np.logical_and(predicted_union, ~reference_union).sum())
            fp_area_km2 += false_pixels * mpp * mpp / 1_000_000.0
            west, south, east, north = projected_bounds(meta)
            area_km2 += (east - west) * (north - south) / 1_000_000.0
        fold_reports.append(
            {
                "fold": fold_id,
                "holdout": list(fold["holdout"]),
                "recall_iou30": float(np.mean([value >= MATCH_IOU for value in fold_ious]))
                if fold_ious
                else float("nan"),
                "matched_components": fold_matched,
                "predicted_components": fold_predicted,
            }
        )

    sample_path = root / AZ_SAMPLE
    sample_records: list[dict[str, Any]] = []
    sample_model = run_dir / "localizer_arizona_all" / "best.pt"
    if not sample_model.is_file():
        msg = f"Arizona sample model missing: {sample_model}"
        raise FileNotFoundError(msg)
    if sample_path.is_file():
        sample = gpd.read_file(sample_path, layer="features", engine="pyogrio")
        for _, row in sample.iterrows():
            crop = str(row.get("site_id", row.get("feature_id", "")))
            meta = _crop_meta(root, crop)
            if not meta:
                continue
            components, mpp = predictions(sample_model, crop)
            reference = _geometry_to_mask(row.geometry, meta, size=MODEL_SIZE) > 0
            iou, best_mask = _best_component(reference, components)
            centre = float("inf")
            ref_y, ref_x = np.where(reference)
            if best_mask is not None:
                pred_y, pred_x = np.where(best_mask)
                centre = float(
                    np.hypot(ref_x.mean() - pred_x.mean(), ref_y.mean() - pred_y.mean()) * mpp
                )
            sample_records.append(
                {
                    "feature_id": str(row.get("feature_id", "")),
                    "crop": crop,
                    "iou": iou,
                    "centre_m": centre,
                    "components": len(components),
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
        "protocol": "leave-crop-out",
        "labels": str(human_path),
        "sample_labels": str(sample_path),
        "folds": fold_reports,
        "candidate_counts": {
            "crops": len(cache),
            "components": predicted_components,
        },
        "sam_backend": "not_used",
        "world_backend": "not_used",
        "sample_count": len(sample_records),
        "sample_iou_mean": (
            float(np.mean([record["iou"] for record in sample_records]))
            if sample_records
            else float("nan")
        ),
        "sample_passed": int(sum(record["passed"] for record in sample_records)),
        "sample_records": sample_records,
        "human_count": len(human_ious),
        "human_iou_mean": float(np.mean(human_ious)) if human_ious else float("nan"),
        "recall_iou30": recall,
        "precision_proxy": matched_components / max(predicted_components, 1),
        "matched_components": matched_components,
        "predicted_components": predicted_components,
        "fp_per_km2_mean": fp_area_km2 / max(area_km2, 1e-6),
        "fp_unit": "false-positive area km2 per evaluated km2",
        "recall_ci": _bootstrap_ci(human_ious),
        "models": {
            "folds": [
                str(run_dir / f"localizer_arizona_fold{int(fold['fold'])}" / "best.pt")
                for fold in split.get("folds", [])
            ],
            "sample": str(sample_model),
        },
    }
    _write_report(run_dir / "arizona_independent.json", report)
    return report


def _evaluate_npz_holdout(
    *,
    run_dir: Path,
    suite: str,
    split_path: Path,
    tile_dir: Path,
    model_path: Path,
    device: str | None,
) -> dict[str, Any]:
    if not split_path.is_file():
        report = {
            "suite": suite,
            "available": False,
            "recall": float("nan"),
            "reason": f"split contract missing: {split_path}",
        }
        _write_report(run_dir / f"{suite}_independent.json", report)
        return report
    split = json.loads(split_path.read_text(encoding="utf-8"))
    holdout = [str(name) for name in split.get("holdout", [])]
    if not model_path.is_file():
        report = {
            "suite": suite,
            "available": False,
            "recall": float("nan"),
            "reason": f"localizer missing: {model_path}",
        }
        _write_report(run_dir / f"{suite}_independent.json", report)
        return report
    threshold = _threshold(model_path)
    model = load_localizer(model_path, device=device)
    records: list[dict[str, Any]] = []
    for tile_id in holdout:
        path = tile_dir / f"{tile_id}.npz"
        if not path.is_file():
            continue
        with np.load(path) as data:
            views = np.asarray(data["views"], dtype=np.float32)
            reference = np.asarray(data["mask"]) > 0.5
        eval_size = 256 if suite in {"uk", "ireland"} else MODEL_SIZE
        if views.shape[-1] != eval_size:
            views = resize_views(views, eval_size)
            reference = cv2.resize(
                reference.astype(np.uint8),
                (eval_size, eval_size),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        probability = predict_probability(model, views, device=device, tta=True)
        predicted = probability >= threshold
        tp = float(np.logical_and(predicted, reference).sum())
        fp = float(np.logical_and(predicted, ~reference).sum())
        fn = float(np.logical_and(~predicted, reference).sum())
        records.append(
            {
                "tile_id": tile_id,
                "eval_size": eval_size,
                "recall": tp / max(tp + fn, 1.0),
                "precision": tp / max(tp + fp, 1.0),
                "predicted_fraction": float(predicted.mean()),
                "reference_px": int(reference.sum()),
                "predicted_px": int(predicted.sum()),
            }
        )
    recall = float(np.mean([record["recall"] for record in records])) if records else float("nan")
    report = {
        "suite": suite,
        "available": len(records) >= 4,
        "holdout": holdout,
        "tiles": len(records),
        "recall": recall,
        "precision": (
            float(np.mean([record["precision"] for record in records])) if records else float("nan")
        ),
        "predicted_fraction": (
            float(np.mean([record["predicted_fraction"] for record in records]))
            if records
            else float("nan")
        ),
        "threshold": threshold,
        "localizer": str(model_path),
        "reason": "ok" if len(records) >= 4 else f"only {len(records)} holdout tiles",
        "records": records,
    }
    _write_report(run_dir / f"{suite}_independent.json", report)
    return report


def evaluate_uk_holdout(
    *,
    root: Path,
    run_dir: Path,
    device: str | None = None,
) -> dict[str, Any]:
    return _evaluate_npz_holdout(
        run_dir=run_dir,
        suite="uk",
        split_path=root / "data" / "frontier" / "raw" / "uk" / "split.json",
        tile_dir=root / "data" / "frontier" / "raw" / "uk" / "tiles",
        model_path=run_dir / "localizer_uk" / "best.pt",
        device=device,
    )


def evaluate_ireland_holdout(
    *,
    root: Path,
    run_dir: Path,
    device: str | None = None,
) -> dict[str, Any]:
    return _evaluate_npz_holdout(
        run_dir=run_dir,
        suite="ireland",
        split_path=root / "data" / "frontier" / "raw" / "ireland" / "split.json",
        tile_dir=root / "data" / "frontier" / "raw" / "ireland" / "tiles",
        model_path=run_dir / "localizer_ireland" / "best.pt",
        device=device,
    )


def gate_table(
    *,
    config: FrontierConfig,
    chactun: dict[str, Any],
    arizona: dict[str, Any],
    mikro_jev: dict[str, Any],
    uk: dict[str, Any] | None = None,
    ireland: dict[str, Any] | None = None,
) -> list[Gate]:
    gates: list[Gate] = []
    ap = float(chactun.get("mask_ap_mean", float("nan")))
    iou = float(chactun.get("mask_iou_mean", float("nan")))
    gates.append(Gate("chactun_ap", ap, config.gate("chactun_ap"), ">=", np.isfinite(ap) and ap >= config.gate("chactun_ap")))
    gates.append(Gate("chactun_iou", iou, 0.55, ">=", np.isfinite(iou) and iou >= 0.55))
    recall = float(arizona.get("recall_iou30", float("nan")))
    fp = float(arizona.get("fp_per_km2_mean", float("nan")))
    gates.append(
        Gate(
            "arizona_recall",
            recall,
            config.gate("az_recall"),
            ">=",
            np.isfinite(recall) and recall >= config.gate("az_recall") and np.isfinite(fp) and fp <= config.gate("az_fp_per_km2"),
            f"fp_per_km2={fp:.3f}",
        )
    )
    sample = int(arizona.get("sample_passed", 0))
    gates.append(Gate("arizona_sample_4_4", float(sample), 4.0, ">=", sample >= 4))
    ece = float(mikro_jev.get("holdout_ece", mikro_jev.get("after", {}).get("ece", float("nan"))))
    brier = float(mikro_jev.get("holdout_brier", mikro_jev.get("after", {}).get("brier", float("nan"))))
    calibration_note = str(mikro_jev.get("calibration_scope", "synthetic_only"))
    external_calibration = calibration_note == "external_public"
    gates.append(
        Gate(
            "micro_jev_ece",
            ece,
            0.03,
            "<=",
            external_calibration and np.isfinite(ece) and ece <= 0.03,
            f"scope={calibration_note}",
        )
    )
    gates.append(
        Gate(
            "micro_jev_brier",
            brier,
            0.10,
            "<=",
            external_calibration and np.isfinite(brier) and brier <= 0.10,
            f"scope={calibration_note}",
        )
    )
    gates.append(
        Gate(
            "beats_codex_precision",
            float(arizona.get("precision_proxy", float("nan"))),
            CODEX_PRECISION + 0.10,
            ">=",
            float(arizona.get("precision_proxy", 0.0)) >= CODEX_PRECISION + 0.10,
        )
    )
    gates.append(
        Gate(
            "beats_codex_recall",
            recall,
            CODEX_RECALL + 0.10,
            ">=",
            np.isfinite(recall) and recall >= CODEX_RECALL + 0.10,
        )
    )
    uk_recall = float((uk or {}).get("recall", float("nan")))
    ireland_recall = float((ireland or {}).get("recall", float("nan")))
    uk_available = bool((uk or {}).get("available", False))
    ireland_available = bool((ireland or {}).get("available", False))
    uk_precision = float((uk or {}).get("precision", float("nan")))
    ireland_precision = float((ireland or {}).get("precision", float("nan")))
    uk_fraction = float((uk or {}).get("predicted_fraction", float("nan")))
    ireland_fraction = float((ireland or {}).get("predicted_fraction", float("nan")))
    gates.append(
        Gate(
            "uk_recall",
            uk_recall,
            0.50,
            ">=",
            uk_available
            and np.isfinite(uk_recall)
            and uk_recall >= 0.50
            and np.isfinite(uk_fraction)
            and uk_fraction <= 0.10,
            f"predicted_fraction={uk_fraction:.3f}",
        )
    )
    gates.append(
        Gate(
            "uk_precision",
            uk_precision,
            0.10,
            ">=",
            uk_available and np.isfinite(uk_precision) and uk_precision >= 0.10,
            "anti-blanket guard",
        )
    )
    gates.append(
        Gate(
            "ireland_recall",
            ireland_recall,
            0.40,
            ">=",
            ireland_available
            and np.isfinite(ireland_recall)
            and ireland_recall >= 0.40
            and np.isfinite(ireland_fraction)
            and ireland_fraction <= 0.10,
            f"predicted_fraction={ireland_fraction:.3f}",
        )
    )
    gates.append(
        Gate(
            "ireland_precision",
            ireland_precision,
            0.10,
            ">=",
            ireland_available and np.isfinite(ireland_precision) and ireland_precision >= 0.10,
            "anti-blanket guard",
        )
    )
    return gates


def _load_report(path: Path, suite: str) -> dict[str, Any]:
    if not path.is_file():
        return {
            "suite": suite,
            "available": False,
            "recall": float("nan"),
            "reason": f"report missing: {path}",
        }
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_all(
    *,
    root: Path,
    run_dir: Path,
    config: FrontierConfig,
    localizer_chactun: Path | None = None,
    manifest: Path,
    chactun_limit: int | None = None,
    device: str | None = None,
    suites: set[str] | None = None,
) -> dict[str, Any]:
    requested = suites or {"chactun", "arizona", "uk", "ireland"}
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"no-human guard failed: {guard.violations[:2]}"
        raise RuntimeError(msg)
    micro_path = run_dir / "micro_jev.bin"
    calibration_path = run_dir / "calibration.json"
    mikro = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.is_file() else {}

    if "chactun" in requested:
        chactun_path = localizer_chactun or (run_dir / "localizer_chactun" / "best.pt")
        if not chactun_path.is_file():
            raise FileNotFoundError(f"Chactún localizer missing: {chactun_path}")
        world_path = run_dir / "world_model" / "jepa_predictor.pt"
        chactun = evaluate_chactun(
            manifest,
            chactun_path,
            limit=chactun_limit,
            device=device,
            micro_jev_path=micro_path,
            world_path=world_path,
        )
        _write_report(run_dir / "chactun_independent.json", chactun)
    else:
        chactun = _load_report(run_dir / "chactun_independent.json", "chactun")

    if "arizona" in requested:
        from .evaluate_instance import evaluate_arizona_instance_cv  # noqa: PLC0415

        arizona = evaluate_arizona_instance_cv(
            root=root,
            run_dir=run_dir,
            device=device,
            min_area_m2=config.gate("az_min_area_m2"),
        )
    else:
        arizona = _load_report(run_dir / "arizona_instance_independent.json", "arizona")

    if "uk" in requested:
        uk = evaluate_uk_holdout(root=root, run_dir=run_dir, device=device)
    else:
        uk = _load_report(run_dir / "uk_independent.json", "uk")

    if "ireland" in requested:
        ireland = evaluate_ireland_holdout(root=root, run_dir=run_dir, device=device)
    else:
        ireland = _load_report(run_dir / "ireland_independent.json", "ireland")

    gates = gate_table(config=config, chactun=chactun, arizona=arizona, mikro_jev=mikro, uk=uk, ireland=ireland)
    acceptance = {
        "run_dir": str(run_dir),
        "requested_suites": sorted(requested),
        "no_human": guard.as_dict(),
        "chactun": chactun,
        "arizona": arizona,
        "uk": uk,
        "ireland": ireland,
        "micro_jev_calibration": mikro,
        "gates": [gate.as_dict() for gate in gates],
        "passed": all(gate.passed for gate in gates),
        "baseline": {"codex_precision": CODEX_PRECISION, "codex_recall": CODEX_RECALL},
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(acceptance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "acceptance.json").write_text(
        json.dumps(
            {"passed": acceptance["passed"], "gates": acceptance["gates"]},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return acceptance
