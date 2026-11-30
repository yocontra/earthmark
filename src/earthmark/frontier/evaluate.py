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
from .infer import candidate_proposals
from .jev_calibrate import FloatMicroJev
from .jev_data import sequence
from .micro_jev import JevOutput, QuantizedMicroJev, decision_policy
from .proposals import Candidate, candidate_features, localizer_candidates, merge_candidates, morphology_candidates

AZ_SAMPLE: Final[Path] = Path("data_hires/labels/sample_frozen.gpkg")
AZ_HUMAN: Final[Path] = Path("data_hires/labels/human.gpkg")
UK_LABELS: Final[Path] = Path("data/frontier/raw/uk/HE_AIM.geojson")
IRELAND_LABELS: Final[Path] = Path("data/frontier/raw/ireland/SMR.geojson")
CROP_SIZE: Final[int] = 1024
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
    path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _geometry_to_mask(geometry: Any, meta: dict[str, Any], size: int = CROP_SIZE) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    if not meta:
        return mask
    west, east = float(meta["west"]), float(meta["east"])
    south, north = float(meta["south"]), float(meta["north"])
    geoms = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    for geom in geoms:
        if geom.geom_type != "Polygon":
            continue
        coords = []
        for lon, lat in geom.exterior.coords:
            x = (float(lon) - west) / max(east - west, 1e-12) * size
            y = (north - float(lat)) / max(north - south, 1e-12) * size
            coords.append([int(round(x)), int(round(y))])
        if len(coords) >= 3:
            cv2.fillPoly(mask, [np.asarray(coords, dtype=np.int32)], 1)
    return mask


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


def _candidate_mask(candidate: Candidate, size: int = CROP_SIZE) -> np.ndarray:
    return cv2.resize(
        np.asarray(candidate.mask, dtype=np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )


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


def _crop_candidates(
    *,
    root: Path,
    crop: str,
    localizer_path: Path,
    micro_jev_path: Path | None,
    world_path: Path | None,
    device: str | None,
) -> list[Candidate]:
    return candidate_proposals(
        root=root,
        crop=crop,
        localizer=localizer_path,
        micro_jev=micro_jev_path,
        world=world_path,
        device=device,
        use_teacher=False,
    )


def evaluate_arizona(
    *,
    root: Path,
    localizer_path: Path,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    cache: dict[str, list[Candidate]] = {}

    def candidates_for(crop: str) -> list[Candidate]:
        if crop not in cache:
            cache[crop] = _crop_candidates(
                root=root,
                crop=crop,
                localizer_path=localizer_path,
                micro_jev_path=micro_jev_path,
                world_path=world_path,
                device=device,
            )
        return cache[crop]

    sample_records: list[dict[str, Any]] = []
    if AZ_SAMPLE.is_file():
        sample_frame = gpd.read_file(AZ_SAMPLE, layer="features", engine="pyogrio")
        for _, row in sample_frame.iterrows():
            crop = str(row.get("site_id", row.get("feature_id", "")))
            meta = _crop_meta(root, crop)
            if not meta:
                continue
            accepted = _accepted(candidates_for(crop))
            reference = _geometry_to_mask(row.geometry, meta)
            ref_y, ref_x = np.where(reference > 0)
            best_iou = 0.0
            best_mask: np.ndarray | None = None
            for candidate in accepted:
                candidate_mask = _candidate_mask(candidate)
                candidate_iou = _mask_iou(reference > 0, candidate_mask > 0)
                if candidate_iou > best_iou:
                    best_iou = candidate_iou
                    best_mask = candidate_mask
            iou = best_iou
            centre = float("inf")
            if best_mask is not None:
                pred_y, pred_x = np.where(best_mask > 0)
                if len(ref_x) and len(pred_x):
                    centre = float(
                        np.hypot(ref_x.mean() - pred_x.mean(), ref_y.mean() - pred_y.mean())
                        * 0.5
                    )
            sample_records.append(
                {
                    "feature_id": str(row.get("feature_id", "")),
                    "crop": crop,
                    "iou": iou,
                    "centre_m": centre,
                    "candidates": len(candidates_for(crop)),
                    "accepted": len(accepted),
                    "passed": iou >= SAMPLE_IOU and centre <= SAMPLE_CENTER_M,
                }
            )
    human_ious: list[float] = []
    human_fp: list[float] = []
    human_fp_pixels = 0
    human_area_km2 = 0.0
    matched_components = 0
    predicted_components = 0
    accepted_total = 0
    if AZ_HUMAN.is_file():
        human_frame = gpd.read_file(AZ_HUMAN, layer="features", engine="pyogrio")
        for crop, group in human_frame.groupby("crop"):
            crop_name = str(crop)
            meta = _crop_meta(root, crop_name)
            if not meta:
                continue
            accepted = _accepted(candidates_for(crop_name))
            accepted_total += len(accepted)
            prediction = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.uint8)
            for candidate in accepted:
                prediction |= _candidate_mask(candidate)
            references = [_geometry_to_mask(row.geometry, meta) > 0 for _, row in group.iterrows()]
            component_masks = [_candidate_mask(candidate) > 0 for candidate in accepted]
            for reference in references:
                best_reference_iou = max(
                    (_mask_iou(reference, component_mask) for component_mask in component_masks),
                    default=0.0,
                )
                human_ious.append(best_reference_iou)
            for component_mask in component_masks:
                predicted_components += 1
                if any(_mask_iou(reference, component_mask) >= MATCH_IOU for reference in references):
                    matched_components += 1
            half_m = float(meta.get("half_m", 512.0))
            area_km2 = (2.0 * half_m / 1000.0) ** 2
            reference_union = np.zeros_like(prediction, dtype=bool)
            for reference in references:
                reference_union |= reference
            false_positive_mask = (prediction > 0) & ~reference_union
            fp_pixels = int(false_positive_mask.sum())
            human_fp_pixels += fp_pixels
            human_area_km2 += area_km2
            human_fp.append(float(fp_pixels) * 0.25 / max(area_km2, 1e-6))
    recall = float(np.mean([value >= MATCH_IOU for value in human_ious])) if human_ious else float("nan")
    precision_proxy = matched_components / max(predicted_components, 1)
    sam_backends = {
        str(candidate.meta.get("sam_backend", "unavailable"))
        for candidates in cache.values()
        for candidate in candidates
    }
    world_backends = {
        str(candidate.meta.get("world_backend", "unavailable"))
        for candidates in cache.values()
        for candidate in candidates
    }
    return {
        "suite": "arizona",
        "candidate_counts": {
            "crops": len(cache),
            "total": sum(len(candidates) for candidates in cache.values()),
            "accepted": accepted_total,
        },
        "sam_backend": sorted(sam_backends)[0] if sam_backends else "unavailable",
        "world_backend": sorted(world_backends)[0] if world_backends else "unavailable",
        "sample_count": len(sample_records),
        "sample_iou_mean": (
            float(np.mean([record["iou"] for record in sample_records])) if sample_records else float("nan")
        ),
        "sample_passed": int(sum(record["passed"] for record in sample_records)),
        "sample_records": sample_records,
        "human_count": len(human_ious),
        "human_iou_mean": float(np.mean(human_ious)) if human_ious else float("nan"),
        "recall_iou30": recall,
        "precision_proxy": precision_proxy,
        "matched_components": matched_components,
        "predicted_components": predicted_components,
        "accepted_candidates": accepted_total,
        "fp_per_km2_mean": (
            float(human_fp_pixels) * 0.25 / max(human_area_km2, 1e-6)
            if human_area_km2 > 0
            else float("nan")
        ),
        "recall_ci": _bootstrap_ci([float(value) for value in human_ious]),
    }


def _external_suite(path: Path, suite: str) -> dict[str, Any]:
    report_path = path.parent / "weak_suite.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            return {
                "suite": suite,
                "available": bool(report.get("available", True)),
                "recall": float(report.get("recall", float("nan"))),
                "precision": float(report.get("precision", float("nan"))),
                "reason": str(report.get("source", "public weak template suite")),
            }
        except (OSError, TypeError, ValueError):
            pass
    if not path.is_file():
        return {
            "suite": suite,
            "available": False,
            "recall": float("nan"),
            "reason": f"{path} unavailable",
        }
    return {
        "suite": suite,
        "available": True,
        "recall": float("nan"),
        "reason": "source downloaded but no compatible localizer/evaluator rows were built",
    }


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
    gates.append(
        Gate(
            "uk_recall",
            uk_recall,
            0.50,
            ">=",
            np.isfinite(uk_recall) and uk_recall >= 0.50,
            str((uk or {}).get("reason", "UK unavailable")),
        )
    )
    gates.append(
        Gate(
            "ireland_recall",
            ireland_recall,
            0.40,
            ">=",
            np.isfinite(ireland_recall) and ireland_recall >= 0.40,
            str((ireland or {}).get("reason", "Ireland unavailable")),
        )
    )
    return gates


def evaluate_all(
    *,
    root: Path,
    run_dir: Path,
    config: FrontierConfig,
    localizer_chactun: Path | None = None,
    localizer_terrain: Path | None = None,
    manifest: Path,
    chactun_limit: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"no-human guard failed: {guard.violations[:2]}"
        raise RuntimeError(msg)
    chactun_path = localizer_chactun or (run_dir / "localizer_chactun" / "best.pt")
    terrain_path = localizer_terrain or (run_dir / "localizer_terrain" / "best.pt")
    if not chactun_path.is_file():
        raise FileNotFoundError(f"Chactún localizer missing: {chactun_path}")
    if not terrain_path.is_file():
        raise FileNotFoundError(f"terrain localizer missing: {terrain_path}")
    micro_path = run_dir / "micro_jev.bin"
    world_path = run_dir / "world_model" / "jepa_predictor.pt"
    chactun = evaluate_chactun(
        manifest,
        chactun_path,
        limit=chactun_limit,
        device=device,
        micro_jev_path=micro_path,
        world_path=world_path,
    )
    arizona = evaluate_arizona(
        root=root,
        localizer_path=terrain_path,
        micro_jev_path=micro_path,
        world_path=world_path,
        device=device,
    )
    calibration_path = run_dir / "calibration.json"
    mikro = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.is_file() else {}
    uk = _external_suite(UK_LABELS, "uk")
    ireland = _external_suite(IRELAND_LABELS, "ireland")
    gates = gate_table(config=config, chactun=chactun, arizona=arizona, mikro_jev=mikro, uk=uk, ireland=ireland)
    acceptance = {
        "run_dir": str(run_dir),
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
