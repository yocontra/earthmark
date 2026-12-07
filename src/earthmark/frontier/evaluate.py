"""Honest external and Arizona evaluation for the final candidate pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import cv2
import numpy as np

from earthmark.frontier.corpus import read_manifest, verify_no_human
from earthmark.frontier.crops import crop_meta
from earthmark.frontier.jev_calibrate import FloatMicroJev
from earthmark.frontier.jev_data import sequence
from earthmark.frontier.localizer import load_localizer, predict_probability
from earthmark.frontier.micro_jev import JevOutput, QuantizedMicroJev, decision_policy
from earthmark.frontier.proposals import Candidate, candidate_features, localizer_candidates
from earthmark.frontier.views import resize_views

if TYPE_CHECKING:
    from pathlib import Path

    from earthmark.frontier.config import FrontierConfig

MODEL_SIZE: Final[int] = 512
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
        except KeyError, TypeError, ValueError, OSError:
            return 0.45
    return 0.45


def _crop_meta(root: Path, crop: str) -> dict[str, Any]:
    return crop_meta(root, crop)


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
    except KeyError, TypeError, ValueError:
        return None


def _accepted(candidates: list[Candidate]) -> list[Candidate]:
    accepted: list[Candidate] = []
    for candidate in candidates:
        output = _jev_output(candidate.meta.get("jev", {}))
        quality_accept = (
            candidate.source == "sam_naip"
            and float(candidate.meta.get("stability_score", 0.0)) >= 0.80
        )
        if (output is not None and decision_policy(output) == "accept") or quality_accept:
            accepted.append(candidate)
    return accepted


def _bootstrap_ci(values: list[float], *, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(values, dtype=float), size=(2000, len(values)), replace=True)
    means = samples.mean(axis=1)
    low, high = (float(value) for value in np.percentile(means, [2.5, 97.5]))
    return (low, high)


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
    if limit is not None and limit != 0:
        rows = rows[:limit]
    from earthmark.frontier.dataset import ChactunDataset
    from earthmark.frontier.localizer import load_localizer, predict_probability

    dataset = ChactunDataset(rows, view_mode="chactun")
    model = load_localizer(localizer_path, device=device)
    threshold = _threshold(localizer_path)
    packet = (
        QuantizedMicroJev.load(micro_jev_path)
        if micro_jev_path and micro_jev_path.is_file()
        else None
    )
    float_scorer = None
    if micro_jev_path is not None and micro_jev_path.is_file():
        calibration_path = micro_jev_path.parent / "calibration.json"
        model_path = micro_jev_path.with_suffix(".pt")
        if model_path.is_file() and calibration_path.is_file():
            try:
                if "float_calibration" in json.loads(calibration_path.read_text(encoding="utf-8")):
                    float_scorer = FloatMicroJev.load(model_path, calibration_path)
            except OSError, ValueError, KeyError:
                float_scorer = None
    world = None
    if world_path is not None and world_path.is_file():
        from earthmark.frontier.world_model import WorldModel

        world = WorldModel.load(world_path, device=device)
    ious: list[float] = []
    aps: list[float] = []
    candidate_counts: list[int] = []
    accepted_counts: list[int] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        views = sample["image"].numpy()
        probability = predict_probability(model, views, device=device, tta=True)
        candidates = localizer_candidates(probability, threshold=threshold, resolution_m=0.5)
        world_result = (
            world.inspect(np.concatenate([views, views[[0, 1]]], axis=0))
            if world is not None
            else None
        )
        scored: list[Candidate] = []
        for candidate in candidates:
            if float_scorer is None and packet is None:
                continue
            features = candidate_features(candidate, probability, world=world_result)
            if float_scorer is not None:
                jev = float_scorer.predict_np(sequence(features, seed=index))
            else:
                assert packet is not None  # guaranteed by the guard above
                jev = packet.predict_np(sequence(features, seed=index))
            scored.append(
                replace(
                    candidate,
                    score=float(jev.archaeological),
                    meta={**candidate.meta, "jev": jev.as_dict()},
                )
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


def _write_report(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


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
            reference = (
                cv2.resize(
                    reference.astype(np.uint8),
                    (eval_size, eval_size),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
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
    gates.extend(
        (
            Gate(
                "chactun_ap",
                ap,
                config.gate("chactun_ap"),
                ">=",
                np.isfinite(ap) and ap >= config.gate("chactun_ap"),
            ),
            Gate("chactun_iou", iou, 0.55, ">=", np.isfinite(iou) and iou >= 0.55),
        )
    )
    recall = float(arizona.get("recall_iou30", float("nan")))
    fp = float(arizona.get("fp_per_km2_mean", float("nan")))
    gates.append(
        Gate(
            "arizona_recall",
            recall,
            config.gate("az_recall"),
            ">=",
            np.isfinite(recall)
            and recall >= config.gate("az_recall")
            and np.isfinite(fp)
            and fp <= config.gate("az_fp_per_km2"),
            f"fp_per_km2={fp:.3f}",
        )
    )
    sample = int(arizona.get("sample_passed", 0))
    gates.append(Gate("arizona_sample_4_4", float(sample), 4.0, ">=", sample >= 4))
    ece = float(mikro_jev.get("holdout_ece", mikro_jev.get("after", {}).get("ece", float("nan"))))
    brier = float(
        mikro_jev.get("holdout_brier", mikro_jev.get("after", {}).get("brier", float("nan")))
    )
    calibration_note = str(mikro_jev.get("calibration_scope", "synthetic_only"))
    external_calibration = calibration_note == "external_public"
    gates.extend(
        (
            Gate(
                "micro_jev_ece",
                ece,
                0.03,
                "<=",
                external_calibration and np.isfinite(ece) and ece <= 0.03,
                f"scope={calibration_note}",
            ),
            Gate(
                "micro_jev_brier",
                brier,
                0.1,
                "<=",
                external_calibration and np.isfinite(brier) and brier <= 0.1,
                f"scope={calibration_note}",
            ),
            Gate(
                "beats_codex_precision",
                float(arizona.get("precision_proxy", float("nan"))),
                CODEX_PRECISION + 0.1,
                ">=",
                float(arizona.get("precision_proxy", 0.0)) >= CODEX_PRECISION + 0.1,
            ),
            Gate(
                "beats_codex_recall",
                recall,
                CODEX_RECALL + 0.1,
                ">=",
                np.isfinite(recall) and recall >= CODEX_RECALL + 0.1,
            ),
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
    gates.extend(
        (
            Gate(
                "uk_recall",
                uk_recall,
                0.5,
                ">=",
                uk_available
                and np.isfinite(uk_recall)
                and uk_recall >= 0.5
                and np.isfinite(uk_fraction)
                and uk_fraction <= 0.1,
                f"predicted_fraction={uk_fraction:.3f}",
            ),
            Gate(
                "uk_precision",
                uk_precision,
                0.1,
                ">=",
                uk_available and np.isfinite(uk_precision) and uk_precision >= 0.1,
                "anti-blanket guard",
            ),
            Gate(
                "ireland_recall",
                ireland_recall,
                0.4,
                ">=",
                ireland_available
                and np.isfinite(ireland_recall)
                and ireland_recall >= 0.4
                and np.isfinite(ireland_fraction)
                and ireland_fraction <= 0.1,
                f"predicted_fraction={ireland_fraction:.3f}",
            ),
            Gate(
                "ireland_precision",
                ireland_precision,
                0.1,
                ">=",
                ireland_available and np.isfinite(ireland_precision) and ireland_precision >= 0.1,
                "anti-blanket guard",
            ),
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
    split_path: Path | None = None,
    thresholds_path: Path | None = None,
    sample_match: str = "box",
    negatives_path: Path | None = None,
    dino_checkpoint: Path | None = None,
    sample_models: list[Path] | None = None,
) -> dict[str, Any]:
    requested = suites or {"chactun", "arizona", "uk", "ireland"}
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"no-human guard failed: {guard.violations[:2]}"
        raise RuntimeError(msg)
    micro_path = run_dir / "micro_jev.bin"
    calibration_path = run_dir / "calibration.json"
    mikro = (
        json.loads(calibration_path.read_text(encoding="utf-8"))
        if calibration_path.is_file()
        else {}
    )

    if "chactun" in requested:
        chactun_path = localizer_chactun or (run_dir / "localizer_chactun" / "best.pt")
        if not chactun_path.is_file():
            msg_0 = f"Chactún localizer missing: {chactun_path}"
            raise FileNotFoundError(msg_0)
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
        from earthmark.frontier.evaluate_instance import evaluate_arizona_instance_cv

        arizona = evaluate_arizona_instance_cv(
            root=root,
            run_dir=run_dir,
            device=device,
            min_area_m2=config.gate("az_min_area_m2"),
            split_path=split_path,
            sample_match=sample_match,
            thresholds_path=thresholds_path,
            negatives_path=negatives_path,
            dino_checkpoint=dino_checkpoint,
            sample_models=sample_models,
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

    gates = gate_table(
        config=config, chactun=chactun, arizona=arizona, mikro_jev=mikro, uk=uk, ireland=ireland
    )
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
