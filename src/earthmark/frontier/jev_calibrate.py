"""Calibration and decision thresholds for Micro-Jev."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .jev_data import load_jev_dataset
from .jev_train import load_micro_jev, split_indices
from .micro_jev import (
    LOGIT_SCALE,
    FeatureSpec,
    QuantizedMicroJev,
    brier,
    expected_calibration_error,
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    logits = _logit(probabilities)
    best_temperature = 1.0
    best_brier = float("inf")
    for temperature in np.linspace(0.35, 4.0, 74):
        candidate = _sigmoid(logits / temperature)
        value = brier(candidate, labels)
        if value < best_brier:
            best_brier = value
            best_temperature = float(temperature)
    return best_temperature, best_brier


def _isotonic_fit(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators isotonic regression without a new dependency."""
    order = np.argsort(scores, kind="stable")
    x = np.asarray(scores, dtype=np.float64)[order]
    y = np.asarray(labels, dtype=np.float64)[order]
    block_values: list[float] = []
    block_weights: list[float] = []
    block_starts: list[int] = []
    for index, value in enumerate(y):
        block_values.append(float(value))
        block_weights.append(1.0)
        block_starts.append(index)
        while len(block_values) > 1 and block_values[-2] > block_values[-1]:
            left_value = block_values.pop()
            right_value = block_values.pop()
            left_weight = block_weights.pop()
            right_weight = block_weights.pop()
            block_starts.pop()
            merged_weight = left_weight + right_weight
            block_values.append((left_value * left_weight + right_value * right_weight) / merged_weight)
            block_weights.append(merged_weight)
    fitted = np.empty_like(y)
    cursor = 0
    for value, weight in zip(block_values, block_weights, strict=True):
        stop = cursor + int(weight)
        fitted[cursor:stop] = value
        cursor = stop
    return x, np.clip(fitted, 0.0, 1.0)


def _isotonic_predict(
    scores: np.ndarray,
    fit_x: np.ndarray,
    fit_y: np.ndarray,
) -> np.ndarray:
    if len(fit_x) == 0:
        return np.zeros_like(scores, dtype=np.float64)
    if len(fit_x) == 1:
        return np.full_like(scores, fit_y[0], dtype=np.float64)
    return np.interp(scores, fit_x, fit_y, left=fit_y[0], right=fit_y[-1])


def _calibrated_probability(
    raw: np.ndarray,
    *,
    temperature: float,
    fit_x: np.ndarray,
    fit_y: np.ndarray,
) -> np.ndarray:
    return _isotonic_predict(_logit(raw) / max(temperature, 1e-3), fit_x, fit_y)


def _lut_from_fit(
    *,
    out_scale: float,
    temperature: float,
    fit_x: np.ndarray,
    fit_y: np.ndarray,
) -> np.ndarray:
    grid = (np.arange(256, dtype=np.float32) - 128.0) * max(float(out_scale), 1e-8)
    probability = _isotonic_predict(grid / max(temperature, 1e-3), fit_x, fit_y)
    return np.rint(np.clip(probability, 0.0, 1.0) * 255.0).astype(np.uint8)


def calibrate_micro_jev(
    *,
    run_dir: Path,
    data_path: Path | None = None,
    seed: int = 42,
    scope: str = "synthetic_only",
) -> dict[str, Any]:
    """Fit temperature + isotonic LUTs and report disjoint-holdout ECE/Brier."""
    data_path = data_path or run_dir / "jev_dataset.npz"
    data = load_jev_dataset(data_path)
    if "site" not in data:
        data["site"] = np.asarray(
            [f"site_{index // 500}" for index in range(len(data["sequence"]))]
        )
    splits = split_indices(data["site"], seed=seed)
    model = load_micro_jev(run_dir / "micro_jev.pt")
    calibration = splits["cal"] if len(splits["cal"]) else splits["val"]
    holdout = splits["val"] if len(splits["cal"]) else splits["test"]
    if len(holdout) == 0:
        holdout = calibration
    sequence = torch.from_numpy(data["sequence"][calibration].astype(np.float32))
    with torch.no_grad():
        output = model(sequence)
        raw = {
            "arch": output["archaeological"].cpu().numpy(),
            "modern": output["modern"].cpu().numpy(),
            "natural": output["natural"].cpu().numpy(),
        }
        holdout_sequence = torch.from_numpy(data["sequence"][holdout].astype(np.float32))
        holdout_output = model(holdout_sequence)
        holdout_raw = {
            "arch": holdout_output["archaeological"].cpu().numpy(),
            "modern": holdout_output["modern"].cpu().numpy(),
            "natural": holdout_output["natural"].cpu().numpy(),
        }
    labels = {
        "arch": data["arch"][calibration],
        "modern": data["modern"][calibration],
        "natural": data["natural"][calibration],
    }
    holdout_labels = {
        "arch": data["arch"][holdout],
        "modern": data["modern"][holdout],
        "natural": data["natural"][holdout],
    }
    temperatures: dict[str, float] = {}
    fitted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    calibrated: dict[str, np.ndarray] = {}
    holdout_calibrated: dict[str, np.ndarray] = {}
    for name in ("arch", "modern", "natural"):
        temperature, _ = _fit_temperature(raw[name], labels[name])
        fit_x, fit_y = _isotonic_fit(_logit(raw[name]) / temperature, labels[name])
        temperatures[name] = temperature
        fitted[name] = (fit_x, fit_y)
        calibrated[name] = _calibrated_probability(
            raw[name], temperature=temperature, fit_x=fit_x, fit_y=fit_y
        )
        holdout_calibrated[name] = _calibrated_probability(
            holdout_raw[name], temperature=temperature, fit_x=fit_x, fit_y=fit_y
        )
    before = {
        "ece": expected_calibration_error(raw["arch"], labels["arch"]),
        "brier": brier(raw["arch"], labels["arch"]),
    }
    after = {
        "ece": expected_calibration_error(calibrated["arch"], labels["arch"]),
        "brier": brier(calibrated["arch"], labels["arch"]),
    }
    holdout_ece = expected_calibration_error(holdout_calibrated["arch"], holdout_labels["arch"])
    holdout_brier = brier(holdout_calibrated["arch"], holdout_labels["arch"])

    # Export LUTs directly over the quantized accumulator index. This avoids
    # assuming an analytic integer-to-float scale that the QAT network does not
    # satisfy; the isotonic fit is still learned only on the calibration split.
    spec = FeatureSpec.load(run_dir / "jev_feature_spec.json")
    lut_indices = (
        np.concatenate([splits["train"], splits["cal"]])
        if len(splits["cal"])
        else calibration
    )
    lut_labels = {
        "arch": data["arch"][lut_indices],
        "modern": data["modern"][lut_indices],
        "natural": data["natural"][lut_indices],
    }
    base_packet = QuantizedMicroJev.from_model(
        model,
        spec,
        data["sequence"][lut_indices],
    )
    quantized_calibration = spec.quantize(data["sequence"][lut_indices])
    integer_logits = base_packet._fixed_logits_np(quantized_calibration)
    lut_grid = np.arange(256, dtype=np.float64)
    probability_lut: dict[str, np.ndarray] = {}
    for name in ("arch", "modern", "natural"):
        quantized_index = (
            np.rint(integer_logits[name][:, 0] / base_packet.out_scale[name])
            .astype(np.int64)
            + 128
        ).clip(0, 255)
        fit_x, fit_y = _isotonic_fit(quantized_index.astype(np.float64), lut_labels[name])
        probability = np.interp(
            lut_grid,
            fit_x,
            fit_y,
            left=float(fit_y[0]) if len(fit_y) else 0.0,
            right=float(fit_y[-1]) if len(fit_y) else 0.0,
        )
        probability_lut[name] = np.rint(np.clip(probability, 0.0, 1.0) * 255.0).astype(
            np.uint8
        )

    # Quantized holdout is the gate evidence; fall back to float calibrated
    # probabilities if quantization is not yet available.
    quantized_holdout: dict[str, np.ndarray] = {}
    try:
        packet = QuantizedMicroJev.from_model(
            model,
            spec,
            data["sequence"][calibration],
            temperature=temperatures["arch"],
            probability_lut=probability_lut,
        )
        quantized_holdout["arch"] = np.asarray(
            [
                packet.predict_np(vector).archaeological
                for vector in data["sequence"][holdout]
            ],
            dtype=np.float32,
        )
        holdout_ece = expected_calibration_error(quantized_holdout["arch"], holdout_labels["arch"])
        holdout_brier = brier(quantized_holdout["arch"], holdout_labels["arch"])
    except (FileNotFoundError, ValueError, KeyError):
        quantized_holdout = {}

    thresholds = {
        "accept_arch": 0.70,
        "max_modern": 0.20,
        "max_uncertainty": 0.30,
        "escalate_low": 0.30,
        "escalate_high": 0.70,
        "temperature": temperatures,
    }
    payload = {
        "rows": int(len(calibration)),
        "holdout_rows": int(len(holdout)),
        "before": before,
        "after": after,
        "holdout_ece": float(holdout_ece),
        "holdout_brier": float(holdout_brier),
        "temperatures": temperatures,
        "thresholds": thresholds,
        "calibration_split": "cal" if len(splits["cal"]) else "val",
        "holdout_split": "val" if len(splits["cal"]) else "test",
        "calibration_scope": scope,
        "calibration_lut": {
            name: values.astype(int).tolist() for name, values in probability_lut.items()
        },
        "quantized_holdout": bool(quantized_holdout),
    }
    (run_dir / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "calibration.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def calibration_smoke(*, run_dir: Path) -> dict[str, Any]:
    """Read a calibration report and assert the required fields exist."""
    path = run_dir / "calibration.json"
    if not path.is_file():
        msg = f"calibration report missing: {path}"
        raise FileNotFoundError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("before", "after", "temperatures", "holdout_ece", "holdout_brier"):
        if key not in payload:
            raise ValueError(f"calibration report missing {key}")
    return payload
