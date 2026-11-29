"""Calibration and decision thresholds for Micro-Jev."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .jev_data import load_jev_dataset, site_split
from .jev_train import load_micro_jev, split_indices
from .micro_jev import brier, expected_calibration_error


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


def calibrate_micro_jev(
    *,
    run_dir: Path,
    data_path: Path | None = None,
    seed: int = 42,
    scope: str = "synthetic_only",
) -> dict[str, Any]:
    """Fit temperature on a disjoint calibration split and report ECE/Brier."""
    data_path = data_path or run_dir / "jev_dataset.npz"
    data = load_jev_dataset(data_path)
    if "site" not in data:
        data["site"] = np.asarray([f"site_{index // 500}" for index in range(len(data["sequence"]))])
    splits = split_indices(data["site"], seed=seed)
    model = load_micro_jev(run_dir / "micro_jev.pt")
    calibration = splits["cal"] if len(splits["cal"]) else splits["val"]
    sequence = torch.from_numpy(data["sequence"][calibration].astype(np.float32))
    with torch.no_grad():
        output = model(sequence)
        raw = {
            "arch": output["archaeological"].cpu().numpy(),
            "modern": output["modern"].cpu().numpy(),
            "natural": output["natural"].cpu().numpy(),
        }
    labels = {
        "arch": data["arch"][calibration],
        "modern": data["modern"][calibration],
        "natural": data["natural"][calibration],
    }
    temperatures: dict[str, float] = {}
    calibrated: dict[str, np.ndarray] = {}
    for name in ("arch", "modern", "natural"):
        temperature, _ = _fit_temperature(raw[name], labels[name])
        temperatures[name] = temperature
        calibrated[name] = _sigmoid(_logit(raw[name]) / temperature)
    before = {
        "ece": expected_calibration_error(raw["arch"], labels["arch"]),
        "brier": brier(raw["arch"], labels["arch"]),
    }
    after = {
        "ece": expected_calibration_error(calibrated["arch"], labels["arch"]),
        "brier": brier(calibrated["arch"], labels["arch"]),
    }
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
        "before": before,
        "after": after,
        "temperatures": temperatures,
        "thresholds": thresholds,
        "calibration_split": "cal" if len(splits["cal"]) else "val",
        "calibration_scope": scope,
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
    for key in ("before", "after", "temperatures"):
        if key not in payload:
            raise ValueError(f"calibration report missing {key}")
    return payload
