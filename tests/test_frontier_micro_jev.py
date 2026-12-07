from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from earthmark.frontier.jev_calibrate import calibrate_micro_jev
from earthmark.frontier.jev_data import build_jev_dataset, load_jev_dataset, site_split
from earthmark.frontier.jev_quantize import parity_micro_jev, quantize_micro_jev
from earthmark.frontier.jev_train import train_micro_jev

if TYPE_CHECKING:
    from pathlib import Path
from earthmark.frontier.micro_jev import (
    QuantizedMicroJev,
    decision_policy,
    deterministic_floor,
    expected_calibration_error,
)


def test_micro_jev_end_to_end(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    summary = build_jev_dataset(run_dir=run_dir, manifest=None, count=512, seed=3)
    assert summary["rows"] == 512
    data = load_jev_dataset(run_dir / "jev_dataset.npz")
    splits = site_split(data["site"], seed=42)
    assert set(np.unique(splits)).issubset({0, 1, 2, 3})
    assert len(np.unique(splits)) >= 3

    metrics = train_micro_jev(
        run_dir=run_dir,
        epochs=6,
        batch_size=128,
        data_path=run_dir / "jev_dataset.npz",
        smoke=True,
        seed=42,
    )
    assert metrics["last_loss"] < metrics["first_loss"]
    assert metrics["best_val_brier"] < 0.2

    calibration = calibrate_micro_jev(run_dir=run_dir, data_path=run_dir / "jev_dataset.npz")
    assert "after" in calibration
    assert calibration["after"]["brier"] <= calibration["before"]["brier"]

    quantization = quantize_micro_jev(run_dir=run_dir, data_path=run_dir / "jev_dataset.npz")
    assert quantization["under_100kb"]

    parity = parity_micro_jev(run_dir=run_dir, vectors=500, data_path=run_dir / "jev_dataset.npz")
    assert parity["bit_exact"]
    assert parity["total_mismatch"] == 0

    packet = QuantizedMicroJev.load(run_dir / "micro_jev.bin")
    positive = data["sequence"][np.argmax(data["arch"])]
    empty = data["sequence"][np.argmax(data["natural"])]
    pos_output = packet.predict_np(positive)
    empty_output = packet.predict_np(empty)
    assert pos_output.archaeological > empty_output.archaeological
    assert all(
        np.isfinite(value)
        for value in (
            pos_output.archaeological,
            pos_output.modern,
            pos_output.natural,
            pos_output.uncertainty,
        )
    )


def test_policy_and_floor() -> None:
    from earthmark.frontier.micro_jev import JevOutput

    accept = JevOutput(0.9, 0.05, 0.05, (0.8,) + (0.0,) * 6, (0.0, 0.0, 1.0, 0.0, 0.0), 0.1)
    assert decision_policy(accept) == "accept"
    reject = JevOutput(
        0.1, 0.8, 0.1, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0, 0.0), 0.1
    )
    assert decision_policy(reject) == "reject"
    assert deterministic_floor(area_m2=1.0, aspect=2.0) == "area_lt_3m2"
    assert deterministic_floor(area_m2=20.0, aspect=13.0) == "aspect_gt_12"


def test_calibration_error_equal_mass() -> None:
    probabilities = np.asarray([0.05, 0.15, 0.55, 0.65, 0.95, 0.99])
    labels = np.asarray([0, 0, 1, 1, 1, 1])
    value = expected_calibration_error(probabilities, labels, bins=3)
    assert 0.0 <= value <= 1.0
