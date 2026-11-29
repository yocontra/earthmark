from __future__ import annotations

from earthmark.frontier.config import FrontierConfig
from earthmark.frontier.evaluate import gate_table


def test_gate_table_fails_closed_without_external_calibration() -> None:
    config = FrontierConfig.load()
    gates = gate_table(
        config=config,
        chactun={"mask_ap_mean": 0.0, "mask_iou_mean": 0.0},
        arizona={"recall_iou30": 0.0, "fp_per_km2_mean": 100.0, "sample_passed": 0, "precision_proxy": 0.0},
        mikro_jev={
            "after": {"ece": 0.001, "brier": 0.001},
            "calibration_scope": "synthetic_only",
        },
    )
    values = {gate.name: gate for gate in gates}
    assert not values["micro_jev_ece"].passed
    assert not values["arizona_recall"].passed
    assert not values["uk_recall"].passed
    assert "synthetic_only" in values["micro_jev_ece"].evidence
