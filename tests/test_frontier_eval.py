from __future__ import annotations

import numpy as np
from shapely.geometry import box

from earthmark.frontier.config import FrontierConfig
from earthmark.frontier.evaluate import (
    _accepted,  # ruff: ignore[import-private-name] -- testing private gate helper
    _mask_iou,  # ruff: ignore[import-private-name] -- testing private gate helper
    gate_table,
)
from earthmark.frontier.proposals import Candidate


def test_gate_table_fails_closed_without_external_calibration() -> None:
    config = FrontierConfig.load()
    gates = gate_table(
        config=config,
        chactun={"mask_ap_mean": 0.0, "mask_iou_mean": 0.0},
        arizona={
            "recall_iou30": 0.0,
            "fp_per_km2_mean": 100.0,
            "sample_passed": 0,
            "precision_proxy": 0.0,
        },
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


def test_candidate_acceptance_and_iou_semantics() -> None:
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[2:8, 2:8] = 1
    payload = {
        "archaeological": 0.9,
        "modern": 0.05,
        "natural": 0.05,
        "type_probs": [0.8, 0.02, 0.02, 0.02, 0.02, 0.02, 0.1],
        "boundary_probs": [0.0, 0.0, 0.0, 0.9, 0.1],
        "uncertainty": 0.1,
    }
    candidate = Candidate(
        candidate_id="c1",
        mask=mask,
        polygon=box(2, 2, 8, 8),
        bbox=(2, 2, 8, 8),
        score=0.9,
        source="localizer",
        area_m2=9.0,
        meta={"jev": payload},
    )
    accepted = _accepted([candidate])
    assert len(accepted) == 1
    assert accepted[0] is candidate
    reference = np.zeros((16, 16), dtype=np.uint8)
    reference[2:6, 2:8] = 1
    iou = _mask_iou(reference > 0, mask > 0)
    assert 0.3 <= iou < 0.8
    outside = np.zeros((16, 16), dtype=np.uint8)
    outside[12:, 12:] = 1
    assert _mask_iou(reference > 0, outside > 0) == 0.0  # ruff: ignore[float-equality-comparison] -- exact expected IoU


def test_external_gates_require_available_suite() -> None:
    config = FrontierConfig.load()
    gates = gate_table(
        config=config,
        chactun={"mask_ap_mean": 0.9, "mask_iou_mean": 0.9},
        arizona={
            "recall_iou30": 0.9,
            "fp_per_km2_mean": 0.0,
            "sample_passed": 4,
            "precision_proxy": 0.9,
        },
        mikro_jev={"after": {"ece": 0.01, "brier": 0.01}, "calibration_scope": "external_public"},
        uk={"recall": 1.0, "available": False, "reason": "missing"},
        ireland={"recall": 1.0, "available": False, "reason": "missing"},
    )
    values = {gate.name: gate for gate in gates}
    assert not values["uk_recall"].passed
    assert not values["ireland_recall"].passed
