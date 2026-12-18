"""Evaluation metrics and planted calibration harness."""

from earthmark.eval.metrics import (
    DetectionItem,
    ReferenceItem,
    SiteEvalReport,
    evaluate_site_detections,
)
from earthmark.eval.planted_bench import (
    PlantedCalibrationReport,
    PlantedFeatureLike,
    PlantedTileLike,
    VetoDecisionLike,
    baseline_relief_detector,
    run_planted_calibration,
)

__all__ = [
    "DetectionItem",
    "PlantedCalibrationReport",
    "PlantedFeatureLike",
    "PlantedTileLike",
    "ReferenceItem",
    "SiteEvalReport",
    "VetoDecisionLike",
    "baseline_relief_detector",
    "evaluate_site_detections",
    "run_planted_calibration",
]
