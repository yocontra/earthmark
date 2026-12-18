"""Deterministic physics and GIS veto checks for Earthmark v2."""

from earthmark.vetoes.stack import (
    SectionMetrics,
    SectionStats,
    VectorLayerMap,
    VectorLayerProvider,
    VetoDecision,
    VetoStack,
    VetoThresholds,
    compute_d8_flow_accumulation,
    detect_seam_and_striping,
    radial_section_stats,
)

__all__ = [
    "SectionMetrics",
    "SectionStats",
    "VectorLayerMap",
    "VectorLayerProvider",
    "VetoDecision",
    "VetoStack",
    "VetoThresholds",
    "compute_d8_flow_accumulation",
    "detect_seam_and_striping",
    "radial_section_stats",
]
