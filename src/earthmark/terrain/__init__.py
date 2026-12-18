"""Terrain processing for Earthmark v2."""

from __future__ import annotations

from earthmark.terrain.cross_section import CrossSectionReport, measure_candidate_sections
from earthmark.terrain.lidar import (
    build_pdal_dfm_pipeline,
    compute_support_mask,
    find_pdal_binary,
    run_pdal_pipeline,
)
from earthmark.terrain.planted import (
    DECOY_KINDS,
    DENSITY_STRATA,
    POSITIVE_KINDS,
    FeatureKind,
    PlantedFeature,
    PlantedTile,
    generate_synthetic_hill_dem,
    inject_planted_features,
    simulate_lidar_density,
)
from earthmark.terrain.relief import (
    METRIC_BAND_NAMES,
    FixedMetricConfig,
    derive_fixed_metric_stack,
    render_chiba_red_relief,
    render_multi_hillshade,
    topographic_openness_and_svf,
)

__all__ = [
    "DECOY_KINDS",
    "DENSITY_STRATA",
    "METRIC_BAND_NAMES",
    "POSITIVE_KINDS",
    "CrossSectionReport",
    "FeatureKind",
    "FixedMetricConfig",
    "PlantedFeature",
    "PlantedTile",
    "build_pdal_dfm_pipeline",
    "compute_support_mask",
    "derive_fixed_metric_stack",
    "find_pdal_binary",
    "generate_synthetic_hill_dem",
    "inject_planted_features",
    "measure_candidate_sections",
    "render_chiba_red_relief",
    "render_multi_hillshade",
    "run_pdal_pipeline",
    "simulate_lidar_density",
    "topographic_openness_and_svf",
]
