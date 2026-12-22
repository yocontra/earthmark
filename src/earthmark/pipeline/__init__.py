"""Real-data pipeline: Southwest ingestion and site-level inference/evaluation."""

from __future__ import annotations

from earthmark.pipeline.infer import (
    build_proposer_detector,
    build_vlm_sft_from_train_manifest,
    load_ssl_encoder_weights,
    mine_hard_negatives_and_finetune,
    run_site_evaluation,
)
from earthmark.pipeline.ingest import (
    SiteCluster,
    SitePlan,
    SiteReference,
    cluster_label_polygons,
    fetch_overpass_vectors,
    ingest_southwest,
    is_within_leakage_radius,
    split_leakage_polygons,
)
from earthmark.pipeline.report import (
    build_discovery_explorer,
    render_discovery_explorer_html,
)
from earthmark.pipeline.scan import (
    ScanCell,
    ScanConfig,
    plan_scan_grid,
    run_arizona_scan,
)

__all__ = [
    "ScanCell",
    "ScanConfig",
    "SiteCluster",
    "SitePlan",
    "SiteReference",
    "build_discovery_explorer",
    "build_proposer_detector",
    "build_vlm_sft_from_train_manifest",
    "cluster_label_polygons",
    "fetch_overpass_vectors",
    "ingest_southwest",
    "is_within_leakage_radius",
    "load_ssl_encoder_weights",
    "mine_hard_negatives_and_finetune",
    "plan_scan_grid",
    "render_discovery_explorer_html",
    "run_arizona_scan",
    "run_site_evaluation",
    "split_leakage_polygons",
]
