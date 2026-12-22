"""Tests for the Stage 2 deterministic physics and GIS veto stack."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from earthmark.pipeline import ingest as ingest_module
from earthmark.vetoes import (
    SectionMetrics,
    SectionStats,
    VetoDecision,
    VetoStack,
    VetoThresholds,
    compute_d8_flow_accumulation,
    detect_seam_and_striping,
    radial_section_stats,
)

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

RESOLUTION_M = 0.5
WINDOW_SIZE = 128
RING_RADIUS_M = 12.0


def _grid_meters(
    size: int = WINDOW_SIZE,
    resolution_m: float = RESOLUTION_M,
) -> tuple[np.ndarray, np.ndarray]:
    coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * resolution_m
    return np.meshgrid(coords, coords, indexing="ij")


def _ring_dem(
    *,
    size: int = WINDOW_SIZE,
    resolution_m: float = RESOLUTION_M,
    radius_m: float = RING_RADIUS_M,
    rim_height_m: float = 0.4,
    sigma_m: float = 0.9,
) -> np.ndarray:
    y_m, x_m = _grid_meters(size, resolution_m)
    radius = np.hypot(x_m, y_m)
    dem = np.zeros((size, size), dtype=np.float64)
    interior = radius < radius_m
    taper = 1.0 - (radius[interior] / radius_m) ** 2
    dem[interior] = -0.04 * taper + 0.012 * taper * (x_m[interior] + 0.6 * y_m[interior]) / radius_m
    half_width = 2.5 * sigma_m
    phase = (radius - radius_m) / half_width
    bump = np.where(np.abs(phase) < 1.0, 0.5 * (1.0 + np.cos(np.pi * phase)), 0.0)
    dem += rim_height_m * bump
    return dem


def _wash_dem(size: int = WINDOW_SIZE) -> np.ndarray:
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)
    channel_x = (size - 1) / 2.0 + 6.0 * np.sin(rows / 16.0)
    return 0.05 * (size - 1 - rows) + 0.02 * np.abs(cols - channel_x)


def _candidate_geometry() -> BaseGeometry:
    return box(
        -RING_RADIUS_M,
        -RING_RADIUS_M,
        RING_RADIUS_M,
        RING_RADIUS_M,
    )


def _far_layers() -> dict[str, list[BaseGeometry]]:
    return {
        "roads": [LineString([(600.0, 0.0), (700.0, 0.0)])],
        "buildings": [Point(650.0, 0.0)],
        "water": [Point(700.0, 0.0)],
        "powerlines": [LineString([(800.0, -50.0), (800.0, 50.0)])],
        "mines": [Point(900.0, 0.0)],
    }


class _LayerProvider:
    def __init__(self, layers: dict[str, list[BaseGeometry]]) -> None:
        self._layers = layers

    def by_name(self, name: str) -> list[BaseGeometry]:
        return list(self._layers.get(name, []))


def test_threshold_defaults_match_contract() -> None:
    thresholds = VetoThresholds()
    assert thresholds.min_support_pts_m2 == 2.0
    assert thresholds.min_support_coverage == 0.75
    assert thresholds.min_support_pixel_pts_m2 == 0.25
    assert thresholds.max_thalweg_flow_acc == 1500.0
    assert thresholds.max_seam_step_m == 0.75
    assert thresholds.max_striping_ratio == 12.0
    assert thresholds.min_relief_delta_z_m == 0.15
    assert thresholds.max_cliff_slope_deg == 38.0
    assert thresholds.min_closure_ratio == 0.25
    assert thresholds.road_buffer_m == 12.0
    assert thresholds.building_buffer_m == 10.0
    assert thresholds.water_buffer_m == 8.0
    assert thresholds.powerline_buffer_m == 15.0
    assert thresholds.mine_buffer_m == 25.0


def test_clean_stone_ring_passes_all_vetoes() -> None:
    thresholds = VetoThresholds()
    decision = VetoStack().evaluate(
        _ring_dem(),
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        vectors=_far_layers(),
        geometry=_candidate_geometry(),
    )
    assert decision.passed, decision.reasons
    assert decision.reasons == []
    assert decision.metrics["max_flow_acc"] > thresholds.max_thalweg_flow_acc
    assert decision.metrics["thalweg_limit"] > thresholds.max_thalweg_flow_acc
    assert decision.metrics["max_flow_acc"] <= decision.metrics["thalweg_limit"]
    assert decision.metrics["section_closure_ratio"] >= thresholds.min_closure_ratio
    assert all(
        decision.metrics[f"{name}_hit"] == 0.0
        for name in ("roads", "buildings", "water", "powerlines", "mines")
    )
    payload = decision.as_dict()
    assert payload["passed"] is True
    assert isinstance(VetoDecision(passed=True, reasons=[], metrics={}).as_dict()["metrics"], dict)


def test_low_ground_support_vetoed() -> None:
    decision = VetoStack().evaluate(
        _ring_dem(),
        support_pts_m2=1.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "insufficient_ground_support" in decision.reasons


def test_partial_ground_support_void_vetoed() -> None:
    dem = _ring_dem()
    window_support = np.full(dem.shape, 5.0, dtype=np.float64)
    window_support[:, : WINDOW_SIZE // 2] = 0.0
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        window_support=window_support,
    )
    assert not decision.passed
    assert "partial_ground_support_void" in decision.reasons
    assert decision.metrics["support_coverage"] == pytest.approx(0.5)


def test_box_support_void_vetoed_despite_covered_window() -> None:
    dem = _ring_dem()
    window_support = np.full(dem.shape, 5.0, dtype=np.float64)
    box_support = window_support.copy()
    box_support[:, : WINDOW_SIZE // 2] = 0.0
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        window_support=window_support,
        box_support=box_support,
    )
    assert not decision.passed
    assert decision.reasons.count("partial_ground_support_void") == 1
    assert decision.metrics["support_coverage"] == pytest.approx(1.0)
    assert decision.metrics["box_support_coverage"] == pytest.approx(0.5)


def test_box_and_window_support_void_reason_deduplicated() -> None:
    dem = _ring_dem()
    support = np.full(dem.shape, 5.0, dtype=np.float64)
    support[:, : WINDOW_SIZE // 2] = 0.0
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        window_support=support,
        box_support=support,
    )
    assert not decision.passed
    assert decision.reasons.count("partial_ground_support_void") == 1
    assert decision.metrics["support_coverage"] == pytest.approx(0.5)
    assert decision.metrics["box_support_coverage"] == pytest.approx(0.5)


def test_full_support_coverage_passes() -> None:
    dem = _ring_dem()
    window_support = np.full(dem.shape, 5.0, dtype=np.float64)
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        window_support=window_support,
    )
    assert decision.passed, decision.reasons
    assert decision.metrics["support_coverage"] == pytest.approx(1.0)
    assert "partial_ground_support_void" not in decision.reasons


@pytest.mark.parametrize(
    "invalid",
    [
        np.ones((0, 8), dtype=np.float64),
        np.ones(8, dtype=np.float64),
        np.full((8, 8), "a"),
    ],
)
def test_invalid_window_support_rejected(invalid: np.ndarray) -> None:
    with pytest.raises(ValueError, match="window_support"):
        VetoStack().evaluate(
            _ring_dem(),
            support_pts_m2=8.0,
            radius_m=RING_RADIUS_M,
            window_support=invalid,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        np.ones((0, 8), dtype=np.float64),
        np.ones(8, dtype=np.float64),
        np.full((8, 8), "a"),
    ],
)
def test_invalid_box_support_rejected(invalid: np.ndarray) -> None:
    with pytest.raises(ValueError, match="box_support"):
        VetoStack().evaluate(
            _ring_dem(),
            support_pts_m2=8.0,
            radius_m=RING_RADIUS_M,
            box_support=invalid,
        )


def test_external_v_valley_drainage_wash_vetoed() -> None:
    decision = VetoStack().evaluate(
        _wash_dem(),
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "thalweg_flow_accumulation" in decision.reasons
    assert decision.metrics["max_flow_acc"] > decision.metrics["thalweg_limit"]


def test_tile_seam_vetoed() -> None:
    dem = _ring_dem()
    dem[WINDOW_SIZE // 2 :, :] += 2.0
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "tile_seam" in decision.reasons
    assert decision.metrics["seam_step_m"] > VetoThresholds().max_seam_step_m


def test_periodic_fft_striping_vetoed() -> None:
    rows, cols = np.mgrid[0:WINDOW_SIZE, 0:WINDOW_SIZE].astype(np.float64)
    dem = 0.25 * np.sin(2.0 * np.pi * cols / 4.0) + 0.01 * rows
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "periodic_striping" in decision.reasons
    assert decision.metrics["striping_ratio"] > VetoThresholds().max_striping_ratio


def test_smooth_ring_not_flagged_as_striping() -> None:
    dem = _ring_dem()
    seam_step_m, striping_ratio = detect_seam_and_striping(dem)
    thresholds = VetoThresholds()
    assert seam_step_m <= thresholds.max_seam_step_m
    assert striping_ratio <= thresholds.max_striping_ratio


def test_tilted_natural_hill_not_flagged_as_striping() -> None:
    dem = _ring_dem()
    _, x_m = _grid_meters()
    tilt = math.tan(math.radians(10.0)) * x_m
    _, striping_ratio = detect_seam_and_striping(dem + tilt)
    assert striping_ratio < 8.0


@pytest.mark.parametrize(
    ("layer", "geometry"),
    [
        ("roads", LineString([(18.0, 0.0), (80.0, 0.0)])),
        ("buildings", Point(20.0, 0.0)),
        ("water", Point(19.0, 0.0)),
        ("powerlines", LineString([(25.0, -10.0), (25.0, 10.0)])),
        ("mines", Point(30.0, 0.0)),
    ],
)
def test_vector_buffer_hit_vetoes(layer: str, geometry: BaseGeometry) -> None:
    layers = _far_layers()
    layers[layer] = [geometry]
    decision = VetoStack().evaluate(
        _ring_dem(),
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        vectors=layers,
        geometry=_candidate_geometry(),
    )
    assert not decision.passed
    assert f"{layer}_buffer" in decision.reasons
    assert decision.metrics[f"{layer}_hit"] == 1.0


def test_vector_by_name_provider_is_supported() -> None:
    layers = _far_layers()
    layers["roads"] = [LineString([(18.0, 0.0), (80.0, 0.0)])]
    provider = _LayerProvider(layers)
    decision = VetoStack().evaluate(
        _ring_dem(),
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
        vectors=provider,
        geometry=_candidate_geometry(),
    )
    assert not decision.passed
    assert "roads_buffer" in decision.reasons


def test_flat_noise_vetoed() -> None:
    rng = np.random.default_rng(42)
    dem = rng.normal(0.0, 0.005, size=(WINDOW_SIZE, WINDOW_SIZE))
    decision = VetoStack().evaluate(
        dem,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "insufficient_relief" in decision.reasons


def test_steep_cliff_vetoed() -> None:
    dem = _ring_dem()
    _, x_m = _grid_meters()
    tilt = math.tan(math.radians(45.0)) * x_m
    decision = VetoStack().evaluate(
        dem + tilt,
        support_pts_m2=8.0,
        radius_m=RING_RADIUS_M,
    )
    assert not decision.passed
    assert "cliff_slope" in decision.reasons
    assert decision.metrics["section_mean_slope_deg"] > VetoThresholds().max_cliff_slope_deg


def test_section_metrics_structurally_satisfy_protocol() -> None:
    metrics = radial_section_stats(_ring_dem())
    assert isinstance(metrics, SectionMetrics)
    assert isinstance(metrics, SectionStats)
    assert metrics.max_delta_z_m >= 0.15
    assert metrics.mean_rim_relief_m > 0.15
    assert metrics.closure_ratio >= 0.25
    assert metrics.mean_slope_deg < 38.0


def test_d8_accumulation_routes_plane_to_global_minimum() -> None:
    rows = np.arange(16, dtype=np.float64)[:, None]
    cols = np.arange(16, dtype=np.float64)[None, :]
    dem = 0.1 * (rows + cols)
    accum = compute_d8_flow_accumulation(dem, resolution_m=1.0)
    assert accum.shape == dem.shape
    assert accum.max() == 256.0


def test_overpass_layer_ignores_non_vehicular_highways() -> None:
    for highway in ("track", "footway", "path", "steps"):
        assert ingest_module._overpass_layer({"highway": highway}) is None
    for highway in ("residential", "primary", "service"):
        assert ingest_module._overpass_layer({"highway": highway}) == "roads"
    assert ingest_module._overpass_layer({"highway": "track", "building": "yes"}) == "buildings"


def test_overpass_layer_excludes_archaeological_buildings() -> None:
    for tags in (
        {"building": "ruins"},
        {"building": "ruin"},
        {"building": "yes", "historic": "ruins"},
        {"building": "yes", "historic": "archaeological_site"},
        {"building": "yes", "ruins": "yes"},
    ):
        assert ingest_module._overpass_layer(tags) is None
    for tags in (
        {"building": "yes"},
        {"building": "residential"},
        {"building": "yes", "tourism": "museum"},
        {"building": "yes", "amenity": "shelter"},
        {"building": None},
        {"building": float("nan")},
    ):
        assert ingest_module._overpass_layer(tags) == "buildings"
