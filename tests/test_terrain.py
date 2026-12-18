"""Tests for Stage 0 LiDAR, fixed-metric relief, cross-sections, and planted tiles."""

from __future__ import annotations

import json
import math
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest

from earthmark.terrain import (
    DECOY_KINDS,
    DENSITY_STRATA,
    METRIC_BAND_NAMES,
    POSITIVE_KINDS,
    CrossSectionReport,
    FeatureKind,
    FixedMetricConfig,
    PlantedFeature,
    PlantedTile,
    build_pdal_dfm_pipeline,
    compute_support_mask,
    derive_fixed_metric_stack,
    find_pdal_binary,
    generate_synthetic_hill_dem,
    inject_planted_features,
    measure_candidate_sections,
    render_chiba_red_relief,
    render_multi_hillshade,
    run_pdal_pipeline,
    simulate_lidar_density,
    topographic_openness_and_svf,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Any


# ---------------------------------------------------------------------------
# LiDAR: PDAL DFM pipeline, runner, support mask
# ---------------------------------------------------------------------------


def test_build_pdal_dfm_pipeline_structure(tmp_path: Path) -> None:
    laz = tmp_path / "raw.laz"
    dfm = tmp_path / "dfm.tif"
    support = tmp_path / "support.tif"
    dtm = tmp_path / "dtm.tif"
    pipeline = build_pdal_dfm_pipeline(laz, dfm, support, dtm)
    stages = pipeline["pipeline"]
    assert isinstance(stages, list)
    types = [stage["type"] for stage in stages]
    assert types[0] == "readers.las"
    assert stages[0]["filename"] == str(laz)
    noise = stages[1]
    assert noise["type"] == "filters.range"
    assert "Classification![7:7]" in noise["limits"]
    assert "Classification![18:18]" in noise["limits"]
    assert types.index("filters.smrf") < types.index("filters.hag_nn")
    assert types.index("filters.range") < types.index("filters.smrf")
    assert types.index("filters.hag_nn") < types.index("writers.gdal")

    writers = {stage["filename"]: stage for stage in stages if stage["type"] == "writers.gdal"}
    assert set(writers) == {str(dfm), str(support), str(dtm)}
    for writer in writers.values():
        assert writer["resolution"] == 0.5
        assert "bounds" not in writer

    dtm_writer = writers[str(dtm)]
    assert dtm_writer["where"] == "Classification[2:2]"
    assert dtm_writer["output_type"] == "idw"

    support_writer = writers[str(support)]
    assert support_writer["where"] == "Classification[2:2]"
    assert support_writer["output_type"] == "count"

    dfm_where = writers[str(dfm)]["where"]
    assert "Classification[2:2]" in dfm_where
    assert "HeightAboveGround[0:2.5]" in dfm_where
    assert "Classification![6:6]" in dfm_where
    assert "&&" in dfm_where
    assert "||" in dfm_where


def test_build_pdal_dfm_pipeline_bounds_and_validation(tmp_path: Path) -> None:
    pipeline = build_pdal_dfm_pipeline(
        tmp_path / "a.laz",
        tmp_path / "dfm.tif",
        tmp_path / "support.tif",
        tmp_path / "dtm.tif",
        resolution_m=1.0,
        max_wall_height_m=3.0,
        bounds=(500.0, 1000.0, 600.0, 1100.0),
    )
    writers = [s for s in pipeline["pipeline"] if s["type"] == "writers.gdal"]
    assert len(writers) == 3
    for writer in writers:
        assert writer["bounds"] == "([500.0,600.0],[1000.0,1100.0])"
        assert writer["resolution"] == 1.0
    assert "HeightAboveGround[0:3.0]" in writers[0]["where"]

    with pytest.raises(ValueError, match="resolution_m"):
        build_pdal_dfm_pipeline(
            tmp_path / "a.laz",
            tmp_path / "dfm.tif",
            tmp_path / "support.tif",
            tmp_path / "dtm.tif",
            resolution_m=0.0,
        )
    with pytest.raises(ValueError, match="max_wall_height_m"):
        build_pdal_dfm_pipeline(
            tmp_path / "a.laz",
            tmp_path / "dfm.tif",
            tmp_path / "support.tif",
            tmp_path / "dtm.tif",
            max_wall_height_m=-1.0,
        )
    with pytest.raises(ValueError, match="bounds"):
        build_pdal_dfm_pipeline(
            tmp_path / "a.laz",
            tmp_path / "dfm.tif",
            tmp_path / "support.tif",
            tmp_path / "dtm.tif",
            bounds=(0.0, 0.0, 1.0),
        )
    with pytest.raises(ValueError, match="increasing"):
        build_pdal_dfm_pipeline(
            tmp_path / "a.laz",
            tmp_path / "dfm.tif",
            tmp_path / "support.tif",
            tmp_path / "dtm.tif",
            bounds=(10.0, 0.0, 5.0, 10.0),
        )


def test_find_pdal_binary_uses_path_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/pdal")
    assert find_pdal_binary() == "/usr/bin/pdal"


def test_find_pdal_binary_falls_back_to_candidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = tmp_path / "pdal"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("earthmark.terrain.lidar.PDAL_FALLBACK_PATHS", (str(fake),))
    assert find_pdal_binary() == str(fake)


def test_find_pdal_binary_returns_none_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("earthmark.terrain.lidar.PDAL_FALLBACK_PATHS", (str(tmp_path / "absent"),))
    assert find_pdal_binary() is None


def test_run_pdal_pipeline_executes_and_returns_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(
        args: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        captured["args"] = args
        captured.update(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout="pdal ok\n", stderr="")

    monkeypatch.setattr("earthmark.terrain.lidar.find_pdal_binary", lambda: "/fake/pdal")
    monkeypatch.setattr("earthmark.terrain.lidar.subprocess.run", fake_run)
    pipeline: Mapping[str, Any] = {"pipeline": [{"type": "writers.null"}]}
    output = run_pdal_pipeline(pipeline, timeout_s=12.0)
    assert output == "pdal ok\n"
    assert captured["args"] == ["/fake/pdal", "pipeline", "--stdin"]
    assert json.loads(captured["input"]) == {"pipeline": [{"type": "writers.null"}]}
    assert captured["timeout"] == 12.0
    assert captured["check"] is False


def test_run_pdal_pipeline_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline: dict[str, Any] = {"pipeline": []}
    monkeypatch.setattr("earthmark.terrain.lidar.find_pdal_binary", lambda: None)
    with pytest.raises(RuntimeError, match="PDAL binary not found"):
        run_pdal_pipeline(pipeline)
    with pytest.raises(ValueError, match="timeout_s"):
        run_pdal_pipeline(pipeline, timeout_s=0.0)

    monkeypatch.setattr("earthmark.terrain.lidar.find_pdal_binary", lambda: "/fake/pdal")

    def failing_run(
        args: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 2, stdout="", stderr=" reader failed\n")

    monkeypatch.setattr("earthmark.terrain.lidar.subprocess.run", failing_run)
    with pytest.raises(RuntimeError, match="reader failed"):
        run_pdal_pipeline(pipeline)

    def timing_out(
        args: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=args, timeout=1.0)

    monkeypatch.setattr("earthmark.terrain.lidar.subprocess.run", timing_out)
    with pytest.raises(TimeoutError, match="timed out"):
        run_pdal_pipeline(pipeline, timeout_s=1.0)


def test_compute_support_mask_thresholds() -> None:
    support = np.array([[0.0, 0.5, 1.9], [2.0, 5.5, np.nan], [12.0, 2.01, -1.0]], dtype=np.float64)
    mask = compute_support_mask(support)
    assert mask.dtype == np.bool_
    expected = np.array(
        [[False, False, False], [True, True, False], [True, True, False]], dtype=bool
    )
    assert np.array_equal(mask, expected)
    strict = compute_support_mask(support, min_pts_m2=5.5)
    assert np.array_equal(
        strict,
        np.array(
            [[False, False, False], [False, True, False], [True, False, False]],
            dtype=bool,
        ),
    )
    with pytest.raises(ValueError, match="non-negative"):
        compute_support_mask(support, min_pts_m2=-1.0)
    with pytest.raises(ValueError, match="2-D"):
        compute_support_mask(np.zeros(4, dtype=np.float64))


# ---------------------------------------------------------------------------
# Relief: fixed-metric stack, openness/SVF, renders
# ---------------------------------------------------------------------------


def test_metric_band_names_and_config_defaults() -> None:
    assert METRIC_BAND_NAMES == (
        "lrm_2m",
        "lrm_6m",
        "lrm_15m",
        "pos_openness",
        "neg_openness",
        "svf",
        "slope_deg",
        "support_log",
    )
    config = FixedMetricConfig()
    assert config.scales_m == (2.0, 6.0, 15.0)
    assert config.clips_m == (1.5, 3.0, 6.0)
    assert config.openness_bounds_deg == (45.0, 115.0)
    assert config.slope_max_deg == 45.0
    assert config.support_max_pts_m2 == 25.0
    assert config.openness_radius_m == 15.0
    assert config.openness_radii_steps == 8
    bad_clips: Any = (1.0, 2.0, 3.0, 4.0)
    with pytest.raises(ValueError, match="three entries"):
        FixedMetricConfig(scales_m=(1.0, 2.0, 3.0), clips_m=bad_clips)
    with pytest.raises(ValueError, match="increasing"):
        FixedMetricConfig(openness_bounds_deg=(115.0, 45.0))
    with pytest.raises(ValueError, match="slope_max_deg"):
        FixedMetricConfig(slope_max_deg=0.0)
    with pytest.raises(ValueError, match="at least 2"):
        FixedMetricConfig(openness_radii_steps=1)


def test_flat_plane_openness_is_ninety_and_svf_is_one() -> None:
    flat = np.full((48, 48), 1_234.5, dtype=np.float64)
    pos, neg, svf = topographic_openness_and_svf(flat, 0.5, radius_m=10.0, radii_steps=8)
    assert pos.shape == flat.shape
    assert np.allclose(pos, 90.0, atol=1e-9)
    assert np.allclose(neg, 90.0, atol=1e-9)
    assert np.allclose(svf, 1.0, atol=1e-12)


def test_tilted_plane_openness_is_ninety_degrees() -> None:
    size = 96
    resolution = 0.5
    yy, xx = np.mgrid[0:size, 0:size]
    plane = 0.12 * xx * resolution + 0.09 * yy * resolution
    pos, neg, svf = topographic_openness_and_svf(plane, resolution, radius_m=10.0)
    inner = (slice(24, 72), slice(24, 72))
    assert np.allclose(pos[inner], 90.0, atol=1e-6)
    assert np.allclose(neg[inner], 90.0, atol=1e-6)
    assert float(svf[inner].mean()) < 1.0
    assert float(svf[inner].mean()) > 0.8


def test_pit_and_peak_openness_sign_and_svf() -> None:
    size = 128
    resolution = 0.5
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    radius_m = np.hypot((xx - center) * resolution, (yy - center) * resolution)
    cone = 5.0 * np.clip(1.0 - radius_m / 6.0, 0.0, 1.0)
    step = 4
    mid = size // 2
    pos_pit, neg_pit, svf_pit = topographic_openness_and_svf(-cone, resolution, radius_m=12.0)
    pos_peak, neg_peak, svf_peak = topographic_openness_and_svf(cone, resolution, radius_m=12.0)
    assert pos_pit[mid, mid] < 80.0
    assert neg_pit[mid, mid] > 100.0
    assert svf_pit[mid, mid] < 0.9
    assert pos_peak[mid, mid] > 100.0
    assert neg_peak[mid, mid] < 80.0
    assert svf_peak[mid, mid] > 0.99
    # Far from the feature both surfaces are flat.
    assert abs(pos_pit[step, step] - 90.0) < 1e-9
    assert abs(svf_pit[step, step] - 1.0) < 1e-12


def test_lrm_fixed_metric_is_invariant_to_distant_cliff() -> None:
    """A 0.5 m wall has identical lrm_2m/lrm_6m on a plain and beside a cliff."""
    resolution = 0.5
    size = 256
    plain = np.zeros((size, size), dtype=np.float64)
    wall_plain = plain.copy()
    wall_plain[128, 80:141] = 0.5
    cliff = np.zeros((size, size), dtype=np.float64)
    cliff[:, 200:] = 30.0
    # The 30 m cliff front is 30 m beyond the wall's eastern end.
    wall_cliff = wall_plain + cliff

    stack_plain = derive_fixed_metric_stack(wall_plain, resolution)
    stack_cliff = derive_fixed_metric_stack(wall_cliff, resolution)

    window = (slice(112, 144), slice(68, 152))
    lrm_plain = stack_plain[:3, window[0], window[1]]
    lrm_cliff = stack_cliff[:3, window[0], window[1]]
    assert np.array_equal(lrm_plain[0], lrm_cliff[0])
    assert np.array_equal(lrm_plain[1], lrm_cliff[1])
    assert np.array_equal(lrm_plain[2], lrm_cliff[2])
    assert np.array_equal(
        stack_plain[:, window[0], window[1]], stack_cliff[:, window[0], window[1]]
    )

    # The wall is visible against the flat plain and the far plain stays neutral.
    assert float(stack_plain[0, 128, 110]) > 0.55
    assert float(stack_plain[1, 128, 110]) > 0.55
    assert float(stack_plain[0, 40, 40]) == pytest.approx(0.5, abs=1e-9)
    assert float(stack_plain[1, 40, 40]) == pytest.approx(0.5, abs=1e-9)


def test_derive_fixed_metric_stack_invariants() -> None:
    resolution = 0.5
    size = 96
    yy, xx = np.mgrid[0:size, 0:size]
    dem = 1_000.0 + 0.8 * xx * resolution + 0.4 * yy * resolution
    wall = dem.copy()
    wall[45:48, 20:76] += 0.5
    stack = derive_fixed_metric_stack(wall, resolution)
    assert stack.shape == (8, size, size)
    assert stack.dtype == np.float32
    assert float(stack.min()) >= 0.0
    assert float(stack.max()) <= 1.0
    assert np.isfinite(stack).all()

    shifted = derive_fixed_metric_stack(wall + 250.0, resolution)
    assert np.allclose(stack[:3], shifted[:3], atol=1e-6)

    # Invalid cells zero every band, and their elevation is excluded.
    valid = np.ones((size, size), dtype=bool)
    valid[0, 0] = False
    masked_dem = wall.copy()
    masked_dem[0, 0] = np.nan
    masked = derive_fixed_metric_stack(masked_dem, resolution, valid=valid)
    unfilled = derive_fixed_metric_stack(masked_dem, resolution)
    assert np.allclose(masked[:, 0, 0], 0.0)
    assert np.allclose(masked[:, 1:, 1:], unfilled[:, 1:, 1:], atol=1e-5)

    assert np.allclose(stack[7], 1.0)
    support = np.zeros((size, size), dtype=np.float64)
    support[:, : size // 2] = 25.0
    support[10, 10] = 2.0
    with_support = derive_fixed_metric_stack(wall, resolution, support_pts_m2=support)
    assert float(with_support[7, 48, 20]) == pytest.approx(1.0, abs=1e-6)
    assert float(with_support[7, 10, 10]) == pytest.approx(
        math.log1p(2.0) / math.log1p(25.0), abs=1e-5
    )
    assert float(with_support[7, 48, 80]) == pytest.approx(0.0, abs=1e-6)
    assert np.array_equal(with_support[6], stack[6])

    with pytest.raises(ValueError, match="2-D"):
        derive_fixed_metric_stack(np.zeros(8), resolution)
    with pytest.raises(ValueError, match="no valid cells"):
        derive_fixed_metric_stack(np.full((8, 8), np.nan), resolution)
    with pytest.raises(ValueError, match="does not match dem"):
        derive_fixed_metric_stack(wall, resolution, valid=np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="does not match dem"):
        derive_fixed_metric_stack(wall, resolution, support_pts_m2=np.ones((4, 4)))
    with pytest.raises(ValueError, match="resolution_m"):
        derive_fixed_metric_stack(wall, -0.5)


def test_render_chiba_red_relief_semantics() -> None:
    flat_pos = np.full((6, 6), 90.0)
    flat_neg = np.full((6, 6), 90.0)
    flat_slope = np.zeros((6, 6))
    flat = render_chiba_red_relief(flat_pos, flat_neg, flat_slope)
    assert flat.shape == (6, 6, 3)
    assert flat.dtype == np.uint8
    assert np.all(flat == 255)

    ridge = render_chiba_red_relief(
        np.full((4, 4), 102.0), np.full((4, 4), 84.0), np.full((4, 4), 5.0)
    )
    valley = render_chiba_red_relief(
        np.full((4, 4), 84.0), np.full((4, 4), 102.0), np.full((4, 4), 5.0)
    )
    assert int(ridge[0, 0, 0]) > int(ridge[0, 0, 2])
    assert int(valley[0, 0, 2]) > int(valley[0, 0, 0])
    assert ridge[0, 0, 1] == ridge[0, 0, 2]
    assert valley[0, 0, 1] == valley[0, 0, 2]

    steep = render_chiba_red_relief(flat_pos, flat_neg, np.full((6, 6), 45.0))
    assert np.all(steep == 0)
    clipped = render_chiba_red_relief(
        np.full((4, 4), 120.0), np.full((4, 4), 60.0), np.full((4, 4), 0.0)
    )
    clipped_edge = render_chiba_red_relief(
        np.full((4, 4), 108.0), np.full((4, 4), 90.0), np.full((4, 4), 0.0)
    )
    assert np.array_equal(clipped, clipped_edge)

    with pytest.raises(ValueError, match="diff_clip_deg"):
        render_chiba_red_relief(flat_pos, flat_neg, flat_slope, diff_clip_deg=0.0)
    with pytest.raises(ValueError, match="share one shape"):
        render_chiba_red_relief(flat_pos, np.full((4, 4), 90.0), flat_slope)


def test_render_multi_hillshade_structure_and_flat_value() -> None:
    flat = np.full((16, 16), 500.0)
    shaded = render_multi_hillshade(flat, 0.5, altitude_deg=45.0)
    assert shaded.shape == (16, 16, 3)
    assert shaded.dtype == np.uint8
    expected = round(255.0 * math.sin(math.radians(45.0)))
    assert np.all(np.abs(shaded.astype(int) - expected) <= 1)

    size = 48
    _yy, xx = np.mgrid[0:size, 0:size]
    ramp = xx * 0.5 * math.tan(math.radians(20.0))
    ramp_shaded = render_multi_hillshade(ramp, 0.5, z_factor=1.0)
    mid = ramp_shaded[12:36, 12:36]
    assert mid.dtype == np.uint8
    channel_means = mid.reshape(-1, 3).mean(axis=0)
    # An east-facing slope is lit from 315 degrees and shaded from 45/135.
    assert channel_means[0] > channel_means[1]
    assert channel_means[1] == pytest.approx(channel_means[2], abs=0.5)
    steep = render_multi_hillshade(ramp * 4.0, 0.5, z_factor=1.0)
    steep_means = steep[12:36, 12:36].reshape(-1, 3).mean(axis=0)
    assert float(steep_means[0] - steep_means[1]) > float(channel_means[0] - channel_means[1])

    with pytest.raises(ValueError, match="three entries"):
        render_multi_hillshade(flat, 0.5, azimuths=(315.0, 45.0))
    with pytest.raises(ValueError, match="altitude_deg"):
        render_multi_hillshade(flat, 0.5, altitude_deg=0.0)
    with pytest.raises(ValueError, match="z_factor"):
        render_multi_hillshade(flat, 0.5, z_factor=-1.0)


# ---------------------------------------------------------------------------
# Cross-sections
# ---------------------------------------------------------------------------


def _ring_on_tilt(
    *,
    size: int = 240,
    resolution_m: float = 0.5,
    radius_m: float = 20.0,
    wall_height_m: float = 1.0,
    wall_sigma_m: float = 1.1,
) -> tuple[np.ndarray, tuple[float, float]]:
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    x_m = (xx - center) * resolution_m
    y_m = (yy - center) * resolution_m
    tilt_m = 0.06 * x_m + 0.04 * y_m
    r = np.hypot(x_m, y_m)
    wall = wall_height_m * np.exp(-0.5 * ((r - radius_m) / wall_sigma_m) ** 2)
    return tilt_m + wall, (center, center)


def test_cross_section_recovers_ring_wall_on_tilted_terrain() -> None:
    dem, center = _ring_on_tilt()
    report = measure_candidate_sections(dem, center, 20.0, 0.5, n_spokes=8, n_samples=81)
    assert isinstance(report, CrossSectionReport)
    assert report.n_spokes == 8
    assert report.center_yx == pytest.approx(center)
    assert report.radius_m == 20.0
    assert report.resolution_m == 0.5
    assert report.distances_m.shape == (81,)
    assert report.spokes_detrended_m.shape == (8, 81)
    assert float(report.distances_m[0]) == pytest.approx(-30.0)
    assert float(report.distances_m[-1]) == pytest.approx(30.0)
    assert abs(report.mean_rim_relief_m - 1.0) <= 0.2
    assert abs(report.max_delta_z_m - 1.0) <= 0.2
    assert report.closure_ratio >= 0.9
    assert abs(report.interior_delta_z_m) <= 0.05
    assert report.mean_slope_deg > 0.0
    # Detrending removes the regional tilt: every spoke peaks near the wall height.
    assert float(report.spokes_detrended_m.min()) > -0.2


def test_cross_section_flat_terrain_has_no_closure() -> None:
    flat = np.zeros((160, 160), dtype=np.float64)
    report = measure_candidate_sections(flat, (80.0, 80.0), 15.0, 0.5)
    assert report.closure_ratio == 0.0
    assert report.mean_rim_relief_m == pytest.approx(0.0, abs=1e-9)
    assert report.max_delta_z_m == pytest.approx(0.0, abs=1e-9)
    assert report.interior_delta_z_m == pytest.approx(0.0, abs=1e-9)
    assert report.mean_slope_deg == pytest.approx(0.0, abs=1e-9)


def test_cross_section_detects_mound_and_depression_interior() -> None:
    size = 200
    resolution = 0.5
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    x_m = (xx - center) * resolution
    y_m = (yy - center) * resolution
    tilt = 0.05 * x_m
    mound = tilt + 2.0 * np.exp(-0.5 * (np.hypot(x_m, y_m) / 5.0) ** 2)
    pit = tilt - 2.0 * np.exp(-0.5 * (np.hypot(x_m, y_m) / 5.0) ** 2)
    mound_report = measure_candidate_sections(mound, (center, center), 15.0, resolution)
    pit_report = measure_candidate_sections(pit, (center, center), 15.0, resolution)
    assert mound_report.interior_delta_z_m > 0.5
    assert pit_report.interior_delta_z_m < -0.5
    assert mound_report.mean_rim_relief_m < mound_report.interior_delta_z_m
    assert pit_report.mean_rim_relief_m > pit_report.interior_delta_z_m
    # max_delta_z_m reports magnitude: a pit's depth counts like a mound's height.
    assert mound_report.max_delta_z_m == pytest.approx(2.0, abs=0.2)
    assert pit_report.max_delta_z_m == pytest.approx(mound_report.max_delta_z_m, abs=0.05)
    assert pit_report.max_delta_z_m > 1.5


def test_cross_section_mean_slope_preserves_regional_slope_with_ring() -> None:
    """mean_slope_deg must come from raw profiles, not the detrended ones."""
    size = 240
    resolution = 0.5
    radius_m = 20.0
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    x_m = (xx - center) * resolution
    y_m = (yy - center) * resolution
    ring = np.exp(-0.5 * ((np.hypot(x_m, y_m) - radius_m) / 1.1) ** 2)
    flat_ring = measure_candidate_sections(
        ring, (center, center), radius_m, resolution, n_spokes=8, n_samples=81
    )
    steep_deg = 10.0
    tilted_ring = measure_candidate_sections(
        math.tan(math.radians(steep_deg)) * x_m + ring,
        (center, center),
        radius_m,
        resolution,
        n_spokes=8,
        n_samples=81,
    )
    angles = np.linspace(0.0, math.pi, 8, endpoint=False)
    plane_contribution = float(
        np.mean(
            [
                math.degrees(math.atan(math.tan(math.radians(steep_deg)) * abs(math.cos(angle))))
                for angle in angles
            ]
        )
    )
    # Detrending still removes the plane from rim relief...
    assert tilted_ring.closure_ratio >= 0.9
    assert tilted_ring.mean_rim_relief_m == pytest.approx(flat_ring.mean_rim_relief_m, abs=0.05)
    # ...but the raw-profile slope keeps the regional tilt.
    assert tilted_ring.mean_slope_deg >= flat_ring.mean_slope_deg + 4.0
    assert tilted_ring.mean_slope_deg >= plane_contribution
    assert tilted_ring.mean_slope_deg <= (flat_ring.mean_slope_deg + plane_contribution + 1.5)
    steeper = measure_candidate_sections(
        math.tan(math.radians(25.0)) * x_m + ring,
        (center, center),
        radius_m,
        resolution,
        n_spokes=8,
        n_samples=81,
    )
    assert steeper.mean_slope_deg > tilted_ring.mean_slope_deg + 5.0


def test_cross_section_summary_dict_and_validation() -> None:
    dem, center = _ring_on_tilt(size=160, radius_m=15.0)
    report = measure_candidate_sections(dem, center, 15.0, 0.5, n_spokes=6, n_samples=49)
    summary = report.summary_dict()
    encoded = json.dumps(summary)
    decoded = json.loads(encoded)
    assert decoded["n_spokes"] == 6
    assert decoded["n_samples"] == 49
    assert decoded["radius_m"] == 15.0
    assert decoded["section_span_m"] == pytest.approx(45.0)
    assert decoded["center_yx"] == [float(center[0]), float(center[1])]
    assert "spokes_detrended_m" not in decoded

    with pytest.raises(ValueError, match="resolution_m"):
        measure_candidate_sections(dem, center, 15.0, 0.0)
    with pytest.raises(ValueError, match="radius_m"):
        measure_candidate_sections(dem, center, 0.5, 0.5)
    with pytest.raises(ValueError, match="n_spokes"):
        measure_candidate_sections(dem, center, 15.0, 0.5, n_spokes=2)
    with pytest.raises(ValueError, match="n_samples"):
        measure_candidate_sections(dem, center, 15.0, 0.5, n_samples=4)
    with pytest.raises(ValueError, match="outside DEM bounds"):
        measure_candidate_sections(dem, (-5.0, 10.0), 15.0, 0.5)
    with pytest.raises(ValueError, match="2-D"):
        measure_candidate_sections(np.zeros(10), center, 15.0, 0.5)


# ---------------------------------------------------------------------------
# Planted benchmark
# ---------------------------------------------------------------------------


def test_density_strata_and_kind_partition() -> None:
    assert DENSITY_STRATA == (
        ("0.5-1", 0.5, 1.0),
        ("1-5", 1.0, 5.0),
        (">=5", 5.0, 12.0),
    )
    positives = set(POSITIVE_KINDS)
    decoys = set(DECOY_KINDS)
    assert positives.isdisjoint(decoys)
    assert positives | decoys == set(FeatureKind)
    assert {kind.value for kind in FeatureKind} == {
        "stone_ring",
        "rectangular_compound",
        "mound",
        "linear_canal",
        "ranch_berm",
        "gully_cut",
        "natural_outcrop",
    }
    assert positives == {
        FeatureKind.STONE_RING,
        FeatureKind.RECTANGULAR_COMPOUND,
        FeatureKind.MOUND,
        FeatureKind.LINEAR_CANAL,
    }
    assert decoys == {
        FeatureKind.RANCH_BERM,
        FeatureKind.GULLY_CUT,
        FeatureKind.NATURAL_OUTCROP,
    }


def test_generate_synthetic_hill_dem_is_deterministic_and_bounded() -> None:
    first = generate_synthetic_hill_dem(size=128, resolution_m=0.5, seed=7, relief_m=18.0)
    second = generate_synthetic_hill_dem(size=128, resolution_m=0.5, seed=7, relief_m=18.0)
    other = generate_synthetic_hill_dem(size=128, resolution_m=0.5, seed=8, relief_m=18.0)
    assert first.shape == (128, 128)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert float(np.ptp(first)) == pytest.approx(18.0, abs=0.01)
    assert float(first.min()) > 300.0
    assert float(first.std()) > 1.0
    with pytest.raises(ValueError, match="size"):
        generate_synthetic_hill_dem(size=4)
    with pytest.raises(ValueError, match="relief_m"):
        generate_synthetic_hill_dem(relief_m=0.0)


def test_simulate_lidar_density_strata_and_support() -> None:
    dem = generate_synthetic_hill_dem(size=192, resolution_m=0.5, seed=3, relief_m=12.0)
    means: dict[str, float] = {}
    for name, low, high in DENSITY_STRATA:
        for seed in range(3):
            observed, support = simulate_lidar_density(dem, 0.5, density_stratum=name, seed=seed)
            assert observed.shape == dem.shape
            assert support.shape == dem.shape
            assert observed.dtype == np.float32
            assert support.dtype == np.float32
            assert float(support.min()) >= 0.0
            assert np.array_equal(np.isnan(observed), support == 0.0)
            assert float(support.mean()) >= low * 0.9
            assert float(support.mean()) <= high * 1.1
            finite = np.isfinite(observed)
            residual = np.abs(observed[finite] - dem[finite])
            assert float(np.median(residual)) < 0.2
            assert float(np.percentile(residual, 99)) < 0.3
            if seed == 0:
                means[name] = float(support.mean())
    assert means[">=5"] > means["0.5-1"] + 2.0
    assert means["1-5"] > means["0.5-1"] - 0.05
    assert means[">=5"] > means["1-5"] - 0.05

    repeated_a, support_a = simulate_lidar_density(dem, 0.5, density_stratum="1-5", seed=11)
    repeated_b, support_b = simulate_lidar_density(dem, 0.5, density_stratum="1-5", seed=11)
    assert np.array_equal(repeated_a, repeated_b, equal_nan=True)
    assert np.array_equal(support_a, support_b)
    with pytest.raises(ValueError, match="unknown density stratum"):
        simulate_lidar_density(dem, 0.5, density_stratum="dense")


def test_inject_planted_features_packs_all_seven_on_512() -> None:
    resolution = 0.5
    base = generate_synthetic_hill_dem(size=512, resolution_m=resolution, seed=42)
    tile = inject_planted_features(
        base,
        tile_id="tile-000",
        resolution_m=resolution,
        density_stratum=">=5",
        seed=42,
    )
    assert isinstance(tile, PlantedTile)
    assert tile.tile_id == "tile-000"
    assert tile.resolution_m == resolution
    assert tile.density_stratum == ">=5"
    assert tile.seed == 42
    assert tile.dem_true.shape == (512, 512)
    assert tile.dem_true.dtype == np.float32
    assert tile.dem_observed.shape == (512, 512)
    assert tile.support_pts_m2.shape == (512, 512)
    assert len(tile.features) == 7
    assert {feature.kind for feature in tile.features} == set(FeatureKind)
    assert all(isinstance(feature, PlantedFeature) for feature in tile.features)
    assert sum(feature.is_positive for feature in tile.features) == len(POSITIVE_KINDS)
    assert sum(not feature.is_positive for feature in tile.features) == len(DECOY_KINDS)

    diff = tile.dem_true.astype(np.float64) - base.astype(np.float64)
    for feature in tile.features:
        half_px = feature.half_extent_m / resolution
        center_row, center_col = feature.center_yx
        assert half_px <= center_row <= 512 - half_px
        assert half_px <= center_col <= 512 - half_px
        row_lo = max(0, int(center_row - half_px))
        row_hi = min(512, int(center_row + half_px) + 1)
        col_lo = max(0, int(center_col - half_px))
        col_hi = min(512, int(center_col + half_px) + 1)
        window = diff[row_lo:row_hi, col_lo:col_hi]
        if feature.relief_m > 0.0:
            assert float(window.max()) >= 0.7 * feature.relief_m
        else:
            assert float(window.min()) <= 0.7 * feature.relief_m

    # Footprints do not overlap.
    for index, left in enumerate(tile.features):
        for right in tile.features[index + 1 :]:
            distance_px = math.dist(left.center_yx, right.center_yx)
            distance_m = distance_px * resolution
            assert distance_m >= left.half_extent_m + right.half_extent_m

    # Simulated LiDAR keeps the stratum support contract on the planted surface.
    assert float(tile.support_pts_m2.mean()) >= 5.0 * 0.9
    assert np.array_equal(np.isnan(tile.dem_observed), tile.support_pts_m2 == 0.0)


def test_inject_planted_features_deterministic_and_subset() -> None:
    base = generate_synthetic_hill_dem(size=192, resolution_m=0.5, seed=5, relief_m=10.0)
    first = inject_planted_features(
        base,
        tile_id="subset",
        positive_kinds=[FeatureKind.STONE_RING, "mound"],
        decoy_kinds=["gully_cut"],
        density_stratum="1-5",
        seed=13,
    )
    second = inject_planted_features(
        base,
        tile_id="subset",
        positive_kinds=[FeatureKind.STONE_RING, "mound"],
        decoy_kinds=["gully_cut"],
        density_stratum="1-5",
        seed=13,
    )
    assert [feature.kind for feature in first.features] == [
        FeatureKind.STONE_RING,
        FeatureKind.MOUND,
        FeatureKind.GULLY_CUT,
    ]
    assert [feature.is_positive for feature in first.features] == [True, True, False]
    assert np.array_equal(first.dem_true, second.dem_true)
    assert np.array_equal(first.dem_observed, second.dem_observed, equal_nan=True)
    assert np.array_equal(first.support_pts_m2, second.support_pts_m2)

    other = inject_planted_features(
        base,
        tile_id="subset",
        positive_kinds=[FeatureKind.STONE_RING, "mound"],
        decoy_kinds=["gully_cut"],
        density_stratum="1-5",
        seed=14,
    )
    assert not np.array_equal(first.dem_true, other.dem_true)

    summary = first.summary_dict()
    decoded = json.loads(json.dumps(summary))
    assert decoded["tile_id"] == "subset"
    assert decoded["density_stratum"] == "1-5"
    assert decoded["shape"] == [192, 192]
    assert [entry["kind"] for entry in decoded["features"]] == [
        "stone_ring",
        "mound",
        "gully_cut",
    ]
    assert [entry["is_positive"] for entry in decoded["features"]] == [True, True, False]

    with pytest.raises(ValueError, match="unknown planted feature kind"):
        inject_planted_features(base, tile_id="bad", positive_kinds=["henge"])
    with pytest.raises(ValueError, match="not a positive kind"):
        inject_planted_features(base, tile_id="bad", positive_kinds=["gully_cut"])
    with pytest.raises(ValueError, match="not a decoy kind"):
        inject_planted_features(base, tile_id="bad", decoy_kinds=["mound"])
    with pytest.raises(ValueError, match="at least one"):
        inject_planted_features(base, tile_id="empty", positive_kinds=[], decoy_kinds=[])
    with pytest.raises(ValueError, match="unknown density stratum"):
        inject_planted_features(base, tile_id="bad", density_stratum="sparse")
    with pytest.raises(ValueError, match="base_dem"):
        inject_planted_features(np.zeros(4), tile_id="bad")
