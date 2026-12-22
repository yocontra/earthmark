"""Offline tests for the resumable Arizona 3DEP EPT scan scanner."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anyio.lowlevel
import numpy as np
import pytest
import torch
from pyproj import Transformer
from typer.testing import CliRunner

from earthmark.cli import app
from earthmark.critic import HYPOTHESIS_NAMES, CriticVerdict
from earthmark.evidence import EvidenceLedger
from earthmark.jsonio import read_json, write_json
from earthmark.models.proposer import ProposerBox
from earthmark.pipeline import ingest as ingest_module
from earthmark.pipeline import scan as scan_module
from earthmark.pipeline.ingest import load_ept_index
from earthmark.pipeline.scan import (
    ScanConfig,
    append_scan_state,
    load_known_sites,
    load_scan_state,
    match_known_site,
    plan_scan_grid,
    run_arizona_scan,
)
from earthmark.sources.vectors import VetoLayers
from earthmark.terrain import derive_fixed_metric_stack, measure_candidate_sections
from earthmark.vetoes import VetoDecision

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

RESOLUTION_M = 0.5
TILE_PX = 64
STRIDE_PX = 56


def _polygon_geometry(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }


def _ept_feature(
    name: str,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> dict[str, object]:
    return {
        "type": "Feature",
        "properties": {"name": name},
        "geometry": _polygon_geometry(min_lon, min_lat, max_lon, max_lat),
    }


def _build_ept_index(
    tmp_path: Path,
    filename: str,
    features: Sequence[dict[str, object]],
) -> Any:
    cache_path = tmp_path / filename
    write_json(
        cache_path,
        {"type": "FeatureCollection", "features": list(features)},
    )
    return load_ept_index(cache_path)


def _test_index(tmp_path: Path) -> Any:
    return _build_ept_index(
        tmp_path,
        "_ept_test.geojson",
        [
            _ept_feature("AZ_Test", -111.01, 32.19, -110.80, 32.21),
            _ept_feature("NM_Far", -106.0, 35.0, -105.0, 36.0),
        ],
    )


TEST_BBOX = (-110.9005, 32.2, -110.8995, 32.2002)


def _config(
    tmp_path: Path,
    *,
    critic_backend: str = "mlx",
    known_sites_path: Path | None = None,
    known_match_radius_m: float = 150.0,
    max_tiles: int | None = None,
    max_critic_plates: int = 10,
    coarse_concurrency: int = 4,
) -> ScanConfig:
    return ScanConfig(
        out_dir=tmp_path / "scan_out",
        proposer_checkpoint=tmp_path / "proposer.pt",
        bbox_wgs84=TEST_BBOX,
        ept_project="AZ_Test",
        tile_size=TILE_PX,
        stride_px=STRIDE_PX,
        resolution_m=RESOLUTION_M,
        critic_backend=critic_backend,
        critic_min_prob=0.65,
        max_tiles=max_tiles,
        max_critic_plates=max_critic_plates,
        known_sites_path=known_sites_path,
        known_match_radius_m=known_match_radius_m,
        min_support_pts_m2=1.0,
        max_missing_fraction=0.5,
        tta=True,
        terrain_floor_weight=0.75,
        seed=7,
        coarse_concurrency=coarse_concurrency,
    )


def _ring_dem(size: int = TILE_PX, resolution_m: float = RESOLUTION_M) -> NDArray[np.float64]:
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    radius = np.hypot(yy - center, xx - center) * resolution_m
    return 1000.0 + 0.6 * np.exp(-(((radius - 5.0) / 0.8) ** 2))


def _rust_rasters(dem: NDArray[np.float64], support: NDArray[np.float32]) -> Any:
    return ingest_module._TileRasters(dem=dem, support=support, source_mode="ql1_ept_dfm")


class _FakeProposer:
    def __init__(self) -> None:
        self.calls = 0
        self.last: tuple[bool, bool, float] | None = None

    def predict_boxes(
        self,
        terrain: np.ndarray,
        aerial: np.ndarray | None,
        *,
        resolution_m: float,
        threshold: float,
        tta: bool,
        terrain_floor_weight: float,
    ) -> list[ProposerBox]:
        del terrain_floor_weight
        self.calls += 1
        self.last = (aerial is not None, tta, threshold)
        terrain_array = np.asarray(terrain)
        if float(np.ptp(terrain_array[0])) <= 0.02:
            return []
        size = int(terrain_array.shape[-1])
        center = (size - 1) / 2.0
        return [
            ProposerBox(
                bbox_yx=(16.0, 16.0, 48.0, 48.0),
                center_yx=(center, center),
                radius_m=5.0,
                score=0.9,
                class_name="enclosure",
                area_m2=math.pi * 25.0,
            )
        ]


class _NoopProposer:
    def predict_boxes(
        self,
        terrain: np.ndarray,
        aerial: np.ndarray | None,
        *,
        resolution_m: float,
        threshold: float,
        tta: bool,
        terrain_floor_weight: float,
    ) -> list[ProposerBox]:
        del terrain, aerial, resolution_m, threshold, tta, terrain_floor_weight
        _ = self
        msg = "proposer must not run when every tile is no_data"
        raise AssertionError(msg)


class _FixedBoxProposer:
    def __init__(self, boxes: list[ProposerBox]) -> None:
        self._boxes = boxes

    def predict_boxes(
        self,
        terrain: np.ndarray,
        aerial: np.ndarray | None,
        *,
        resolution_m: float,
        threshold: float,
        tta: bool,
        terrain_floor_weight: float,
    ) -> list[ProposerBox]:
        del terrain, aerial, resolution_m, threshold, tta, terrain_floor_weight
        return list(self._boxes)


def _centered_box() -> ProposerBox:
    return ProposerBox(
        bbox_yx=(16.0, 16.0, 48.0, 48.0),
        center_yx=(31.5, 31.5),
        radius_m=5.0,
        score=0.9,
        class_name="enclosure",
        area_m2=math.pi * 25.0,
    )


def _critic_verdict(prob: float = 0.9) -> CriticVerdict:
    scores = dict.fromkeys(HYPOTHESIS_NAMES, 0.02)
    scores["archaeological_earthwork"] = prob
    return CriticVerdict(
        scores=scores,
        winning_hypothesis="archaeological_earthwork",
        calibrated_arch_prob=prob,
        evidence_observations=[
            "closed circular rim in LRM panel",
            "uniform ground support across the enclosure",
        ],
        falsifying_check="field survey finds no wall or compaction anomaly",
        backend="fake",
    )


class _FakeCritic:
    def __init__(self) -> None:
        self.plates: list[tuple[Path, str]] = []

    def judge_plate(self, plate_path: Path, *, context: str = "") -> CriticVerdict:
        self.plates.append((Path(plate_path), context))
        return _critic_verdict()


def test_critic_context_is_score_and_class_free(tmp_path: Path) -> None:
    plate_path = tmp_path / "plate.png"
    plate_path.write_bytes(b"plate")
    section = measure_candidate_sections(
        _ring_dem(),
        (31.5, 31.5),
        5.0,
        RESOLUTION_M,
    )
    candidate = scan_module._ScanCandidate(
        candidate_id="candidate_scorefree",
        cell_id="cell_scorefree",
        lat=32.0,
        lon=-111.0,
        box=_centered_box(),
        decision=VetoDecision(passed=True, reasons=[], metrics={}),
        section=section,
        plate_path=plate_path,
        input_hashes={},
        support_pts_m2=5.0,
        lrm_max_residual_m=0.1,
        mean_elevation_m=1000.0,
        curvature_std=0.01,
    )
    critic = _FakeCritic()
    scored, outcome = scan_module._score_candidate_with_critic(
        critic,
        candidate,
        min_prob=0.5,
    )
    assert outcome == "accepted"
    assert scored is not None
    context = critic.plates[0][1]
    assert "max_delta_z_m=" in context
    assert "score=" not in context
    assert "class=" not in context


def test_plan_scan_grid_filters_ept_and_project(tmp_path: Path) -> None:
    index = _build_ept_index(
        tmp_path,
        "_ept_grid.geojson",
        [
            _ept_feature("AZ_Alpha", -111.004, 32.196, -110.998, 32.202),
            _ept_feature("AZ_Beta", -111.001, 32.199, -110.995, 32.205),
            _ept_feature("NM_Far", -106.0, 35.0, -105.0, 36.0),
        ],
    )
    bbox = (-111.003, 32.197, -110.999, 32.201)
    cells = plan_scan_grid(
        bbox_wgs84=bbox,
        ept_index=index,
        tile_size=TILE_PX,
        stride_px=STRIDE_PX,
        resolution_m=RESOLUTION_M,
    )
    assert cells
    step_m = STRIDE_PX * RESOLUTION_M
    tile_m = TILE_PX * RESOLUTION_M
    seen: set[str] = set()
    for cell in cells:
        assert cell.cell_id not in seen
        seen.add(cell.cell_id)
        min_x, min_y, max_x, max_y = cell.bounds_32612
        assert max_x - min_x == pytest.approx(tile_m)
        assert max_y - min_y == pytest.approx(tile_m)
        assert min_x == pytest.approx(cell.col * step_m)
        assert min_y == pytest.approx(cell.row * step_m)
        assert cell.ept_urls == tuple(sorted(cell.ept_urls))
        assert cell.ept_urls
        assert all("NM_Far" not in url for url in cell.ept_urls)
        lon_min, lat_min, lon_max, lat_max = cell.bounds_wgs84
        assert lon_min < lon_max
        assert lat_min < lat_max
    assert any(len(cell.ept_urls) == 2 for cell in cells)

    alpha_cells = plan_scan_grid(
        bbox_wgs84=bbox,
        ept_index=index,
        ept_project="AZ_Alpha",
        tile_size=TILE_PX,
        stride_px=STRIDE_PX,
        resolution_m=RESOLUTION_M,
    )
    assert alpha_cells
    assert all(len(cell.ept_urls) == 1 for cell in alpha_cells)
    assert all("AZ_Alpha" in cell.ept_urls[0] for cell in alpha_cells)

    beta_cells = plan_scan_grid(
        bbox_wgs84=None,
        ept_index=index,
        ept_project="AZ_Beta",
        tile_size=TILE_PX,
        stride_px=STRIDE_PX,
        resolution_m=RESOLUTION_M,
    )
    assert beta_cells
    assert all(len(cell.ept_urls) == 1 for cell in beta_cells)
    assert all("AZ_Beta" in cell.ept_urls[0] for cell in beta_cells)
    beta_min_lon = min(cell.bounds_wgs84[0] for cell in beta_cells)
    assert beta_min_lon == pytest.approx(-111.001, abs=0.002)

    assert (
        plan_scan_grid(
            bbox_wgs84=bbox,
            ept_index=index,
            ept_project="NO_SUCH_PROJECT",
            tile_size=TILE_PX,
            stride_px=STRIDE_PX,
            resolution_m=RESOLUTION_M,
        )
        == []
    )


def test_state_helpers_roundtrip_and_validate(tmp_path: Path) -> None:
    state_path = tmp_path / "scan_state.jsonl"
    assert load_scan_state(state_path) == {}
    append_scan_state(state_path, {"cell_id": "r000001_c000001", "status": "empty"})
    append_scan_state(
        state_path,
        {"cell_id": "r000001_c000002", "status": "coarse_hit", "coarse_max_prob": 0.8},
    )
    state = load_scan_state(state_path)
    assert set(state) == {"r000001_c000001", "r000001_c000002"}
    assert state["r000001_c000002"]["status"] == "coarse_hit"
    assert state["r000001_c000002"]["coarse_max_prob"] == 0.8
    with pytest.raises(ValueError, match="status must be one of"):
        append_scan_state(state_path, {"cell_id": "x", "status": "bogus"})


async def test_resume_skips_recorded_cells_and_processes_new_cells(tmp_path: Path) -> None:
    index = _test_index(tmp_path)
    config = _config(tmp_path, critic_backend="none", max_tiles=1)
    calls: list[tuple[float, float, float, float]] = []

    async def fake_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        await anyio.lowlevel.checkpoint()
        del ept_urls
        bounds = cast("tuple[float, float, float, float]", kwargs["bounds"])
        calls.append(bounds)
        zeros = np.zeros((TILE_PX, TILE_PX), dtype=np.float64)
        support = np.zeros((TILE_PX, TILE_PX), dtype=np.float32)
        return _rust_rasters(zeros, support)

    def fake_proposer_factory(*, with_aerial: bool) -> _NoopProposer:
        del with_aerial
        return _NoopProposer()

    planned = plan_scan_grid(
        bbox_wgs84=config.bbox_wgs84,
        ept_index=index,
        ept_project=config.ept_project,
        tile_size=config.tile_size,
        stride_px=config.stride_px,
        resolution_m=config.resolution_m,
    )
    assert len(planned) >= 3

    await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    state_path = config.out_dir / "scan_state.jsonl"
    state_after_first = load_scan_state(state_path)
    assert len(calls) == 1
    assert len(state_after_first) == 1
    first_entry = next(iter(state_after_first.values()))
    assert first_entry["status"] == "no_data"

    await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    state_after_second = load_scan_state(state_path)
    assert len(calls) == 2
    assert calls[1] != calls[0]
    assert len(state_after_second) == 2
    assert set(state_after_second) > set(state_after_first)
    assert all(entry["status"] == "no_data" for entry in state_after_second.values())


def test_scan_config_rejects_bad_coarse_concurrency(tmp_path: Path) -> None:
    config = _config(tmp_path, coarse_concurrency=0)
    with pytest.raises(ValueError, match="coarse_concurrency must be at least 1"):
        scan_module._validate_config(config)
    assert scan_module.SCAN_NAIP_TIMEOUT_S == 20.0


async def test_coarse_concurrency_prefetch_isolates_dirs_and_orders_state(
    tmp_path: Path,
) -> None:
    index = _test_index(tmp_path)
    base_config = _config(
        tmp_path,
        critic_backend="none",
        max_tiles=6,
        coarse_concurrency=2,
    )
    config = replace(
        base_config,
        bbox_wgs84=(-110.902, 32.198, -110.890, 32.202),
    )
    planned = plan_scan_grid(
        bbox_wgs84=config.bbox_wgs84,
        ept_index=index,
        ept_project=config.ept_project,
        tile_size=config.tile_size,
        stride_px=config.stride_px,
        resolution_m=config.resolution_m,
    )
    assert len(planned) >= 6
    expected = planned[:6]
    active_names: set[str] = set()
    work_dirs: list[Path] = []
    max_active = 0
    call_count = 0

    async def fake_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        nonlocal call_count, max_active
        del ept_urls
        cell_dir = cast("Path", kwargs["work_dir"])
        work_dirs.append(cell_dir)
        assert cell_dir.parent == config.out_dir / "_raw_cache"
        marker = cell_dir / "ept_0_dfm.tif"
        cell_dir.mkdir(parents=True, exist_ok=True)
        assert not marker.exists()
        marker.write_text(cell_dir.name, encoding="utf-8")
        active_names.add(cell_dir.name)
        max_active = max(max_active, len(active_names))
        call_count += 1
        await anyio.sleep(0.08 if call_count == 1 else 0.01)
        assert marker.read_text(encoding="utf-8") == cell_dir.name
        active_names.discard(cell_dir.name)
        zeros = np.zeros((TILE_PX, TILE_PX), dtype=np.float64)
        support = np.zeros((TILE_PX, TILE_PX), dtype=np.float32)
        return _rust_rasters(zeros, support)

    def fake_proposer_factory(*, with_aerial: bool) -> _NoopProposer:
        del with_aerial
        return _NoopProposer()

    payload = await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    assert max_active == 2
    assert call_count == 6
    assert len(work_dirs) == 6
    assert len({path.name for path in work_dirs}) == 6
    assert {path.name for path in work_dirs} == {cell.cell_id for cell in expected}
    for cell in expected:
        assert not (config.out_dir / "_raw_cache" / cell.cell_id).exists()
    raw_cache = config.out_dir / "_raw_cache"
    assert not raw_cache.exists() or not list(raw_cache.iterdir())

    state_path = config.out_dir / "scan_state.jsonl"
    state = load_scan_state(state_path)
    assert list(state) == [cell.cell_id for cell in expected]
    assert all(entry["status"] == "no_data" for entry in state.values())
    summary = cast("dict[str, Any]", payload["summary"])
    assert summary["status_counts"]["no_data"] == 6


async def test_coarse_temp_dir_cleaned_on_fetch_error(tmp_path: Path) -> None:
    index = _test_index(tmp_path)
    config = _config(
        tmp_path,
        critic_backend="none",
        max_tiles=1,
        coarse_concurrency=2,
    )

    async def failing_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        del ept_urls
        cell_dir = cast("Path", kwargs["work_dir"])
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "partial.tif").write_text("partial", encoding="utf-8")
        await anyio.lowlevel.checkpoint()
        msg = "simulated EPT failure"
        raise RuntimeError(msg)

    def fake_proposer_factory(*, with_aerial: bool) -> _NoopProposer:
        del with_aerial
        return _NoopProposer()

    payload = await run_arizona_scan(
        config,
        fetch_tile_fn=failing_fetch,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    state = load_scan_state(config.out_dir / "scan_state.jsonl")
    assert len(state) == 1
    entry = next(iter(state.values()))
    assert entry["status"] == "error"
    assert "simulated EPT failure" in str(entry["error"])
    raw_cache = config.out_dir / "_raw_cache"
    assert not raw_cache.exists() or not list(raw_cache.iterdir())
    summary = cast("dict[str, Any]", payload["summary"])
    assert summary["status_counts"]["error"] == 1


async def test_full_coarse_to_fine_pipeline_outputs(tmp_path: Path) -> None:
    index = _test_index(tmp_path)
    config = _config(tmp_path, critic_backend="mlx")
    calls = 0
    naip_calls: list[tuple[tuple[float, float, float, float], int, int]] = []
    vector_calls: list[tuple[tuple[float, float, float, float], Path, str]] = []
    created_proposers: list[tuple[bool, _FakeProposer]] = []
    critic_factory_calls = 0
    fake_critic = _FakeCritic()

    async def fake_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        nonlocal calls
        await anyio.lowlevel.checkpoint()
        del ept_urls, kwargs
        calls += 1
        support = np.full((TILE_PX, TILE_PX), 5.0, dtype=np.float32)
        if calls == 1:
            return _rust_rasters(_ring_dem(), support)
        return _rust_rasters(np.full((TILE_PX, TILE_PX), 1000.0, dtype=np.float64), support)

    def fake_proposer_factory(*, with_aerial: bool) -> _FakeProposer:
        proposer = _FakeProposer()
        created_proposers.append((with_aerial, proposer))
        return proposer

    async def fake_naip(bounds: tuple[float, float, float, float], **kwargs: Any) -> np.ndarray:
        await anyio.lowlevel.checkpoint()
        width = int(cast("int", kwargs["width"]))
        height = int(cast("int", kwargs["height"]))
        naip_calls.append((bounds, width, height))
        return np.full((4, height, width), 0.5, dtype=np.float32)

    async def fake_vectors(
        bbox: tuple[float, float, float, float],
        vectors_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        await anyio.lowlevel.checkpoint()
        vector_calls.append((bbox, vectors_dir, site_id))
        return True

    def fake_critic_factory() -> _FakeCritic:
        nonlocal critic_factory_calls
        critic_factory_calls += 1
        return fake_critic

    payload = await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        fetch_naip_fn=fake_naip,
        fetch_vectors_fn=fake_vectors,
        critic_factory=fake_critic_factory,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )

    planned = plan_scan_grid(
        bbox_wgs84=config.bbox_wgs84,
        ept_index=index,
        ept_project=config.ept_project,
        tile_size=config.tile_size,
        stride_px=config.stride_px,
        resolution_m=config.resolution_m,
    )
    assert len(planned) >= 2
    assert calls == len(planned)

    out_dir = config.out_dir
    state = load_scan_state(out_dir / "scan_state.jsonl")
    assert len(state) == len(planned)
    hit_cells = [cell_id for cell_id, entry in state.items() if entry["status"] == "coarse_hit"]
    empty_cells = [cell_id for cell_id, entry in state.items() if entry["status"] == "empty"]
    assert len(hit_cells) == 1
    assert len(empty_cells) == len(planned) - 1

    hits_root = out_dir / "hits"
    hit_dirs = [path for path in hits_root.iterdir() if path.is_dir()]
    assert [path.name for path in hit_dirs] == hit_cells
    hit_dir = hits_root / hit_cells[0]
    for name in ("dem.npy", "support.npy", "terrain.npy", "meta.json"):
        assert (hit_dir / name).is_file()
    meta = cast("dict[str, Any]", read_json(hit_dir / "meta.json"))
    assert meta["cell_id"] == hit_cells[0]
    assert len(meta["ept_urls"]) == 1
    for empty_cell in empty_cells:
        assert not (hits_root / empty_cell).exists()

    assert len(created_proposers) == 2
    coarse_with_aerial, coarse_proposer = created_proposers[0]
    fine_with_aerial, fine_proposer = created_proposers[1]
    assert coarse_with_aerial is False
    assert fine_with_aerial is True
    assert coarse_proposer.last == (False, False, 0.25)
    assert fine_proposer.last == (True, True, 0.25)
    assert len(naip_calls) == 1
    assert naip_calls[0][1:] == (TILE_PX, TILE_PX)
    assert len(vector_calls) == 1
    assert vector_calls[0][2] == hit_cells[0]
    assert critic_factory_calls == 1
    assert len(fake_critic.plates) == 1
    critic_context = fake_critic.plates[0][1]
    assert "max_delta_z_m=" in critic_context
    assert "score=" not in critic_context
    assert "class=" not in critic_context

    summary = cast("dict[str, Any]", payload["summary"])
    assert summary["n_coarse_hits"] == 1
    assert summary["n_veto_passed"] == 1
    assert summary["n_critic_judged"] == 1
    assert summary["n_critic_failures"] == 0
    assert summary["n_novel_candidates"] == 1
    assert summary["n_known_confirmations"] == 0
    assert summary["redacted_restricted_matches"] == 0
    assert summary["n_evidence_records"] == 1
    assert summary["status_counts"]["coarse_hit"] == 1
    assert summary["status_counts"]["empty"] == len(planned) - 1

    novel_rows = cast("list[dict[str, Any]]", payload["novel_candidates"])
    assert len(novel_rows) == 1
    row = novel_rows[0]
    assert row["combined_score"] == pytest.approx(0.9 * 0.9)
    assert row["proposer_score"] == pytest.approx(0.9)
    assert row["critic_arch_prob"] == pytest.approx(0.9)
    assert row["winning_hypothesis"] == "archaeological_earthwork"
    assert row["evidence"] == [
        "closed circular rim in LRM panel",
        "uniform ground support across the enclosure",
    ]
    candidate_id = str(row["candidate_id"])
    assert row["plate"] == f"plates/{candidate_id}.png"
    assert (out_dir / "plates" / f"{candidate_id}.png").is_file()

    ledger = EvidenceLedger(out_dir / "evidence.jsonl")
    records = ledger.read_all(verify=True)
    assert len(records) == 1
    assert records[0].candidate_id == candidate_id
    assert records[0].sensitivity == "public"
    assert records[0].proposer_score == pytest.approx(0.9)
    assert records[0].critic_verdict is not None
    assert set(records[0].input_hashes) == {"dem", "terrain", "support", "aerial"}

    discoveries = cast("dict[str, Any]", read_json(out_dir / "discoveries.json"))
    assert discoveries["schema"] == "earthmark.arizona_scan.v1"
    assert discoveries["redacted_restricted_matches"] == 0
    assert len(discoveries["novel_candidates"]) == 1
    assert discoveries["known_confirmations"] == []

    geojson = cast("dict[str, Any]", read_json(out_dir / "discoveries.geojson"))
    assert geojson["type"] == "FeatureCollection"
    features = cast("list[dict[str, Any]]", geojson["features"])
    assert len(features) == 1
    coords = cast("list[float]", features[0]["geometry"]["coordinates"])
    assert coords == [row["lon"], row["lat"]]
    assert features[0]["properties"]["combined_score"] == pytest.approx(0.81)

    report = (out_dir / "report.html").read_text(encoding="utf-8")
    assert candidate_id in report
    assert f"plates/{candidate_id}.png" in report
    assert "OpenStreetMap" in report
    assert "0.810" in report
    assert "closed circular rim in LRM panel" in report
    assert "field survey finds no wall" in report


@pytest.mark.parametrize(
    ("half_void", "expected_vector_calls", "expected_candidates"),
    [(True, 0, 0), (False, 1, 1)],
)
async def test_fine_stage_support_void_skips_overpass(
    tmp_path: Path,
    half_void: bool,
    expected_vector_calls: int,
    expected_candidates: int,
) -> None:
    config = _config(tmp_path, critic_backend="none")
    out_dir = config.out_dir
    cell = scan_module.ScanCell(
        cell_id="cell_support_void",
        row=0,
        col=0,
        bounds_32612=(0.0, 0.0, TILE_PX * RESOLUTION_M, TILE_PX * RESOLUTION_M),
        bounds_wgs84=(-111.0, 32.0, -110.99, 32.01),
        ept_urls=("https://example.test/ept",),
    )
    dem = _ring_dem()
    support = np.full((TILE_PX, TILE_PX), 5.0, dtype=np.float64)
    if half_void:
        support[:, : TILE_PX // 2] = 0.0
    terrain = derive_fixed_metric_stack(dem, RESOLUTION_M, support_pts_m2=support)
    hit_dir = out_dir / "hits" / cell.cell_id
    hit_dir.mkdir(parents=True, exist_ok=True)
    np.save(hit_dir / "dem.npy", dem.astype(np.float32))
    np.save(hit_dir / "support.npy", support.astype(np.float32))
    np.save(hit_dir / "terrain.npy", terrain)
    vector_calls = 0

    async def fake_naip(bounds: tuple[float, float, float, float], **kwargs: Any) -> np.ndarray:
        await anyio.lowlevel.checkpoint()
        del bounds
        width = int(cast("int", kwargs["width"]))
        height = int(cast("int", kwargs["height"]))
        return np.full((4, height, width), 0.5, dtype=np.float32)

    async def fake_vectors(
        bbox: tuple[float, float, float, float],
        vectors_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        nonlocal vector_calls
        await anyio.lowlevel.checkpoint()
        del bbox, site_id
        vector_calls += 1
        for name in ingest_module.VETO_LAYER_NAMES:
            write_json(
                vectors_dir / f"{name}.geojson",
                {"type": "FeatureCollection", "features": []},
            )
        return True

    candidates = await scan_module._scan_fine_cell(
        config=config,
        cell=cell,
        out_dir=out_dir,
        proposer=_FixedBoxProposer([_centered_box()]),
        fetch_naip_fn=fake_naip,
        fetch_vectors_fn=fake_vectors,
    )
    assert vector_calls == expected_vector_calls
    assert len(candidates) == expected_candidates


async def test_fetch_scan_vectors_reuses_existing_layers_without_fetch(tmp_path: Path) -> None:
    config = _config(tmp_path, critic_backend="none")
    cell = scan_module.ScanCell(
        cell_id="cell_cached_vectors",
        row=0,
        col=0,
        bounds_32612=(0.0, 0.0, TILE_PX * RESOLUTION_M, TILE_PX * RESOLUTION_M),
        bounds_wgs84=(-111.0, 32.0, -110.99, 32.01),
        ept_urls=("https://example.test/ept",),
    )
    vectors_dir = config.out_dir / "vectors" / cell.cell_id
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for name in ingest_module.VETO_LAYER_NAMES:
        write_json(vectors_dir / f"{name}.geojson", {"type": "FeatureCollection", "features": []})
    fetch_calls = 0

    async def fail_fetch(
        bbox: tuple[float, float, float, float],
        target_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        nonlocal fetch_calls
        await anyio.lowlevel.checkpoint()
        del bbox, target_dir, site_id
        fetch_calls += 1
        msg = "existing local vectors must be reused"
        raise AssertionError(msg)

    result_dir, layers = await scan_module._fetch_scan_vectors(
        config=config,
        cell=cell,
        out_dir=config.out_dir,
        fetch_vectors_fn=fail_fetch,
    )
    assert fetch_calls == 0
    assert result_dir == vectors_dir
    assert layers is not None


async def test_fetch_scan_vectors_fetches_when_a_layer_file_is_missing(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, critic_backend="none")
    cell = scan_module.ScanCell(
        cell_id="cell_partial_vectors",
        row=0,
        col=0,
        bounds_32612=(0.0, 0.0, TILE_PX * RESOLUTION_M, TILE_PX * RESOLUTION_M),
        bounds_wgs84=(-111.0, 32.0, -110.99, 32.01),
        ept_urls=("https://example.test/ept",),
    )
    vectors_dir = config.out_dir / "vectors" / cell.cell_id
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for name in ingest_module.VETO_LAYER_NAMES[:-1]:
        write_json(vectors_dir / f"{name}.geojson", {"type": "FeatureCollection", "features": []})
    fetch_calls = 0

    async def fake_fetch(
        bbox: tuple[float, float, float, float],
        target_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        nonlocal fetch_calls
        await anyio.lowlevel.checkpoint()
        del bbox, site_id
        fetch_calls += 1
        for name in ingest_module.VETO_LAYER_NAMES:
            write_json(
                target_dir / f"{name}.geojson",
                {"type": "FeatureCollection", "features": []},
            )
        return True

    _result_dir, layers = await scan_module._fetch_scan_vectors(
        config=config,
        cell=cell,
        out_dir=config.out_dir,
        fetch_vectors_fn=fake_fetch,
    )
    assert fetch_calls == 1
    assert layers is not None


async def test_scan_fine_cell_reuses_provided_corridor_vectors(tmp_path: Path) -> None:
    config = _config(tmp_path, critic_backend="none")
    out_dir = config.out_dir
    cell = scan_module.ScanCell(
        cell_id="cell_corridor_reuse",
        row=0,
        col=0,
        bounds_32612=(0.0, 0.0, TILE_PX * RESOLUTION_M, TILE_PX * RESOLUTION_M),
        bounds_wgs84=(-111.0, 32.0, -110.99, 32.01),
        ept_urls=("https://example.test/ept",),
    )
    dem = _ring_dem()
    support = np.full((TILE_PX, TILE_PX), 5.0, dtype=np.float64)
    terrain = derive_fixed_metric_stack(dem, RESOLUTION_M, support_pts_m2=support)
    hit_dir = out_dir / "hits" / cell.cell_id
    hit_dir.mkdir(parents=True, exist_ok=True)
    np.save(hit_dir / "dem.npy", dem.astype(np.float32))
    np.save(hit_dir / "support.npy", support.astype(np.float32))
    np.save(hit_dir / "terrain.npy", terrain)
    corridor_dir = out_dir / "_corridor_vectors"
    corridor_dir.mkdir(parents=True, exist_ok=True)
    fetch_calls = 0

    async def fake_naip(bounds: tuple[float, float, float, float], **kwargs: Any) -> np.ndarray:
        await anyio.lowlevel.checkpoint()
        del bounds
        width = int(cast("int", kwargs["width"]))
        height = int(cast("int", kwargs["height"]))
        return np.full((4, height, width), 0.5, dtype=np.float32)

    async def fail_fetch(
        bbox: tuple[float, float, float, float],
        vectors_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        nonlocal fetch_calls
        await anyio.lowlevel.checkpoint()
        del bbox, vectors_dir, site_id
        fetch_calls += 1
        msg = "corridor vectors must be reused for every fine cell"
        raise AssertionError(msg)

    candidates = await scan_module._scan_fine_cell(
        config=config,
        cell=cell,
        out_dir=out_dir,
        proposer=_FixedBoxProposer([_centered_box()]),
        fetch_naip_fn=fake_naip,
        fetch_vectors_fn=fail_fetch,
        corridor_vectors=(corridor_dir, VetoLayers()),
    )
    assert fetch_calls == 0
    assert len(candidates) == 1


async def test_run_fine_stage_prefetches_corridor_vectors_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path, critic_backend="none")
    out_dir = config.out_dir
    cells = [
        scan_module.ScanCell(
            cell_id=f"cell_corridor_{index}",
            row=0,
            col=index,
            bounds_32612=(0.0, 0.0, TILE_PX * RESOLUTION_M, TILE_PX * RESOLUTION_M),
            bounds_wgs84=(-111.0, 32.0, -110.99, 32.01),
            ept_urls=("https://example.test/ept",),
        )
        for index in range(2)
    ]
    dem = _ring_dem()
    support = np.full((TILE_PX, TILE_PX), 5.0, dtype=np.float64)
    terrain = derive_fixed_metric_stack(dem, RESOLUTION_M, support_pts_m2=support)
    for cell in cells:
        hit_dir = out_dir / "hits" / cell.cell_id
        hit_dir.mkdir(parents=True, exist_ok=True)
        np.save(hit_dir / "dem.npy", dem.astype(np.float32))
        np.save(hit_dir / "support.npy", support.astype(np.float32))
        np.save(hit_dir / "terrain.npy", terrain)
    prefetch_calls: list[tuple[tuple[float, float, float, float], Path, str, float]] = []

    async def fake_overpass(
        bbox: tuple[float, float, float, float],
        vectors_dir: Path,
        *,
        site_id: str,
        timeout_s: float = 30.0,
    ) -> bool:
        await anyio.lowlevel.checkpoint()
        prefetch_calls.append((bbox, vectors_dir, site_id, timeout_s))
        for name in ingest_module.VETO_LAYER_NAMES:
            write_json(
                vectors_dir / f"{name}.geojson",
                {"type": "FeatureCollection", "features": []},
            )
        return True

    async def fake_naip(bounds: tuple[float, float, float, float], **kwargs: Any) -> np.ndarray:
        await anyio.lowlevel.checkpoint()
        del bounds
        width = int(cast("int", kwargs["width"]))
        height = int(cast("int", kwargs["height"]))
        return np.full((4, height, width), 0.5, dtype=np.float32)

    def proposer_factory(*, with_aerial: bool) -> _FixedBoxProposer:
        del with_aerial
        return _FixedBoxProposer([_centered_box()])

    monkeypatch.setattr(scan_module, "fetch_overpass_vectors", fake_overpass)
    hit_entries = [{"cell_id": cell.cell_id, "status": "coarse_hit"} for cell in cells]
    cells_by_id = {cell.cell_id: cell for cell in cells}

    for _ in range(2):
        candidates = await scan_module._run_fine_stage(
            config=config,
            hit_entries=hit_entries,
            cells_by_id=cells_by_id,
            out_dir=out_dir,
            proposer_factory=proposer_factory,
            fetch_naip_fn=fake_naip,
            fetch_vectors_fn=scan_module.fetch_overpass_vectors,
        )
        assert len(candidates) == 2

    assert len(prefetch_calls) == 1
    bbox, vectors_dir, site_id, timeout_s = prefetch_calls[0]
    assert bbox == TEST_BBOX
    assert vectors_dir == out_dir / "_corridor_vectors"
    assert site_id == f"{out_dir.name}_corridor"
    assert timeout_s == 25.0
    marker = read_json(out_dir / "_corridor_vectors" / "_complete.json")
    assert marker == {"hit": True}


async def test_restricted_known_site_matches_redacted_from_all_outputs(tmp_path: Path) -> None:
    index = _test_index(tmp_path)
    planned = plan_scan_grid(
        bbox_wgs84=TEST_BBOX,
        ept_index=index,
        ept_project="AZ_Test",
        tile_size=TILE_PX,
        stride_px=STRIDE_PX,
        resolution_m=RESOLUTION_M,
    )
    first_cell = planned[0]
    min_x, _min_y, _max_x, max_y = first_cell.bounds_32612
    to_wgs84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    candidate_lon, candidate_lat = to_wgs84.transform(
        min_x + 0.5 * (TILE_PX - 1) * RESOLUTION_M,
        max_y - 0.5 * (TILE_PX - 1) * RESOLUTION_M,
    )
    restricted_name = "SECRET_RESTRICTED_SITE_ALPHA"
    known_sites_path = tmp_path / "known_sites.json"
    write_json(
        known_sites_path,
        [
            {
                "name": restricted_name,
                "lat": float(candidate_lat),
                "lon": float(candidate_lon),
                "sensitivity": "restricted",
            }
        ],
    )
    config = _config(
        tmp_path,
        critic_backend="mlx",
        known_sites_path=known_sites_path,
        known_match_radius_m=150.0,
    )
    calls = 0

    async def fake_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        nonlocal calls
        await anyio.lowlevel.checkpoint()
        del ept_urls, kwargs
        calls += 1
        support = np.full((TILE_PX, TILE_PX), 5.0, dtype=np.float32)
        if calls == 1:
            return _rust_rasters(_ring_dem(), support)
        return _rust_rasters(np.full((TILE_PX, TILE_PX), 1000.0, dtype=np.float64), support)

    def fake_proposer_factory(*, with_aerial: bool) -> _FakeProposer:
        del with_aerial
        return _FakeProposer()

    async def fake_naip(bounds: tuple[float, float, float, float], **kwargs: Any) -> np.ndarray:
        await anyio.lowlevel.checkpoint()
        del bounds
        width = int(cast("int", kwargs["width"]))
        height = int(cast("int", kwargs["height"]))
        return np.full((4, height, width), 0.5, dtype=np.float32)

    async def fake_vectors(
        bbox: tuple[float, float, float, float],
        vectors_dir: Path,
        *,
        site_id: str,
    ) -> bool:
        await anyio.lowlevel.checkpoint()
        del bbox, vectors_dir, site_id
        return True

    payload = await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        fetch_naip_fn=fake_naip,
        fetch_vectors_fn=fake_vectors,
        critic_factory=_FakeCritic,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    assert payload["redacted_restricted_matches"] == 1
    assert payload["novel_candidates"] == []
    assert payload["known_confirmations"] == []
    summary = cast("dict[str, Any]", payload["summary"])
    assert summary["n_veto_passed"] == 1
    assert summary["n_novel_candidates"] == 0
    assert summary["redacted_restricted_matches"] == 1
    assert summary["n_evidence_records"] == 0

    match = match_known_site(
        float(candidate_lat),
        float(candidate_lon),
        load_known_sites(known_sites_path),
        150.0,
    )
    assert match.is_known_site is True
    assert match.matched_known_name == "restricted_site"
    assert match.matched_sensitivity == "restricted"

    out_dir = config.out_dir
    geojson = cast("dict[str, Any]", read_json(out_dir / "discoveries.geojson"))
    assert geojson["features"] == []
    leaked_coord_strings = {
        f"{candidate_lat:.6f}",
        f"{candidate_lon:.6f}",
        str(round(float(candidate_lat), 6)),
        str(round(float(candidate_lon), 6)),
    }
    output_files = [
        out_dir / "discoveries.json",
        out_dir / "discoveries.geojson",
        out_dir / "report.html",
    ]
    evidence_path = out_dir / "evidence.jsonl"
    if evidence_path.is_file():
        output_files.append(evidence_path)
    for path in output_files:
        text = path.read_text(encoding="utf-8")
        assert restricted_name not in text
        assert 'restricted_site"' not in text
        for coord_text in leaked_coord_strings:
            assert coord_text not in text, f"{coord_text} leaked into {path.name}"
    assert "1 restricted known-site matches were redacted" in (out_dir / "report.html").read_text(
        encoding="utf-8"
    )


async def test_low_support_and_nan_tiles_logged_no_data(tmp_path: Path) -> None:
    index = _test_index(tmp_path)
    config = _config(tmp_path, critic_backend="none", max_tiles=4)
    calls = 0

    async def fake_fetch(ept_urls: Sequence[str], **kwargs: Any) -> Any:
        nonlocal calls
        await anyio.lowlevel.checkpoint()
        del ept_urls, kwargs
        calls += 1
        shape = (TILE_PX, TILE_PX)
        if calls == 1:
            return _rust_rasters(
                np.full(shape, 1000.0, dtype=np.float64),
                np.zeros(shape, dtype=np.float32),
            )
        if calls == 2:
            return _rust_rasters(
                np.full(shape, np.nan, dtype=np.float64),
                np.full(shape, 5.0, dtype=np.float32),
            )
        if calls == 3:
            dem = np.full(shape, 1000.0, dtype=np.float64)
            dem[: int(TILE_PX * 0.8), :] = np.nan
            return _rust_rasters(dem, np.full(shape, 5.0, dtype=np.float32))
        return _rust_rasters(
            np.full(shape, 1000.0, dtype=np.float64),
            np.full(shape, np.nan, dtype=np.float32),
        )

    def fake_proposer_factory(*, with_aerial: bool) -> _NoopProposer:
        del with_aerial
        return _NoopProposer()

    payload = await run_arizona_scan(
        config,
        fetch_tile_fn=fake_fetch,
        proposer_factory=fake_proposer_factory,
        ept_index=index,
    )
    state = load_scan_state(config.out_dir / "scan_state.jsonl")
    assert len(state) == 4
    assert all(entry["status"] == "no_data" for entry in state.values())
    reasons = {entry.get("reason") for entry in state.values()}
    assert reasons == {"low_support", "missing_fraction"}
    hits_root = config.out_dir / "hits"
    assert not hits_root.exists() or not list(hits_root.iterdir())
    summary = cast("dict[str, Any]", payload["summary"])
    assert summary["status_counts"]["no_data"] == 4
    assert summary["n_coarse_hits"] == 0
    assert summary["n_novel_candidates"] == 0
    assert (config.out_dir / "discoveries.json").is_file()
    assert (config.out_dir / "report.html").is_file()


def test_cli_scan_help_lists_all_flags() -> None:
    """Scan CLI help exposes every scan configuration option."""
    runner = CliRunner()
    result = runner.invoke(app, ["scan", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    for option in (
        "--out",
        "--checkpoint",
        "--ept-project",
        "--bbox",
        "--backbone",
        "--aerial-backbone",
        "--hidden-dim",
        "--tile-size",
        "--stride-px",
        "--resolution-m",
        "--coarse-threshold",
        "--fine-threshold",
        "--critic-backend",
        "--critic-model",
        "--critic-adapter",
        "--critic-min-prob",
        "--max-tiles",
        "--max-critic-plates",
        "--known-sites-path",
        "--known-match-radius-m",
        "--ept-cache-path",
        "--device",
        "--tta",
        "--no-tta",
        "--terrain-floor-weight",
    ):
        assert option in result.output, f"missing option {option}"


def test_cli_ingest_sw_help_lists_known_site_flags() -> None:
    """ingest-sw CLI help exposes expanded known-site and hard-negative flags."""
    runner = CliRunner()
    result = runner.invoke(app, ["ingest-sw", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    for option in (
        "--include-known-sites",
        "--no-include-known-sites",
        "--known-sites-path",
        "--max-hard-neg-buildings",
    ):
        assert option in result.output, f"missing option {option}"


def test_cli_scan_validates_inputs(tmp_path: Path) -> None:
    """Scan CLI rejects missing checkpoints, absent area filters, bad bboxes, and bad thresholds."""
    runner = CliRunner()
    out = tmp_path / "scan_out"
    checkpoint = tmp_path / "proposer.pt"
    missing = runner.invoke(
        app,
        ["scan", "--out", str(out), "--checkpoint", str(checkpoint), "--bbox", "0,0,1,1"],
    )
    assert missing.exit_code == 2
    assert "--checkpoint file not found" in missing.output

    checkpoint.write_bytes(b"checkpoint")
    no_area = runner.invoke(
        app,
        ["scan", "--out", str(out), "--checkpoint", str(checkpoint)],
    )
    assert no_area.exit_code == 2
    assert "--ept-project or --bbox" in no_area.output

    bad_bbox = runner.invoke(
        app,
        ["scan", "--out", str(out), "--checkpoint", str(checkpoint), "--bbox", "1,0,0,1"],
    )
    assert bad_bbox.exit_code == 2
    assert "min_lon < max_lon" in bad_bbox.output

    malformed_bbox = runner.invoke(
        app,
        ["scan", "--out", str(out), "--checkpoint", str(checkpoint), "--bbox", "0,0,1"],
    )
    assert malformed_bbox.exit_code == 2
    assert "--bbox must be" in malformed_bbox.output

    bad_threshold = runner.invoke(
        app,
        [
            "scan",
            "--out",
            str(out),
            "--checkpoint",
            str(checkpoint),
            "--bbox",
            "0,0,1,1",
            "--coarse-threshold",
            "1.5",
        ],
    )
    assert bad_threshold.exit_code == 2
    assert "--coarse-threshold must lie in [0, 1]" in bad_threshold.output

    bad_backend = runner.invoke(
        app,
        [
            "scan",
            "--out",
            str(out),
            "--checkpoint",
            str(checkpoint),
            "--bbox",
            "0,0,1,1",
            "--critic-backend",
            "bogus",
        ],
    )
    assert bad_backend.exit_code == 2
    assert "unsupported --critic-backend" in bad_backend.output


def test_cli_ingest_sw_rejects_negative_hard_neg_cap() -> None:
    """ingest-sw CLI rejects a negative --max-hard-neg-buildings value."""
    runner = CliRunner()
    result = runner.invoke(app, ["ingest-sw", "--max-hard-neg-buildings", "-1"])
    assert result.exit_code == 2
    assert "--max-hard-neg-buildings must be non-negative" in result.output


def test_match_known_site_public_restricted_and_geojson_loading(tmp_path: Path) -> None:
    sites_path = tmp_path / "known_sites.json"
    write_json(
        sites_path,
        [
            {"name": "Public Site", "lat": 32.0, "lon": -111.0, "sensitivity": "public"},
            {"name": "Secret Site", "lat": 32.1, "lon": -111.1, "sensitivity": "restricted"},
            {"name": "Default Site", "lat": 32.2, "lon": -111.2},
        ],
    )
    sites = load_known_sites(sites_path)
    assert len(sites) == 3
    assert [site.sensitivity for site in sites] == ["public", "restricted", "restricted"]

    public_match = match_known_site(32.0005, -111.0005, sites, 150.0)
    assert public_match.is_known_site is True
    assert public_match.matched_known_name == "Public Site"
    assert public_match.matched_sensitivity == "public"

    restricted_match = match_known_site(32.1005, -111.1005, sites, 150.0)
    assert restricted_match.is_known_site is True
    assert restricted_match.matched_known_name == "restricted_site"
    assert restricted_match.matched_sensitivity == "restricted"
    assert "Secret Site" not in repr(restricted_match)

    default_match = match_known_site(32.2005, -111.2005, sites, 150.0)
    assert default_match.matched_known_name == "restricted_site"

    miss = match_known_site(33.0, -112.0, sites, 150.0)
    assert miss.is_known_site is False
    assert miss.matched_known_name is None
    assert miss.matched_sensitivity is None

    geojson_path = tmp_path / "known_sites.geojson"
    write_json(
        geojson_path,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "Geo Site", "sensitivity": "public"},
                    "geometry": {"type": "Point", "coordinates": [-110.5, 31.5]},
                }
            ],
        },
    )
    geo_sites = load_known_sites(geojson_path)
    assert len(geo_sites) == 1
    assert geo_sites[0].name == "Geo Site"
    assert geo_sites[0].lat == pytest.approx(31.5)
    assert geo_sites[0].lon == pytest.approx(-110.5)


class _FakeTorchModel:
    def __init__(self) -> None:
        self.to_calls = 0
        self.eval_calls = 0

    def to(self, device: torch.device) -> _FakeTorchModel:
        del device
        self.to_calls += 1
        return self

    def eval(self) -> _FakeTorchModel:
        self.eval_calls += 1
        return self

    def __call__(
        self,
        terrain: torch.Tensor,
        aerial: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        height, width = int(terrain.shape[-2]), int(terrain.shape[-1])
        fg_value = 10.0 if aerial is None else -10.0
        fg_logits = torch.full((1, 1, height, width), fg_value)
        class_logits = torch.zeros((1, 5, height, width))
        class_logits[:, 1, :, :] = 10.0
        return SimpleNamespace(fg_logits=fg_logits, class_logits=class_logits)


def test_predict_boxes_with_tta_applies_terrain_floor() -> None:
    model = _FakeTorchModel()
    terrain = torch.zeros((8, 32, 32))
    aerial = torch.zeros((4, 32, 32))
    output = scan_module._predict_boxes_with_tta(
        cast("Any", model),
        terrain,
        aerial,
        resolution_m=0.5,
        threshold=0.25,
        device=torch.device("cpu"),
        tta=True,
        terrain_floor_weight=0.75,
    )
    assert model.to_calls >= 1
    assert model.eval_calls >= 1
    assert len(output) == 1
    box = output[0]
    assert box.bbox_yx == (0.0, 0.0, 32.0, 32.0)
    assert 0.70 < box.score < 0.80
    assert box.class_name == "enclosure"

    no_floor = scan_module._predict_boxes_with_tta(
        cast("Any", model),
        terrain,
        aerial,
        resolution_m=0.5,
        threshold=0.25,
        device=torch.device("cpu"),
        tta=False,
        terrain_floor_weight=0.0,
    )
    assert no_floor == []

    terrain_only = scan_module._predict_boxes_with_tta(
        cast("Any", model),
        terrain,
        None,
        resolution_m=0.5,
        threshold=0.25,
        device=torch.device("cpu"),
        tta=True,
        terrain_floor_weight=0.75,
    )
    assert len(terrain_only) == 1
    assert terrain_only[0].score > 0.95
