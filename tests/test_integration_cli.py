"""End-to-end offline pipeline and CLI tests for Earthmark v2."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import numpy as np
import pytest
import rasterio
import torch
from PIL import Image
from rasterio.transform import from_origin
from scipy import ndimage
from typer.testing import CliRunner

from earthmark.cli import app
from earthmark.critic import (
    HYPOTHESIS_NAMES,
    LocalVLMCritic,
    export_mlx_vlm_sft_dataset,
    render_six_panel_plate,
)
from earthmark.evidence import EvidenceLedger, EvidenceRecord, export_public_catalog
from earthmark.hashing import sha256_bytes
from earthmark.jsonio import read_json
from earthmark.models import DinoCVModel, DinoCVTrainer, DualStreamProposer
from earthmark.pipeline.scan import ARIZONA_PRIORITY_CORRIDORS, ScanConfig
from earthmark.terrain import (
    METRIC_BAND_NAMES,
    FixedMetricConfig,
    derive_fixed_metric_stack,
    generate_synthetic_hill_dem,
    inject_planted_features,
    measure_candidate_sections,
    render_chiba_red_relief,
    render_multi_hillshade,
    topographic_openness_and_svf,
)
from earthmark.vetoes import VetoStack

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


@dataclass(frozen=True)
class _CrossSectionView:
    distances_m: NDArray[np.float64]
    spokes_detrended_m: NDArray[np.float64]
    max_delta_z_m: float
    closure_ratio: float


def _as_dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast("dict[str, Any]", value)


def _json_object(path: Path) -> dict[str, Any]:
    return _as_dict(read_json(path))


def _fill_nonfinite(values: np.ndarray) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    if finite.all():
        return array
    assert finite.any()
    indices: Any = ndimage.distance_transform_edt(
        ~finite,
        return_distances=False,
        return_indices=True,
    )
    rows = np.asarray(indices[0], dtype=np.intp)
    cols = np.asarray(indices[1], dtype=np.intp)
    return np.asarray(array[rows, cols], dtype=np.float64)


def _verdict_payload() -> dict[str, object]:
    scores: dict[str, float] = dict.fromkeys(HYPOTHESIS_NAMES, 0.05)
    scores["archaeological_earthwork"] = 0.82
    return {
        "scores": scores,
        "winning_hypothesis": "archaeological_earthwork",
        "calibrated_arch_prob": 0.75,
        "evidence_observations": ["closed circular rim in LRM panel"],
        "falsifying_check": "field survey reports no wall or compaction anomaly",
    }


def _candidate_window(
    tile_dem: np.ndarray,
    support_pts_m2: np.ndarray,
    *,
    center_yx: tuple[float, float],
    radius_m: float,
    resolution_m: float,
) -> tuple[NDArray[np.float64], float]:
    dem = np.asarray(tile_dem, dtype=np.float64)
    support = np.asarray(support_pts_m2, dtype=np.float64)
    height, width = dem.shape
    center_y, center_x = center_yx
    half = max(math.ceil(1.6 * radius_m / resolution_m) + 2, 5)
    row_start = max(0, math.floor(center_y) - half)
    row_stop = min(height, math.ceil(center_y) + half + 1)
    col_start = max(0, math.floor(center_x) - half)
    col_stop = min(width, math.ceil(center_x) + half + 1)
    if row_stop - row_start < 8:
        row_start = max(0, min(row_start, height - 8))
        row_stop = min(height, row_start + 8)
    if col_stop - col_start < 8:
        col_start = max(0, min(col_start, width - 8))
        col_stop = min(width, col_start + 8)
    window_dem = _fill_nonfinite(dem[row_start:row_stop, col_start:col_stop])
    support_window = support[row_start:row_stop, col_start:col_stop]
    mean_support = float(np.mean(np.where(np.isfinite(support_window), support_window, 0.0)))
    return window_dem, mean_support


def _verify_chain(ledger: EvidenceLedger) -> list[EvidenceRecord]:
    records = ledger.read_all(verify=True)
    assert all(record.verify_seal() for record in records)
    return records


def test_end_to_end_offline_pipeline(tmp_path: Path) -> None:
    """Run synthetic Stage 0 -> Stage 4 pipeline using offline local components."""
    resolution_m = 0.5
    base_dem = generate_synthetic_hill_dem(size=96, resolution_m=resolution_m, seed=13)
    tile = inject_planted_features(
        base_dem,
        tile_id="e2e",
        resolution_m=resolution_m,
        density_stratum=">=5",
        seed=13,
    )
    positives = [feature for feature in tile.features if feature.is_positive]
    assert positives
    feature = positives[0]

    # Stage 1: fixed-metric stack -> DINO-CV step -> dual-stream proposer forward.
    stack = derive_fixed_metric_stack(
        tile.dem_observed,
        resolution_m,
        support_pts_m2=tile.support_pts_m2,
    )
    assert stack.shape == (len(METRIC_BAND_NAMES), 96, 96)
    assert stack.dtype == np.float32
    assert np.isfinite(stack).all()
    assert float(stack.min()) >= 0.0
    assert float(stack.max()) <= 1.0

    torch.manual_seed(0)
    batch = torch.from_numpy(np.stack([stack, stack], axis=0))
    dino = DinoCVModel(
        backbone_name="resnet18",
        in_channels=len(METRIC_BAND_NAMES),
        pretrained=False,
        embedding_dim=16,
        hidden_dim=32,
    )
    trainer = DinoCVTrainer(dino, lr=1e-3, device="cpu")
    loss = trainer.train_epoch([batch])
    assert math.isfinite(loss)

    proposer = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone=None,
        pretrained=False,
        hidden_dim=16,
    )
    proposer.eval()
    with torch.no_grad():
        output = proposer(batch[:1])
    assert output.fg_logits.shape == (1, 1, 96, 96)
    assert output.class_logits.shape == (1, 5, 96, 96)
    assert torch.isfinite(output.fg_logits).all()
    assert torch.isfinite(output.class_logits).all()

    # Stage 2: radial cross-section + deterministic veto stack.
    center_yx = (float(feature.center_yx[0]), float(feature.center_yx[1]))
    radius_m = max(float(feature.half_extent_m), 2.0 * resolution_m)
    cross = measure_candidate_sections(
        tile.dem_observed,
        center_yx,
        radius_m,
        resolution_m,
    )
    assert cross.distances_m.dtype == np.float32
    assert cross.spokes_detrended_m.dtype == np.float32
    window_dem, mean_support = _candidate_window(
        tile.dem_observed,
        tile.support_pts_m2,
        center_yx=center_yx,
        radius_m=radius_m,
        resolution_m=resolution_m,
    )
    decision = VetoStack(resolution_m=resolution_m).evaluate(
        window_dem,
        support_pts_m2=mean_support,
        radius_m=radius_m,
        section=cross,
        require_closure=False,
    )
    assert isinstance(decision.passed, bool)
    assert decision.metrics["support_pts_m2"] == pytest.approx(mean_support)
    assert "section_max_delta_z_m" in decision.metrics
    assert "insufficient_ground_support" not in decision.reasons
    assert isinstance(decision.reasons, list)

    # Stage 3: six-panel plate, local mocked Ollama critic, and SFT JSONL export.
    filled_dem = _fill_nonfinite(tile.dem_observed)
    pos_deg, neg_deg, _ = topographic_openness_and_svf(filled_dem, resolution_m)
    cfg = FixedMetricConfig()
    slope_deg = np.asarray(stack[6], dtype=np.float64) * cfg.slope_max_deg
    red_relief = render_chiba_red_relief(pos_deg, neg_deg, slope_deg)
    hillshade = render_multi_hillshade(filled_dem, resolution_m)
    view = _CrossSectionView(
        distances_m=np.asarray(cross.distances_m, dtype=np.float64),
        spokes_detrended_m=np.asarray(cross.spokes_detrended_m, dtype=np.float64),
        max_delta_z_m=float(cross.max_delta_z_m),
        closure_ratio=float(cross.closure_ratio),
    )
    plate_path = tmp_path / "plate.png"
    plate = render_six_panel_plate(
        filled_dem,
        {"lrm": np.asarray(stack[1], dtype=np.float64)},
        view,
        support_pts_m2=np.asarray(tile.support_pts_m2, dtype=np.float64),
        red_relief=red_relief,
        hillshade=hillshade,
        resolution_m=resolution_m,
        title="E2E candidate",
        out_path=plate_path,
    )
    assert plate.shape == (512, 768, 3)
    assert plate.dtype == np.uint8
    assert plate_path.is_file()

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.read())
        assert body["stream"] is False
        assert len(body["images"]) == 1
        return httpx.Response(200, json={"response": json.dumps(_verdict_payload())})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        critic = LocalVLMCritic(
            backend="ollama",
            cache_dir=tmp_path / "critic_cache",
            http_client=client,
        )
        verdict = critic.judge_plate(plate_path, context="E2E candidate")
    assert calls == 1
    assert verdict.backend == "ollama"
    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert verdict.calibrated_arch_prob == 0.75

    sft_path = tmp_path / "sft" / "train.jsonl"
    record_payload: dict[str, object] = {
        "images": [str(plate_path)],
        "verdict": verdict.model_dump(),
        "context": "E2E candidate",
    }
    count = export_mlx_vlm_sft_dataset([record_payload], sft_path)
    assert count == 1
    lines = sft_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = _as_dict(json.loads(lines[0]))
    assert entry["images"] == [str(plate_path)]
    messages = cast("list[object]", entry["messages"])
    roles = [_as_dict(message)["role"] for message in messages]
    assert roles == ["system", "user", "assistant"]
    assistant = _as_dict(messages[2])
    assistant_verdict = _as_dict(json.loads(cast("str", assistant["content"])))
    assert assistant_verdict["winning_hypothesis"] == "archaeological_earthwork"
    assert set(_as_dict(assistant_verdict["scores"])) == set(HYPOTHESIS_NAMES)

    # Stage 4: sealed evidence ledger, chain verification, and public catalog export.
    ledger = EvidenceLedger(tmp_path / "evidence.jsonl")
    evidence = EvidenceRecord(
        candidate_id="cand-e2e",
        site_hint="synthetic_e2e",
        lat=35.0,
        lon=-111.0,
        radius_m=radius_m,
        proposer_score=0.91,
        class_name=feature.kind.value,
        input_hashes={
            "dem": sha256_bytes(np.asarray(tile.dem_observed, dtype=np.float32).tobytes()),
            "plate": sha256_bytes(plate.tobytes()),
        },
        veto_passed=decision.passed,
        veto_reasons=list(decision.reasons),
        cross_section_summary=cross.summary_dict(),
        critic_verdict=verdict.model_dump(),
        human_review_status="unreviewed",
        sensitivity="public",
        recorded_at=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
    )
    sealed = ledger.append(evidence)
    assert sealed.sealed()
    assert sealed.verify_seal()
    assert isinstance(sealed.critic_verdict, dict)
    records = _verify_chain(ledger)
    assert len(records) == 1
    assert records[0].candidate_id == "cand-e2e"
    assert records[0].verify_seal()
    catalog = export_public_catalog(records, tmp_path / "public_catalog.json", decimals=2)
    assert catalog["record_count"] == 1
    assert catalog["withheld_count"] == 0
    catalog_records = cast("list[object]", catalog["records"])
    catalog_entry = _as_dict(catalog_records[0])
    assert catalog_entry["lat"] == 35.0
    assert catalog_entry["lon"] == -111.0
    assert (tmp_path / "public_catalog.json").is_file()


def test_cli_info_reports_environment() -> None:
    """Info command reports runtime, device, PDAL, region, labels, and optional VLM status."""
    runner = CliRunner()
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0, result.output
    output = result.output
    assert "Python" in output
    assert "PyTorch" in output
    assert "Device" in output
    assert "PDAL" in output
    assert "us_southwest" in output
    assert "Preserved labels" in output
    assert "mlx_vlm" in output


def test_cli_terrain_geotiff_writes_outputs(tmp_path: Path) -> None:
    """Terrain command reads a GeoTIFF DEM and adopts its pixel resolution."""
    dem_path = tmp_path / "dem.tif"
    dem = generate_synthetic_hill_dem(size=48, resolution_m=0.5, seed=3, relief_m=1.0)
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=48,
        width=48,
        count=1,
        dtype="float32",
        crs="EPSG:32612",
        transform=from_origin(500_000.0, 3_900_000.0, 1.0, 1.0),
        nodata=-9999.0,
    ) as dataset:
        dataset.write(dem, 1)
    out = tmp_path / "terrain_dem"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "terrain",
            "--dem",
            str(dem_path),
            "--radius-m",
            "10",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    stack = np.load(out / "terrain_stack.npy")
    assert stack.shape == (len(METRIC_BAND_NAMES), 48, 48)
    summary = _json_object(out / "terrain_summary.json")
    assert summary["resolution_m"] == 1.0
    assert summary["source"] == str(dem_path)
    assert (out / "chiba_red_relief.png").is_file()
    assert (out / "multi_hillshade.png").is_file()


def test_cli_info_reads_preserved_labels_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Info command reports the preserved v1 Southwest label count when the file exists."""
    labels_dir = tmp_path / "data_v2" / "preserved_v1_labels"
    labels_dir.mkdir(parents=True)
    labels_path = labels_dir / "labels_arch.geojson"
    labels_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name": "one"},
                        "geometry": {"type": "Point", "coordinates": [-111.0, 35.0]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0, result.output
    assert "1 labels" in result.output


def test_cli_terrain_synthetic_writes_outputs(tmp_path: Path) -> None:
    """Terrain command writes fixed-metric stack, renders, and cross-section JSON."""
    out = tmp_path / "terrain"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["terrain", "--synthetic", "--size", "96", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    stack = np.load(out / "terrain_stack.npy")
    assert stack.shape == (len(METRIC_BAND_NAMES), 96, 96)
    assert stack.dtype == np.float32
    assert np.isfinite(stack).all()
    assert float(stack.min()) >= 0.0
    assert float(stack.max()) <= 1.0
    for name in ("chiba_red_relief.png", "multi_hillshade.png"):
        with Image.open(out / name) as image:
            assert image.mode == "RGB"
            assert image.size == (96, 96)
    cross = _json_object(out / "cross_section.json")
    assert cross["n_samples"] > 0
    summary = _json_object(out / "terrain_summary.json")
    assert summary["band_names"] == list(METRIC_BAND_NAMES)
    assert summary["resolution_m"] == 0.5


def test_cli_planted_bench_metrics(tmp_path: Path) -> None:
    """Planted benchmark achieves high-density recall while suppressing low-density triggers."""
    out = tmp_path / "bench"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["planted-bench", "--tiles", "6", "--size", "256", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    report = _json_object(out / "report.json")
    assert report["tiles"] == 6
    assert report["total_positives"] == 24
    assert report["total_decoys"] == 18
    by_stratum = _as_dict(report["by_stratum"])
    assert set(by_stratum) == {"0.5-1", "1-5", ">=5"}
    high = _as_dict(by_stratum[">=5"])
    low = _as_dict(by_stratum["0.5-1"])
    assert high["tiles"] == 2
    assert high["total_positives"] == 8
    assert high["positive_recall"] >= 0.5
    assert high["found_positives"] >= 4
    assert low["tiles"] == 2
    assert low["triggered_decoys"] == 0
    assert low["decoy_fp_rate"] <= 0.25
    assert low["positive_recall"] <= 0.25
    by_density = _as_dict(report["by_density"])
    assert "void" in by_density


def test_cli_pretrain_ssl_data_dir(tmp_path: Path) -> None:
    """Pretrain CLI reads an 8-band .npy stack directory and saves metrics."""
    data_dir = tmp_path / "stacks"
    data_dir.mkdir()
    for index in range(2):
        dem = generate_synthetic_hill_dem(size=32, resolution_m=0.5, seed=index, relief_m=1.0)
        np.save(data_dir / f"stack_{index}.npy", derive_fixed_metric_stack(dem, 0.5))
    out = tmp_path / "pretrain_dir"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "pretrain-ssl",
            "--data-dir",
            str(data_dir),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "encoder.pt").is_file()
    metrics = _json_object(out / "metrics.json")
    assert metrics["tiles"] == 2
    assert math.isfinite(float(metrics["final_loss"]))


def test_cli_pretrain_ssl_synthetic(tmp_path: Path) -> None:
    """Pretrain CLI runs DINO-CV offline and saves checkpoint plus metrics."""
    out = tmp_path / "pretrain"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "pretrain-ssl",
            "--synthetic-tiles",
            "4",
            "--size",
            "64",
            "--device",
            "cpu",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    checkpoint = out / "encoder.pt"
    assert checkpoint.is_file()
    assert checkpoint.stat().st_size > 0
    metrics = _json_object(out / "metrics.json")
    assert metrics["tiles"] == 4
    assert metrics["epochs"] == 1
    assert math.isfinite(float(metrics["final_loss"]))
    losses = cast("list[object]", metrics["losses"])
    assert len(losses) == 1


def test_cli_train_manifest(tmp_path: Path) -> None:
    """Train CLI loads a split manifest with site-disjoint samples and saves history."""
    manifest_dir = tmp_path / "manifest_data"
    manifest_dir.mkdir()
    entries: list[dict[str, object]] = []
    for index in range(4):
        positive = index < 2
        dem = generate_synthetic_hill_dem(
            size=64,
            resolution_m=0.5,
            seed=10 + index,
            relief_m=1.0,
        )
        np.save(
            manifest_dir / f"terrain_{index}.npy",
            derive_fixed_metric_stack(dem, 0.5).astype(np.float32),
        )
        fg_mask = np.zeros((64, 64), dtype=np.float32)
        class_mask = np.zeros((64, 64), dtype=np.int64)
        if positive:
            fg_mask[16:32, 16:32] = 1.0
            class_mask[16:32, 16:32] = 1
        np.save(manifest_dir / f"fg_{index}.npy", fg_mask)
        np.save(manifest_dir / f"class_{index}.npy", class_mask)
        entries.append(
            {
                "split": "train" if index < 3 else "val",
                "sample_id": f"sample_{index}",
                "site_id": f"site_{index}",
                "terrain": f"terrain_{index}.npy",
                "fg_mask": f"fg_{index}.npy",
                "class_mask": f"class_{index}.npy",
                "is_positive": positive,
                "mean_slope_deg": 2.0 + index,
                "mean_elevation_m": 1_400.0,
                "curvature_std": 0.1,
            }
        )
    manifest_path = manifest_dir / "manifest.json"
    manifest_path.write_text(json.dumps(entries), encoding="utf-8")
    out = tmp_path / "train_manifest"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train",
            "--manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--backbone",
            "resnet18",
            "--hidden-dim",
            "8",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "proposer.pt").is_file()
    history = _json_object(out / "history.json")
    metrics = _as_dict(history["metrics"])
    assert math.isfinite(float(metrics["train_loss"]))
    assert math.isfinite(float(metrics["val_loss"]))


def test_cli_train_synthetic(tmp_path: Path) -> None:
    """Train CLI runs site-disjoint proposer training and saves checkpoint and history."""
    out = tmp_path / "train"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["train", "--synthetic", "--size", "64", "--device", "cpu", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    checkpoint = out / "proposer.pt"
    assert checkpoint.is_file()
    assert checkpoint.stat().st_size > 0
    history = _json_object(out / "history.json")
    metrics = _as_dict(history["metrics"])
    assert math.isfinite(float(metrics["train_loss"]))
    assert math.isfinite(float(metrics["val_loss"]))
    assert math.isfinite(float(metrics["best_val_loss"]))
    assert int(cast("int", history["train_samples"])) >= 2
    assert int(cast("int", history["val_samples"])) >= 1


def test_cli_train_validates_and_forwards_loss_hyperparameters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train CLI validates loss weights, forwards them, and records them in history."""
    runner = CliRunner()
    for flag, value in (
        ("--pos-weight", "0"),
        ("--pos-weight", "inf"),
        ("--neg-peak-weight", "-0.1"),
        ("--neg-peak-weight", "nan"),
        ("--tversky-alpha", "0"),
        ("--tversky-beta", "inf"),
    ):
        result = runner.invoke(
            app,
            [
                "train",
                "--synthetic",
                "--size",
                "64",
                "--device",
                "cpu",
                flag,
                value,
                "--out",
                str(tmp_path / "invalid"),
            ],
        )
        assert result.exit_code != 0
        assert flag in result.output
    captured: dict[str, Any] = {}

    def fake_train_proposer(*_args: object, **kwargs: object) -> dict[str, float]:
        captured.update(kwargs)
        return {
            "train_loss": 0.5,
            "val_loss": 0.4,
            "best_val_loss": 0.4,
            "steps": 2.0,
            "epochs": 1.0,
            "final_lr": 1e-3,
        }

    monkeypatch.setattr("earthmark.cli.train_proposer", fake_train_proposer)
    out = tmp_path / "train_forward"
    result = runner.invoke(
        app,
        [
            "train",
            "--synthetic",
            "--size",
            "64",
            "--device",
            "cpu",
            "--hidden-dim",
            "8",
            "--pos-weight",
            "2.25",
            "--neg-peak-weight",
            "0.3",
            "--tversky-alpha",
            "0.6",
            "--tversky-beta",
            "0.4",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["pos_weight"] == pytest.approx(2.25)
    assert captured["neg_peak_weight"] == pytest.approx(0.3)
    assert captured["tversky_alpha"] == pytest.approx(0.6)
    assert captured["tversky_beta"] == pytest.approx(0.4)
    history = _json_object(out / "history.json")
    assert float(history["pos_weight"]) == pytest.approx(2.25)
    assert float(history["neg_peak_weight"]) == pytest.approx(0.3)
    assert float(history["tversky_alpha"]) == pytest.approx(0.6)
    assert float(history["tversky_beta"]) == pytest.approx(0.4)


def test_cli_export_vlm_sft_manifest(tmp_path: Path) -> None:
    """Export CLI renders manifest candidates and exports existing plate records."""
    manifest_dir = tmp_path / "sft_manifest"
    manifest_dir.mkdir()
    existing_plate = manifest_dir / "existing.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(existing_plate, format="PNG")
    dem = generate_synthetic_hill_dem(size=48, resolution_m=0.5, seed=5, relief_m=1.0)
    np.save(manifest_dir / "dem.npy", dem)
    np.save(manifest_dir / "stack.npy", derive_fixed_metric_stack(dem, 0.5))
    verdict = _verdict_payload()
    manifest_path = manifest_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "candidate_id": "existing",
                        "images": ["existing.png"],
                        "verdict": verdict,
                    },
                    {
                        "candidate_id": "rendered",
                        "dem": "dem.npy",
                        "stack": "stack.npy",
                        "resolution_m": 0.5,
                        "radius_m": 8.0,
                        "verdict": verdict,
                        "context": "rendered candidate",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "sft_manifest_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["export-vlm-sft", "--manifest", str(manifest_path), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    lines = (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert (out / "plates" / "rendered.png").is_file()
    first = _as_dict(json.loads(lines[0]))
    assert first["images"] == [str(existing_plate)]


def test_cli_export_vlm_sft_synthetic(tmp_path: Path) -> None:
    """Export CLI renders a six-panel plate and writes multimodal SFT JSONL."""
    out = tmp_path / "sft"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["export-vlm-sft", "--synthetic", "--size", "96", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    dataset = out / "dataset.jsonl"
    assert dataset.is_file()
    lines = dataset.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = _as_dict(json.loads(lines[0]))
    assert set(entry) == {"images", "messages"}
    images = cast("list[object]", entry["images"])
    assert len(images) == 1
    assert (out / "plates" / "synthetic_plate.png").is_file()
    assert Path(cast("str", images[0])).is_file()
    messages = cast("list[object]", entry["messages"])
    assert [_as_dict(message)["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
    ]
    assistant = _as_dict(messages[2])
    verdict = _as_dict(json.loads(cast("str", assistant["content"])))
    assert verdict["winning_hypothesis"] == "archaeological_earthwork"
    assert set(_as_dict(verdict["scores"])) == set(HYPOTHESIS_NAMES)


def test_cli_eval_site_metrics(tmp_path: Path) -> None:
    """Eval CLI matches GeoJSON references with JSON detections and writes site_eval.json."""
    ref_path = tmp_path / "references.geojson"
    pred_path = tmp_path / "detections.json"
    out = tmp_path / "eval"
    ref_payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "item_id": "r1",
                    "site_id": "site_a",
                    "radius_m": 10.0,
                },
                "geometry": {"type": "Point", "coordinates": [-111.0, 35.0]},
            },
            {
                "type": "Feature",
                "properties": {
                    "item_id": "r2",
                    "site_id": "site_b",
                    "radius_m": 10.0,
                },
                "geometry": {"type": "Point", "coordinates": [-111.01, 35.01]},
            },
        ],
    }
    pred_payload = [
        {
            "item_id": "p1",
            "site_id": "site_a",
            "lat": 35.0,
            "lon": -111.0,
            "score": 0.9,
        },
        {
            "item_id": "p2",
            "site_id": "site_b",
            "lat": 35.01,
            "lon": -111.01,
            "score": 0.8,
        },
        {
            "item_id": "p3",
            "site_id": "site_c",
            "lat": 35.2,
            "lon": -111.2,
            "score": 0.7,
        },
    ]
    ref_path.write_text(json.dumps(ref_payload), encoding="utf-8")
    pred_path.write_text(json.dumps(pred_payload), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "eval",
            "--pred",
            str(pred_path),
            "--ref",
            str(ref_path),
            "--area-km2",
            "0.01",
            "--bootstrap-iters",
            "50",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    report = _json_object(out / "site_eval.json")
    assert report["n_references"] == 2
    assert report["n_detections"] == 3
    assert report["n_matched"] == 2
    assert report["recall"] == 1.0
    assert float(report["precision"]) == pytest.approx(2.0 / 3.0)
    assert float(report["fp_per_km2"]) == pytest.approx(100.0)


def test_cli_scan_rejects_nonpositive_concurrency(tmp_path: Path) -> None:
    """Scan CLI rejects --concurrency values below 1."""
    checkpoint = tmp_path / "proposer.pt"
    checkpoint.write_bytes(b"checkpoint")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "scan",
            "--out",
            str(tmp_path / "scan_out"),
            "--checkpoint",
            str(checkpoint),
            "--bbox",
            "0,0,1,1",
            "--concurrency",
            "0",
        ],
    )
    assert result.exit_code == 2
    assert "--concurrency must be at least 1" in result.output


def test_cli_build_report_writes_explorer_bundle(tmp_path: Path) -> None:
    """build-report aggregates scan discoveries into HTML, JSON, and GeoJSON outputs."""
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    payload = {
        "schema": "earthmark.arizona_scan.v1",
        "config": {"stride_px": 448, "resolution_m": 0.5, "tile_size": 512},
        "summary": {
            "n_cells_in_state": 4,
            "n_cells_planned": 4,
            "n_novel_candidates": 1,
            "n_known_confirmations": 0,
            "redacted_restricted_matches": 0,
        },
        "novel_candidates": [
            {
                "candidate_id": "cand-1",
                "cell_id": "cell-1",
                "lat": 32.2,
                "lon": -111.0,
                "class_name": "enclosure",
                "proposer_score": 0.9,
                "critic_arch_prob": 0.85,
                "combined_score": 0.87,
                "winning_hypothesis": "archaeological_earthwork",
                "evidence": ["closed circular rim in LRM panel"],
                "falsifying_check": "field survey finds no wall",
                "radius_m": 5.0,
            }
        ],
        "known_confirmations": [],
        "redacted_restricted_matches": 0,
    }
    (scan_dir / "discoveries.json").write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "explorer"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "build-report",
            "--scan-dir",
            str(scan_dir),
            "--out",
            str(out),
            "--title",
            "Synthetic Explorer",
        ],
        env={"COLUMNS": "300"},
    )
    assert result.exit_code == 0, result.output
    index_path = out / "index.html"
    combined_json = out / "discoveries_combined.json"
    combined_geojson = out / "discoveries_combined.geojson"
    assert index_path.is_file()
    assert combined_json.is_file()
    assert combined_geojson.is_file()
    assert str(index_path) in result.output
    assert str(combined_json) in result.output
    assert str(combined_geojson) in result.output
    combined = _json_object(combined_json)
    assert combined["title"] == "Synthetic Explorer"
    summary = _as_dict(combined["summary"])
    assert summary["n_scans"] == 1
    assert summary["n_cells_in_state"] == 4
    assert summary["n_novel_candidates"] == 1
    assert summary["n_known_confirmations"] == 0
    geojson = _json_object(combined_geojson)
    assert geojson["type"] == "FeatureCollection"
    features = cast("list[object]", geojson["features"])
    assert len(features) == 1


def test_arizona_priority_corridors_are_valid_public_az_bboxes() -> None:
    """ARIZONA_PRIORITY_CORRIDORS lists 8 public Arizona corridors with valid bounds."""
    corridors = ARIZONA_PRIORITY_CORRIDORS
    assert len(corridors) == 8
    slugs = [corridor.slug for corridor in corridors]
    assert len(set(slugs)) == 8
    assert {
        "pueblo_la_plata",
        "agua_fria",
        "wupatki",
        "verde_valley",
        "homolovi",
    } <= set(slugs)
    for corridor in corridors:
        assert corridor.slug.strip()
        assert corridor.label.strip()
        assert corridor.notes.strip()
        assert corridor.default_max_tiles > 0
        west, south, east, north = corridor.bbox
        assert len(corridor.bbox) == 4
        assert all(math.isfinite(value) for value in corridor.bbox)
        assert west < east
        assert south < north
        assert -114.9 <= west < east <= -109.0
        assert 31.2 <= south < north <= 37.1
        public_text = f"{corridor.slug} {corridor.label} {corridor.notes}".lower()
        assert "restricted" not in public_text
        assert "secret" not in public_text


def test_cli_scan_az_runs_corridors_sequentially_and_rebuilds_explorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scan-az scans each corridor in order and rebuilds the explorer after each run."""
    checkpoint = tmp_path / "proposer.pt"
    checkpoint.write_bytes(b"checkpoint")
    out_dir = tmp_path / "az_statewide"
    events: list[tuple[str, object]] = []
    configs: list[ScanConfig] = []
    explorer_calls: list[tuple[list[Path], Path]] = []

    async def fake_run_arizona_scan(config: ScanConfig) -> dict[str, object]:
        await asyncio.sleep(0)
        configs.append(config)
        events.append(("scan", config.out_dir.name))
        return {
            "summary": {
                "n_cells_in_state": 3,
                "n_novel_candidates": 1,
                "n_known_confirmations": 0,
            }
        }

    def fake_build_discovery_explorer(
        scan_dirs: Sequence[Path],
        explorer_out: Path,
    ) -> Path:
        explorer_calls.append((list(scan_dirs), Path(explorer_out)))
        events.append(("explorer", len(scan_dirs)))
        return Path(explorer_out) / "index.html"

    monkeypatch.setattr("earthmark.cli.run_arizona_scan", fake_run_arizona_scan)
    monkeypatch.setattr(
        "earthmark.cli.build_discovery_explorer",
        fake_build_discovery_explorer,
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "scan-az",
            "--out-dir",
            str(out_dir),
            "--proposer-checkpoint",
            str(checkpoint),
            "--tiles-per-corridor",
            "12",
            "--concurrency",
            "2",
            "--coarse-threshold",
            "0.3",
            "--fine-threshold",
            "0.2",
            "--terrain-floor-weight",
            "0.6",
            "--no-tta",
            "--critic-backend",
            "none",
            "--critic-min-prob",
            "0.7",
        ],
        env={"COLUMNS": "300"},
    )
    assert result.exit_code == 0, result.output
    corridors = list(ARIZONA_PRIORITY_CORRIDORS)
    assert len(configs) == len(corridors)
    assert len(explorer_calls) == len(corridors)
    assert events == [
        event
        for index in range(len(corridors))
        for event in (("scan", corridors[index].slug), ("explorer", index + 1))
    ]
    expected_explorer_dir = out_dir / "explorer"
    for index, (corridor, config) in enumerate(zip(corridors, configs, strict=True)):
        assert config.out_dir == out_dir / corridor.slug
        assert config.bbox_wgs84 == corridor.bbox
        assert config.max_tiles == 12
        assert config.coarse_concurrency == 2
        assert config.critic_backend == "none"
        assert config.critic_min_prob == 0.7
        assert config.coarse_threshold == 0.3
        assert config.fine_threshold == 0.2
        assert config.terrain_floor_weight == 0.6
        assert config.tta is False
        scan_dirs, explorer_out = explorer_calls[index]
        assert explorer_out == expected_explorer_dir
        assert scan_dirs == [out_dir / item.slug for item in corridors[: index + 1]]


def test_cli_scan_az_filters_corridors_and_uses_custom_explorer_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scan-az accepts repeatable/comma-separated slugs and a custom explorer directory."""
    checkpoint = tmp_path / "proposer.pt"
    checkpoint.write_bytes(b"checkpoint")
    out_dir = tmp_path / "az_statewide"
    explorer_dir = tmp_path / "custom_explorer"
    scanned: list[Path] = []
    explorer_dirs: list[Path] = []

    async def fake_run_arizona_scan(config: ScanConfig) -> dict[str, object]:
        await asyncio.sleep(0)
        scanned.append(config.out_dir)
        return {}

    def fake_build_discovery_explorer(
        scan_dirs: Sequence[Path],
        explorer_out: Path,
    ) -> Path:
        explorer_dirs.append(Path(explorer_out))
        return Path(explorer_out) / "index.html"

    monkeypatch.setattr("earthmark.cli.run_arizona_scan", fake_run_arizona_scan)
    monkeypatch.setattr(
        "earthmark.cli.build_discovery_explorer",
        fake_build_discovery_explorer,
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "scan-az",
            "--out-dir",
            str(out_dir),
            "--explorer-dir",
            str(explorer_dir),
            "--proposer-checkpoint",
            str(checkpoint),
            "--corridors",
            "wupatki,pueblo_la_plata",
            "--corridors",
            "agua_fria",
        ],
        env={"COLUMNS": "300"},
    )
    assert result.exit_code == 0, result.output
    assert scanned == [
        out_dir / "pueblo_la_plata",
        out_dir / "agua_fria",
        out_dir / "wupatki",
    ]
    assert explorer_dirs == [explorer_dir, explorer_dir, explorer_dir]
