from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import geopandas
import numpy as np
import pytest
import torch
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Point, box
from typer.testing import CliRunner

from earthmark.cli import app
from earthmark.evidence import EvidenceLedger
from earthmark.jsonio import read_json, write_json
from earthmark.models import DinoCVModel, DualStreamProposer, ProposerBox
from earthmark.pipeline import cluster_label_polygons, split_leakage_polygons
from earthmark.pipeline import infer as infer_module
from earthmark.pipeline.infer import load_ssl_encoder_weights
from earthmark.terrain import derive_fixed_metric_stack

RESOLUTION_M = 0.5
VETO_LAYERS = ("roads", "buildings", "water", "powerlines", "mines")


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    assert isinstance(payload, dict)
    return cast("dict[str, Any]", payload)


def _as_dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast("dict[str, Any]", value)


def _as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return cast("list[object]", value)


def _ring_dem(size: int = 128, *, ring_radius_m: float = 12.0) -> np.ndarray:
    rows, cols = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    radius_m = np.hypot((rows - center) * RESOLUTION_M, (cols - center) * RESOLUTION_M)
    return np.asarray(
        1000.0 + 1.2 * np.exp(-(((radius_m - ring_radius_m) / 1.5) ** 2)),
        dtype=np.float64,
    )


def _write_npy_tile(
    directory: Path,
    site_id: str,
    *,
    dem: np.ndarray,
    positive: bool = False,
) -> dict[str, str]:
    site_dir = directory / "sites" / site_id
    site_dir.mkdir(parents=True, exist_ok=True)
    height, width = int(dem.shape[0]), int(dem.shape[1])
    support = np.full((height, width), 8.0, dtype=np.float32)
    stack = derive_fixed_metric_stack(dem, RESOLUTION_M, support_pts_m2=support)
    fg_mask = np.zeros((height, width), dtype=np.float32)
    class_mask = np.zeros((height, width), dtype=np.int64)
    if positive:
        center_y, center_x = height // 2, width // 2
        fg_mask[center_y - 8 : center_y + 8, center_x - 8 : center_x + 8] = 1.0
        class_mask[center_y - 8 : center_y + 8, center_x - 8 : center_x + 8] = 1
    np.save(site_dir / "dem.npy", dem.astype(np.float32))
    np.save(site_dir / "support.npy", support)
    np.save(site_dir / "terrain.npy", stack)
    np.save(site_dir / "fg_mask.npy", fg_mask)
    np.save(site_dir / "class_mask.npy", class_mask)
    return {
        "dem": f"sites/{site_id}/dem.npy",
        "support": f"sites/{site_id}/support.npy",
        "terrain": f"sites/{site_id}/terrain.npy",
        "fg_mask": f"sites/{site_id}/fg_mask.npy",
        "class_mask": f"sites/{site_id}/class_mask.npy",
    }


def _save_proposer_checkpoint(path: Path, *, hidden_dim: int = 16) -> Path:
    torch.manual_seed(3)
    model = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone=None,
        pretrained=False,
        hidden_dim=hidden_dim,
    )
    torch.save(model.state_dict(), path)
    return path


def _write_empty_vector_layers(vectors_dir: Path) -> None:
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for name in VETO_LAYERS:
        write_json(vectors_dir / f"{name}.geojson", {"type": "FeatureCollection", "features": []})


def test_cluster_label_polygons_enforces_2000m_leakage_guard() -> None:
    """Clustering merges nearby polygons and drops everything within 2000 m of test/val AOIs."""
    polygons = [
        box(300.0, -25.0, 350.0, 25.0),
        box(1900.0, -25.0, 1950.0, 25.0),
        box(2200.0, -25.0, 2250.0, 25.0),
        box(3400.0, -25.0, 3450.0, 25.0),
        box(9000.0, -25.0, 9050.0, 25.0),
        box(20000.0, -25.0, 20050.0, 25.0),
    ]
    labels = geopandas.GeoDataFrame(
        {"name": [f"poly_{index}" for index in range(len(polygons))]},
        geometry=polygons,
        crs="EPSG:32612",
    )
    aoi_geometries = [Point(0.0, 0.0), Point(9000.0, 0.0)]
    clusters, excluded_count = cluster_label_polygons(
        labels,
        metric_crs="EPSG:32612",
        merge_radius_m=2000.0,
        exclusion_geometries=aoi_geometries,
        exclusion_radius_m=2000.0,
    )
    assert excluded_count == 3
    assert len(clusters) == 2
    assert len(clusters[0].polygons) == 2
    assert len(clusters[1].polygons) == 1
    for cluster in clusters:
        for aoi in aoi_geometries:
            assert cluster.geometry.distance(aoi) > 2000.0
    kept, excluded = split_leakage_polygons(polygons, aoi_geometries, radius_m=2000.0)
    assert len(kept) == 3
    assert len(excluded) == 3


def test_load_ssl_encoder_weights_into_proposer(tmp_path: Path) -> None:
    """SSL student encoder state loads into terrain_encoder and fails when nothing matches."""
    torch.manual_seed(0)
    ssl_model = DinoCVModel(
        backbone_name="resnet18",
        pretrained=False,
        embedding_dim=8,
        hidden_dim=16,
    )
    checkpoint = ssl_model.save_encoder(tmp_path / "encoder.pt")
    proposer = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone=None,
        pretrained=False,
        hidden_dim=16,
    )
    matched = load_ssl_encoder_weights(proposer, checkpoint)
    assert matched > 0
    saved_state = ssl_model.student.state_dict()
    loaded_state = proposer.terrain_encoder.state_dict()
    assert set(saved_state) == set(loaded_state)
    for key, tensor in saved_state.items():
        assert torch.equal(tensor, loaded_state[key])
    other = DualStreamProposer(
        terrain_backbone="convnext_small",
        aerial_backbone=None,
        pretrained=False,
        hidden_dim=16,
    )
    with pytest.raises(ValueError, match="no SSL terrain encoder weights matched"):
        load_ssl_encoder_weights(other, checkpoint)


def test_build_critic_routes_mlx_model_to_mlx_model_kwarg() -> None:
    """MLX critic backend receives --critic-model through mlx_model, not Ollama's model."""
    critic = infer_module._build_critic("mlx", model="my/3b", adapter=None)
    assert critic.mlx_model == "my/3b"


def test_cli_train_with_ssl_checkpoint_and_hard_negatives(tmp_path: Path) -> None:
    """Train CLI loads SSL encoder weights and runs one hard-negative fine-tune round offline."""
    torch.manual_seed(1)
    ssl_model = DinoCVModel(
        backbone_name="resnet18",
        pretrained=False,
        embedding_dim=8,
        hidden_dim=16,
    )
    checkpoint = ssl_model.save_encoder(tmp_path / "encoder.pt")
    out = tmp_path / "train_hard"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train",
            "--synthetic",
            "--size",
            "64",
            "--device",
            "cpu",
            "--backbone",
            "resnet18",
            "--hidden-dim",
            "8",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--ssl-checkpoint",
            str(checkpoint),
            "--hard-neg-rounds",
            "1",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "proposer.pt").is_file()
    history = _read_json_object(out / "history.json")
    assert int(cast("int", history["ssl_matched_tensors"])) > 0
    assert int(cast("int", history["hard_neg_rounds"])) == 1
    metrics = _as_dict(history["metrics"])
    assert math.isfinite(float(cast("float", metrics["train_loss"])))
    assert float(cast("float", metrics["rounds"])) == 1.0
    assert float(cast("float", metrics["hard_negatives"])) >= 0.0


def test_cli_planted_bench_with_checkpoint(tmp_path: Path) -> None:
    """Planted bench CLI decodes boxes with a trained proposer checkpoint offline."""
    checkpoint = _save_proposer_checkpoint(tmp_path / "proposer.pt", hidden_dim=16)
    out = tmp_path / "planted"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "planted-bench",
            "--tiles",
            "2",
            "--size",
            "96",
            "--checkpoint",
            str(checkpoint),
            "--backbone",
            "resnet18",
            "--aerial-backbone",
            "resnet18",
            "--hidden-dim",
            "16",
            "--device",
            "cpu",
            "--score-threshold",
            "0.30",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    report = _read_json_object(out / "report.json")
    assert int(cast("int", report["tiles"])) == 2
    settings = _as_dict(report["settings"])
    assert settings["checkpoint"] == str(checkpoint)
    assert settings["backbone"] == "resnet18"


def test_cli_build_vlm_sft_from_synthetic_train_manifest(tmp_path: Path) -> None:
    """build-vlm-sft renders real plates from synthetic train/val tiles and writes dataset.jsonl."""
    manifest_dir = tmp_path / "train"
    manifest_dir.mkdir()
    dem = _ring_dem(64, ring_radius_m=10.0)
    entries: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    specs = (
        ("train", "pos_train", True),
        ("train", "neg_mining_site", False),
        ("val", "pos_val", True),
        ("val", "neg_canyon_site", False),
    )
    for role, site_id, positive in specs:
        paths = _write_npy_tile(manifest_dir, site_id, dem=dem, positive=positive)
        entries[role].append(
            {
                "site_id": site_id,
                "sample_id": site_id,
                "role": role,
                "resolution_m": RESOLUTION_M,
                **paths,
                "aerial": None,
                "is_positive": positive,
                "references": [],
                "notes": site_id,
            }
        )
    manifest = manifest_dir / "train_manifest.json"
    write_json(manifest, entries)
    out = tmp_path / "sft_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "build-vlm-sft",
            "--train-manifest",
            str(manifest),
            "--out",
            str(out),
            "--max-pos",
            "2",
            "--max-neg",
            "2",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest_payload = _read_json_object(out / "sft_manifest.json")
    assert int(cast("int", manifest_payload["count"])) == 4
    records = _as_list(manifest_payload["records"])
    assert len(records) == 4
    positive_count = sum(1 for record in records if bool(_as_dict(record).get("is_positive")))
    assert positive_count == 2
    images: set[str] = set()
    for record in records:
        entry = _as_dict(record)
        verdict = _as_dict(entry["verdict"])
        image_paths = _as_list(entry["images"])
        assert len(image_paths) == 1
        image_path = Path(cast("str", image_paths[0]))
        assert image_path.is_file()
        images.add(str(image_path))
        with Image.open(image_path) as image:
            assert image.size == (1200, 800)
        winner = cast("str", verdict["winning_hypothesis"])
        if bool(entry["is_positive"]):
            assert winner == "archaeological_earthwork"
            assert float(cast("float", verdict["calibrated_arch_prob"])) >= 0.5
        else:
            assert winner in {
                "natural_geology",
                "modern_ranching_or_mining",
                "hydrology_or_drainage",
            }
            assert float(cast("float", verdict["calibrated_arch_prob"])) < 0.5
    assert len(images) == 4
    lines = (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    for line in lines:
        entry = _as_dict(json.loads(line))
        assert set(entry) == {"images", "messages"}
        messages = _as_list(entry["messages"])
        roles = [_as_dict(message)["role"] for message in messages]
        assert roles == ["system", "user", "assistant"]
        verdict = _as_dict(json.loads(cast("str", _as_dict(messages[2])["content"])))
        assert verdict["backend"] == "plate_sft"


def test_cli_run_eval_offline_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run-eval exercises vetoes, plates, sealed evidence, public catalog, and metrics offline."""
    manifest_dir = tmp_path / "test_data"
    manifest_dir.mkdir()
    dem = _ring_dem(128, ring_radius_m=12.0)
    to_metric = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    ring_radius_px = 12.0 / RESOLUTION_M
    center_px = 128.0 / 2.0
    bbox_px = [
        center_px - ring_radius_px,
        center_px - ring_radius_px,
        center_px + ring_radius_px,
        center_px + ring_radius_px,
    ]

    def site_entry(
        site_id: str,
        *,
        role: str,
        lat: float,
        lon: float,
        sensitivity: str,
        with_vectors: bool,
    ) -> dict[str, object]:
        paths = _write_npy_tile(manifest_dir, site_id, dem=dem, positive=True)
        center_x, center_y = to_metric.transform(lon, lat)
        half_m = 128.0 * RESOLUTION_M / 2.0
        bounds_32612 = [
            float(center_x) - half_m,
            float(center_y) - half_m,
            float(center_x) + half_m,
            float(center_y) + half_m,
        ]
        vectors_name: str | None = None
        if with_vectors:
            _write_empty_vector_layers(manifest_dir / "vectors" / site_id)
            vectors_name = f"vectors/{site_id}"
        references: list[dict[str, object]] = []
        if role == "test":
            references.append(
                {
                    "item_id": f"{site_id}_ref_00",
                    "site_id": site_id,
                    "lat": lat,
                    "lon": lon,
                    "radius_m": 12.0,
                    "bbox_px": bbox_px,
                }
            )
        return {
            "site_id": site_id,
            "sample_id": site_id,
            "role": role,
            "lat": lat,
            "lon": lon,
            "bounds_32612": bounds_32612,
            "resolution_m": RESOLUTION_M,
            **paths,
            "aerial": None,
            "vectors_dir": vectors_name,
            "references": references,
            "sensitivity": sensitivity,
            "is_positive": role == "test",
        }

    manifest = manifest_dir / "test_manifest.json"
    write_json(
        manifest,
        {
            "test": [
                site_entry(
                    "test_public_ring",
                    role="test",
                    lat=35.0,
                    lon=-111.0,
                    sensitivity="public",
                    with_vectors=True,
                ),
                site_entry(
                    "test_restricted_ring",
                    role="test",
                    lat=35.2,
                    lon=-111.2,
                    sensitivity="restricted",
                    with_vectors=True,
                ),
            ],
            "negative_control": [
                site_entry(
                    "neg_control_ring",
                    role="negative_control",
                    lat=35.4,
                    lon=-111.4,
                    sensitivity="public",
                    with_vectors=True,
                )
            ],
        },
    )
    checkpoint = _save_proposer_checkpoint(tmp_path / "proposer.pt", hidden_dim=8)

    def fake_predict(
        _model: DualStreamProposer,
        terrain: torch.Tensor,
        _aerial: torch.Tensor | None,
        *,
        resolution_m: float,
        score_threshold: float,
        device: torch.device,
    ) -> list[ProposerBox]:
        del score_threshold, device
        height = int(terrain.shape[-2])
        width = int(terrain.shape[-1])
        center_y = height / 2.0
        center_x = width / 2.0
        half_px = 12.0 / resolution_m
        return [
            ProposerBox(
                bbox_yx=(
                    center_y - half_px,
                    center_x - half_px,
                    center_y + half_px,
                    center_x + half_px,
                ),
                center_yx=(center_y, center_x),
                radius_m=12.0,
                score=0.91,
                class_name="enclosure",
                area_m2=math.pi * 12.0 * 12.0,
            )
        ]

    monkeypatch.setattr(infer_module, "_predict_tile_boxes", fake_predict)
    out = tmp_path / "eval_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run-eval",
            "--checkpoint",
            str(checkpoint),
            "--test-manifest",
            str(manifest),
            "--backbone",
            "resnet18",
            "--aerial-backbone",
            "resnet18",
            "--hidden-dim",
            "8",
            "--device",
            "cpu",
            "--score-threshold",
            "0.30",
            "--critic-backend",
            "none",
            "--max-critic-plates",
            "2",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    summary = _read_json_object(out / "eval_summary.json")
    assert int(cast("int", summary["n_tiles"])) == 3
    assert int(cast("int", summary["n_decoded_candidates"])) == 3
    assert int(cast("int", summary["n_veto_passed"])) == 3
    assert int(cast("int", summary["n_surviving_test"])) == 2
    assert int(cast("int", summary["n_surviving_negative_control"])) == 1
    expected_tile_area_km2 = 128.0 * 128.0 * RESOLUTION_M * RESOLUTION_M / 1e6
    assert float(cast("float", summary["negative_control_area_km2"])) == pytest.approx(
        expected_tile_area_km2
    )
    assert float(cast("float", summary["negative_control_fp_per_km2"])) == pytest.approx(
        1.0 / expected_tile_area_km2
    )
    test_metrics = _as_dict(summary["test_metrics"])
    assert int(cast("int", test_metrics["n_references"])) == 2
    assert int(cast("int", test_metrics["n_detections"])) == 2
    assert int(cast("int", test_metrics["n_matched"])) == 2
    assert float(cast("float", test_metrics["recall"])) == pytest.approx(1.0)
    assert float(cast("float", test_metrics["precision"])) == pytest.approx(1.0)
    ledger = EvidenceLedger(out / "evidence.jsonl")
    records = ledger.read_all(verify=True)
    assert len(records) == 3
    assert all(record.verify_seal() for record in records)
    assert all({"dem", "terrain", "support"} <= set(record.input_hashes) for record in records)
    sensitivities = {record.site_hint: record.sensitivity for record in records}
    assert sensitivities["test_restricted_ring"] == "restricted"
    assert sensitivities["test_public_ring"] == "public"
    catalog = _read_json_object(out / "public_catalog.json")
    assert int(cast("int", catalog["record_count"])) == 2
    assert int(cast("int", catalog["withheld_count"])) == 1
    catalog_records = _as_list(catalog["records"])
    assert len(catalog_records) == 2
    for record in catalog_records:
        assert _as_dict(record)["sensitivity"] == "public"
        assert _as_dict(record)["site_hint"] != "test_restricted_ring"
    plate_paths = sorted((out / "plates").glob("*.png"))
    assert len(plate_paths) == 2
    for plate in plate_paths:
        with Image.open(plate) as image:
            assert image.size == (1200, 800)
    assert int(cast("int", summary["evidence_records"])) == 3
    assert int(cast("int", summary["public_catalog_records"])) == 2
    assert int(cast("int", summary["public_catalog_withheld"])) == 1
