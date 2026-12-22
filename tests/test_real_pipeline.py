from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, cast

import anyio
import geopandas
import httpx
import numpy as np
import pytest
import torch
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Point, box
from typer.testing import CliRunner

from earthmark.cli import app
from earthmark.config import AoiSpec, RegionConfig
from earthmark.critic import HYPOTHESIS_NAMES, CriticVerdict
from earthmark.evidence import EvidenceLedger
from earthmark.jsonio import read_json, write_json
from earthmark.models import (
    CLASS_NAMES,
    DinoCVModel,
    DualStreamProposer,
    ProposerBox,
    SiteTileSample,
    assert_site_disjoint,
)
from earthmark.pipeline import SitePlan, cluster_label_polygons, split_leakage_polygons
from earthmark.pipeline import infer as infer_module
from earthmark.pipeline import ingest as ingest_module
from earthmark.pipeline.infer import build_planted_aug_samples, load_ssl_encoder_weights
from earthmark.pipeline.ingest import (
    build_ept_dfm_pipeline,
    find_matching_ept_urls,
    load_ept_index,
)
from earthmark.sources import US3DEP, VetoLayers
from earthmark.terrain import CrossSectionReport, derive_fixed_metric_stack

RESOLUTION_M = 0.5
VETO_LAYERS = ("roads", "buildings", "water", "powerlines", "mines")
EPT_BOUNDS_32612 = (500000.0, 3600000.0, 500128.0, 3600128.0)
EPT_BBOX_WGS84 = (-111.0, 32.0, -110.9, 32.1)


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


def test_mine_false_positives_moves_model_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hard-negative mining moves the proposer onto the inference device first."""
    model = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone=None,
        pretrained=False,
        hidden_dim=16,
    )
    original_to = model.to
    moved_to: list[tuple[Any, ...]] = []

    def spy_to(*args: Any, **kwargs: Any) -> DualStreamProposer:
        moved_to.append(args)
        return original_to(*args, **kwargs)

    monkeypatch.setattr(model, "to", spy_to)
    sample = SiteTileSample(
        sample_id="neg_0",
        site_id="site_0",
        terrain=torch.zeros(8, 8, 8, dtype=torch.float32),
        fg_mask=torch.zeros(1, 8, 8, dtype=torch.float32),
        class_mask=torch.zeros(8, 8, dtype=torch.long),
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=False,
    )
    device = torch.device("cpu")
    infer_module._mine_false_positives(
        model,
        [sample],
        device=device,
        score_threshold=0.5,
        max_keep=4,
        round_index=0,
    )
    assert moved_to == [(device,)]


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


def test_cli_train_filters_oversized_positive_masks(tmp_path: Path) -> None:
    """max_pos_fg_fraction drops flood-tile positives while keeping localized masks."""
    manifest_dir = tmp_path / "mask_train"
    manifest_dir.mkdir()
    dem = _ring_dem(64, ring_radius_m=10.0)
    terrain = derive_fixed_metric_stack(dem, RESOLUTION_M)
    specs = (
        ("train", "pos_local", True, "localized"),
        ("train", "pos_flood", True, "flood"),
        ("train", "neg_train", False, "empty"),
        ("val", "neg_val", False, "empty"),
    )
    entries: list[dict[str, object]] = []
    for index, (split, sample_id, positive, mask_kind) in enumerate(specs):
        fg_mask = np.zeros((64, 64), dtype=np.float32)
        class_mask = np.zeros((64, 64), dtype=np.int64)
        if mask_kind == "localized":
            fg_mask[24:40, 24:40] = 1.0
            class_mask[24:40, 24:40] = 1
        elif mask_kind == "flood":
            fg_mask[:, :] = 1.0
            class_mask[:, :] = 1
        terrain_path = manifest_dir / f"terrain_{index}.npy"
        fg_path = manifest_dir / f"fg_{index}.npy"
        class_path = manifest_dir / f"class_{index}.npy"
        np.save(terrain_path, terrain.astype(np.float32))
        np.save(fg_path, fg_mask)
        np.save(class_path, class_mask)
        entries.append(
            {
                "split": split,
                "sample_id": sample_id,
                "site_id": f"site_{index}",
                "terrain": terrain_path.name,
                "fg_mask": fg_path.name,
                "class_mask": class_path.name,
                "is_positive": positive,
                "mean_slope_deg": 2.0 + index,
                "mean_elevation_m": 1000.0,
                "curvature_std": 0.1,
            }
        )
    manifest = manifest_dir / "manifest.json"
    write_json(manifest, entries)
    out = tmp_path / "mask_train_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train",
            "--manifest",
            str(manifest),
            "--max-pos-fg-fraction",
            "0.45",
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--backbone",
            "resnet18",
            "--hidden-dim",
            "8",
            "--epochs",
            "1",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    history = _read_json_object(out / "history.json")
    assert int(cast("int", history["excluded_oversized_positives"])) == 1
    assert int(cast("int", history["train_samples"])) == 2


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
        context = cast("str", entry["context"])
        assert "positive=" not in context
        assert "site=" not in context
        assert "candidate=" not in context
        for token in (
            "max_delta_z_m=",
            "mean_rim_relief_m=",
            "interior_delta_z_m=",
            "closure_ratio=",
            "mean_slope_deg=",
            "support_pts_m2=",
            "lrm_max_residual_m=",
            "mean_elevation_m=",
            "curvature_std=",
        ):
            assert token in context
        assert re.search(r"max_delta_z_m=-?\d+\.\d{3}", context)
        assert re.search(r"closure_ratio=\d+\.\d{2}", context)
        assert re.search(r"mean_slope_deg=\d+\.\d{2}", context)
        assert re.search(r"support_pts_m2=\d+\.\d{2}", context)
        assert re.search(r"lrm_max_residual_m=-?\d+\.\d{3}", context)
        assert re.search(r"mean_elevation_m=-?\d+\.\d", context)
        assert re.search(r"curvature_std=\d+\.\d{4}", context)
        verdict = _as_dict(entry["verdict"])
        observations = [cast("str", item) for item in _as_list(verdict["evidence_observations"])]
        assert observations
        observation_text = " ".join(observations)
        for token in (
            "max_delta_z_m=",
            "mean_rim_relief_m=",
            "interior_delta_z_m=",
            "closure_ratio=",
            "mean_slope_deg=",
            "support_pts_m2=",
            "lrm_max_residual_m=",
            "mean_elevation_m=",
            "curvature_std=",
        ):
            assert token in observation_text
        assert re.search(r"max_delta_z_m=-?\d+\.\d{3}", observation_text)
        assert re.search(r"mean_rim_relief_m=-?\d+\.\d{3}", observation_text)
        assert re.search(r"interior_delta_z_m=-?\d+\.\d{3}", observation_text)
        assert re.search(r"closure_ratio=\d+\.\d{2}", observation_text)
        assert re.search(r"mean_slope_deg=\d+\.\d{2}", observation_text)
        assert re.search(r"support_pts_m2=\d+\.\d{2}", observation_text)
        assert re.search(r"lrm_max_residual_m=-?\d+\.\d{3}", observation_text)
        assert re.search(r"mean_elevation_m=-?\d+\.\d", observation_text)
        assert re.search(r"curvature_std=\d+\.\d{4}", observation_text)
        assert "site=" not in observation_text
        assert "candidate=" not in observation_text
        assert "positive=" not in observation_text
        assert "concrete panel-by-panel observation" not in observation_text
        assert "<specific" not in observation_text
        falsifying = cast("str", verdict["falsifying_check"])
        assert "site=" not in falsifying
        assert "candidate=" not in falsifying
        assert "positive=" not in falsifying
        assert "closure_ratio=" in falsifying
        image_paths = _as_list(entry["images"])
        assert len(image_paths) == 1
        image_path = Path(cast("str", image_paths[0]))
        assert image_path.is_file()
        images.add(str(image_path))
        with Image.open(image_path) as image:
            assert image.size == (768, 512)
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
        user_content = cast("str", _as_dict(messages[1])["content"])
        assistant_content = cast("str", _as_dict(messages[2])["content"])
        for content in (user_content, assistant_content):
            assert "site=" not in content
            assert "candidate=" not in content
            assert "positive=" not in content
        for token in (
            "max_delta_z_m=",
            "mean_rim_relief_m=",
            "interior_delta_z_m=",
            "closure_ratio=",
            "mean_slope_deg=",
            "support_pts_m2=",
            "lrm_max_residual_m=",
            "mean_elevation_m=",
            "curvature_std=",
        ):
            assert token in user_content
        verdict = _as_dict(json.loads(assistant_content))
        assert verdict["backend"] == "plate_sft"


def test_build_vlm_sft_hard_decoys_cover_all_negative_hypotheses(tmp_path: Path) -> None:
    """hard_decoys adds calibrated plates across all four non-archaeological hypotheses."""
    manifest_dir = tmp_path / "decoy_train"
    manifest_dir.mkdir()
    dem = _ring_dem(64, ring_radius_m=10.0)
    entries: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    for role, site_id, positive in (
        ("train", "pos_decoy", True),
        ("train", "neg_decoy", False),
    ):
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
    out = tmp_path / "decoy_sft"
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
            "1",
            "--max-neg",
            "1",
            "--hard-decoys",
            "4",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = _read_json_object(out / "sft_manifest.json")
    assert int(cast("int", payload["count"])) == 6
    records = [_as_dict(item) for item in _as_list(payload["records"])]
    decoys = [record for record in records if str(record["candidate_id"]).startswith("hard_decoy_")]
    assert len(decoys) == 4
    expected_hypotheses = {
        "modern_ranching_or_mining",
        "hydrology_or_drainage",
        "natural_geology",
        "lidar_artifact",
    }
    assert {str(record["hypothesis"]) for record in decoys} == expected_hypotheses
    metric_tokens = (
        "max_delta_z_m=",
        "mean_rim_relief_m=",
        "interior_delta_z_m=",
        "closure_ratio=",
        "mean_slope_deg=",
        "support_pts_m2=",
        "lrm_max_residual_m=",
        "mean_elevation_m=",
        "curvature_std=",
    )
    for record in decoys:
        assert bool(record["is_positive"]) is False
        verdict = _as_dict(record["verdict"])
        assert verdict["winning_hypothesis"] == record["hypothesis"]
        assert verdict["winning_hypothesis"] in expected_hypotheses
        calibrated = float(cast("float", verdict["calibrated_arch_prob"]))
        assert 0.08 <= calibrated <= 0.22
        context = cast("str", record["context"])
        for forbidden in ("site=", "candidate=", "positive="):
            assert forbidden not in context
        for token in metric_tokens:
            assert token in context
        observation_text = " ".join(
            cast("str", item) for item in _as_list(verdict["evidence_observations"])
        )
        for token in metric_tokens:
            assert token in observation_text
        assert "site=" not in observation_text
        assert "candidate=" not in observation_text
        for image_path in _as_list(record["images"]):
            assert Path(cast("str", image_path)).is_file()


def _section_report(
    *,
    closure_ratio: float,
    mean_rim_relief_m: float,
    max_delta_z_m: float,
) -> CrossSectionReport:
    empty = np.zeros(4, dtype=np.float32)
    return CrossSectionReport(
        center_yx=(10.0, 10.0),
        radius_m=10.0,
        resolution_m=RESOLUTION_M,
        max_delta_z_m=max_delta_z_m,
        mean_rim_relief_m=mean_rim_relief_m,
        interior_delta_z_m=0.05,
        closure_ratio=closure_ratio,
        mean_slope_deg=4.0,
        n_spokes=4,
        distances_m=empty,
        spokes_detrended_m=np.zeros((4, 4), dtype=np.float32),
    )


def test_render_and_critic_context_omits_proposer_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 3 critic never sees Stage 1 proposer score or identifying site tokens."""
    dem = _ring_dem(64, ring_radius_m=10.0)
    support = np.full(dem.shape, 8.0, dtype=np.float64)
    stack = np.asarray(
        derive_fixed_metric_stack(dem, RESOLUTION_M, support_pts_m2=support),
        dtype=np.float32,
    )
    tile = infer_module._EvalTile(
        site_id="hidden_site_name",
        role="test",
        lat=35.0,
        lon=-111.0,
        bounds_32612=(0.0, 0.0, 32.0, 32.0),
        resolution_m=RESOLUTION_M,
        dem_path=None,
        dem=dem,
        terrain=stack,
        support=support,
        aerial=None,
        vectors_dir=None,
        sensitivity="public",
        references=(),
    )
    box = ProposerBox(
        bbox_yx=(10.0, 10.0, 30.0, 30.0),
        center_yx=(20.0, 20.0),
        radius_m=10.0,
        score=0.912,
        class_name="enclosure",
        area_m2=math.pi * 10.0 * 10.0,
    )
    candidate = infer_module._Candidate(
        candidate_id="hidden_candidate_id",
        tile=tile,
        box=box,
        lat=35.0,
        lon=-111.0,
        decision=infer_module.VetoDecision(
            passed=True,
            reasons=[],
            metrics={"support_pts_m2": 8.0},
        ),
        section=_section_report(closure_ratio=0.9, mean_rim_relief_m=0.5, max_delta_z_m=1.0),
    )
    seen_contexts: list[str] = []

    class _StubCritic:
        @staticmethod
        def judge_plate(plate_path: Path | str, *, context: str = "") -> CriticVerdict:
            del plate_path
            seen_contexts.append(context)
            return CriticVerdict.model_validate(
                {
                    "scores": dict.fromkeys(HYPOTHESIS_NAMES, 0.2),
                    "winning_hypothesis": "natural_geology",
                    "calibrated_arch_prob": 0.2,
                    "evidence_observations": ["ring visible in DEM panel"],
                    "falsifying_check": "field excavation",
                    "backend": "stub",
                }
            )

    def fake_build_critic(
        _backend: str,
        *,
        model: str | None,
        adapter: Path | None,
    ) -> Any:
        del model, adapter
        return _StubCritic()

    monkeypatch.setattr(infer_module, "_build_critic", fake_build_critic)
    updated, plates_written, verdicts, failures = infer_module._render_and_critic(
        [candidate],
        tmp_path / "render_out",
        max_critic_plates=1,
        critic_backend="ollama",
        critic_model=None,
        critic_adapter=None,
    )
    assert plates_written == 1
    assert verdicts == {"hidden_site_name": 1}
    assert failures == {}
    assert len(updated) == 1
    assert updated[0].critic_verdict is not None
    assert len(seen_contexts) == 1
    context = seen_contexts[0]
    for forbidden in ("score=", "site=", "candidate=", "positive="):
        assert forbidden not in context
    assert "hidden_site_name" not in context
    assert "hidden_candidate_id" not in context
    assert "score" not in context


def test_positive_hypothesis_verdict_scales_with_terrain_evidence() -> None:
    """Calibrated arch probability rises monotonically with terrain evidence for both polarities."""
    strong_section = _section_report(
        closure_ratio=0.9,
        mean_rim_relief_m=0.55,
        max_delta_z_m=1.4,
    )
    weak_section = _section_report(
        closure_ratio=0.1,
        mean_rim_relief_m=0.05,
        max_delta_z_m=0.1,
    )
    strong_lrm = 0.7
    weak_lrm = 0.05

    strong_prob = infer_module._estimate_calibrated_arch_prob(
        positive=True,
        section=strong_section,
        lrm_max_residual_m=strong_lrm,
    )
    weak_prob = infer_module._estimate_calibrated_arch_prob(
        positive=True,
        section=weak_section,
        lrm_max_residual_m=weak_lrm,
    )
    assert strong_prob > weak_prob
    assert 0.62 <= weak_prob < strong_prob <= 0.92

    strong_negative_prob = infer_module._estimate_calibrated_arch_prob(
        positive=False,
        section=strong_section,
        lrm_max_residual_m=strong_lrm,
    )
    weak_negative_prob = infer_module._estimate_calibrated_arch_prob(
        positive=False,
        section=weak_section,
        lrm_max_residual_m=weak_lrm,
    )
    assert strong_negative_prob > weak_negative_prob
    assert 0.05 <= weak_negative_prob < strong_negative_prob <= 0.28

    for positive in (True, False):
        verdict = infer_module._positive_hypothesis_verdict(
            positive=positive,
            winner="natural_geology" if not positive else "archaeological_earthwork",
            section=strong_section,
            mean_support_pts_m2=8.0,
            lrm_max_residual_m=strong_lrm,
            mean_elevation_m=1000.0,
            curvature_std=0.02,
        )
        parsed = CriticVerdict.model_validate(verdict.model_dump(mode="json"))
        assert parsed.backend == "plate_sft"
        assert set(parsed.scores) == set(HYPOTHESIS_NAMES)
        winner = parsed.winning_hypothesis
        assert parsed.scores[winner] == max(parsed.scores.values())
        if positive:
            assert parsed.winning_hypothesis == "archaeological_earthwork"
            assert parsed.calibrated_arch_prob == strong_prob
            assert parsed.calibrated_arch_prob >= 0.62
        else:
            assert parsed.winning_hypothesis == "natural_geology"
            assert parsed.calibrated_arch_prob == strong_negative_prob
            assert parsed.calibrated_arch_prob < 0.5


def test_build_vlm_sft_hard_positives_calibrated_and_leak_free(tmp_path: Path) -> None:
    """hard_positives appends planted positive records with continuous calibrated probabilities."""
    manifest = tmp_path / "empty_manifest.json"
    write_json(manifest, {"train": [], "val": []})
    out = tmp_path / "hard_pos_sft"
    count = infer_module.build_vlm_sft_from_train_manifest(
        manifest,
        out,
        max_pos=0,
        max_neg=0,
        seed=7,
        hard_positives=4,
    )
    assert count == 4
    payload = _read_json_object(out / "sft_manifest.json")
    assert int(cast("int", payload["count"])) == 4
    records = [_as_dict(item) for item in _as_list(payload["records"])]
    assert [str(record["candidate_id"]) for record in records] == [
        f"hard_pos_{index:03d}" for index in range(4)
    ]
    assert {str(record["hypothesis"]) for record in records} == {"archaeological_earthwork"}
    calibrated_values: list[float] = []
    expected_classes = {"enclosure", "compound", "mound", "linear_earthwork"}
    for record in records:
        assert bool(record["is_positive"]) is True
        verdict = _as_dict(record["verdict"])
        assert verdict["winning_hypothesis"] == "archaeological_earthwork"
        calibrated = float(cast("float", verdict["calibrated_arch_prob"]))
        assert 0.62 <= calibrated <= 0.92
        calibrated_values.append(calibrated)
        context = cast("str", record["context"])
        for forbidden in ("score=", "site=", "candidate=", "positive=", "hard_pos_"):
            assert forbidden not in context
        assert re.search(r"class=(enclosure|compound|mound|linear_earthwork)", context)
        observations = " ".join(
            cast("str", item) for item in _as_list(verdict["evidence_observations"])
        )
        for forbidden in ("score=", "site=", "candidate=", "positive=", "hard_pos_"):
            assert forbidden not in observations
        for image_path in _as_list(record["images"]):
            assert Path(cast("str", image_path)).is_file()
    assert len(set(calibrated_values)) > 1
    observed_classes: set[str] = set()
    for record in records:
        match = re.search(r"class=(\S+)", cast("str", record["context"]))
        assert match is not None
        observed_classes.add(match.group(1))
    assert observed_classes == expected_classes
    lines = (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4


def test_cli_build_vlm_sft_rejects_negative_hard_positives(tmp_path: Path) -> None:
    """--hard-positives rejects negative values with a usage error."""
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"train": [], "val": []})
    result = CliRunner().invoke(
        app,
        [
            "build-vlm-sft",
            "--train-manifest",
            str(manifest),
            "--out",
            str(tmp_path / "out"),
            "--hard-positives",
            "-1",
        ],
    )
    assert result.exit_code != 0
    assert "--hard-positives must be non-negative" in result.output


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
            assert image.size == (768, 512)
    assert int(cast("int", summary["evidence_records"])) == 3
    assert int(cast("int", summary["public_catalog_records"])) == 2
    assert int(cast("int", summary["public_catalog_withheld"])) == 1
    proposer_only = _as_dict(summary["proposer_only_metrics"])
    assert int(cast("int", proposer_only["n_decoded_test"])) == 2
    assert int(cast("int", proposer_only["n_decoded_negative_control"])) == 1
    assert int(cast("int", proposer_only["n_matched"])) == 2
    assert float(cast("float", proposer_only["recall"])) == pytest.approx(1.0)
    assert float(cast("float", proposer_only["precision"])) == pytest.approx(1.0)
    assert float(cast("float", proposer_only["negative_control_fp_per_km2"])) == pytest.approx(
        1.0 / expected_tile_area_km2
    )
    post_critic = _as_dict(summary["post_critic_metrics"])
    assert int(cast("int", post_critic["n_surviving_test"])) == 0
    assert int(cast("int", post_critic["n_surviving_negative_control"])) == 0
    assert int(cast("int", post_critic["n_matched"])) == 0
    assert float(cast("float", post_critic["recall"])) == pytest.approx(0.0)
    assert float(cast("float", post_critic["precision"])) == pytest.approx(0.0)
    assert float(cast("float", post_critic["negative_control_fp_per_km2"])) == pytest.approx(0.0)
    by_site = _as_dict(summary["by_site"])
    assert set(by_site) == {"test_public_ring", "test_restricted_ring", "neg_control_ring"}
    for site_id in ("test_public_ring", "test_restricted_ring"):
        site = _as_dict(by_site[site_id])
        assert site["role"] == "test"
        assert int(cast("int", site["n_decoded"])) == 1
        assert int(cast("int", site["n_veto_passed"])) == 1
        assert int(cast("int", site["n_matched"])) == 1
        assert int(cast("int", site["n_critic_verdicts"])) == 0
        assert int(cast("int", site["n_critic_failures"])) == 0
        assert float(cast("float", site["max_score"])) == pytest.approx(0.91)
        assert site["veto_reasons"] == []
    negative = _as_dict(by_site["neg_control_ring"])
    assert negative["role"] == "negative_control"
    assert int(cast("int", negative["n_decoded"])) == 1
    assert int(cast("int", negative["n_veto_passed"])) == 1
    assert int(cast("int", negative["n_matched"])) == 0
    assert int(cast("int", negative["n_critic_verdicts"])) == 0
    assert float(cast("float", negative["max_score"])) == pytest.approx(0.91)
    assert negative["veto_reasons"] == []


def test_run_site_evaluation_handles_critic_value_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One malformed critic verdict is warned and counted without aborting the evaluation."""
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

    def site_entry(site_id: str, *, lat: float, lon: float) -> dict[str, object]:
        paths = _write_npy_tile(manifest_dir, site_id, dem=dem, positive=True)
        center_x, center_y = to_metric.transform(lon, lat)
        half_m = 128.0 * RESOLUTION_M / 2.0
        bounds_32612 = [
            float(center_x) - half_m,
            float(center_y) - half_m,
            float(center_x) + half_m,
            float(center_y) + half_m,
        ]
        _write_empty_vector_layers(manifest_dir / "vectors" / site_id)
        return {
            "site_id": site_id,
            "sample_id": site_id,
            "role": "test",
            "lat": lat,
            "lon": lon,
            "bounds_32612": bounds_32612,
            "resolution_m": RESOLUTION_M,
            **paths,
            "aerial": None,
            "vectors_dir": f"vectors/{site_id}",
            "references": [
                {
                    "item_id": f"{site_id}_ref_00",
                    "site_id": site_id,
                    "lat": lat,
                    "lon": lon,
                    "radius_m": 12.0,
                    "bbox_px": bbox_px,
                }
            ],
            "sensitivity": "public",
            "is_positive": True,
        }

    manifest = manifest_dir / "test_manifest.json"
    write_json(
        manifest,
        {
            "test": [
                site_entry("test_a_ring", lat=35.0, lon=-111.0),
                site_entry("test_b_ring", lat=35.2, lon=-111.2),
            ],
            "negative_control": [],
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
        center_y = int(terrain.shape[-2]) / 2.0
        center_x = int(terrain.shape[-1]) / 2.0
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

    seen_contexts: list[str] = []

    class _StubCritic:
        @staticmethod
        def judge_plate(plate_path: Path | str, *, context: str = "") -> CriticVerdict:
            seen_contexts.append(context)
            if "test_a_ring" in Path(plate_path).name:
                msg = "malformed critic verdict JSON"
                raise ValueError(msg)
            return CriticVerdict.model_validate(
                {
                    "scores": dict.fromkeys(HYPOTHESIS_NAMES, 0.2),
                    "winning_hypothesis": "natural_geology",
                    "calibrated_arch_prob": 0.2,
                    "evidence_observations": ["ring visible in DEM panel"],
                    "falsifying_check": "field excavation",
                    "backend": "stub",
                }
            )

    def fake_build_critic(
        _backend: str,
        *,
        model: str | None,
        adapter: Path | None,
    ) -> Any:
        del model, adapter
        return _StubCritic()

    monkeypatch.setattr(infer_module, "_predict_tile_boxes", fake_predict)
    monkeypatch.setattr(infer_module, "_build_critic", fake_build_critic)
    out = tmp_path / "eval_out"
    with caplog.at_level("WARNING"):
        summary = infer_module.run_site_evaluation(
            checkpoint=checkpoint,
            test_manifest=manifest,
            out_dir=out,
            backbone="resnet18",
            aerial_backbone=None,
            hidden_dim=8,
            device="cpu",
            score_threshold=0.30,
            critic_backend="ollama",
            max_critic_plates=2,
        )
    assert int(cast("int", summary["n_plates"])) == 2
    assert int(cast("int", summary["n_critic_verdicts"])) == 1
    assert int(cast("int", summary["n_critic_failures"])) == 1
    persisted = _read_json_object(out / "eval_summary.json")
    assert int(cast("int", persisted["n_critic_failures"])) == 1
    expected_warning = "critic failed for candidate test_a_ring__c000"
    assert any(expected_warning in record.message for record in caplog.records)
    assert len(seen_contexts) == 2
    for context in seen_contexts:
        assert "site=" not in context
        assert "candidate=" not in context
        assert "positive=" not in context
        assert "test_a_ring" not in context
        assert "test_b_ring" not in context
        assert "class=enclosure" in context
        assert "score=" not in context
        for token in (
            "max_delta_z_m=",
            "mean_rim_relief_m=",
            "interior_delta_z_m=",
            "closure_ratio=",
            "mean_slope_deg=",
            "support_pts_m2=",
            "lrm_max_residual_m=",
            "mean_elevation_m=",
            "curvature_std=",
        ):
            assert token in context
        assert re.search(r"max_delta_z_m=-?\d+\.\d{3}", context)
        assert re.search(r"closure_ratio=\d+\.\d{2}", context)
        assert re.search(r"mean_slope_deg=\d+\.\d{2}", context)
        assert re.search(r"support_pts_m2=\d+\.\d{2}", context)
        assert re.search(r"lrm_max_residual_m=-?\d+\.\d{3}", context)
        assert re.search(r"mean_elevation_m=-?\d+\.\d", context)
        assert re.search(r"curvature_std=\d+\.\d{4}", context)
    site_breakdown = _as_dict(persisted["by_site"])
    assert set(site_breakdown) == {"test_a_ring", "test_b_ring"}
    site_a = _as_dict(site_breakdown["test_a_ring"])
    assert int(cast("int", site_a["n_critic_failures"])) == 1
    assert int(cast("int", site_a["n_critic_verdicts"])) == 0
    assert site_a["veto_reasons"] == []
    site_b = _as_dict(site_breakdown["test_b_ring"])
    assert int(cast("int", site_b["n_critic_verdicts"])) == 1
    assert int(cast("int", site_b["n_matched"])) == 1
    assert site_b["veto_reasons"] == []
    proposer_only = _as_dict(persisted["proposer_only_metrics"])
    assert int(cast("int", proposer_only["n_decoded_test"])) == 2
    assert int(cast("int", proposer_only["n_decoded_negative_control"])) == 0
    assert int(cast("int", proposer_only["n_matched"])) == 2
    assert float(cast("float", proposer_only["recall"])) == pytest.approx(1.0)
    assert float(cast("float", proposer_only["precision"])) == pytest.approx(1.0)
    post_critic = _as_dict(persisted["post_critic_metrics"])
    assert int(cast("int", post_critic["n_surviving_test"])) == 0
    assert int(cast("int", post_critic["n_surviving_negative_control"])) == 0
    assert int(cast("int", post_critic["n_matched"])) == 0
    assert float(cast("float", post_critic["recall"])) == pytest.approx(0.0)
    assert float(cast("float", post_critic["precision"])) == pytest.approx(0.0)
    ledger = EvidenceLedger(out / "evidence.jsonl")
    records = ledger.read_all(verify=True)
    assert len(records) == 2
    assert all(record.verify_seal() for record in records)
    by_site = {record.site_hint: record for record in records}
    assert by_site["test_a_ring"].critic_verdict is None
    scored_verdict = by_site["test_b_ring"].critic_verdict
    assert isinstance(scored_verdict, dict)
    assert scored_verdict["winning_hypothesis"] == "natural_geology"
    assert len(sorted((out / "plates").glob("*.png"))) == 2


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


def _write_ept_index(tmp_path: Path, *, name: str = "AZ_Site") -> Any:
    cache_path = tmp_path / "_ept_resources.geojson"
    write_json(
        cache_path,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": name},
                    "geometry": _polygon_geometry(-111.5, 31.5, -110.5, 32.5),
                }
            ],
        },
    )
    return load_ept_index(cache_path)


def _make_site(site_id: str, *, role: str = "train") -> SitePlan:
    return SitePlan(
        site_id=site_id,
        role=role,
        lat=32.1,
        lon=-110.95,
        center_32612=(500064.0, 3600064.0),
        is_positive=role != "negative_control",
        sensitivity="public",
        named_aoi=False,
    )


def _marker_rasters(source_mode: str) -> Any:
    return ingest_module._TileRasters(
        dem=np.full((4, 4), 1000.0, dtype=np.float64),
        support=np.full((4, 4), 9.0, dtype=np.float32),
        source_mode=cast("Any", source_mode),
    )


def test_find_matching_ept_urls_handles_url_and_name_properties(tmp_path: Path) -> None:
    cache_path = tmp_path / "_ept_resources.geojson"
    write_json(
        cache_path,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"url": "s3://usgs-lidar-public/AZ_Alpha/ept.json"},
                    "geometry": _polygon_geometry(-112.4, 32.6, -111.6, 33.4),
                },
                {
                    "type": "Feature",
                    "properties": {"name": "AZ_Beta"},
                    "geometry": _polygon_geometry(-112.2, 32.9, -111.8, 33.2),
                },
                {
                    "type": "Feature",
                    "properties": {"name": "NM_Far"},
                    "geometry": _polygon_geometry(-106.0, 35.0, -105.0, 36.0),
                },
            ],
        },
    )
    index = load_ept_index(cache_path)
    matches = find_matching_ept_urls(index, (-112.3, 33.0, -111.7, 33.6))
    assert len(matches) == 2
    assert set(matches) == {
        "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/AZ_Alpha/ept.json",
        "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/AZ_Beta/ept.json",
    }
    assert matches[0].endswith("/AZ_Alpha/ept.json")
    assert find_matching_ept_urls(index, (-100.0, 40.0, -99.0, 41.0)) == []


def test_load_ept_index_returns_empty_for_corrupt_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "_ept_resources.geojson"
    cache_path.write_text("not-json", encoding="utf-8")
    index = load_ept_index(cache_path)
    assert index.urls == ()
    assert find_matching_ept_urls(index, EPT_BBOX_WGS84) == []


def test_build_ept_dfm_pipeline_emits_expected_stages(tmp_path: Path) -> None:
    out_tif = tmp_path / "ept_dfm.tif"
    pipeline = build_ept_dfm_pipeline(
        "https://example.test/ept.json",
        EPT_BOUNDS_32612,
        metric_crs="EPSG:32612",
        resolution_m=RESOLUTION_M,
        out_tif=out_tif,
    )
    stages = cast("list[dict[str, object]]", pipeline["pipeline"])
    assert [stage["type"] for stage in stages] == [
        "readers.ept",
        "filters.reprojection",
        "filters.range",
        "writers.gdal",
    ]
    reader = stages[0]
    assert reader["filename"] == "https://example.test/ept.json"
    transformer = Transformer.from_crs("EPSG:32612", "EPSG:3857", always_xy=True)
    xs, ys = transformer.transform(
        [EPT_BOUNDS_32612[0] - 32.0, EPT_BOUNDS_32612[2] + 32.0] * 2,
        [
            EPT_BOUNDS_32612[1] - 32.0,
            EPT_BOUNDS_32612[1] - 32.0,
            EPT_BOUNDS_32612[3] + 32.0,
            EPT_BOUNDS_32612[3] + 32.0,
        ],
    )
    xmin = min(float(value) for value in xs)
    xmax = max(float(value) for value in xs)
    ymin = min(float(value) for value in ys)
    ymax = max(float(value) for value in ys)
    assert reader["bounds"] == f"([{xmin},{xmax}],[{ymin},{ymax}])"
    assert stages[1]["out_srs"] == "EPSG:32612"
    assert stages[2]["limits"] == "Classification[2:2]"
    writer = stages[3]
    assert writer["filename"] == str(out_tif)
    assert writer["resolution"] == RESOLUTION_M
    assert writer["output_type"] == "idw,count"
    assert writer["gdaldriver"] == "GTiff"


async def test_fetch_site_rasters_prefers_ept_dfm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = _make_site("site_ept", role="test")
    calls: list[str] = []

    async def fake_fetch_ept(ept_urls: list[str], **kwargs: object) -> Any:
        del kwargs
        await anyio.lowlevel.checkpoint()
        calls.append(f"ept:{len(ept_urls)}")
        return _marker_rasters("ql1_ept_dfm")

    async def unexpected(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        msg = "unexpected fetcher call"
        raise AssertionError(msg)

    monkeypatch.setattr(ingest_module, "_fetch_ept_dfm", fake_fetch_ept)
    monkeypatch.setattr(ingest_module, "_fetch_ql1_dfm", unexpected)
    monkeypatch.setattr(ingest_module, "_fetch_dem_cog", unexpected)
    rasters = await ingest_module._fetch_site_rasters(
        US3DEP(),
        site=site,
        bounds=EPT_BOUNDS_32612,
        bbox_wgs84=EPT_BBOX_WGS84,
        metric_crs="EPSG:32612",
        tile_size=256,
        resolution_m=RESOLUTION_M,
        use_ql1=True,
        work_dir=tmp_path / "work",
        ept_index=_write_ept_index(tmp_path),
    )
    assert rasters.source_mode == "ql1_ept_dfm"
    assert calls == ["ept:1"]


@pytest.mark.parametrize("ept_state", ["error", "miss"])
async def test_fetch_site_rasters_skips_slow_laz_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ept_state: str,
) -> None:
    site = _make_site("site_fallback", role="train")
    ept_index = _write_ept_index(tmp_path) if ept_state == "error" else None
    calls: list[str] = []

    async def maybe_fetch_ept(ept_urls: list[str], **kwargs: object) -> Any:
        del kwargs
        await anyio.lowlevel.checkpoint()
        calls.append(f"ept:{len(ept_urls)}")
        msg = "EPT PDAL failed"
        raise RuntimeError(msg)

    async def maybe_fetch_laz(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        calls.append("laz")
        return _marker_rasters("ql1_laz_dfm")

    async def fake_fetch_cog(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        calls.append("cog")
        return _marker_rasters("dem_1m_cog")

    monkeypatch.setattr(ingest_module, "_fetch_ept_dfm", maybe_fetch_ept)
    monkeypatch.setattr(ingest_module, "_fetch_ql1_dfm", maybe_fetch_laz)
    monkeypatch.setattr(ingest_module, "_fetch_dem_cog", fake_fetch_cog)
    rasters = await ingest_module._fetch_site_rasters(
        US3DEP(),
        site=site,
        bounds=EPT_BOUNDS_32612,
        bbox_wgs84=EPT_BBOX_WGS84,
        metric_crs="EPSG:32612",
        tile_size=256,
        resolution_m=RESOLUTION_M,
        use_ql1=True,
        work_dir=tmp_path / "work",
        ept_index=ept_index,
    )
    assert rasters.source_mode == "dem_1m_cog"
    assert "laz" not in calls
    assert calls[-1] == "cog"
    if ept_state == "miss":
        assert not any(call.startswith("ept:") for call in calls)
    else:
        assert calls[0] == "ept:1"


async def test_fetch_site_rasters_uses_slow_laz_when_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = _make_site("site_slow_laz", role="train")
    calls: list[str] = []

    async def fail_ept(ept_urls: list[str], **kwargs: object) -> Any:
        del kwargs
        await anyio.lowlevel.checkpoint()
        calls.append(f"ept:{len(ept_urls)}")
        msg = "EPT failed"
        raise RuntimeError(msg)

    async def fake_laz(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        calls.append("laz")
        return _marker_rasters("ql1_laz_dfm")

    async def fail_cog(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        msg = "DEM COG should not be reached"
        raise AssertionError(msg)

    monkeypatch.setattr(ingest_module, "_fetch_ept_dfm", fail_ept)
    monkeypatch.setattr(ingest_module, "_fetch_ql1_dfm", fake_laz)
    monkeypatch.setattr(ingest_module, "_fetch_dem_cog", fail_cog)
    rasters = await ingest_module._fetch_site_rasters(
        US3DEP(),
        site=site,
        bounds=EPT_BOUNDS_32612,
        bbox_wgs84=EPT_BBOX_WGS84,
        metric_crs="EPSG:32612",
        tile_size=256,
        resolution_m=RESOLUTION_M,
        use_ql1=True,
        work_dir=tmp_path / "work",
        ept_index=_write_ept_index(tmp_path),
        allow_slow_laz=True,
    )
    assert rasters.source_mode == "ql1_laz_dfm"
    assert calls == ["ept:1", "laz"]


async def test_skip_ql1_disables_test_aoi_ql1_fetching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = _make_site("aoi_test_skip", role="test")
    train_site = _make_site("aoi_train_skip", role="train")
    ql1_ids = ingest_module._assign_ql1_ids(
        test_plans=[site],
        train_plans=[train_site],
        val_plans=[],
        neg_plans=[],
        max_ql1_sites=80,
        skip_ql1=True,
    )
    assert ql1_ids == set()
    enabled_ids = ingest_module._assign_ql1_ids(
        test_plans=[site],
        train_plans=[train_site],
        val_plans=[],
        neg_plans=[],
        max_ql1_sites=80,
    )
    assert enabled_ids == {"aoi_test_skip", "aoi_train_skip"}
    calls: list[str] = []

    async def unexpected(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        msg = "QL1 fetchers should not run when skip_ql1 is enabled"
        raise AssertionError(msg)

    async def fake_cog(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        await anyio.lowlevel.checkpoint()
        calls.append("cog")
        return _marker_rasters("dem_1m_cog")

    monkeypatch.setattr(ingest_module, "_fetch_ept_dfm", unexpected)
    monkeypatch.setattr(ingest_module, "_fetch_ql1_dfm", unexpected)
    monkeypatch.setattr(ingest_module, "_fetch_dem_cog", fake_cog)
    rasters = await ingest_module._fetch_site_rasters(
        US3DEP(),
        site=site,
        bounds=EPT_BOUNDS_32612,
        bbox_wgs84=EPT_BBOX_WGS84,
        metric_crs="EPSG:32612",
        tile_size=256,
        resolution_m=RESOLUTION_M,
        use_ql1=site.site_id in ql1_ids,
        work_dir=tmp_path / "work",
        ept_index=_write_ept_index(tmp_path),
    )
    assert rasters.source_mode == "dem_1m_cog"
    assert calls == ["cog"]


def test_background_negative_inherits_ql1_eligibility_from_parent() -> None:
    """Paired *_bg negatives get QL1 whenever their parent site is selected."""
    parent = _make_site("arch_cluster_0000", role="train")
    background = SitePlan(
        site_id=f"{parent.site_id}_bg",
        role="train",
        lat=parent.lat,
        lon=parent.lon,
        center_32612=(parent.center_32612[0] + 800.0, parent.center_32612[1]),
        is_positive=False,
        sensitivity=parent.sensitivity,
        named_aoi=False,
        source_polygons=(),
    )
    unselected_parent = _make_site("arch_cluster_0001", role="train")
    unselected_background = SitePlan(
        site_id=f"{unselected_parent.site_id}_bg",
        role="train",
        lat=unselected_parent.lat,
        lon=unselected_parent.lon,
        center_32612=(
            unselected_parent.center_32612[0] + 800.0,
            unselected_parent.center_32612[1],
        ),
        is_positive=False,
        sensitivity=unselected_parent.sensitivity,
        named_aoi=False,
        source_polygons=(),
    )
    ql1_ids = ingest_module._assign_ql1_ids(
        test_plans=[],
        train_plans=[parent, unselected_parent],
        val_plans=[],
        neg_plans=[],
        background_plans=[background, unselected_background],
        max_ql1_sites=1,
    )
    assert ql1_ids == {"arch_cluster_0000", "arch_cluster_0000_bg"}
    val_parent = _make_site("aoi_val_pair", role="val")
    val_background = SitePlan(
        site_id=f"{val_parent.site_id}_bg",
        role="val",
        lat=val_parent.lat,
        lon=val_parent.lon,
        center_32612=(val_parent.center_32612[0], val_parent.center_32612[1] + 800.0),
        is_positive=False,
        sensitivity=val_parent.sensitivity,
        named_aoi=False,
        source_polygons=(),
    )
    val_ql1_ids = ingest_module._assign_ql1_ids(
        test_plans=[],
        train_plans=[],
        val_plans=[val_parent],
        neg_plans=[],
        background_plans=[val_background],
        max_ql1_sites=1,
    )
    assert val_ql1_ids == {"aoi_val_pair", "aoi_val_pair_bg"}
    assert (
        ingest_module._assign_ql1_ids(
            test_plans=[],
            train_plans=[parent],
            val_plans=[],
            neg_plans=[],
            background_plans=[background],
            max_ql1_sites=1,
            skip_ql1=True,
        )
        == set()
    )


def test_val_positive_sites_get_site_disjoint_background_negatives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Val positives pair with val *_bg negatives kept clear of test/negative/train sites."""
    to_metric = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    val_lat, val_lon = 32.1, -110.95
    val_x, val_y = to_metric.transform(val_lon, val_lat)
    train_lon, train_lat = to_wgs84.transform(val_x + 2100.0, val_y)
    region = RegionConfig(
        region="synthetic_val_bg",
        name="Synthetic val background test",
        metric_crs="EPSG:32612",
        bounds=(-111.2, 31.9, -110.7, 32.3),
        aois={
            "train_site_alpha": AoiSpec(
                center=(float(train_lat), float(train_lon)),
                role="train",
            ),
            "val_site_alpha": AoiSpec(center=(val_lat, val_lon), role="val"),
        },
    )
    labels = tmp_path / "labels.geojson"
    write_json(
        labels,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "far_polygon"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [-100.0, 40.0],
                                [-99.99, 40.0],
                                [-99.99, 40.01],
                                [-100.0, 40.0],
                            ]
                        ],
                    },
                }
            ],
        },
    )

    def fake_load_region_config(region_name: str) -> RegionConfig:
        del region_name
        return region

    monkeypatch.setattr(ingest_module, "load_region_config", fake_load_region_config)
    prep = ingest_module._prepare_ingest(
        region_name=region.region,
        labels_path=labels,
        max_train_sites=1,
        max_val_sites=1,
        max_neg_sites=1,
        max_ql1_sites=80,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
    )
    assert [plan.site_id for plan in prep.val_plans] == ["val_site_alpha"]
    assert [plan.site_id for plan in prep.val_backgrounds] == ["val_site_alpha_bg"]
    val_background = prep.val_backgrounds[0]
    assert val_background.role == "val"
    assert not val_background.is_positive
    assert val_background.sensitivity == prep.val_plans[0].sensitivity
    assert val_background.center_32612 == pytest.approx(
        (val_x, val_y + ingest_module.BACKGROUND_OFFSET_M)
    )
    assert "val_site_alpha_bg" in prep.ql1_site_ids
    assert "val_site_alpha" in prep.ql1_site_ids
    train_ids = {plan.site_id for plan in prep.train_sites}
    assert train_ids.isdisjoint({plan.site_id for plan in (*prep.val_plans, *prep.val_backgrounds)})
    tile = ingest_module.DEFAULT_TILE_SIZE
    resolution = ingest_module.DEFAULT_RESOLUTION_M
    val_box = box(
        *ingest_module._tile_bounds(
            val_background.center_32612, tile_size=tile, resolution_m=resolution
        )
    )
    for plan in prep.train_sites:
        train_box = box(
            *ingest_module._tile_bounds(plan.center_32612, tile_size=tile, resolution_m=resolution)
        )
        assert val_box.distance(train_box) > ingest_module.LEAKAGE_MARGIN_M

    def sample(site_id: str, *, is_positive: bool) -> SiteTileSample:
        return SiteTileSample(
            sample_id=site_id,
            site_id=site_id,
            terrain=np.zeros((1, 1), dtype=np.float32),
            fg_mask=np.zeros((1, 1), dtype=np.float32),
            class_mask=np.zeros((1, 1), dtype=np.int64),
            mean_slope_deg=0.0,
            mean_elevation_m=0.0,
            curvature_std=0.0,
            is_positive=is_positive,
        )

    assert_site_disjoint(
        [sample(plan.site_id, is_positive=plan.is_positive) for plan in prep.train_sites],
        [
            sample(plan.site_id, is_positive=plan.is_positive)
            for plan in (*prep.val_plans, *prep.val_backgrounds)
        ],
    )


def test_localized_clusters_sort_before_oversized_clusters() -> None:
    """Localized site-scale clusters (<= 7500 m^2) sort ahead of oversized clusters."""
    oversized = box(100.0, 100.0, 400.0, 400.0)
    localized_small = box(5000.0, 100.0, 5040.0, 140.0)
    localized_large = box(10000.0, 100.0, 10050.0, 140.0)
    labels = geopandas.GeoDataFrame(
        {"name": ["oversized", "localized_small", "localized_large"]},
        geometry=[oversized, localized_small, localized_large],
        crs="EPSG:32612",
    )
    clusters, excluded_count = cluster_label_polygons(
        labels,
        metric_crs="EPSG:32612",
        merge_radius_m=2000.0,
    )
    assert excluded_count == 0
    assert len(clusters) == 3
    assert [cluster.total_area_m2 for cluster in clusters] == pytest.approx(
        [2000.0, 1600.0, 90000.0]
    )
    assert clusters[0].total_area_m2 <= ingest_module.LOCALIZED_CLUSTER_MAX_AREA_M2
    assert clusters[1].total_area_m2 <= ingest_module.LOCALIZED_CLUSTER_MAX_AREA_M2
    assert clusters[2].total_area_m2 > ingest_module.LOCALIZED_CLUSTER_MAX_AREA_M2


@pytest.mark.parametrize(
    ("failure_mode", "status", "body"),
    [
        ("status", 406, b"<html>406 Not Acceptable</html>"),
        ("status", 200, b"<html>Overpass error page</html>"),
        ("status", 502, b"bad gateway"),
        ("status", 429, b"rate limited"),
        ("timeout", 406, b""),
    ],
)
async def test_overpass_mirror_fallback_advances_past_failures(
    failure_mode: str,
    status: int,
    body: bytes,
) -> None:
    """406/429/5xx, timeouts, and HTML bodies advance to the next working mirror."""
    ingest_module.reset_overpass_circuit_breaker()
    try:
        attempts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            attempts.append(url)
            assert request.headers.get("user-agent") == "earthmark/0.2 (research)"
            if url == ingest_module.OVERPASS_URLS[0]:
                if failure_mode == "timeout":
                    timeout_msg = "mirror timed out"
                    raise httpx.ReadTimeout(timeout_msg, request=request)
                return httpx.Response(status, content=body, headers={"content-type": "text/html"})
            if url == ingest_module.OVERPASS_URLS[1]:
                return httpx.Response(
                    200,
                    json={
                        "elements": [
                            {
                                "type": "way",
                                "tags": {"highway": "residential"},
                                "geometry": [
                                    {"lat": 35.0, "lon": -111.0},
                                    {"lat": 35.001, "lon": -111.001},
                                ],
                            },
                            {
                                "type": "node",
                                "tags": {"building": "yes"},
                                "lat": 35.0,
                                "lon": -111.0,
                            },
                        ],
                    },
                )
            msg = f"unexpected mirror attempt: {url}"
            raise AssertionError(msg)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            hit, features_by_layer = await ingest_module._fetch_overpass_layers(
                (-111.0, 35.0, -110.9, 35.1),
                site_id="site_mirror",
                client=client,
                timeout_s=5.0,
            )
        assert hit is True
        assert attempts == [ingest_module.OVERPASS_URLS[0], ingest_module.OVERPASS_URLS[1]]
        assert len(features_by_layer["roads"]) == 1
        assert len(features_by_layer["buildings"]) == 1
        assert features_by_layer["water"] == []
    finally:
        ingest_module.reset_overpass_circuit_breaker()


def test_refresh_overpass_vectors_writes_geojson_for_all_sites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """refresh_overpass_vectors fetches each test and negative-control site and writes GeoJSONs."""
    manifest_dir = tmp_path / "run"
    manifest_dir.mkdir()
    to_metric = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    entries: dict[str, list[dict[str, object]]] = {"test": [], "negative_control": []}
    for role, site_id, lat, lon in (
        ("test", "test_site", 35.0, -111.0),
        ("negative_control", "neg_site", 35.1, -111.1),
    ):
        center_x, center_y = to_metric.transform(lon, lat)
        entries[role].append(
            {
                "site_id": site_id,
                "role": role,
                "lat": lat,
                "lon": lon,
                "bounds_32612": [
                    float(center_x) - 64.0,
                    float(center_y) - 64.0,
                    float(center_x) + 64.0,
                    float(center_y) + 64.0,
                ],
                "resolution_m": RESOLUTION_M,
                "vectors_dir": f"vectors/{site_id}",
            }
        )
    manifest = manifest_dir / "test_manifest.json"
    write_json(manifest, entries)
    calls: list[str] = []

    async def fake_fetch(
        bbox_wgs84: tuple[float, float, float, float],
        *,
        site_id: str,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 45.0,
    ) -> tuple[bool, dict[str, list[dict[str, object]]]]:
        del bbox_wgs84, client, timeout_s
        await anyio.lowlevel.checkpoint()
        calls.append(site_id)
        features_by_layer: dict[str, list[dict[str, object]]] = {name: [] for name in VETO_LAYERS}
        features_by_layer["roads"] = [
            {
                "type": "Feature",
                "properties": {"highway": "residential"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-111.0, 35.0], [-111.001, 35.001]],
                },
            }
        ]
        return True, features_by_layer

    monkeypatch.setattr(ingest_module, "_fetch_overpass_layers", fake_fetch)
    summary = ingest_module.refresh_overpass_vectors(manifest)
    assert summary["sites"] == 2
    assert summary["hits"] == 2
    assert summary["layer_counts"] == {
        "roads": 2,
        "buildings": 0,
        "water": 0,
        "powerlines": 0,
        "mines": 0,
    }
    assert calls == ["test_site", "neg_site"]
    for site_id in ("test_site", "neg_site"):
        vectors_dir = manifest_dir / "vectors" / site_id
        for name in VETO_LAYERS:
            payload = _read_json_object(vectors_dir / f"{name}.geojson")
            assert payload["type"] == "FeatureCollection"
            assert isinstance(payload["features"], list)
        roads = _read_json_object(vectors_dir / "roads.geojson")
        assert len(cast("list[object]", roads["features"])) == 1

    calls.clear()
    skipped_summary = ingest_module.refresh_overpass_vectors(manifest, skip_if_nonempty=True)
    assert calls == []
    assert skipped_summary["sites"] == 2
    assert skipped_summary["hits"] == 0
    assert skipped_summary["layer_counts"]["roads"] == 2


def test_cli_refresh_vectors_reports_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """refresh-vectors CLI command forwards options and prints the summary table."""
    manifest = tmp_path / "test_manifest.json"
    write_json(manifest, {"test": [], "negative_control": []})
    captured: list[tuple[Path, float, bool]] = []

    def fake_refresh(
        test_manifest_path: Path,
        *,
        timeout_s: float = 45.0,
        skip_if_nonempty: bool = False,
    ) -> dict[str, Any]:
        captured.append((test_manifest_path, timeout_s, skip_if_nonempty))
        return {"sites": 3, "hits": 2, "layer_counts": {"roads": 5, "buildings": 1}}

    monkeypatch.setattr("earthmark.cli.refresh_overpass_vectors", fake_refresh)
    result = CliRunner().invoke(
        app,
        [
            "refresh-vectors",
            "--test-manifest",
            str(manifest),
            "--timeout-s",
            "12.5",
            "--skip-if-nonempty",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured == [(manifest, 12.5, True)]
    assert "Sites" in result.output
    assert "Layer counts" in result.output
    assert "roads" in result.output


def test_build_planted_aug_samples_localized_positive_masks_and_disjoint_sites() -> None:
    """Planted augmentation yields localized masks across all four positive kinds."""
    samples = build_planted_aug_samples(4, size=128, resolution_m=RESOLUTION_M, seed=11)
    positives = [sample for sample in samples if sample.is_positive]
    negatives = [sample for sample in samples if not sample.is_positive]
    assert len(positives) == 4
    assert len(negatives) == 1
    assert [sample.site_id for sample in positives] == [
        f"planted_aug_{index:03d}" for index in range(4)
    ]
    assert len({sample.site_id for sample in samples}) == len(samples)
    assert all(sample.aerial is None for sample in samples)

    observed_classes: set[int] = set()
    for sample in positives:
        fg_mask = np.asarray(cast("np.ndarray", sample.fg_mask), dtype=np.float64)
        class_mask = np.asarray(cast("np.ndarray", sample.class_mask), dtype=np.int64)
        assert fg_mask.shape == (128, 128)
        assert class_mask.shape == (128, 128)
        foreground = fg_mask > 0.5
        assert bool(foreground.any())
        area_fraction = float(foreground.mean())
        assert 0.0 < area_fraction < 0.25
        assert not bool(foreground.all())
        classes = {int(value) for value in np.unique(class_mask[foreground])} - {0}
        assert classes
        assert all(value > 0 for value in classes)
        observed_classes |= classes
    expected_classes = {
        CLASS_NAMES.index(name) for name in ("enclosure", "compound", "mound", "linear_earthwork")
    }
    assert observed_classes == expected_classes

    for sample in negatives:
        assert not bool(np.asarray(cast("np.ndarray", sample.fg_mask), dtype=np.float64).any())
        assert not bool(np.asarray(cast("np.ndarray", sample.class_mask), dtype=np.int64).any())

    assert_site_disjoint(positives[:2], positives[2:], negatives)
    with pytest.raises(ValueError, match="site_id leakage"):
        assert_site_disjoint(positives[:1], positives[:1])


def test_build_planted_aug_samples_multiscale_shapes_and_masks() -> None:
    """Multi-scale planted tiles keep exact shapes and non-empty/zero masks."""
    samples = build_planted_aug_samples(8, size=64, resolution_m=RESOLUTION_M, seed=7)
    positives = [sample for sample in samples if sample.is_positive]
    negatives = [sample for sample in samples if not sample.is_positive]
    assert len(positives) == 8
    assert len(negatives) == 2
    assert [sample.sample_id for sample in positives] == [
        f"planted_aug_{index:03d}" for index in range(8)
    ]
    assert [sample.sample_id for sample in negatives] == [
        f"planted_aug_neg_{index:03d}" for index in range(2)
    ]
    for sample in samples:
        terrain = np.asarray(sample.terrain, dtype=np.float32)
        fg_mask = np.asarray(cast("np.ndarray", sample.fg_mask), dtype=np.float64)
        class_mask = np.asarray(cast("np.ndarray", sample.class_mask), dtype=np.int64)
        assert terrain.shape == (8, 64, 64)
        assert fg_mask.shape == (64, 64)
        assert class_mask.shape == (64, 64)
        if sample.is_positive:
            assert bool(fg_mask.any())
            assert int(np.count_nonzero(fg_mask > 0.5)) > 0
        else:
            assert not bool(fg_mask.any())
            assert not bool(class_mask.any())

    cycling_classes = (
        CLASS_NAMES.index("enclosure"),
        CLASS_NAMES.index("compound"),
        CLASS_NAMES.index("mound"),
        CLASS_NAMES.index("linear_earthwork"),
    )
    for offset, index in enumerate((1, 3, 5, 7)):
        sample = positives[index]
        class_mask = np.asarray(cast("np.ndarray", sample.class_mask), dtype=np.int64)
        assert cycling_classes[offset] in {int(value) for value in np.unique(class_mask)}


def test_evaluate_box_closure_requires_enclosure_class() -> None:
    """Closure veto fires for enclosures on a solid mound, not for mound class."""
    size = 128
    rows, cols = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    mound = 1000.0 + 1.5 * np.exp(-(((rows - center) ** 2 + (cols - center) ** 2) / (2.0 * 6.0**2)))
    flat = np.full(mound.shape, 1000.0, dtype=np.float64)
    support = np.full(mound.shape, 8.0, dtype=np.float64)
    terrain = np.zeros((8, size, size), dtype=np.float32)

    def _tile(dem: np.ndarray) -> infer_module._EvalTile:
        return infer_module._EvalTile(
            site_id="closure_site",
            role="test",
            lat=35.0,
            lon=-111.0,
            bounds_32612=(0.0, 0.0, 64.0, 64.0),
            resolution_m=RESOLUTION_M,
            dem_path=None,
            dem=dem,
            terrain=terrain,
            support=support,
            aerial=None,
            vectors_dir=None,
            sensitivity="public",
            references=(),
        )

    def _box(class_name: str) -> ProposerBox:
        return ProposerBox(
            bbox_yx=(center - 16.0, center - 16.0, center + 16.0, center + 16.0),
            center_yx=(center, center),
            radius_m=12.0,
            score=0.9,
            class_name=class_name,
            area_m2=math.pi * 12.0 * 12.0,
        )

    vectors = VetoLayers()
    ring_decision, _ = infer_module._evaluate_box(
        _tile(mound),
        _box("stone_ring"),
        vectors=vectors,
    )
    assert "low_enclosure_closure" in ring_decision.reasons
    mound_decision, _ = infer_module._evaluate_box(
        _tile(mound),
        _box("mound"),
        vectors=vectors,
    )
    assert "low_enclosure_closure" not in mound_decision.reasons
    flat_decision, _ = infer_module._evaluate_box(
        _tile(flat),
        _box("mound"),
        vectors=vectors,
    )
    assert "insufficient_relief" in flat_decision.reasons
