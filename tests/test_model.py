"""CPU smoke tests for the two-stage detector, training, inference, and screening."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast, override

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from earthmark.config import PatchConfig, TrainConfig, UnetConfig, load_region
from earthmark.infer import infer_aoi, read_candidates, write_candidates
from earthmark.model import (
    PATCH_SIZE,
    build_patch,
    build_unet,
    extract_chip,
    load_patch,
    load_unet,
    predict_patch_grid,
    predict_unet,
)
from earthmark.screen import ScreenError, screen_region
from earthmark.train import TrainingDataError, train_all
from earthmark.types import Candidate

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

PATCH_EPOCHS = 1
UNET_EPOCHS = 1
SMALL_UNET = 64
SAMPLE_COUNT = 4
VAL_COUNT = 2


def _train_config() -> TrainConfig:
    return TrainConfig(
        seed=7,
        patch=PatchConfig(size=PATCH_SIZE, batch_size=2, epochs=PATCH_EPOCHS, lr=1e-3),
        unet=UnetConfig(
            size=SMALL_UNET,
            batch_size=2,
            epochs=UNET_EPOCHS,
            patience=1,
            lr=1e-3,
        ),
    )


def _write_patch_shard(root: Path, *, split: int, count: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    x = rng.random((count, 3, PATCH_SIZE, PATCH_SIZE)).astype(np.float16)
    y = np.array([index % 2 for index in range(count)], dtype=np.int8)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"shard_{split:02d}.npz"
    np.savez_compressed(
        path,
        x=x,
        y=y,
        feature_id=np.array([f"f{index}" for index in range(count)]),
        aoi=np.array(["synthetic"] * count),
        transform=np.zeros((count, 6), dtype=np.float64),
        split=np.full(count, split, dtype=np.int16),
        valid_mask=np.ones((count, PATCH_SIZE, PATCH_SIZE), dtype=bool),
    )
    return path


def _write_chip_shard(root: Path, *, split: int, count: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    size = SMALL_UNET
    x = rng.random((count, 3, size, size)).astype(np.float16)
    y = np.zeros((count, size, size), dtype=np.float16)
    quarter = size // 4
    for index in range(count):
        if index % 2 == 0:
            y[index, quarter : 2 * quarter, quarter : 2 * quarter] = 1.0
            x[index, :, quarter : 2 * quarter, quarter : 2 * quarter] = 0.95
    meta = np.array(
        [
            json.dumps({"split": split, "aoi": "synthetic", "row": index, "col": index})
            for index in range(count)
        ]
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"shard_{split:02d}.npz"
    np.savez_compressed(path, x=x, y=y, meta=meta)
    return path


def _checkpoint_patch(path: Path) -> Path:
    model = build_patch(pretrained=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "arch": "patch_resnet18"}, path)
    return path


def _checkpoint_unet(path: Path) -> Path:
    model = build_unet(pretrained=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "arch": "context_unet"}, path)
    return path


def _write_stack(path: Path, *, size: int = 260, seed: int = 3) -> Path:
    rng = np.random.default_rng(seed)
    data = rng.random((6, size, size)).astype(np.float32)
    data[:, :20, :20] = -9999.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=6,
        dtype="float32",
        crs="EPSG:32612",
        transform=from_origin(500_000.0, 3_700_000.0, 1.0, 1.0),
        nodata=-9999.0,
    ) as dst:
        dst.write(data)
    return path


def test_patch_forward_backward_cpu() -> None:
    model = build_patch(pretrained=False)
    logits = model(torch.randn(2, 3, PATCH_SIZE, PATCH_SIZE))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0]))
    loss.backward()
    assert logits.shape == (2,)
    assert torch.isfinite(loss)
    gradients = [param.grad for param in model.parameters() if param.grad is not None]
    assert gradients
    assert all(torch.isfinite(grad).all() for grad in gradients)


def test_unet_forward_backward_cpu() -> None:
    model = build_unet(pretrained=False)
    logits = model(torch.randn(1, 3, SMALL_UNET, SMALL_UNET))
    target = torch.zeros(1, 1, SMALL_UNET, SMALL_UNET)
    target[..., 8:24, 8:24] = 1.0
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    loss.backward()
    assert logits.shape == (1, 1, SMALL_UNET, SMALL_UNET)
    assert torch.isfinite(loss)


def test_predict_patch_grid_is_bounded_and_georeferenced() -> None:
    model = build_patch(pretrained=False)
    stack = np.random.default_rng(0).random((3, 160, 176)).astype(np.float32)
    stack[:, :30, :] = -9999.0
    transform = from_origin(-111.2, 33.5, 1.0 / 111_320.0, 1.0 / 111_320.0)
    grid, candidates = predict_patch_grid(
        model,
        stack,
        stride=16,
        threshold=1.0,
        device="cpu",
        transform=transform,
        crs="EPSG:4326",
        aoi="synthetic",
        model_run_id="unit",
    )
    assert grid.dtype == np.float32
    assert grid.max() <= 1.0
    assert grid.min() >= 0.0
    assert np.isfinite(grid).all()
    assert grid.shape == (4, 5)

    _, loose = predict_patch_grid(
        model,
        stack,
        stride=16,
        threshold=0.0,
        device="cpu",
        transform=transform,
        crs="EPSG:4326",
        aoi="synthetic",
        model_run_id="unit",
    )
    assert loose
    for cand in loose:
        assert cand.rank in {"I", "II", "III"}
        assert -112.0 < cand.lon < -110.0
        assert 32.0 < cand.lat < 34.0
        assert cand.area_m2 > 0.0
        assert 0.0 <= cand.patch_score <= 1.0
    assert sum(1 for cand in loose if cand.rank == "I") >= 1
    assert [cand.score for cand in loose] == sorted((cand.score for cand in loose), reverse=True)
    assert candidates == []  # no sigmoid output reaches 1.0


def test_predict_patch_grid_without_transform_uses_pixel_coordinates() -> None:
    model = build_patch(pretrained=False)
    stack = np.random.default_rng(1).random((3, 128, 128)).astype(np.float32)
    _, candidates = predict_patch_grid(model, stack, stride=8, threshold=0.0, device="cpu")
    assert candidates
    assert all(cand.source == "patch_grid:pixel" for cand in candidates)


def test_predict_unet_returns_same_size_probabilities() -> None:
    model = build_unet(pretrained=False)
    chip = np.random.default_rng(2).random((3, 100, 130)).astype(np.float32)
    probability = predict_unet(model, chip, device="cpu")
    assert probability.shape == (100, 130)
    assert probability.dtype == np.float32
    assert float(probability.min()) >= 0.0
    assert float(probability.max()) <= 1.0


def test_extract_chip_pads_at_edges() -> None:
    stack = np.random.default_rng(4).random((3, 200, 200)).astype(np.float32)
    chip, top, left = extract_chip(stack, row=5, col=5, size=64)
    assert chip.shape == (3, 64, 64)
    assert (top, left) == (-27, -27)
    assert np.allclose(chip[:, 32, 32], stack[:, 5, 5])
    chip, top, left = extract_chip(stack, row=195, col=195, size=64)
    assert (top, left) == (163, 163)
    assert np.allclose(chip[:, 32, 32], stack[:, 195, 195])


async def test_train_all_smoke_writes_checkpoints_and_metrics(tmp_path: Path) -> None:
    patches = tmp_path / "patches"
    chips = tmp_path / "chips"
    _write_patch_shard(patches / "train", split=2, count=SAMPLE_COUNT, seed=11)
    _write_patch_shard(patches / "val", split=1, count=VAL_COUNT, seed=12)
    _write_chip_shard(chips / "train", split=2, count=SAMPLE_COUNT, seed=13)
    _write_chip_shard(chips / "val", split=1, count=VAL_COUNT, seed=14)
    runs = tmp_path / "runs"

    report = await train_all(
        _train_config(),
        patches_dir=patches,
        chips_dir=chips,
        out_dir=runs,
        device="cpu",
        pretrained=False,
    )

    assert report.patch_ckpt == runs / "az_patch_fold0" / "best.pt"
    assert report.unet_ckpt == runs / "az_unet_fold0" / "best.pt"
    assert report.patch_ckpt.exists()
    assert report.unet_ckpt.exists()
    assert (runs / "metrics.json").exists()
    assert (runs / "az_patch_fold0" / "config.yaml").exists()
    assert (runs / "az_unet_fold0" / "metrics.json").exists()
    assert report.metrics
    assert all(np.isfinite(value) for value in report.metrics.values())

    loaded_patch = load_patch(report.patch_ckpt, device="cpu")
    loaded_unet = load_unet(report.unet_ckpt, device="cpu")
    with torch.inference_mode():
        assert loaded_patch(torch.randn(1, 3, PATCH_SIZE, PATCH_SIZE)).shape == (1,)
        assert loaded_unet(torch.randn(1, 3, SMALL_UNET, SMALL_UNET)).shape == (
            1,
            1,
            SMALL_UNET,
            SMALL_UNET,
        )

    stored = json.loads((runs / "metrics.json").read_text(encoding="utf-8"))
    assert "patch_val_loss" in stored
    assert "unet_val_loss" in stored


async def test_train_all_missing_data_raises(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError):
        await train_all(
            _train_config(),
            patches_dir=tmp_path / "empty_patches",
            chips_dir=tmp_path / "empty_chips",
            out_dir=tmp_path / "runs",
            device="cpu",
            pretrained=False,
        )


async def test_infer_aoi_writes_candidates_grid_and_overlay(tmp_path: Path) -> None:
    derived = tmp_path / "derived"
    stack_path = _write_stack(derived / "smoke" / "stack.tif")
    patch_ckpt = _checkpoint_patch(tmp_path / "ckpt" / "patch.pt")
    unet_ckpt = _checkpoint_unet(tmp_path / "ckpt" / "unet.pt")
    out = tmp_path / "candidates" / "smoke.gpkg"

    path = await infer_aoi(
        "smoke",
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        out=out,
        stride=20,
        derived_dir=derived,
        device="cpu",
        threshold=0.0,
        unet_min=0.0,
    )

    assert path == out
    assert out.exists()
    frame = gpd.read_file(out)
    assert len(frame) >= 1
    assert set(frame.columns) >= {
        "candidate_id",
        "rank",
        "score",
        "patch_score",
        "unet_score",
    }
    assert frame["lon"].between(-113.0, -110.0).all()
    assert frame["lat"].between(32.0, 35.0).all()

    grid_path = out.with_name(out.stem + "_prob.tif")
    overlay_path = out.with_name(out.stem + "_overlay.png")
    manifest_path = out.with_name(out.stem + "_manifest.json")
    assert grid_path.exists()
    assert overlay_path.exists()
    assert manifest_path.exists()
    with rasterio.open(grid_path) as grid:
        values = grid.read(1)
    assert values.max() <= 1.0
    assert values.min() >= 0.0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["aoi"] == "smoke"
    assert manifest["candidates"] == len(frame)
    assert stack_path.exists()


def test_candidate_round_trip(tmp_path: Path) -> None:
    candidate = Candidate(
        candidate_id="roundtrip-00000",
        aoi="roundtrip",
        lon=-111.1,
        lat=33.4,
        score=12.5,
        patch_score=0.7,
        unet_score=0.4,
        rank="I",
        area_m2=100.0,
        bbox=(-111.2, 33.3, -111.0, 33.5),
        source="patch_grid",
        model_run_id="unit",
    )
    path = write_candidates([candidate], tmp_path / "roundtrip.geojson")
    loaded = read_candidates(path)
    assert loaded == [candidate]

    empty_geojson = write_candidates([], tmp_path / "empty.geojson")
    assert read_candidates(empty_geojson) == []
    empty_gpkg = write_candidates([], tmp_path / "empty.gpkg")
    assert read_candidates(empty_gpkg) == []


async def test_screen_region_resumes_and_merges(tmp_path: Path) -> None:
    derived = tmp_path / "derived"
    _write_stack(derived / "tile_a" / "stack.tif", size=240)
    patch_ckpt = _checkpoint_patch(tmp_path / "ckpt" / "patch.pt")
    unet_ckpt = _checkpoint_unet(tmp_path / "ckpt" / "unet.pt")
    out = tmp_path / "candidates" / "region.geojson"

    cfg = await load_region("az")
    first = await screen_region(
        cfg,
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        stride_coarse=50,
        stride_fine=10,
        out=out,
        derived_dir=derived,
        device="cpu",
        threshold=0.0,
        coarse_threshold=0.0,
        unet_min=0.0,
        max_refine=1,
        min_free_gb=0.0,
    )
    assert first.exists()
    first_rows = len(gpd.read_file(out))
    assert first_rows >= 1
    summary_path = out.with_name(out.stem + "_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["tiles_total"] == 1
    assert summary["tiles_processed_this_run"] == 1

    second = await screen_region(
        cfg,
        patch_ckpt=patch_ckpt,
        unet_ckpt=unet_ckpt,
        stride_coarse=50,
        stride_fine=10,
        out=out,
        derived_dir=derived,
        device="cpu",
        threshold=0.0,
        coarse_threshold=0.0,
        unet_min=0.0,
        max_refine=1,
        min_free_gb=0.0,
    )
    resumed = json.loads(summary_path.read_text(encoding="utf-8"))
    assert second.exists()
    assert resumed["tiles_processed_this_run"] == 0
    assert len(gpd.read_file(out)) == first_rows
    assert (out.parent / "tiles" / "tile_a.geojson").exists()
    assert (out.parent / "grids" / "tile_a_coarse_prob.tif").exists()


async def test_screen_rejects_fine_statewide_stride(tmp_path: Path) -> None:
    cfg = await load_region("az")
    with pytest.raises(ScreenError):
        await screen_region(
            cfg,
            patch_ckpt=tmp_path / "patch.pt",
            unet_ckpt=tmp_path / "unet.pt",
            stride_coarse=5,
            stride_fine=5,
            out=tmp_path / "out.gpkg",
            derived_dir=tmp_path,
            min_free_gb=0.0,
        )


class _TinyPatchModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3 * PATCH_SIZE * PATCH_SIZE, 1)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.linear(x.flatten(1)).squeeze(1))


class _FixedDataset(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self) -> None:
        self.x = torch.zeros(SAMPLE_COUNT, 3, PATCH_SIZE, PATCH_SIZE)
        self.y = torch.tensor([0.0, 1.0, 0.0, 1.0])

    def __len__(self) -> int:
        return SAMPLE_COUNT

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def test_patch_metrics_are_from_best_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from earthmark import train as train_mod

    cfg = TrainConfig(
        seed=3,
        patch=PatchConfig(size=PATCH_SIZE, batch_size=2, epochs=3, lr=1e-3),
    )
    losses = [0.5, 0.2, 0.9]
    aps = [0.2, 0.9, 0.4]
    eval_calls = {"count": 0}
    ap_calls = {"count": 0}

    def fake_evaluate(
        model: object, loader: object, criterion: object, device: object
    ) -> tuple[float, NDArray[np.float32], NDArray[np.float32]]:
        index = eval_calls["count"]
        eval_calls["count"] += 1
        return (
            losses[index],
            np.asarray([0.6, 0.4], dtype=np.float32),
            np.asarray([1.0, 0.0], dtype=np.float32),
        )

    def fake_average_precision(labels: object, probabilities: object) -> tuple[float, bool]:
        index = ap_calls["count"]
        ap_calls["count"] += 1
        return aps[index], True

    monkeypatch.setattr(train_mod, "build_patch", lambda **_: _TinyPatchModel())
    monkeypatch.setattr(train_mod, "_evaluate_patch", fake_evaluate)
    monkeypatch.setattr(train_mod, "_average_precision", fake_average_precision)
    dataset = _FixedDataset()
    metrics = train_mod._train_patch_model(
        cfg,
        dataset,
        dataset,
        tmp_path,
        device=torch.device("cpu"),
        pretrained=False,
    )
    assert metrics["best_epoch"] == 1.0  # ruff: ignore[float-equality-comparison] -- exact epoch index
    assert metrics["val_ap"] == pytest.approx(0.9)
    assert metrics["val_loss"] == pytest.approx(0.2)
    stored = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert stored["val_ap"] == pytest.approx(0.9)
    assert stored["val_loss"] == pytest.approx(0.2)


def test_overlay_heatmap_uses_patch_lattice_not_full_stretch() -> None:
    from earthmark.infer import _resample_heatmap  # ruff: ignore[import-private-name] -- testing the private resampler

    extent = 300
    size = 112
    stride = 5
    positions = list(range(0, extent - size + 1, stride))
    if positions[-1] != extent - size:
        positions.append(extent - size)
    grid = np.zeros((len(positions), len(positions)), dtype=np.float32)
    grid[2, 3] = 1.0
    full = _resample_heatmap(grid, extent, extent, size=size, stride=stride)
    peak_row, peak_col = np.unravel_index(int(np.argmax(full)), full.shape)
    # Cell (2, 3) is centred at pixel (2*5+56, 3*5+56) = (66, 71); bilinear
    # sampling places the peak exactly on the lattice centre.
    assert peak_row == pytest.approx(66, abs=1)
    assert peak_col == pytest.approx(71, abs=1)
