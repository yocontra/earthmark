"""Offline tests for scale/photometric jitter, D4 TTA, terrain floor, and critic filtering."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast, override

import numpy as np
import pytest
import torch

from earthmark.models import CLASS_NAMES, SiteTileSample
from earthmark.models import train as train_module
from earthmark.models.train import augment_training_sample
from earthmark.pipeline import infer as infer_module

NUM_BANDS = 8


def _sample(
    *,
    tile: int = 32,
    terrain: torch.Tensor | None = None,
    aerial: torch.Tensor | None = None,
) -> SiteTileSample:
    fg_mask = torch.zeros(1, tile, tile, dtype=torch.float32)
    fg_mask[:, 12:20, 12:20] = 1.0
    class_mask = torch.zeros(tile, tile, dtype=torch.long)
    class_mask[12:20, 12:20] = 2
    if terrain is None:
        terrain = torch.zeros(NUM_BANDS, tile, tile, dtype=torch.float32)
    return SiteTileSample(
        sample_id="sample",
        site_id="site",
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=True,
        aerial=aerial,
    )


def _numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def test_scale_spatial_shrink_and_zoom_preserve_shape_dtype_and_values() -> None:
    """Scale jitter keeps exact (H, W), dtypes, and finite values for both directions."""
    tile = 32
    rng = np.random.default_rng(7)
    terrain = rng.uniform(-1.0, 1.0, size=(NUM_BANDS, tile, tile)).astype(np.float32)
    fg_mask = np.zeros((1, tile, tile), dtype=np.float32)
    fg_mask[:, 12:20, 12:20] = 1.0
    class_mask = np.zeros((tile, tile), dtype=np.int64)
    class_mask[12:20, 12:20] = 2
    areas: dict[float, float] = {}
    for scale in (0.75, 1.35):
        scaled_terrain = train_module._scale_spatial(
            terrain,
            scale=scale,
            order=1,
            pad_mode="reflect",
        )
        scaled_fg = train_module._scale_spatial(
            fg_mask,
            scale=scale,
            order=0,
            pad_mode="zero",
        )
        scaled_class = train_module._scale_spatial(
            class_mask,
            scale=scale,
            order=0,
            pad_mode="zero",
        )
        assert scaled_terrain.shape == terrain.shape
        assert scaled_fg.shape == fg_mask.shape
        assert scaled_class.shape == class_mask.shape
        assert scaled_terrain.dtype == np.float32
        assert scaled_fg.dtype == np.float32
        assert scaled_class.dtype == np.int64
        assert np.isfinite(scaled_terrain).all()
        assert set(np.unique(scaled_fg).tolist()) <= {0.0, 1.0}
        assert set(np.unique(scaled_class).tolist()) <= {0, 2}
        areas[scale] = float(np.count_nonzero(scaled_fg > 0.5))
    assert areas[0.75] < areas[1.35]

    base = _sample(
        tile=tile,
        terrain=torch.from_numpy(terrain),
        aerial=torch.from_numpy(rng.uniform(0.0, 1.0, size=(4, tile, tile)).astype(np.float32)),
    )
    for seed in range(24):
        augmented = augment_training_sample(base, np.random.default_rng(seed))
        out_terrain = _numpy(augmented.terrain)
        out_fg = _numpy(augmented.fg_mask)
        out_class = _numpy(augmented.class_mask)
        assert augmented.aerial is not None
        out_aerial = _numpy(augmented.aerial)
        assert out_terrain.shape == (NUM_BANDS, tile, tile)
        assert out_fg.shape == (1, tile, tile)
        assert out_class.shape == (tile, tile)
        assert out_aerial.shape == (4, tile, tile)
        assert out_terrain.dtype == np.float32
        assert out_fg.dtype == np.float32
        assert out_class.dtype == np.int64
        assert out_aerial.dtype == np.float32
        assert np.isfinite(out_terrain).all()
        assert np.isfinite(out_aerial).all()
        assert set(np.unique(out_fg).tolist()) <= {0.0, 1.0}
        assert set(np.unique(out_class).tolist()) <= {0, 2}


def test_aerial_photometric_jitter_bounds_and_alignment() -> None:
    """RGB jitter stays in [0, 1], alpha is untouched, and terrain/masks stay aligned."""
    tile = 32
    terrain = torch.zeros(NUM_BANDS, tile, tile, dtype=torch.float32)
    terrain[:, 14:18, 14:18] = 0.9
    aerial = torch.full((4, tile, tile), 0.5, dtype=torch.float32)
    aerial[3] = 0.42
    base = _sample(tile=tile, terrain=terrain, aerial=aerial)
    changed_rgb = False
    for seed in range(24):
        augmented = augment_training_sample(base, np.random.default_rng(seed))
        out_terrain = _numpy(augmented.terrain)
        out_fg = _numpy(augmented.fg_mask)
        out_class = _numpy(augmented.class_mask)
        assert augmented.aerial is not None
        out_aerial = _numpy(augmented.aerial)
        assert out_aerial.shape == (4, tile, tile)
        assert np.isfinite(out_aerial).all()
        assert float(out_aerial[:3].min()) >= 0.0
        assert float(out_aerial[:3].max()) <= 1.0
        assert np.allclose(out_aerial[3], 0.42)
        if not np.allclose(out_aerial[:3], 0.5):
            changed_rgb = True
        mask = out_fg[0] if out_fg.ndim == 3 else out_fg
        labels = out_class[0] if out_class.ndim == 3 else out_class
        peak_y, peak_x = np.unravel_index(
            int(np.argmax(out_terrain[0])),
            out_terrain.shape[-2:],
        )
        assert float(mask[peak_y, peak_x]) > 0.5
        assert int(labels[peak_y, peak_x]) == 2
    assert changed_rgb


class _AsymmetricStubProposer(torch.nn.Module):
    def __init__(self, *, zero_with_aerial: bool = False) -> None:
        super().__init__()
        self.zero_with_aerial = zero_with_aerial
        self.calls = 0

    @override
    def forward(
        self,
        terrain: torch.Tensor,
        aerial: torch.Tensor | None = None,
    ) -> Any:
        self.calls += 1
        height = int(terrain.shape[-2])
        width = int(terrain.shape[-1])
        class_logits = torch.zeros(
            terrain.shape[0],
            len(CLASS_NAMES),
            height,
            width,
            dtype=terrain.dtype,
            device=terrain.device,
        )
        if self.zero_with_aerial and aerial is not None:
            fg_logits = torch.full_like(terrain[:, :1], -10.0)
        else:
            rows = torch.arange(height, dtype=terrain.dtype, device=terrain.device)
            columns = torch.arange(width, dtype=terrain.dtype, device=terrain.device)
            row_bias = rows.view(1, height, 1)
            column_bias = columns.view(1, 1, width)
            bias = ((row_bias + 0.3 * column_bias) / float(height)).unsqueeze(1)
            fg_logits = terrain[:, :1] * 6.0 + bias - 2.5
        return SimpleNamespace(fg_logits=fg_logits, class_logits=class_logits)


def _block_terrain(tile: int = 32) -> torch.Tensor:
    terrain = torch.zeros(NUM_BANDS, tile, tile, dtype=torch.float32)
    terrain[:, 4:12, 4:12] = 1.0
    return terrain


def test_d4_tta_peak_score_is_equivalent_across_rotations() -> None:
    """Four-way D4 TTA yields the same peak box score for 90-degree input rotations."""
    model = _AsymmetricStubProposer()
    stub = cast("Any", model)
    terrain = _block_terrain()
    peak_scores: list[float] = []
    for rotation in range(4):
        rotated = torch.rot90(terrain, rotation, dims=(-2, -1)).contiguous()
        boxes = infer_module._predict_tile_boxes(
            stub,
            rotated,
            None,
            resolution_m=1.0,
            score_threshold=0.5,
            device=torch.device("cpu"),
            tta=True,
            terrain_floor_weight=0.0,
        )
        assert boxes
        peak_scores.append(max(float(box.score) for box in boxes))
    assert model.calls == 16
    for score in peak_scores[1:]:
        assert score == pytest.approx(peak_scores[0], rel=1e-5, abs=1e-6)


def test_terrain_floor_resists_adversarial_aerial_zeroing() -> None:
    """Terrain floor keeps a strong terrain probability when aerial drives it to zero."""
    stub = cast("Any", _AsymmetricStubProposer(zero_with_aerial=True))
    terrain = _block_terrain()
    aerial = torch.zeros(4, 32, 32, dtype=torch.float32)
    floored_boxes = infer_module._predict_tile_boxes(
        stub,
        terrain,
        aerial,
        resolution_m=1.0,
        score_threshold=0.5,
        device=torch.device("cpu"),
        tta=False,
        terrain_floor_weight=0.75,
    )
    assert floored_boxes
    assert max(float(box.score) for box in floored_boxes) > 0.5
    unfloored_boxes = infer_module._predict_tile_boxes(
        stub,
        terrain,
        aerial,
        resolution_m=1.0,
        score_threshold=0.5,
        device=torch.device("cpu"),
        tta=False,
        terrain_floor_weight=0.0,
    )
    assert unfloored_boxes == []
    with pytest.raises(ValueError, match="terrain_floor_weight"):
        infer_module._predict_tile_boxes(
            stub,
            terrain,
            aerial,
            resolution_m=1.0,
            score_threshold=0.5,
            device=torch.device("cpu"),
            tta=False,
            terrain_floor_weight=1.2,
        )


def _candidate_with_verdict(verdict: object) -> Any:
    return cast("Any", SimpleNamespace(critic_verdict=verdict))


def test_critic_accepted_respects_custom_min_prob() -> None:
    """Critic acceptance uses the configured probability threshold."""
    verdict = {
        "winning_hypothesis": "archaeological_earthwork",
        "calibrated_arch_prob": 0.60,
    }
    candidate = _candidate_with_verdict(verdict)
    assert infer_module._critic_accepted(candidate)
    assert infer_module._critic_accepted(candidate, min_prob=0.55)
    assert infer_module._critic_accepted(candidate, min_prob=0.50)
    assert not infer_module._critic_accepted(candidate, min_prob=0.65)
    assert not infer_module._critic_accepted(
        _candidate_with_verdict(
            {
                "winning_hypothesis": "natural_geology",
                "calibrated_arch_prob": 0.99,
            }
        ),
        min_prob=0.1,
    )
    assert not infer_module._critic_accepted(
        _candidate_with_verdict(None),
        min_prob=0.1,
    )
