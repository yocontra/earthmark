"""Offline unit tests for Earthmark v2 device, DINO-CV, proposer, and trainer modules."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from earthmark.models import (
    CLASS_NAMES,
    DinoCVModel,
    DinoCVTrainer,
    DualStreamProposer,
    HardNegativeBank,
    SiteTileSample,
    TerrainEncoder,
    TopographyMatchedSampler,
    assert_site_disjoint,
    decode_enclosures,
    make_terrain_cross_views,
    proposer_loss,
    resolve_device,
    train_proposer,
)
from earthmark.models import proposer as proposer_module
from earthmark.models import train as train_module
from earthmark.models.proposer import AERIAL_DROPOUT
from earthmark.models.train import augment_training_sample

if TYPE_CHECKING:
    from pathlib import Path

NUM_BANDS = 8
BAND_LRM_2M = 0
BAND_LRM_6M = 1
BAND_LRM_15M = 2
BAND_POS_OPENNESS = 3
BAND_NEG_OPENNESS = 4
BAND_SVF = 5
BAND_SLOPE_DEG = 6
BAND_SUPPORT_LOG = 7


def _terrain_stack(height: int = 32, width: int = 32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    channels = torch.arange(1, NUM_BANDS + 1, dtype=torch.float32).view(NUM_BANDS, 1, 1)
    return torch.rand(NUM_BANDS, height, width, generator=generator) * channels + 0.25


def _sample(
    sample_id: str,
    site_id: str,
    *,
    positive: bool,
    slope: float = 5.0,
    elevation: float = 1500.0,
    curvature: float = 0.1,
    fg_pixels: int = 0,
    class_value: int = 0,
    tile: int = 8,
    with_aerial: bool = False,
) -> SiteTileSample:
    terrain = torch.zeros(NUM_BANDS, tile, tile, dtype=torch.float32)
    fg_mask = torch.zeros(1, tile, tile, dtype=torch.float32)
    if fg_pixels > 0:
        count = min(fg_pixels, tile * tile)
        fg_mask.view(-1)[:count] = 1.0
    class_mask = torch.zeros(tile, tile, dtype=torch.long)
    if fg_pixels > 0:
        class_mask.view(-1)[: min(fg_pixels, tile * tile)] = class_value
    aerial = torch.zeros(4, tile, tile, dtype=torch.float32) if with_aerial else None
    return SiteTileSample(
        sample_id=sample_id,
        site_id=site_id,
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=slope,
        mean_elevation_m=elevation,
        curvature_std=curvature,
        is_positive=positive,
        aerial=aerial,
    )


def _tiny_proposer(*, aerial_backbone: str | None = "resnet18") -> DualStreamProposer:
    return DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone=aerial_backbone,
        pretrained=False,
        hidden_dim=16,
        aerial_dropout=0.30,
    )


def test_resolve_device_explicit_and_auto() -> None:
    """Explicit cpu is honored and auto tokens resolve to a real device."""
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device(" CPU ").type == "cpu"
    auto_kind = resolve_device("auto").type
    assert auto_kind in {"cpu", "mps", "cuda"}
    assert resolve_device(None).type == auto_kind
    assert resolve_device("").type == auto_kind


def test_cross_views_zero_disjoint_bands_and_keep_support() -> None:
    """Cross views zero complementary band groups while retaining shared context."""
    torch.manual_seed(0)
    stack = _terrain_stack().unsqueeze(0)
    view_a, view_b = make_terrain_cross_views(stack, noise_std=0.05)
    assert view_a.shape == stack.shape
    assert view_b.shape == stack.shape
    for band in (BAND_LRM_15M, BAND_NEG_OPENNESS, BAND_SLOPE_DEG):
        assert torch.count_nonzero(view_a[:, band]) == 0
    for band in (BAND_LRM_2M, BAND_POS_OPENNESS, BAND_SVF):
        assert torch.count_nonzero(view_b[:, band]) == 0
    for band in (BAND_LRM_6M, BAND_SUPPORT_LOG):
        assert torch.count_nonzero(view_a[:, band]) > 0
        assert torch.count_nonzero(view_b[:, band]) > 0
    assert torch.count_nonzero(view_a[:, BAND_POS_OPENNESS]) > 0
    assert torch.count_nonzero(view_b[:, BAND_LRM_15M]) > 0
    assert torch.isfinite(view_a).all()
    assert torch.isfinite(view_b).all()


def test_cross_views_reject_bad_shape() -> None:
    """Cross-view builder requires eight floating bands."""
    with pytest.raises(ValueError, match="terrain stack"):
        make_terrain_cross_views(torch.zeros(4, 8, 8))
    with pytest.raises(ValueError, match="bands"):
        make_terrain_cross_views(torch.zeros(1, 7, 8, 8))


def test_terrain_encoder_stem_adaptation_and_gradient_flow() -> None:
    """Adapted stem receives gradients and no early layer is frozen."""
    torch.manual_seed(0)
    encoder = TerrainEncoder(backbone_name="resnet18", in_channels=8, pretrained=False)
    stem = encoder.stem_conv
    assert stem.in_channels == 8
    assert torch.allclose(
        stem.weight[:, :1].expand_as(stem.weight),
        stem.weight,
    )
    assert all(parameter.requires_grad for parameter in encoder.parameters())
    features = encoder.forward_features(torch.randn(2, 8, 64, 64))
    assert len(features) >= 2
    encoder(torch.randn(2, 8, 64, 64)).sum().backward()
    assert stem.weight.grad is not None
    assert float(stem.weight.grad.abs().sum()) > 0.0
    early_grads = {
        name: parameter.grad
        for name, parameter in encoder.named_parameters()
        if ("layer1" in name or "conv1" in name) and parameter.grad is not None
    }
    assert early_grads
    assert any(float(grad.abs().sum()) > 0.0 for grad in early_grads.values())


def test_dino_cv_model_loss_ema_and_save_encoder(tmp_path: Path) -> None:
    """DINO student-teacher model computes finite loss and saves student encoder."""
    torch.manual_seed(0)
    model = DinoCVModel(
        backbone_name="resnet18",
        in_channels=8,
        embedding_dim=16,
        hidden_dim=32,
    )
    stack = torch.randn(2, 8, 64, 64)
    view_a, view_b = make_terrain_cross_views(stack)
    student_a = model(view_a)
    student_b = model(view_b)
    teacher_a = model.teacher_forward(view_a)
    teacher_b = model.teacher_forward(view_b)
    assert student_a.shape == (2, 16)
    assert not teacher_a.requires_grad
    loss = 0.5 * (model.dino_loss(student_a, teacher_b) + model.dino_loss(student_b, teacher_a))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.student.stem_conv.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.teacher.parameters())
    model.update_teacher()
    path = model.save_encoder(tmp_path / "encoder.pt")
    assert path.is_file()
    assert path.stat().st_size > 0
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(saved, dict)


def test_dino_cv_trainer_one_epoch_cpu() -> None:
    """Local DINO-CV trainer runs one epoch on CPU with finite loss."""
    torch.manual_seed(0)
    model = DinoCVModel(
        backbone_name="resnet18",
        in_channels=8,
        embedding_dim=16,
        hidden_dim=32,
    )
    trainer = DinoCVTrainer(model, lr=1e-3, device="cpu")
    loss = trainer.train_epoch([torch.randn(2, 8, 64, 64)])
    assert math.isfinite(loss)


def test_dual_stream_proposer_forward_dual_and_terrain_only() -> None:
    """Proposer supports terrain+aerial and terrain-only forward paths."""
    torch.manual_seed(0)
    model = _tiny_proposer()
    model.eval()
    terrain = torch.randn(2, 8, 64, 64)
    aerial = torch.randn(2, 4, 64, 64)
    output = model(terrain, aerial)
    assert output.fg_logits.shape == (2, 1, 64, 64)
    assert output.class_logits.shape == (2, len(CLASS_NAMES), 64, 64)
    assert torch.isfinite(output.fg_logits).all()
    assert torch.isfinite(output.class_logits).all()
    missing_aerial = model(terrain, None)
    assert torch.isfinite(missing_aerial.fg_logits).all()
    terrain_only = _tiny_proposer(aerial_backbone=None)
    terrain_only.eval()
    terrain_output = terrain_only(terrain)
    assert not terrain_only.has_aerial
    assert terrain_output.fg_logits.shape == (2, 1, 64, 64)
    assert terrain_output.class_logits.shape == (2, len(CLASS_NAMES), 64, 64)
    assert torch.isfinite(terrain_output.class_logits).all()


def test_dual_stream_proposer_terrain_norm_handles_small_amplitude_b1() -> None:
    """Terrain BatchNorm yields varying terrain-only logits for B=1 in train and eval."""
    assert math.isclose(AERIAL_DROPOUT, 0.65)
    torch.manual_seed(0)
    model = _tiny_proposer(aerial_backbone=None)
    assert isinstance(model.terrain_norm, torch.nn.BatchNorm2d)
    generator = torch.Generator().manual_seed(7)
    terrain = torch.randn(1, NUM_BANDS, 64, 64, generator=generator) * 0.015
    assert float(terrain.std()) == pytest.approx(0.015, rel=0.05)
    for training in (True, False):
        model.train(training)
        output = model(terrain, None)
        assert output.fg_logits.shape == (1, 1, 64, 64)
        assert output.class_logits.shape == (1, len(CLASS_NAMES), 64, 64)
        assert torch.isfinite(output.fg_logits).all()
        assert torch.isfinite(output.class_logits).all()
        assert float(output.fg_logits.detach().std()) > 1e-4
        assert float(output.class_logits.detach().std()) > 1e-4


def test_dual_stream_modality_dropout() -> None:
    """Training-time aerial dropout with p=1 ignores aerial input entirely."""
    torch.manual_seed(1)
    model = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone="resnet18",
        pretrained=False,
        hidden_dim=16,
        aerial_dropout=1.0,
    )
    model.train()
    terrain = torch.randn(2, 8, 64, 64)
    aerial_one = torch.randn(2, 4, 64, 64)
    aerial_two = torch.randn(2, 4, 64, 64) * 5.0 + 3.0
    output_one = model(terrain, aerial_one)
    output_two = model(terrain, aerial_two)
    assert torch.allclose(output_one.fg_logits, output_two.fg_logits, atol=1e-6)
    assert torch.allclose(output_one.class_logits, output_two.class_logits, atol=1e-6)
    model.aerial_dropout = 0.30
    partial = model(terrain, aerial_one)
    assert torch.isfinite(partial.fg_logits).all()


def test_proposer_loss_finite_and_backpropagates() -> None:
    """Weighted BCE+Dice+CE loss is finite and updates both heads."""
    torch.manual_seed(0)
    fg_logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    class_logits = torch.randn(2, len(CLASS_NAMES), 16, 16, requires_grad=True)
    fg_mask = (torch.rand(2, 1, 16, 16) > 0.7).to(dtype=torch.float32)
    class_mask = torch.zeros(2, 16, 16, dtype=torch.long)
    loss = proposer_loss(fg_logits, class_logits, fg_mask, class_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert fg_logits.grad is not None
    assert class_logits.grad is not None
    assert torch.isfinite(fg_logits.grad).all()
    assert torch.isfinite(class_logits.grad).all()


def test_decode_enclosures_filters_area_and_picks_class() -> None:
    """Enclosure decoder filters components by area and averages class logits."""
    probability = np.zeros((48, 48), dtype=np.float32)
    probability[4:24, 4:24] = 0.9
    probability[40:41, 40:41] = 0.95
    class_logits = np.full((len(CLASS_NAMES), 48, 48), -5.0, dtype=np.float32)
    class_logits[2, 4:24, 4:24] = 5.0
    boxes = decode_enclosures(
        probability,
        class_logits,
        resolution_m=0.5,
        threshold=0.45,
        min_area_m2=30.0,
        max_area_m2=20_000.0,
    )
    assert len(boxes) == 1
    box = boxes[0]
    assert box.bbox_yx == (4.0, 4.0, 24.0, 24.0)
    assert box.center_yx == pytest.approx((13.5, 13.5))
    assert box.radius_m == pytest.approx(math.sqrt(100.0 / math.pi))
    assert box.score == pytest.approx(0.9)
    assert box.class_name == "compound"
    assert box.area_m2 == pytest.approx(100.0)


def test_decode_enclosures_never_labels_foreground_box_background() -> None:
    """Background logits dominate box interior but positive classes still win."""
    probability = np.zeros((32, 32), dtype=np.float32)
    probability[8:24, 8:24] = 0.9
    class_logits = np.full((len(CLASS_NAMES), 32, 32), -2.0, dtype=np.float32)
    class_logits[0, 8:24, 8:24] = 5.0
    class_logits[1, 8:24, 8:24] = 1.0
    class_logits[2, 8:24, 8:24] = 2.0
    boxes = decode_enclosures(probability, class_logits, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    assert boxes[0].class_name != "background"
    assert boxes[0].class_name == "compound"

    class_map = np.zeros((32, 32), dtype=np.int64)
    class_map[10:12, 10:12] = 2
    integer_boxes = decode_enclosures(probability, class_map, resolution_m=1.0, min_area_m2=30.0)
    assert len(integer_boxes) == 1
    assert integer_boxes[0].class_name == "compound"

    background_only = np.zeros((32, 32), dtype=np.int64)
    fallback_boxes = decode_enclosures(
        probability,
        background_only,
        resolution_m=1.0,
        min_area_m2=30.0,
    )
    assert fallback_boxes[0].class_name == "enclosure"


def test_decode_enclosures_accepts_tensor_and_default_class() -> None:
    """Torch probability maps decode with default enclosure class."""
    probability = torch.zeros(1, 16, 16, dtype=torch.float32)
    probability[0, 2:12, 2:12] = 0.8
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    assert boxes[0].class_name == "enclosure"
    assert boxes[0].area_m2 == pytest.approx(100.0)


def test_decode_enclosures_splits_giant_plateau_into_crisp_peaks() -> None:
    """A >4,000 m² plateau with two peaks decodes as two separate boxes, not one blob."""
    probability = np.zeros((128, 128), dtype=np.float32)
    probability[8:108, 8:108] = 0.50
    probability[10:30, 10:30] = 0.99
    probability[70:90, 70:90] = 0.99
    boxes = decode_enclosures(
        probability,
        resolution_m=1.0,
        threshold=0.45,
        min_area_m2=30.0,
        max_area_m2=6_000.0,
    )
    assert len(boxes) == 2
    assert sorted(box.bbox_yx for box in boxes) == [
        (10.0, 10.0, 30.0, 30.0),
        (70.0, 70.0, 90.0, 90.0),
    ]
    for box in boxes:
        assert box.area_m2 == pytest.approx(400.0)
        assert box.score == pytest.approx(0.99)
    for bad_area in (0.0, -10.0, math.nan):
        with pytest.raises(ValueError, match="refine_blob_area_m2"):
            decode_enclosures(probability, resolution_m=1.0, refine_blob_area_m2=bad_area)


def test_decode_enclosures_tightens_diffuse_mound_around_sharp_peak() -> None:
    """A 2,000 m² diffuse mound tightens onto its sharp central peak."""
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[8:58, 12:52] = 0.52
    probability[23:43, 22:42] = 0.99
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    box = boxes[0]
    core = (23.0, 22.0, 43.0, 42.0)
    assert box.bbox_yx == core
    assert box.area_m2 == pytest.approx(400.0)
    assert box.area_m2 < 1_200.0
    inter_h = max(0.0, min(box.bbox_yx[2], core[2]) - max(box.bbox_yx[0], core[0]))
    inter_w = max(0.0, min(box.bbox_yx[3], core[3]) - max(box.bbox_yx[1], core[1]))
    inter = inter_h * inter_w
    box_area = (box.bbox_yx[2] - box.bbox_yx[0]) * (box.bbox_yx[3] - box.bbox_yx[1])
    core_area = (core[2] - core[0]) * (core[3] - core[1])
    iou = inter / (box_area + core_area - inter)
    assert iou >= 0.9


def test_decode_enclosures_splits_two_peak_plateau_into_tight_boxes() -> None:
    """A 3,500 m² two-peak plateau splits into two tight peak boxes."""
    probability = np.zeros((80, 64), dtype=np.float32)
    probability[4:74, 4:54] = 0.52
    probability[8:28, 8:28] = 0.99
    probability[50:70, 30:50] = 0.99
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 2
    assert sorted(box.bbox_yx for box in boxes) == [
        (8.0, 8.0, 28.0, 28.0),
        (50.0, 30.0, 70.0, 50.0),
    ]
    for box in boxes:
        assert box.area_m2 == pytest.approx(400.0)
        assert box.area_m2 < 1_200.0


def test_decode_enclosures_second_pass_refines_dense_subcomponent() -> None:
    """A >2,500 m² sub-component gets a second refinement pass at 72% of peak."""
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[2:62, 2:62] = 0.65
    probability[22:42, 22:42] = 0.99
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    assert boxes[0].bbox_yx == (22.0, 22.0, 42.0, 42.0)
    assert boxes[0].area_m2 == pytest.approx(400.0)


def test_decode_enclosures_second_pass_falls_back_to_first_pass_subcomponent() -> None:
    """When pass 2 emits no valid boxes, the first-pass sub-component is kept."""
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[2:57, 2:57] = 0.65
    probability[27:32, 27:32] = 0.99
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    assert boxes[0].area_m2 == pytest.approx(3_025.0)


def test_assert_site_disjoint_rejects_overlap() -> None:
    """Site leakage across train/val/test raises ValueError."""
    train = [
        _sample("a", "site_1", positive=True),
        _sample("b", "site_2", positive=False),
    ]
    val = [_sample("c", "site_2", positive=False)]
    test = [_sample("d", "site_1", positive=False)]
    with pytest.raises(ValueError, match="site_id leakage"):
        assert_site_disjoint(train, val)
    with pytest.raises(ValueError, match="site_id leakage"):
        assert_site_disjoint(train, [_sample("e", "site_3", positive=False)], test)
    assert_site_disjoint(
        train,
        [_sample("f", "site_3", positive=False)],
        [_sample("g", "site_4", positive=False)],
    )


def test_topography_matched_sampler_selects_matching_slope_bin() -> None:
    """Topography sampler draws matching-slope negatives instead of canyon-rim spikes."""
    positives = [
        _sample("p1", "s1", positive=True, slope=2.0),
        _sample("p2", "s2", positive=True, slope=2.0),
    ]
    negatives = [
        _sample("n_match_1", "s3", positive=False, slope=2.0),
        _sample("n_match_2", "s4", positive=False, slope=2.1),
        _sample("n_rim_1", "s5", positive=False, slope=45.0),
        _sample("n_rim_2", "s6", positive=False, slope=44.0),
    ]
    sampler = TopographyMatchedSampler(positives, negatives, n_bins=4, seed=0)
    assert sampler.bin_of(positives[0]) == sampler.bin_of(negatives[0])
    drawn = sampler.draw_negatives(20)
    assert len(drawn) == 20
    assert all(sample.mean_slope_deg < 10.0 for sample in drawn)


def test_topography_matched_sampler_uses_nearest_bin_fallback() -> None:
    """Missing positive bins fall back to the nearest occupied Manhattan bin."""
    positives = [_sample("p", "s1", positive=True, slope=0.0)]
    negatives = [
        _sample("near", "s2", positive=False, slope=5.0),
        _sample("far", "s3", positive=False, slope=100.0),
    ]
    sampler = TopographyMatchedSampler(positives, negatives, n_bins=4, seed=0)
    positive_bin = sampler.bin_of(positives[0])
    near_bin = sampler.bin_of(negatives[0])
    assert positive_bin not in sampler.bin_counts
    assert sampler.nearest_bin(positive_bin) == near_bin
    drawn = sampler.draw_negatives(10)
    assert drawn
    assert all(sample.sample_id == "near" for sample in drawn)


def test_hard_negative_bank_rejects_positives_and_draws_wide_area() -> None:
    """Hard-negative bank rejects positives and can draw wide-area false positives."""
    positive = _sample("pos", "s1", positive=True, fg_pixels=10)
    with pytest.raises(ValueError, match="rejects positive"):
        HardNegativeBank([positive])
    bank = HardNegativeBank(seed=0, min_wide_area_px=64)
    with pytest.raises(ValueError, match="rejects positive"):
        bank.add(positive)
    small = _sample("small", "s2", positive=False, fg_pixels=4, tile=16)
    wide = _sample("wide", "s3", positive=False, fg_pixels=100, tile=16)
    bank.extend([small, wide])
    assert len(bank) == 2
    drawn = bank.draw(5)
    assert len(drawn) == 5
    assert all(not sample.is_positive for sample in drawn)
    wide_drawn = bank.draw_wide_area(5)
    assert len(wide_drawn) == 5
    assert all(sample.sample_id == "wide" for sample in wide_drawn)


def test_dino_cv_trainer_warmup_and_cosine_schedule() -> None:
    """Optional schedule warms up linearly, then decays cosine to the floor."""
    model = DinoCVModel(
        backbone_name="resnet18",
        in_channels=8,
        embedding_dim=16,
        hidden_dim=32,
    )
    trainer = DinoCVTrainer(
        model,
        lr=1e-3,
        device="cpu",
        total_epochs=4,
        warmup_epochs=2,
    )
    assert trainer.lr_at_epoch(0) == pytest.approx(5e-4)
    assert trainer.lr_at_epoch(1) == pytest.approx(1e-3)
    assert trainer.lr_at_epoch(3) < 1e-3
    assert trainer.lr_at_epoch(3) > 5e-5
    assert trainer.lr_at_epoch(4) == pytest.approx(5e-5)
    constant = DinoCVTrainer(model, lr=1e-3, device="cpu")
    assert constant.lr_at_epoch(3) == pytest.approx(1e-3)


def test_dino_cv_model_rejects_invalid_temperatures_and_momentum() -> None:
    """Temperatures must be finite and positive and center momentum in [0, 1]."""
    with pytest.raises(ValueError, match="teacher_temp"):
        DinoCVModel(
            backbone_name="resnet18",
            in_channels=8,
            embedding_dim=16,
            hidden_dim=32,
            teacher_temp=0.0,
        )
    with pytest.raises(ValueError, match="student_temp"):
        DinoCVModel(
            backbone_name="resnet18",
            in_channels=8,
            embedding_dim=16,
            hidden_dim=32,
            student_temp=math.nan,
        )
    with pytest.raises(ValueError, match="center_momentum"):
        DinoCVModel(
            backbone_name="resnet18",
            in_channels=8,
            embedding_dim=16,
            hidden_dim=32,
            center_momentum=1.5,
        )


def test_train_proposer_accepts_pos_weight_and_steps_cosine_lr() -> None:
    """train_proposer forwards pos_weight and anneals LR from lr to lr * 0.05."""
    torch.manual_seed(0)
    model = _tiny_proposer(aerial_backbone=None)
    samples = [
        _sample(
            "tr_pos",
            "site_a",
            positive=True,
            fg_pixels=16,
            class_value=1,
            tile=64,
        ),
        _sample("tr_neg", "site_b", positive=False, tile=64),
    ]
    metrics = train_proposer(
        model,
        samples,
        [],
        epochs=2,
        batch_size=2,
        lr=1e-2,
        device="cpu",
        seed=0,
        pos_weight=3.5,
    )
    assert math.isfinite(metrics["train_loss"])
    assert metrics["final_lr"] == pytest.approx(1e-2 * 0.05)
    with pytest.raises(ValueError, match="pos_weight"):
        train_proposer(model, samples, [], epochs=1, device="cpu", pos_weight=0.0)
    with pytest.raises(ValueError, match="neg_peak_weight"):
        train_proposer(model, samples, [], epochs=1, device="cpu", neg_peak_weight=-0.1)


def test_train_proposer_one_epoch_cpu_and_site_leakage_guard(tmp_path: Path) -> None:
    """One-epoch CPU proposer training returns finite losses and rejects site leakage."""
    torch.manual_seed(0)
    model = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone="resnet18",
        pretrained=False,
        hidden_dim=8,
        aerial_dropout=0.30,
    )
    train_samples = [
        _sample(
            "tr1",
            "site_a",
            positive=True,
            slope=5.0,
            fg_pixels=16,
            class_value=1,
            tile=64,
            with_aerial=True,
        ),
        _sample(
            "tr2",
            "site_b",
            positive=False,
            slope=25.0,
            fg_pixels=4,
            tile=64,
        ),
    ]
    val_samples = [
        _sample(
            "va1",
            "site_c",
            positive=True,
            slope=6.0,
            fg_pixels=16,
            class_value=1,
            tile=64,
            with_aerial=True,
        ),
    ]
    save_path = tmp_path / "best.pt"
    metrics = train_proposer(
        model,
        train_samples,
        val_samples,
        epochs=1,
        batch_size=2,
        grad_accum_steps=2,
        device="cpu",
        seed=0,
        save_path=save_path,
    )
    assert math.isfinite(metrics["train_loss"])
    assert math.isfinite(metrics["val_loss"])
    assert math.isfinite(metrics["best_val_loss"])
    assert metrics["steps"] >= 1.0
    assert save_path.is_file()
    leak_train = [_sample("l1", "site_shared", positive=True)]
    leak_val = [_sample("l2", "site_shared", positive=False)]
    with pytest.raises(ValueError, match="site_id leakage"):
        train_proposer(model, leak_train, leak_val, epochs=1, device="cpu")


def _numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _centered_positive_sample(tile: int = 64, *, constant_terrain: float = 0.0) -> SiteTileSample:
    fg_mask = torch.zeros(1, tile, tile, dtype=torch.float32)
    fg_mask[:, 28:36, 28:36] = 1.0
    class_mask = torch.zeros(tile, tile, dtype=torch.long)
    class_mask[28:36, 28:36] = 2
    terrain = torch.full((NUM_BANDS, tile, tile), constant_terrain, dtype=torch.float32)
    return SiteTileSample(
        sample_id="pos",
        site_id="site_quad",
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=True,
    )


def test_augment_training_sample_moves_mask_across_all_quadrants() -> None:
    """D4 plus translation moves a centered positive mask into all four quadrants."""
    tile = 64
    sample = _centered_positive_sample(tile)
    quadrants: set[tuple[bool, bool]] = set()
    for seed in range(64):
        augmented = augment_training_sample(sample, np.random.default_rng(seed))
        mask = _numpy(augmented.fg_mask)
        mask = mask[0] if mask.ndim == 3 else mask
        rows, columns = np.nonzero(mask > 0.5)
        assert rows.size > 0
        center_y = (float(rows.min()) + float(rows.max()) + 1.0) / 2.0
        center_x = (float(columns.min()) + float(columns.max()) + 1.0) / 2.0
        quadrants.add((center_y >= tile / 2.0, center_x >= tile / 2.0))
    assert len(quadrants) == 4


def test_augment_training_sample_preserves_terrain_mask_alignment() -> None:
    """Argmax of the shifted terrain peak stays inside the shifted masks."""
    tile = 64
    sample = _centered_positive_sample(tile)
    terrain = torch.zeros(NUM_BANDS, tile, tile, dtype=torch.float32)
    terrain[:, 30:34, 30:34] = 0.9
    peak_sample = SiteTileSample(
        sample_id=sample.sample_id,
        site_id=sample.site_id,
        terrain=terrain,
        fg_mask=sample.fg_mask,
        class_mask=sample.class_mask,
        mean_slope_deg=sample.mean_slope_deg,
        mean_elevation_m=sample.mean_elevation_m,
        curvature_std=sample.curvature_std,
        is_positive=sample.is_positive,
    )
    for seed in range(16):
        augmented = augment_training_sample(peak_sample, np.random.default_rng(seed))
        terrain_array = _numpy(augmented.terrain)
        mask = _numpy(augmented.fg_mask)
        mask = mask[0] if mask.ndim == 3 else mask
        labels = _numpy(augmented.class_mask)
        labels = labels[0] if labels.ndim == 3 else labels
        peak_y, peak_x = np.unravel_index(
            int(np.argmax(terrain_array[0])),
            terrain_array.shape[-2:],
        )
        assert float(mask[peak_y, peak_x]) > 0.5
        assert int(labels[peak_y, peak_x]) == 2


def test_augment_training_sample_reflects_terrain_without_zero_borders() -> None:
    """Reflect padding keeps constant terrain non-zero at all borders after shifting."""
    tile = 64
    sample = _centered_positive_sample(tile, constant_terrain=0.5)
    for seed in range(8):
        augmented = augment_training_sample(sample, np.random.default_rng(seed))
        terrain = _numpy(augmented.terrain)
        assert bool((terrain > 0.0).all())
        assert bool((terrain[:, 0, :] > 0.0).all())
        assert bool((terrain[:, -1, :] > 0.0).all())
        assert bool((terrain[:, :, 0] > 0.0).all())
        assert bool((terrain[:, :, -1] > 0.0).all())
        support_band = terrain[BAND_SUPPORT_LOG]
        assert float(support_band.min()) == pytest.approx(float(support_band.max()))
        assert 0.25 <= float(support_band.flat[0]) <= 0.90
    negative = SiteTileSample(
        sample_id="neg",
        site_id="site_neg",
        terrain=torch.full((NUM_BANDS, tile, tile), 0.5, dtype=torch.float32),
        fg_mask=torch.zeros(1, tile, tile, dtype=torch.float32),
        class_mask=torch.zeros(tile, tile, dtype=torch.long),
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=False,
    )
    for seed in range(8):
        augmented = augment_training_sample(negative, np.random.default_rng(seed))
        terrain = _numpy(augmented.terrain)
        assert bool((terrain[:, 0, :] > 0.0).all())
        assert bool((terrain[:, -1, :] > 0.0).all())
        assert bool((terrain[:, :, 0] > 0.0).all())
        assert bool((terrain[:, :, -1] > 0.0).all())


def test_augment_training_sample_is_deterministic_and_preserves_types() -> None:
    """Same RNG seed gives identical arrays; numpy stays numpy and torch stays torch."""
    rng = np.random.default_rng(5)
    terrain = rng.uniform(-0.5, 0.5, size=(NUM_BANDS, 32, 32)).astype(np.float32)
    fg_mask = np.zeros((1, 32, 32), dtype=np.float32)
    fg_mask[:, 12:20, 12:20] = 1.0
    class_mask = np.zeros((1, 32, 32), dtype=np.int64)
    class_mask[:, 12:20, 12:20] = 3
    aerial = rng.uniform(0.0, 1.0, size=(4, 32, 32)).astype(np.float32)
    original_terrain = terrain.copy()
    original_fg = fg_mask.copy()
    original_class = class_mask.copy()
    original_aerial = aerial.copy()
    sample = SiteTileSample(
        sample_id="det",
        site_id="site_det",
        terrain=terrain,
        fg_mask=fg_mask,
        class_mask=class_mask,
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=True,
        aerial=aerial,
    )
    first = augment_training_sample(sample, np.random.default_rng(123))
    second = augment_training_sample(sample, np.random.default_rng(123))
    assert isinstance(first.terrain, np.ndarray)
    assert isinstance(first.fg_mask, np.ndarray)
    assert isinstance(first.class_mask, np.ndarray)
    first_aerial = first.aerial
    second_aerial = second.aerial
    assert isinstance(first_aerial, np.ndarray)
    assert isinstance(second_aerial, np.ndarray)
    assert np.array_equal(_numpy(first.terrain), _numpy(second.terrain))
    assert np.array_equal(_numpy(first.fg_mask), _numpy(second.fg_mask))
    assert np.array_equal(_numpy(first.class_mask), _numpy(second.class_mask))
    assert np.array_equal(_numpy(first_aerial), _numpy(second_aerial))
    assert np.array_equal(terrain, original_terrain)
    assert np.array_equal(fg_mask, original_fg)
    assert np.array_equal(class_mask, original_class)
    assert np.array_equal(aerial, original_aerial)
    tensor_sample = SiteTileSample(
        sample_id="det_t",
        site_id="site_det",
        terrain=torch.from_numpy(terrain),
        fg_mask=torch.from_numpy(fg_mask),
        class_mask=torch.from_numpy(class_mask),
        mean_slope_deg=5.0,
        mean_elevation_m=1500.0,
        curvature_std=0.1,
        is_positive=True,
        aerial=torch.from_numpy(aerial),
    )
    converted = augment_training_sample(tensor_sample, np.random.default_rng(9))
    assert isinstance(converted.terrain, torch.Tensor)
    assert isinstance(converted.fg_mask, torch.Tensor)
    assert isinstance(converted.class_mask, torch.Tensor)
    assert isinstance(converted.aerial, torch.Tensor)
    assert converted.terrain.dtype == torch.float32
    assert converted.class_mask.dtype == torch.int64
    assert converted.terrain.is_contiguous()
    assert converted.class_mask.is_contiguous()


def test_augment_training_sample_randomizes_support_band() -> None:
    """Band 7 is constant, either unchanged or randomized inside [0.25, 0.90]."""
    tile = 32
    sample = _centered_positive_sample(tile)
    unchanged = 0
    randomized: list[float] = []
    for seed in range(64):
        augmented = augment_training_sample(sample, np.random.default_rng(seed))
        terrain = _numpy(augmented.terrain)
        assert terrain.shape == (NUM_BANDS, tile, tile)
        assert terrain.dtype == np.float32
        band = terrain[BAND_SUPPORT_LOG]
        assert np.isfinite(band).all()
        assert float(band.min()) == float(band.max())
        value = float(band.flat[0])
        if value == 0.0:
            unchanged += 1
        else:
            assert 0.25 <= value <= 0.90
            randomized.append(value)
    assert unchanged > 0
    assert len(randomized) > 1
    assert len(set(randomized)) > 1
    first = augment_training_sample(sample, np.random.default_rng(123))
    second = augment_training_sample(sample, np.random.default_rng(123))
    assert np.array_equal(_numpy(first.terrain), _numpy(second.terrain))


def test_augment_training_sample_gaussian_smoothing_is_safe() -> None:
    """Smoothing branch returns finite, contiguous float32 arrays of the same shape."""
    tile = 32
    base = _centered_positive_sample(tile)
    terrain_array = np.zeros((NUM_BANDS, tile, tile), dtype=np.float32)
    rows, columns = np.indices((tile, tile))
    terrain_array[0] = (((rows + columns) % 2) * 2.0 - 1.0).astype(np.float32)
    terrain_array[6] = 0.5
    sample = SiteTileSample(
        sample_id=base.sample_id,
        site_id=base.site_id,
        terrain=torch.from_numpy(terrain_array),
        fg_mask=base.fg_mask,
        class_mask=base.class_mask,
        mean_slope_deg=base.mean_slope_deg,
        mean_elevation_m=base.mean_elevation_m,
        curvature_std=base.curvature_std,
        is_positive=base.is_positive,
    )
    smoothed_seen = False
    unsmoothed_seen = False
    for seed in range(32):
        augmented = augment_training_sample(sample, np.random.default_rng(seed))
        assert isinstance(augmented.terrain, torch.Tensor)
        assert augmented.terrain.dtype == torch.float32
        assert augmented.terrain.is_contiguous()
        array = _numpy(augmented.terrain)
        assert array.shape == (NUM_BANDS, tile, tile)
        assert array.dtype == np.float32
        assert np.isfinite(array).all()
        assert not np.isnan(array).any()
        assert float(array[:6].min()) >= -1.0
        assert float(array[:6].max()) <= 1.0
        assert float(array[6].min()) >= 0.0
        assert float(array[6].max()) <= 1.0
        if float(np.abs(array[0]).max()) < 0.5:
            smoothed_seen = True
        else:
            unsmoothed_seen = True
    assert smoothed_seen
    assert unsmoothed_seen


def test_perturb_terrain_preserves_small_amplitude_snr() -> None:
    """Band-relative noise keeps >10:1 signal-to-noise ratio on 0.015-amplitude bands."""
    tile = 64
    rows, columns = np.indices((tile, tile), dtype=np.float32)
    wave = np.sin(2.0 * np.pi * (rows + columns) / tile).astype(np.float32)
    wave = (0.015 / float(np.std(wave))) * wave
    base = np.repeat(wave[np.newaxis], 7, axis=0).astype(np.float32)
    base[BAND_SLOPE_DEG] += 0.5
    for seed in range(16):
        terrain = base.copy()
        perturbed = train_module._perturb_terrain(terrain, np.random.default_rng(seed))
        for band in range(7):
            original = base[band].ravel()
            output = perturbed[band].ravel()
            gain = float(np.dot(output, original) / np.dot(original, original))
            residual = output - gain * original
            signal_std = float(np.std(gain * original))
            noise_std = float(np.std(residual))
            assert noise_std > 0.0
            assert signal_std / noise_std > 10.0


def test_proposer_loss_negative_topk_suppression() -> None:
    """Negative-tile top-k penalty strongly punishes a localized high-logit blob."""
    fg_logits = torch.full((1, 1, 32, 32), -5.0, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        fg_logits[0, 0, 8:16, 8:16] = 4.0
    class_logits = torch.zeros(1, len(CLASS_NAMES), 32, 32, dtype=torch.float32)
    fg_mask = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    class_mask = torch.zeros(1, 32, 32, dtype=torch.long)
    suppressed = proposer_loss(fg_logits, class_logits, fg_mask, class_mask)
    baseline = proposer_loss(
        fg_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_weight=0.0,
    )
    explicit = proposer_loss(
        fg_logits,
        class_logits,
        fg_mask,
        class_mask,
        pos_weight=3.5,
    )
    assert torch.isfinite(suppressed)
    assert float((suppressed - baseline).detach()) > 0.5
    assert torch.allclose(suppressed.detach(), explicit.detach())
    huge_topk = proposer_loss(
        fg_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_topk=10_000,
    )
    assert torch.isfinite(huge_topk)
    suppressed.backward()
    assert fg_logits.grad is not None
    peak_grad = fg_logits.grad[0, 0, 8:16, 8:16]
    background_grad = fg_logits.grad[0, 0, 20:28, 20:28]
    assert float(peak_grad.mean() - background_grad.mean()) > 1e-4
    positive_mask = torch.ones(1, 1, 32, 32, dtype=torch.float32)
    positive_default = proposer_loss(
        fg_logits.detach(),
        class_logits,
        positive_mask,
        class_mask,
    )
    positive_zero = proposer_loss(
        fg_logits.detach(),
        class_logits,
        positive_mask,
        class_mask,
        neg_peak_weight=0.0,
    )
    assert torch.isfinite(positive_default)
    assert torch.allclose(positive_default.detach(), positive_zero.detach())
    with pytest.raises(ValueError, match="neg_peak_weight"):
        proposer_loss(
            fg_logits.detach(),
            class_logits,
            fg_mask,
            class_mask,
            neg_peak_weight=-1.0,
        )
    with pytest.raises(ValueError, match="neg_peak_weight"):
        proposer_loss(
            fg_logits.detach(),
            class_logits,
            fg_mask,
            class_mask,
            neg_peak_weight=math.nan,
        )
    with pytest.raises(ValueError, match="neg_peak_topk"):
        proposer_loss(
            fg_logits.detach(),
            class_logits,
            fg_mask,
            class_mask,
            neg_peak_topk=0,
        )


def test_proposer_loss_defaults_use_rebalanced_weights() -> None:
    """Defaults use pos_weight 3.5, Tversky 0.45/0.55, neg_peak_weight 0.45, focal_gamma 0.0."""
    fg_logits = torch.full((1, 1, 16, 16), -2.0, dtype=torch.float32)
    with torch.no_grad():
        fg_logits[0, 0, 4:8, 4:8] = 3.0
    class_logits = torch.zeros(1, len(CLASS_NAMES), 16, 16, dtype=torch.float32)
    class_mask = torch.zeros(1, 16, 16, dtype=torch.long)
    positive_mask = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    positive_mask[0, 0, 4:8, 4:8] = 1.0
    positive_default = proposer_loss(fg_logits, class_logits, positive_mask, class_mask)
    positive_new = proposer_loss(
        fg_logits,
        class_logits,
        positive_mask,
        class_mask,
        pos_weight=3.5,
        tversky_alpha=0.45,
        tversky_beta=0.55,
        focal_gamma=0.0,
        neg_tiles_only=False,
    )
    positive_old = proposer_loss(
        fg_logits,
        class_logits,
        positive_mask,
        class_mask,
        pos_weight=8.0,
    )
    assert torch.allclose(positive_default, positive_new)
    assert not torch.allclose(positive_default, positive_old)
    negative_mask = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    negative_default = proposer_loss(fg_logits, class_logits, negative_mask, class_mask)
    negative_new = proposer_loss(
        fg_logits,
        class_logits,
        negative_mask,
        class_mask,
        neg_peak_weight=0.45,
        neg_tiles_only=False,
    )
    negative_old = proposer_loss(
        fg_logits,
        class_logits,
        negative_mask,
        class_mask,
        neg_peak_weight=0.40,
        neg_tiles_only=False,
    )
    assert torch.allclose(negative_default, negative_new)
    assert not torch.allclose(negative_default, negative_old)


def test_negative_peak_loss_penalizes_positive_tile_background_decoy() -> None:
    """High-logit decoy in positive-tile background outside the halo is sharply penalized."""
    target = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    target[0, 0, 30:34, 30:34] = 1.0
    quiet_logits = torch.full((1, 1, 64, 64), -5.0, dtype=torch.float32)
    decoy_logits = quiet_logits.clone()
    decoy_logits[0, 0, 4:12, 4:12] = 4.0
    quiet = proposer_module._negative_peak_loss(
        quiet_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=64,
        neg_tiles_only=False,
    )
    decoy = proposer_module._negative_peak_loss(
        decoy_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=64,
        neg_tiles_only=False,
    )
    assert float(decoy) > 0.0
    assert float(decoy - quiet) > 3.5


def test_negative_peak_loss_ignores_logits_inside_target_and_halo() -> None:
    """High logits inside target or its 12-pixel halo are never treated as background."""
    target = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    target[0, 0, 15:18, 15:18] = 1.0
    quiet_logits = torch.full((1, 1, 32, 32), -5.0, dtype=torch.float32)
    halo_logits = quiet_logits.clone()
    halo_logits[0, 0, 12:21, 12:21] = 4.0
    quiet = proposer_module._negative_peak_loss(
        quiet_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=64,
        neg_tiles_only=False,
    )
    halo = proposer_module._negative_peak_loss(
        halo_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=64,
        neg_tiles_only=False,
    )
    assert torch.allclose(halo, quiet)
    no_fg = proposer_module._negative_peak_loss(
        halo_logits,
        torch.zeros_like(target),
        neg_peak_weight=0.35,
        neg_peak_topk=64,
    )
    assert float(no_fg) > 3.5


def test_negative_peak_loss_25x25_dilation_protects_adjacent_walls() -> None:
    """25x25 dilation protects pixels next to positives while penalizing far background."""
    target = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    target[0, 0, 30:34, 30:34] = 1.0
    quiet_logits = torch.full((1, 1, 64, 64), -5.0, dtype=torch.float32)
    adjacent_logits = quiet_logits.clone()
    adjacent_logits[0, 0, 24:28, 30:34] = 4.0
    far_logits = quiet_logits.clone()
    far_logits[0, 0, 4:12, 4:12] = 4.0
    quiet = proposer_module._negative_peak_loss(
        quiet_logits,
        target,
        neg_peak_weight=0.45,
        neg_peak_topk=64,
    )
    adjacent = proposer_module._negative_peak_loss(
        adjacent_logits,
        target,
        neg_peak_weight=0.45,
        neg_peak_topk=64,
    )
    far = proposer_module._negative_peak_loss(
        far_logits,
        target,
        neg_peak_weight=0.45,
        neg_peak_topk=64,
    )
    assert torch.allclose(adjacent, quiet)
    assert float(far - quiet) > 3.5


def test_negative_peak_loss_all_foreground_tile_returns_zero() -> None:
    """A tile with no background pixels after 25x25 dilation contributes finite zero loss."""
    target = torch.ones(1, 1, 32, 32, dtype=torch.float32)
    fg_logits = torch.full((1, 1, 32, 32), 4.0, dtype=torch.float32)
    loss = proposer_module._negative_peak_loss(
        fg_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=64,
    )
    assert torch.isfinite(loss)
    assert float(loss) == 0.0


def test_negative_peak_loss_pure_negative_tile_matches_topk_bce() -> None:
    """Pure-negative tiles receive the exact top-k BCE-with-logits penalty."""
    target = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    fg_logits = torch.full((1, 1, 16, 16), -4.0, dtype=torch.float32)
    with torch.no_grad():
        fg_logits[0, 0, 2:5, 2:5] = 3.5
        fg_logits[0, 0, 8:11, 9:12] = 1.25
    loss = proposer_module._negative_peak_loss(
        fg_logits,
        target,
        neg_peak_weight=0.35,
        neg_peak_topk=10,
    )
    expected_peak = torch.topk(fg_logits.flatten(), k=10).values
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        expected_peak,
        torch.zeros_like(expected_peak),
    )
    assert torch.allclose(loss, expected)
    weighted_zero = proposer_module._negative_peak_loss(
        fg_logits,
        target,
        neg_peak_weight=0.0,
        neg_peak_topk=10,
    )
    assert float(weighted_zero) == 0.0


def test_dual_stream_proposer_fusion_is_terrain_primary_residual() -> None:
    """Fusion stays terrain-primary when aerial is zeroed or adversarially negated."""
    torch.manual_seed(0)
    model = DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone="resnet18",
        pretrained=False,
        hidden_dim=8,
        aerial_residual_scale=0.35,
    )
    model.eval()
    assert model.aerial_residual_scale == pytest.approx(0.35)
    terrain_features = [
        torch.randn(1, channels, 16 >> index, 16 >> index)
        for index, channels in enumerate(model.terrain_channels)
    ]
    with torch.no_grad():
        terrain_projected = [
            model.terrain_lateral[index](feature) for index, feature in enumerate(terrain_features)
        ]
        zeroed = model._fuse_levels(
            terrain_features,
            [torch.zeros_like(projected) for projected in terrain_projected],
        )
        adversarial = model._fuse_levels(
            terrain_features,
            [-projected for projected in terrain_projected],
        )
        terrain_only = model._fuse_levels(terrain_features, None)
    for projected, zero_level, adversarial_level, only_level in zip(
        terrain_projected,
        zeroed,
        adversarial,
        terrain_only,
        strict=True,
    ):
        assert torch.allclose(zero_level, projected, atol=1e-6)
        assert torch.allclose(only_level, projected, atol=1e-6)
        assert torch.all(adversarial_level * projected >= 0.0)
        assert torch.all(adversarial_level.abs() >= 0.65 * projected.abs() - 1e-6)
        assert torch.all(adversarial_level.abs() <= 1.35 * projected.abs() + 1e-6)
    with pytest.raises(ValueError, match="aerial_residual_scale"):
        DualStreamProposer(
            terrain_backbone="resnet18",
            aerial_backbone="resnet18",
            pretrained=False,
            hidden_dim=8,
            aerial_residual_scale=1.5,
        )


def test_negative_peak_loss_neg_tiles_only_skips_positive_tiles() -> None:
    """neg_tiles_only skips positive tiles while still suppressing pure negative tiles."""
    target = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    target[0, 0, 6:10, 6:10] = 1.0
    logits = torch.full((2, 1, 16, 16), -4.0, dtype=torch.float32)
    with torch.no_grad():
        logits[0, 0, 1:4, 1:4] = 4.0
        logits[1, 0, 2:5, 2:5] = 4.0
    skipped = proposer_module._negative_peak_loss(
        logits,
        target,
        neg_peak_weight=0.40,
        neg_peak_topk=16,
        neg_tiles_only=True,
    )
    single_negative = proposer_module._negative_peak_loss(
        logits[1:2],
        target[1:2],
        neg_peak_weight=0.40,
        neg_peak_topk=16,
        neg_tiles_only=True,
    )
    assert float(single_negative) > 0.0
    assert torch.allclose(skipped, single_negative)
    positive_only = proposer_module._negative_peak_loss(
        logits[:1],
        target[:1],
        neg_peak_weight=0.40,
        neg_peak_topk=16,
        neg_tiles_only=True,
    )
    assert float(positive_only) == 0.0
    unfiltered = proposer_module._negative_peak_loss(
        logits,
        target,
        neg_peak_weight=0.40,
        neg_peak_topk=16,
        neg_tiles_only=False,
    )
    assert float(unfiltered) > 0.0


def test_proposer_loss_tversky_penalizes_false_negatives_more_than_false_positives() -> None:
    """Beta > alpha weights missed foreground more heavily than false alarms."""
    class_logits = torch.zeros(1, len(CLASS_NAMES), 16, 16, dtype=torch.float32)
    class_mask = torch.zeros(1, 16, 16, dtype=torch.long)
    fn_target = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    fn_target[0, 0, 4:12, 4:12] = 1.0
    fn_logits = torch.full((1, 1, 16, 16), -6.0, dtype=torch.float32)
    fn_default = proposer_loss(
        fn_logits,
        class_logits,
        fn_target,
        class_mask,
        neg_peak_weight=0.0,
    )
    fn_swapped = proposer_loss(
        fn_logits,
        class_logits,
        fn_target,
        class_mask,
        neg_peak_weight=0.0,
        tversky_alpha=0.70,
        tversky_beta=0.30,
    )
    assert float(fn_default) > float(fn_swapped)
    fp_target = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    fp_logits = torch.full((1, 1, 16, 16), -6.0, dtype=torch.float32)
    with torch.no_grad():
        fp_logits[0, 0, 4:12, 4:12] = 6.0
    fp_default = proposer_loss(
        fp_logits,
        class_logits,
        fp_target,
        class_mask,
        neg_peak_weight=0.0,
    )
    fp_swapped = proposer_loss(
        fp_logits,
        class_logits,
        fp_target,
        class_mask,
        neg_peak_weight=0.0,
        tversky_alpha=0.70,
        tversky_beta=0.30,
    )
    assert float(fp_default) < float(fp_swapped)
    for alpha in (-0.1, math.nan):
        with pytest.raises(ValueError, match="tversky_alpha"):
            proposer_loss(
                fn_logits,
                class_logits,
                fn_target,
                class_mask,
                tversky_alpha=alpha,
            )
    for beta in (-0.1, math.nan):
        with pytest.raises(ValueError, match="tversky_beta"):
            proposer_loss(
                fn_logits,
                class_logits,
                fn_target,
                class_mask,
                tversky_beta=beta,
            )


def test_proposer_loss_focal_downweights_easy_examples() -> None:
    """Focal BCE lowers loss on easy pixels and keeps hard-pixel penalties intact."""
    class_logits = torch.zeros(1, len(CLASS_NAMES), 8, 8, dtype=torch.float32)
    class_mask = torch.zeros(1, 8, 8, dtype=torch.long)
    fg_mask = torch.zeros(1, 1, 8, 8, dtype=torch.float32)
    easy_logits = torch.full((1, 1, 8, 8), -9.0, dtype=torch.float32)
    easy_plain = proposer_loss(
        easy_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_weight=0.0,
        focal_gamma=0.0,
    )
    easy_focal = proposer_loss(
        easy_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_weight=0.0,
        focal_gamma=1.5,
    )
    assert float(easy_focal) < float(easy_plain)
    hard_logits = torch.full((1, 1, 8, 8), 9.0, dtype=torch.float32)
    hard_plain = proposer_loss(
        hard_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_weight=0.0,
        focal_gamma=0.0,
    )
    hard_focal = proposer_loss(
        hard_logits,
        class_logits,
        fg_mask,
        class_mask,
        neg_peak_weight=0.0,
        focal_gamma=1.5,
    )
    assert float(hard_focal) == pytest.approx(float(hard_plain), rel=0.01)
    for gamma in (-0.1, math.nan):
        with pytest.raises(ValueError, match="focal_gamma"):
            proposer_loss(
                easy_logits,
                class_logits,
                fg_mask,
                class_mask,
                focal_gamma=gamma,
            )


def test_decode_enclosures_peak_preserving_score() -> None:
    """Box score blends mean and 90th percentile so a bright peak beats the mean."""
    probability = np.full((32, 32), 0.1, dtype=np.float32)
    probability[8:20, 8:20] = 0.5
    probability[9:13, 9:13] = 0.99
    boxes = decode_enclosures(probability, resolution_m=1.0, min_area_m2=30.0)
    assert len(boxes) == 1
    box = boxes[0]
    vals = probability[8:20, 8:20]
    mean = float(vals.mean())
    p90 = float(np.percentile(vals, 90))
    assert p90 > mean
    assert box.score > mean
    assert box.score == pytest.approx(0.5 * mean + 0.5 * p90)
