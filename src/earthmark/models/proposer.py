"""Dual-stream terrain/aerial proposer with gated fusion and box decoding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast, override

import numpy as np
import torch
from scipy import ndimage
from torch import Tensor, nn
from torch.nn import functional

from earthmark.models.dino_cv import TERRAIN_CHANNELS, TerrainEncoder

if TYPE_CHECKING:
    from collections.abc import Sequence

CLASS_NAMES: tuple[str, ...] = (
    "background",
    "enclosure",
    "compound",
    "mound",
    "linear_earthwork",
)
AERIAL_CHANNELS = 4
AERIAL_DROPOUT = 0.65
DINOV3_SAT493M_BACKBONE = "vit_large_patch16_dinov3.sat493m"


@dataclass(frozen=True, slots=True)
class ProposerBox:
    """One decoded enclosure candidate in tile pixel coordinates."""

    bbox_yx: tuple[float, float, float, float]
    center_yx: tuple[float, float]
    radius_m: float
    score: float
    class_name: str
    area_m2: float


class ProposerOutput(NamedTuple):
    """Foreground and class logits produced by the proposer head."""

    fg_logits: Tensor
    class_logits: Tensor


def _nearest_level_index(
    target_size: tuple[int, int],
    source_sizes: Sequence[tuple[int, int]],
) -> int:
    target_h, target_w = target_size
    best_index = 0
    best_distance = math.inf
    for index, (source_h, source_w) in enumerate(source_sizes):
        distance = abs(math.log(max(target_h, 1) / max(source_h, 1))) + abs(
            math.log(max(target_w, 1) / max(source_w, 1))
        )
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


class DualStreamProposer(nn.Module):
    """Terrain plus optional aerial encoder with spatial gated fusion and top-down FPN."""

    def __init__(
        self,
        terrain_backbone: str = "convnext_small",
        aerial_backbone: str | None = "resnet18",
        *,
        in_channels: int = TERRAIN_CHANNELS,
        aerial_channels: int = AERIAL_CHANNELS,
        pretrained: bool = False,
        num_classes: int = len(CLASS_NAMES),
        hidden_dim: int = 128,
        aerial_dropout: float = AERIAL_DROPOUT,
        aerial_residual_scale: float = 0.35,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            msg = f"hidden_dim must be positive, got {hidden_dim}"
            raise ValueError(msg)
        if num_classes <= 0:
            msg = f"num_classes must be positive, got {num_classes}"
            raise ValueError(msg)
        if not 0.0 <= aerial_dropout <= 1.0:
            msg = f"aerial_dropout must be in [0, 1], got {aerial_dropout}"
            raise ValueError(msg)
        if not math.isfinite(aerial_residual_scale) or not 0.0 <= aerial_residual_scale <= 1.0:
            msg = f"aerial_residual_scale must be in [0, 1], got {aerial_residual_scale}"
            raise ValueError(msg)
        self.in_channels = in_channels
        self.aerial_channels = aerial_channels
        self.aerial_dropout = aerial_dropout
        self.aerial_residual_scale = aerial_residual_scale
        self.terrain_norm = nn.BatchNorm2d(in_channels)
        self.terrain_encoder = TerrainEncoder(
            terrain_backbone,
            in_channels=in_channels,
            pretrained=pretrained,
        )
        self.terrain_channels: tuple[int, ...] = self.terrain_encoder.out_channels
        self.aerial_encoder: TerrainEncoder | None = None
        self.aerial_channels_list: tuple[int, ...] = ()
        if aerial_backbone is not None:
            aerial_encoder = TerrainEncoder(
                aerial_backbone,
                in_channels=aerial_channels,
                pretrained=pretrained,
            )
            self.aerial_encoder = aerial_encoder
            self.aerial_channels_list = aerial_encoder.out_channels
        self.terrain_lateral = nn.ModuleList(
            nn.Conv2d(channels, hidden_dim, kernel_size=1) for channels in self.terrain_channels
        )
        self.aerial_lateral = nn.ModuleList(
            nn.Conv2d(channels, hidden_dim, kernel_size=1) for channels in self.aerial_channels_list
        )
        self.fusion_gates = (
            nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(2 * hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                )
                for _ in self.terrain_channels
            )
            if self.aerial_encoder is not None
            else nn.ModuleList()
        )
        self.smooth = nn.ModuleList(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            for _ in self.terrain_channels[:-1]
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fg_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.class_head = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)

    @property
    def has_aerial(self) -> bool:
        """Whether an aerial stream backbone was constructed."""
        return self.aerial_encoder is not None

    def _encode_aerial(self, terrain: Tensor, aerial: Tensor | None) -> list[Tensor] | None:
        if self.aerial_encoder is None or aerial is None:
            return None
        if aerial.ndim != 4:
            msg = f"aerial batch must be 4D, got shape {tuple(aerial.shape)}"
            raise ValueError(msg)
        if aerial.shape[1] != self.aerial_channels:
            msg = f"expected {self.aerial_channels} aerial channels, got {aerial.shape[1]}"
            raise ValueError(msg)
        aerial_features = self.aerial_encoder.forward_features(aerial)
        aerial_projected = [
            cast("Tensor", conv(feature))
            for conv, feature in zip(self.aerial_lateral, aerial_features, strict=True)
        ]
        if self.training and self.aerial_dropout > 0.0:
            batch = terrain.shape[0]
            keep = (torch.rand(batch, 1, 1, 1, device=terrain.device) >= self.aerial_dropout).to(
                dtype=terrain.dtype
            )
            aerial_projected = [projected * keep for projected in aerial_projected]
        return aerial_projected

    def _fuse_levels(
        self,
        terrain_features: Sequence[Tensor],
        aerial_projected: Sequence[Tensor] | None,
    ) -> list[Tensor]:
        aerial_sizes = (
            [(projected.shape[-2], projected.shape[-1]) for projected in aerial_projected]
            if aerial_projected is not None
            else []
        )
        fused_levels: list[Tensor] = []
        for index, terrain_feature in enumerate(terrain_features):
            terrain_projected = cast("Tensor", self.terrain_lateral[index](terrain_feature))
            if aerial_projected is None:
                fused_levels.append(terrain_projected)
                continue
            aerial_index = _nearest_level_index(
                (terrain_projected.shape[-2], terrain_projected.shape[-1]),
                aerial_sizes,
            )
            aerial_feature = aerial_projected[aerial_index]
            if aerial_feature.shape[-2:] != terrain_projected.shape[-2:]:
                aerial_feature = functional.interpolate(
                    aerial_feature,
                    size=terrain_projected.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            gate_logits = self.fusion_gates[index](
                torch.cat([terrain_projected, aerial_feature], dim=1)
            )
            modulation = self.aerial_residual_scale * torch.tanh(cast("Tensor", gate_logits))
            fused_levels.append(terrain_projected + modulation * aerial_feature)
        return fused_levels

    def _top_down(self, fused_levels: Sequence[Tensor]) -> Tensor:
        top = fused_levels[-1]
        for level_index in range(len(fused_levels) - 2, -1, -1):
            level = fused_levels[level_index]
            top = functional.interpolate(
                top,
                size=level.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            top = cast("Tensor", self.smooth[level_index](top + level))
        return cast("Tensor", self.head(top))

    @override
    def forward(self, terrain: Tensor, aerial: Tensor | None = None) -> ProposerOutput:
        """Run terrain (and optional aerial) tiles through the proposer."""
        if terrain.ndim != 4:
            msg = f"terrain batch must be 4D, got shape {tuple(terrain.shape)}"
            raise ValueError(msg)
        if terrain.shape[1] != self.in_channels:
            msg = f"expected {self.in_channels} terrain channels, got {terrain.shape[1]}"
            raise ValueError(msg)
        input_size = (terrain.shape[-2], terrain.shape[-1])
        normalized_terrain = self.terrain_norm(terrain)
        terrain_features = self.terrain_encoder.forward_features(normalized_terrain)
        aerial_projected = self._encode_aerial(terrain, aerial)
        features = self._top_down(self._fuse_levels(terrain_features, aerial_projected))
        fg_logits = cast("Tensor", self.fg_head(features))
        class_logits = cast("Tensor", self.class_head(features))
        if (fg_logits.shape[-2], fg_logits.shape[-1]) != input_size:
            fg_logits = functional.interpolate(
                fg_logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
            class_logits = functional.interpolate(
                class_logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
        return ProposerOutput(fg_logits=fg_logits, class_logits=class_logits)


def _negative_peak_loss(
    fg_logits: Tensor,
    target: Tensor,
    *,
    neg_peak_weight: float,
    neg_peak_topk: int,
    neg_tiles_only: bool = False,
) -> Tensor:
    if neg_peak_weight <= 0.0:
        return fg_logits.new_zeros(())
    dilated_fg = functional.max_pool2d(target, kernel_size=25, stride=1, padding=12)
    bg_mask = dilated_fg < 0.5
    flat_logits = fg_logits.reshape(fg_logits.shape[0], -1)
    flat_bg = bg_mask.reshape(bg_mask.shape[0], -1)
    tile_losses: list[Tensor] = []
    for b in range(fg_logits.shape[0]):
        if neg_tiles_only and float(target[b].sum()) > 0.5:
            continue
        bg_logits = flat_logits[b][flat_bg[b]]
        if bg_logits.numel() == 0:
            continue
        topk = min(neg_peak_topk, int(bg_logits.numel()))
        peak_logits = torch.topk(bg_logits, k=topk).values
        tile_losses.append(
            functional.binary_cross_entropy_with_logits(
                peak_logits,
                torch.zeros_like(peak_logits),
            ),
        )
    if not tile_losses:
        return fg_logits.new_zeros(())
    return torch.stack(tile_losses).mean()


def _validate_loss_args(
    *,
    pos_weight: float,
    neg_peak_weight: float,
    neg_peak_topk: int,
    tversky_alpha: float,
    tversky_beta: float,
    focal_gamma: float,
) -> None:
    if not math.isfinite(pos_weight) or pos_weight <= 0.0:
        msg = f"pos_weight must be positive and finite, got {pos_weight}"
        raise ValueError(msg)
    if not math.isfinite(neg_peak_weight) or neg_peak_weight < 0.0:
        msg = f"neg_peak_weight must be non-negative and finite, got {neg_peak_weight}"
        raise ValueError(msg)
    if neg_peak_topk < 1:
        msg = f"neg_peak_topk must be at least 1, got {neg_peak_topk}"
        raise ValueError(msg)
    if not math.isfinite(tversky_alpha) or tversky_alpha < 0.0:
        msg = f"tversky_alpha must be non-negative and finite, got {tversky_alpha}"
        raise ValueError(msg)
    if not math.isfinite(tversky_beta) or tversky_beta < 0.0:
        msg = f"tversky_beta must be non-negative and finite, got {tversky_beta}"
        raise ValueError(msg)
    if not math.isfinite(focal_gamma) or focal_gamma < 0.0:
        msg = f"focal_gamma must be non-negative and finite, got {focal_gamma}"
        raise ValueError(msg)


def proposer_loss(
    fg_logits: Tensor,
    class_logits: Tensor,
    fg_mask: Tensor,
    class_mask: Tensor,
    *,
    pos_weight: float = 3.5,
    dice_weight: float = 1.0,
    ce_weight: float = 1.0,
    neg_peak_weight: float = 0.45,
    neg_peak_topk: int = 64,
    tversky_alpha: float = 0.45,
    tversky_beta: float = 0.55,
    focal_gamma: float = 0.0,
    neg_tiles_only: bool = False,
) -> Tensor:
    """Focal weighted BCE plus recall-weighted Tversky plus multi-class cross entropy.

    Every tile (`neg_tiles_only=False`, default) receives a top-k peak penalty
    over background outside a 25x25 dilated foreground mask, suppressing
    localized false-positive blobs on both positive and negative tiles while
    leaving adjacent ruin walls inside the buffer unpenalized. Set
    `neg_tiles_only=True` to restrict the penalty to pure negative tiles.
    """
    _validate_loss_args(
        pos_weight=pos_weight,
        neg_peak_weight=neg_peak_weight,
        neg_peak_topk=neg_peak_topk,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        focal_gamma=focal_gamma,
    )
    target = fg_mask.to(dtype=fg_logits.dtype)
    if target.ndim == fg_logits.ndim - 1:
        target = target.unsqueeze(1)
    if fg_logits.ndim != 4 or target.ndim != 4:
        msg = "foreground logits and mask must be 4D (B, 1, H, W)"
        raise ValueError(msg)
    if fg_logits.shape[-2:] != target.shape[-2:]:
        fg_logits = functional.interpolate(
            fg_logits,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    weight = torch.tensor(pos_weight, device=fg_logits.device, dtype=fg_logits.dtype)
    bce_raw = functional.binary_cross_entropy_with_logits(
        fg_logits,
        target,
        pos_weight=weight,
        reduction="none",
    )
    probabilities = torch.sigmoid(fg_logits)
    if focal_gamma > 0.0:
        prob_t = probabilities * target + (1.0 - probabilities) * (1.0 - target)
        bce = (((1.0 - prob_t).clamp_min(0.0) ** focal_gamma) * bce_raw).mean()
    else:
        bce = bce_raw.mean()
    tp = (probabilities * target).sum(dim=(-2, -1))
    fp = (probabilities * (1.0 - target)).sum(dim=(-2, -1))
    fn = ((1.0 - probabilities) * target).sum(dim=(-2, -1))
    tversky = (1.0 - (tp + 1.0) / (tp + tversky_alpha * fp + tversky_beta * fn + 1.0)).mean()
    labels = class_mask.to(dtype=torch.long)
    if labels.ndim == class_logits.ndim:
        labels = labels.squeeze(1)
    if labels.ndim != 3 or class_logits.ndim != 4:
        msg = "class logits and mask must be 4D logits and 3D labels"
        raise ValueError(msg)
    if class_logits.shape[-2:] != labels.shape[-2:]:
        class_logits = functional.interpolate(
            class_logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    ce = functional.cross_entropy(class_logits, labels)
    neg_peak_loss = _negative_peak_loss(
        fg_logits,
        target,
        neg_peak_weight=neg_peak_weight,
        neg_peak_topk=neg_peak_topk,
        neg_tiles_only=neg_tiles_only,
    )
    return bce + dice_weight * tversky + ce_weight * ce + neg_peak_weight * neg_peak_loss


def _to_numpy(value: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _squeeze_probability_map(fg_prob: Tensor | np.ndarray) -> np.ndarray:
    array = _to_numpy(fg_prob)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        msg = f"fg_prob must be 2D or leading-singleton 3D/4D, got shape {array.shape}"
        raise ValueError(msg)
    return array.astype(np.float64, copy=False)


def _prepare_class_map(
    class_logits: Tensor | np.ndarray | None,
    spatial_shape: tuple[int, int],
) -> np.ndarray | None:
    if class_logits is None:
        return None
    array = _to_numpy(class_logits)
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 2:
        if array.shape != spatial_shape:
            msg = f"class map shape {array.shape} does not match fg_prob shape {spatial_shape}"
            raise ValueError(msg)
        return array.astype(np.int64, copy=False)
    if array.ndim != 3:
        msg = f"class_logits must be 3D (C, H, W), got shape {array.shape}"
        raise ValueError(msg)
    if array.shape[-2:] != spatial_shape:
        msg = (
            f"class_logits spatial shape {array.shape[-2:]} does not match "
            f"fg_prob shape {spatial_shape}"
        )
        raise ValueError(msg)
    return array.astype(np.float64, copy=False)


def _validate_decode_args(
    *,
    resolution_m: float,
    threshold: float,
    min_area_m2: float,
    max_area_m2: float,
    refine_blob_area_m2: float,
) -> None:
    if resolution_m <= 0.0:
        msg = f"resolution_m must be positive, got {resolution_m}"
        raise ValueError(msg)
    if not 0.0 <= threshold <= 1.0:
        msg = f"threshold must be in [0, 1], got {threshold}"
        raise ValueError(msg)
    if min_area_m2 < 0.0 or max_area_m2 < min_area_m2:
        msg = f"invalid area bounds: [{min_area_m2}, {max_area_m2}]"
        raise ValueError(msg)
    if not math.isfinite(refine_blob_area_m2) or refine_blob_area_m2 <= 0.0:
        msg = f"refine_blob_area_m2 must be positive and finite, got {refine_blob_area_m2}"
        raise ValueError(msg)


def _component_class_name(class_map: np.ndarray | None, component: np.ndarray) -> str:
    if class_map is None:
        return CLASS_NAMES[1]
    if class_map.ndim == 2:
        values = class_map[component]
        positive = values[values > 0]
        if positive.size:
            counts = np.bincount(positive)
            class_index = int(np.argmax(counts))
        else:
            class_index = 1
    elif class_map.shape[0] <= 1:
        return CLASS_NAMES[1]
    else:
        means = class_map[1:, component].mean(axis=1)
        class_index = 1 + int(np.argmax(means))
    return CLASS_NAMES[class_index] if class_index < len(CLASS_NAMES) else CLASS_NAMES[1]


def _component_box(
    probability: np.ndarray,
    component: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    class_map: np.ndarray | None,
    *,
    resolution_m: float,
    min_area_m2: float,
    max_area_m2: float,
) -> ProposerBox | None:
    pixel_count = int(component.sum())
    if pixel_count == 0:
        return None
    area_m2 = pixel_count * resolution_m * resolution_m
    if area_m2 < min_area_m2 or area_m2 > max_area_m2:
        return None
    ys, xs = np.nonzero(component)
    y_min = int(ys.min())
    y_max = int(ys.max()) + 1
    x_min = int(xs.min())
    x_max = int(xs.max()) + 1
    weights = probability * component
    weight_sum = float(weights.sum())
    if weight_sum > 0.0:
        center_y = float((weights * rows).sum() / weight_sum)
        center_x = float((weights * columns).sum() / weight_sum)
    else:
        center_y = (y_min + y_max - 1) / 2.0
        center_x = (x_min + x_max - 1) / 2.0
    vals = probability[component]
    score = 0.5 * float(vals.mean()) + 0.5 * float(np.percentile(vals, 90))
    return ProposerBox(
        bbox_yx=(float(y_min), float(x_min), float(y_max), float(x_max)),
        center_yx=(center_y, center_x),
        radius_m=math.sqrt(area_m2 / math.pi),
        score=score,
        class_name=_component_class_name(class_map, component),
        area_m2=float(area_m2),
    )


def _second_pass_boxes(
    probability: np.ndarray,
    component: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    class_map: np.ndarray | None,
    *,
    threshold: float,
    sub_max: float,
    resolution_m: float,
    min_area_m2: float,
    max_area_m2: float,
    structure: np.ndarray,
) -> list[ProposerBox]:
    pass_threshold = max(threshold, 0.72 * sub_max)
    pass_binary = component & (probability >= pass_threshold)
    pass_labels, pass_count = cast(
        "tuple[np.ndarray, int]",
        ndimage.label(pass_binary, structure=structure),
    )
    boxes: list[ProposerBox] = []
    for pass_index in range(1, int(pass_count) + 1):
        box = _component_box(
            probability,
            pass_labels == pass_index,
            rows,
            columns,
            class_map,
            resolution_m=resolution_m,
            min_area_m2=min_area_m2,
            max_area_m2=max_area_m2,
        )
        if box is not None:
            boxes.append(box)
    return boxes


def _refined_component_boxes(
    probability: np.ndarray,
    component: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    class_map: np.ndarray | None,
    *,
    threshold: float,
    resolution_m: float,
    min_area_m2: float,
    max_area_m2: float,
    structure: np.ndarray,
) -> list[ProposerBox]:
    pixel_area_m2 = resolution_m * resolution_m
    sub_threshold = max(threshold, 0.60 * float(probability[component].max()))
    sub_binary = component & (probability >= sub_threshold)
    sub_labels, sub_count = cast(
        "tuple[np.ndarray, int]",
        ndimage.label(sub_binary, structure=structure),
    )
    boxes: list[ProposerBox] = []
    for sub_index in range(1, int(sub_count) + 1):
        sub_component = sub_labels == sub_index
        sub_pixel_count = int(sub_component.sum())
        if sub_pixel_count == 0:
            continue
        sub_area_m2 = sub_pixel_count * pixel_area_m2
        sub_max = float(probability[sub_component].max())
        sub_boxes: list[ProposerBox] = []
        if sub_area_m2 > 2_500.0 and sub_max > threshold * 1.4:
            sub_boxes = _second_pass_boxes(
                probability,
                sub_component,
                rows,
                columns,
                class_map,
                threshold=threshold,
                sub_max=sub_max,
                resolution_m=resolution_m,
                min_area_m2=min_area_m2,
                max_area_m2=max_area_m2,
                structure=structure,
            )
        if not sub_boxes:
            sub_box = _component_box(
                probability,
                sub_component,
                rows,
                columns,
                class_map,
                resolution_m=resolution_m,
                min_area_m2=min_area_m2,
                max_area_m2=max_area_m2,
            )
            if sub_box is not None:
                sub_boxes = [sub_box]
        boxes.extend(sub_boxes)
    return boxes


def decode_enclosures(
    fg_prob: Tensor | np.ndarray,
    class_logits: Tensor | np.ndarray | None = None,
    *,
    resolution_m: float = 0.5,
    threshold: float = 0.45,
    min_area_m2: float = 30.0,
    max_area_m2: float = 20_000.0,
    refine_blob_area_m2: float = 1_200.0,
) -> list[ProposerBox]:
    """Decode connected foreground components into scored ProposerBox candidates."""
    _validate_decode_args(
        resolution_m=resolution_m,
        threshold=threshold,
        min_area_m2=min_area_m2,
        max_area_m2=max_area_m2,
        refine_blob_area_m2=refine_blob_area_m2,
    )
    probability = _squeeze_probability_map(fg_prob)
    class_map = _prepare_class_map(class_logits, (probability.shape[0], probability.shape[1]))
    binary = probability >= threshold
    structure = np.ones((3, 3), dtype=np.int8)
    label_result = cast("tuple[np.ndarray, int]", ndimage.label(binary, structure=structure))
    labels, component_count = label_result
    if component_count == 0:
        return []
    height, width = probability.shape
    rows = np.arange(height, dtype=np.float64)[:, None]
    columns = np.arange(width, dtype=np.float64)[None, :]
    boxes: list[ProposerBox] = []
    pixel_area_m2 = resolution_m * resolution_m
    for label_index in range(1, int(component_count) + 1):
        component = labels == label_index
        pixel_count = int(component.sum())
        if pixel_count == 0:
            continue
        area_m2 = pixel_count * pixel_area_m2
        if area_m2 > refine_blob_area_m2:
            refined = _refined_component_boxes(
                probability,
                component,
                rows,
                columns,
                class_map,
                threshold=threshold,
                resolution_m=resolution_m,
                min_area_m2=min_area_m2,
                max_area_m2=max_area_m2,
                structure=structure,
            )
            if refined:
                boxes.extend(refined)
            elif area_m2 <= max_area_m2:
                fallback = _component_box(
                    probability,
                    component,
                    rows,
                    columns,
                    class_map,
                    resolution_m=resolution_m,
                    min_area_m2=min_area_m2,
                    max_area_m2=max_area_m2,
                )
                if fallback is not None:
                    boxes.append(fallback)
            continue
        box = _component_box(
            probability,
            component,
            rows,
            columns,
            class_map,
            resolution_m=resolution_m,
            min_area_m2=min_area_m2,
            max_area_m2=max_area_m2,
        )
        if box is not None:
            boxes.append(box)
    boxes.sort(key=lambda box: (-box.score, box.bbox_yx))
    return boxes
