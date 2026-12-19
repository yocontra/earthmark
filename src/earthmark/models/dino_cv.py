"""Terrain encoder, cross-view augmentation, and local DINO-CV self-distillation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol, cast, override

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional

from earthmark.models.device import resolve_device

BAND_LRM_2M = 0
BAND_LRM_6M = 1
BAND_LRM_15M = 2
BAND_POS_OPENNESS = 3
BAND_NEG_OPENNESS = 4
BAND_SVF = 5
BAND_SLOPE_DEG = 6
BAND_SUPPORT_LOG = 7

TERRAIN_CHANNELS = 8
NOISE_STD = 0.02

_VIEW_A_ZEROED: tuple[int, ...] = (BAND_LRM_15M, BAND_NEG_OPENNESS, BAND_SLOPE_DEG)
_VIEW_B_ZEROED: tuple[int, ...] = (BAND_LRM_2M, BAND_POS_OPENNESS, BAND_SVF)


class _FeatureInfoLike(Protocol):
    def channels(self) -> list[int]: ...


def _create_features_backbone(backbone_name: str, *, pretrained: bool) -> nn.Module:
    is_vit = "vit" in backbone_name.lower() or "dinov3" in backbone_name.lower()
    try:
        if is_vit:
            model = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
                in_chans=3,
                dynamic_img_size=True,
            )
        else:
            model = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
                in_chans=3,
            )
    except (RuntimeError, ValueError, KeyError, OSError, ImportError) as exc:
        if "." not in backbone_name:
            msg = f"unsupported timm backbone {backbone_name!r}: {exc}"
            raise ValueError(msg) from exc
        fallback = backbone_name.split(".", 1)[0]
        try:
            if is_vit:
                model = timm.create_model(
                    fallback,
                    pretrained=pretrained,
                    features_only=True,
                    in_chans=3,
                    dynamic_img_size=True,
                )
            else:
                model = timm.create_model(
                    fallback,
                    pretrained=pretrained,
                    features_only=True,
                    in_chans=3,
                )
        except (RuntimeError, ValueError, KeyError, OSError, ImportError) as fallback_exc:
            msg = f"unsupported timm backbone {backbone_name!r}: {fallback_exc}"
            raise ValueError(msg) from exc
    return model


def _adapt_first_conv(module: nn.Module, in_channels: int) -> str | None:
    """Replace the first Conv2d stem with a variance-preserving mean-repeat adaptation."""
    for raw_name, child in module.named_modules():
        name = str(raw_name)
        if not isinstance(child, nn.Conv2d):
            continue
        if child.in_channels == in_channels:
            return name
        new_conv = nn.Conv2d(
            in_channels,
            child.out_channels,
            kernel_size=child.kernel_size,
            stride=child.stride,
            padding=child.padding,
            dilation=child.dilation,
            groups=child.groups,
            bias=child.bias is not None,
            padding_mode=child.padding_mode,
        )
        with torch.no_grad():
            old_in = child.weight.shape[1]
            if child.groups == 1:
                mean_weight = child.weight.mean(dim=1, keepdim=True)
                weight = mean_weight.repeat(1, in_channels, 1, 1)
                scale = math.sqrt(old_in / in_channels)
                new_conv.weight.copy_(weight * scale)
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            if child.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(child.bias)
        parent_path, _, leaf = name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        setattr(parent, leaf, new_conv)
        return name
    return None


class TerrainEncoder(nn.Module):
    """Timm feature backbone adapted to multi-band terrain stacks; never freezes early layers."""

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        in_channels: int = TERRAIN_CHANNELS,
        *,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            msg = f"in_channels must be positive, got {in_channels}"
            raise ValueError(msg)
        self.backbone_name = backbone_name
        self.in_channels = in_channels
        backbone = _create_features_backbone(backbone_name, pretrained=pretrained)
        info = getattr(backbone, "feature_info", None)
        if info is None:
            msg = f"backbone {backbone_name!r} did not expose feature_info"
            raise ValueError(msg)
        channels = cast("_FeatureInfoLike", info).channels()
        self.out_channels: tuple[int, ...] = tuple(int(channel) for channel in channels)
        if not self.out_channels:
            msg = f"backbone {backbone_name!r} reported no feature channels"
            raise ValueError(msg)
        self._stem_name: str | None = _adapt_first_conv(backbone, in_channels)
        for parameter in backbone.parameters():
            parameter.requires_grad = True
        self.backbone = backbone

    @property
    def stem_conv(self) -> nn.Conv2d:
        """The adapted first convolutional stem."""
        if self._stem_name is None:
            msg = f"backbone {self.backbone_name!r} has no convolutional stem"
            raise RuntimeError(msg)
        module = self.backbone.get_submodule(self._stem_name)
        if not isinstance(module, nn.Conv2d):
            msg = f"stem {self._stem_name!r} is not a Conv2d"
            raise TypeError(msg)
        return module

    def forward_features(self, x: Tensor) -> list[Tensor]:
        """Return multi-scale feature maps for a terrain batch."""
        if x.ndim != 4:
            msg = f"terrain batch must be 4D (B, C, H, W), got shape {tuple(x.shape)}"
            raise ValueError(msg)
        if x.shape[1] != self.in_channels:
            msg = f"expected {self.in_channels} input channels, got {x.shape[1]}"
            raise ValueError(msg)
        raw: object = self.backbone(x)
        if isinstance(raw, Tensor):
            return [raw]
        return [cast("Tensor", item) for item in cast("Iterable[object]", raw)]

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the final-stage globally averaged embedding."""
        features = self.forward_features(x)
        return functional.adaptive_avg_pool2d(features[-1], 1).flatten(1)


def _augment_view(
    stack: Tensor,
    *,
    zero_channels: tuple[int, ...],
    noise_std: float,
) -> Tensor:
    view = stack.clone()
    if bool(torch.rand(()) < 0.5):
        view = torch.flip(view, dims=(-1,))
    if bool(torch.rand(()) < 0.5):
        view = torch.flip(view, dims=(-2,))
    keep_mask = torch.ones(TERRAIN_CHANNELS, device=stack.device, dtype=stack.dtype)
    keep_mask[list(zero_channels)] = 0.0
    if view.ndim == 4:
        keep = keep_mask.view(1, TERRAIN_CHANNELS, 1, 1)
    else:
        keep = keep_mask.view(TERRAIN_CHANNELS, 1, 1)
    if noise_std > 0.0:
        amplitude = view.detach().square().mean(dim=(-2, -1), keepdim=True).sqrt()
        noise = torch.randn_like(view) * amplitude * noise_std
        view += noise * keep
    return view * keep


def make_terrain_cross_views(
    stack: Tensor,
    *,
    noise_std: float = NOISE_STD,
) -> tuple[Tensor, Tensor]:
    """Split an 8-band terrain stack into two masked, independently augmented DINO views."""
    if stack.ndim not in {3, 4}:
        msg = f"terrain stack must be 3D or 4D, got shape {tuple(stack.shape)}"
        raise ValueError(msg)
    if stack.shape[-3] != TERRAIN_CHANNELS:
        msg = f"terrain stack must have {TERRAIN_CHANNELS} bands, got {stack.shape[-3]}"
        raise ValueError(msg)
    if not stack.is_floating_point():
        msg = "terrain stack must use a floating point dtype"
        raise TypeError(msg)
    if noise_std < 0.0:
        msg = f"noise_std must be non-negative, got {noise_std}"
        raise ValueError(msg)
    view_a = _augment_view(stack, zero_channels=_VIEW_A_ZEROED, noise_std=noise_std)
    view_b = _augment_view(stack, zero_channels=_VIEW_B_ZEROED, noise_std=noise_std)
    return view_a, view_b


class DinoCVModel(nn.Module):
    """Student-teacher DINO self-distillation over terrain encoder views."""

    center: Tensor

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        *,
        in_channels: int = TERRAIN_CHANNELS,
        pretrained: bool = False,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        teacher_momentum: float = 0.996,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0.0 <= teacher_momentum <= 1.0:
            msg = f"teacher_momentum must be in [0, 1], got {teacher_momentum}"
            raise ValueError(msg)
        if not 0.0 <= center_momentum <= 1.0:
            msg = f"center_momentum must be in [0, 1], got {center_momentum}"
            raise ValueError(msg)
        if not math.isfinite(teacher_temp) or teacher_temp <= 0.0:
            msg = f"teacher_temp must be finite and positive, got {teacher_temp}"
            raise ValueError(msg)
        if not math.isfinite(student_temp) or student_temp <= 0.0:
            msg = f"student_temp must be finite and positive, got {student_temp}"
            raise ValueError(msg)
        self.backbone_name = backbone_name
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.teacher_momentum = teacher_momentum
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.student = TerrainEncoder(backbone_name, in_channels=in_channels, pretrained=pretrained)
        self.teacher = TerrainEncoder(backbone_name, in_channels=in_channels, pretrained=pretrained)
        self.teacher.load_state_dict(self.student.state_dict())
        feature_dim = self.student.out_channels[-1]
        self.student_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.teacher_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.teacher_head.load_state_dict(self.student_head.state_dict())
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False
        for parameter in self.teacher_head.parameters():
            parameter.requires_grad = False
        self.register_buffer("center", torch.zeros(1, embedding_dim))
        self.teacher.eval()
        self.teacher_head.eval()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return student embeddings for a terrain batch."""
        return cast("Tensor", self.student_head(self.student(x)))

    def teacher_forward(self, x: Tensor) -> Tensor:
        """Return teacher embeddings without gradients."""
        self.teacher.eval()
        self.teacher_head.eval()
        with torch.no_grad():
            return cast("Tensor", self.teacher_head(self.teacher(x)))

    def dino_loss(self, student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
        """Centered, sharpened cross-entropy between student and teacher views."""
        if student_logits.ndim != 2 or teacher_logits.ndim != 2:
            msg = "student and teacher logits must be 2D (B, D)"
            raise ValueError(msg)
        if student_logits.shape != teacher_logits.shape:
            msg = (
                f"student logits shape {tuple(student_logits.shape)} does not match "
                f"teacher logits shape {tuple(teacher_logits.shape)}"
            )
            raise ValueError(msg)
        center = self.center.to(device=teacher_logits.device, dtype=teacher_logits.dtype)
        with torch.no_grad():
            teacher_probs = functional.softmax(
                (teacher_logits - center) / self.teacher_temp,
                dim=-1,
            )
            batch_center = teacher_logits.mean(dim=0, keepdim=True)
            new_center = self.center_momentum * center + (1.0 - self.center_momentum) * batch_center
            self.center.copy_(new_center.to(device=self.center.device, dtype=self.center.dtype))
        student_log_probs = functional.log_softmax(student_logits / self.student_temp, dim=-1)
        return -(teacher_probs * student_log_probs).sum(dim=-1).mean()

    def update_teacher(self, momentum: float | None = None) -> None:
        """EMA-update teacher parameters and buffers from the student."""
        ema = self.teacher_momentum if momentum is None else momentum
        if not 0.0 <= ema <= 1.0:
            msg = f"momentum must be in [0, 1], got {ema}"
            raise ValueError(msg)
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher.parameters(),
                self.student.parameters(),
                strict=True,
            ):
                teacher_param.mul_(ema).add_(student_param.detach(), alpha=1.0 - ema)
            for teacher_param, student_param in zip(
                self.teacher_head.parameters(),
                self.student_head.parameters(),
                strict=True,
            ):
                teacher_param.mul_(ema).add_(student_param.detach(), alpha=1.0 - ema)
            for teacher_buf, student_buf in zip(
                self.teacher.buffers(),
                self.student.buffers(),
                strict=True,
            ):
                if teacher_buf.is_floating_point():
                    teacher_buf.mul_(ema).add_(student_buf.detach(), alpha=1.0 - ema)
                else:
                    teacher_buf.copy_(student_buf)

    def save_encoder(self, path: str | Path) -> Path:
        """Save student encoder weights to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.student.state_dict(), target)
        return target


def _extract_terrain_stack(batch: object) -> Tensor:
    if isinstance(batch, Tensor):
        return batch
    if isinstance(batch, Mapping):
        value = cast("Mapping[str, object]", batch).get("terrain")
        if isinstance(value, Tensor):
            return value
        msg = "mapping batch must contain a Tensor under 'terrain'"
        raise TypeError(msg)
    if isinstance(batch, (tuple, list)) and batch:
        first = batch[0]
        if isinstance(first, Tensor):
            return first
    msg = f"unsupported loader batch type: {type(batch).__name__}"
    raise TypeError(msg)


class DinoCVTrainer:
    """Local MPS/CPU DINO-CV trainer with symmetric cross-view distillation."""

    def __init__(
        self,
        model: DinoCVModel,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str | torch.device | None = None,
        total_epochs: int | None = None,
        warmup_epochs: int = 2,
        min_lr_ratio: float = 0.05,
    ) -> None:
        if lr <= 0.0:
            msg = f"lr must be positive, got {lr}"
            raise ValueError(msg)
        if total_epochs is not None and total_epochs <= 0:
            msg = f"total_epochs must be positive, got {total_epochs}"
            raise ValueError(msg)
        if warmup_epochs < 0:
            msg = f"warmup_epochs must be non-negative, got {warmup_epochs}"
            raise ValueError(msg)
        if total_epochs is not None and warmup_epochs > total_epochs:
            msg = (
                f"warmup_epochs must not exceed total_epochs, got {warmup_epochs} > {total_epochs}"
            )
            raise ValueError(msg)
        if not 0.0 < min_lr_ratio <= 1.0:
            msg = f"min_lr_ratio must be in (0, 1], got {min_lr_ratio}"
            raise ValueError(msg)
        self.model = model
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
        self.model.to(self.device)
        self.base_lr = lr
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr_ratio = min_lr_ratio
        self.epoch = 0
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    def lr_at_epoch(self, epoch: int) -> float:
        """Return the scheduled learning rate for a zero-based epoch index."""
        if epoch < 0:
            msg = f"epoch must be non-negative, got {epoch}"
            raise ValueError(msg)
        if self.total_epochs is None:
            return self.base_lr
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            return self.base_lr * (epoch + 1) / self.warmup_epochs
        if epoch >= self.total_epochs:
            return self.base_lr * self.min_lr_ratio
        decay_epochs = self.total_epochs - self.warmup_epochs
        if decay_epochs <= 0:
            return self.base_lr
        progress = (epoch - self.warmup_epochs) / decay_epochs
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor = self.base_lr * self.min_lr_ratio
        return floor + (self.base_lr - floor) * cosine

    def train_epoch(
        self,
        loader: Iterable[object],
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> float:
        """Run one distillation epoch and return the mean batch loss."""
        opt = self.optimizer if optimizer is None else optimizer
        if self.total_epochs is not None:
            epoch_lr = self.lr_at_epoch(self.epoch)
            for group in opt.param_groups:
                group["lr"] = epoch_lr
        self.model.train()
        total_loss = 0.0
        batches = 0
        for batch in loader:
            stack = _extract_terrain_stack(batch)
            if stack.ndim != 4:
                msg = f"terrain stack batch must be 4D, got shape {tuple(stack.shape)}"
                raise ValueError(msg)
            stack = stack.to(device=self.device, dtype=torch.float32)
            view_a, view_b = make_terrain_cross_views(stack)
            student_a = self.model(view_a)
            student_b = self.model(view_b)
            teacher_a = self.model.teacher_forward(view_a)
            teacher_b = self.model.teacher_forward(view_b)
            loss = 0.5 * (
                self.model.dino_loss(student_a, teacher_b)
                + self.model.dino_loss(student_b, teacher_a)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            self.model.update_teacher()
            total_loss += float(loss.detach().item())
            batches += 1
        self.epoch += 1
        return total_loss / batches if batches else 0.0
