"""High-resolution multi-head ConvNeXt instance localizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Protocol, cast, override

import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase] -- torch FFN idiom
from torch import nn

if TYPE_CHECKING:

    class Conv2dLike(Protocol):
        """The 3x3 stem conv that timm exposes as ``stem_0``."""

        out_channels: int
        kernel_size: tuple[int, int]
        stride: tuple[int, int]
        padding: tuple[int, int]
        bias: torch.Tensor | None
        weight: torch.Tensor


IN_CHANNELS: Final[int] = 10
DEFAULT_THRESHOLDS: Final[dict[str, float]] = {
    "fg": 0.45,
    "peak": 0.25,
    "min_distance": 3.0,
}


class ConvNextInstanceUNet(nn.Module):
    """ConvNeXt-T U-Net with stride-1/2 skips and instance heads."""

    def __init__(self, *, in_channels: int = IN_CHANNELS, pretrained: bool = False) -> None:
        super().__init__()
        import timm

        self.encoder: Any = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        if in_channels != 3:
            conv = cast("Conv2dLike", self.encoder.stem_0)
            stem: nn.Conv2d = nn.Conv2d(
                in_channels,
                conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                bias=conv.bias is not None,
            )
            with torch.no_grad():
                terrain = conv.weight.mean(dim=1, keepdim=True).repeat(1, 6, 1, 1)
                rgb = conv.weight[:, :3]
                nir = conv.weight[:, 0:1]
                stem.weight[:, :6].copy_(0.5 * terrain)
                stem.weight[:, 6:9].copy_(0.5 * rgb)
                stem.weight[:, 9:10].copy_(0.5 * nir)
                if stem.bias is not None and conv.bias is not None:
                    stem.bias.copy_(conv.bias)
            self.encoder.stem_0 = stem
        for name, parameter in self.encoder.named_parameters():
            if name.startswith("stages_0"):
                parameter.requires_grad_(requires_grad=False)

        self.terrain_stem1 = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1),
            nn.GroupNorm(8, 24),
            nn.GELU(),
        )
        self.naip_stem1 = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1),
            nn.GroupNorm(8, 24),
            nn.GELU(),
        )
        self.fuse_stem1 = nn.Sequential(
            nn.Conv2d(48, 32, 1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.stem2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        channels = list(self.encoder.feature_info.channels())
        self.reduce = nn.Conv2d(channels[-1], 128, 1)
        self.decoders = nn.ModuleList(
            [
                self._decoder(128 + channels[-2], 128),
                self._decoder(128 + channels[-3], 64),
                self._decoder(64 + channels[-4], 32),
                self._decoder(32 + 64, 32),
                self._decoder(32 + 32, 32),
            ]
        )
        self.fg = nn.Conv2d(32, 1, 1)
        self.dist = nn.Conv2d(32, 1, 1)
        self.center = nn.Conv2d(32, 1, 1)
        self.boundary = nn.Conv2d(32, 1, 1)
        nn.init.constant_(cast("torch.Tensor", self.fg.bias), -2.94)
        nn.init.constant_(cast("torch.Tensor", self.boundary.bias), -2.94)
        nn.init.constant_(cast("torch.Tensor", self.center.bias), -2.19)

    @staticmethod
    def _decoder(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GELU(),
        )

    @override
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        terrain = self.terrain_stem1(x[:, :6].contiguous())
        naip = self.naip_stem1(x[:, 6:10].contiguous())
        stem1 = self.fuse_stem1(torch.cat([terrain, naip], dim=1))
        stem2 = self.stem2(stem1)
        features = self.encoder(x)
        out = self.reduce(features[-1])
        for decoder, skip in zip(self.decoders[:3], features[-2::-1], strict=True):
            out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = decoder(torch.cat([out, skip], dim=1))
        out = F.interpolate(out, size=stem2.shape[-2:], mode="bilinear", align_corners=False)
        out = self.decoders[3](torch.cat([out, stem2], dim=1))
        out = F.interpolate(out, size=stem1.shape[-2:], mode="bilinear", align_corners=False)
        out = self.decoders[4](torch.cat([out, stem1], dim=1))
        return {
            "fg": self.fg(out),
            "dist": self.dist(out),
            "center": self.center(out),
            "boundary": self.boundary(out),
        }


def build_instance_localizer(
    *, in_channels: int = IN_CHANNELS, pretrained: bool = False
) -> ConvNextInstanceUNet:
    return ConvNextInstanceUNet(in_channels=in_channels, pretrained=pretrained)


def focal_bce(
    logits: torch.Tensor, target: torch.Tensor, *, alpha: float = 0.75, gamma: float = 2.0
) -> torch.Tensor:
    target = target.clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability = torch.sigmoid(logits)
    p_t = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def batch_focal_tversky(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 0.75,
    eps: float = 1e-6,
) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    target = target.clamp(0.0, 1.0)
    dims = (0, 2, 3)
    tp = (probability * target).sum(dim=dims)
    fp = (probability * (1.0 - target)).sum(dim=dims)
    fn = ((1.0 - probability) * target).sum(dim=dims)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1.0 - score).pow(gamma).mean()


def instance_loss(
    output: dict[str, torch.Tensor],
    fg: torch.Tensor,
    dist: torch.Tensor,
    center: torch.Tensor,
    boundary: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pos_weight = torch.tensor(4.0, device=output["fg"].device)
    fg_loss = 0.5 * F.binary_cross_entropy_with_logits(
        output["fg"], fg, pos_weight=pos_weight
    ) + 0.5 * batch_focal_tversky(output["fg"], fg, alpha=0.5, beta=0.5, gamma=1.0)
    dist_probability = torch.sigmoid(output["dist"])
    dist_weight = 1.0 + 4.0 * fg
    dist_loss = (F.smooth_l1_loss(dist_probability, dist, reduction="none") * dist_weight).mean()
    center_target = center.clamp(0.0, 1.0)
    center_prob = torch.sigmoid(output["center"])
    center_weight = 1.0 + 50.0 * center_target
    center_bce = F.binary_cross_entropy_with_logits(
        output["center"], center_target, reduction="none"
    )
    center_loss = (center_bce * center_weight).mean() + 0.5 * (
        ((center_prob - center_target) ** 2) * center_weight
    ).mean()
    boundary_loss = focal_bce(output["boundary"], boundary, alpha=0.8, gamma=2.0)
    total = fg_loss + 1.0 * dist_loss + 1.5 * center_loss + 1.5 * boundary_loss
    return total, {
        "fg": fg_loss.detach(),
        "dist": dist_loss.detach(),
        "center": center_loss.detach(),
        "boundary": boundary_loss.detach(),
    }


def load_instance_localizer(path: Any, *, device: str | None = None) -> ConvNextInstanceUNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = build_instance_localizer(in_channels=int(config.get("in_channels", IN_CHANNELS)))
    state = {
        key: value
        for key, value in checkpoint["model"].items()
        if not key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))
    }
    model.load_state_dict(state)
    device_name = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval().to(device_name)
    return model
