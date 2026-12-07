"""High-resolution small-structure instance U-Net for Arizona structural remains.

This arm is built for 2--10 m structures (8--40 px at the frozen 0.25 m tile
GSD).  The shared :class:`~earthmark.frontier.instance_model.ConvNextInstanceUNet`
only exposes the ImageNet stem's ``/4`` features and a single 3x3 full-resolution
skip, so sub-5 m walls are blurred before the decoder sees them.

Design:

* the pretrained ConvNeXt-T encoder is kept intact (ImageNet stem, 1/4--1/32),
* a dedicated stride-1 / stride-2 "high-resolution stem" carries details the
  encoder never sees at full resolution,
* the decoder is a five-stage U-Net ending in full-resolution dilated context,
* foreground supervision mixes Dice, focal and positive-weighted BCE; the
  center head uses a peak-weighted BCE + MSE so the watershed seeds stay sharp.

The module is standalone and intentionally not wired into ``instance_model`` or
``instance_train``; see ``scripts/eval_small_structure_fold0.py`` for the loader
hook used by the existing evaluator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast, override

import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]
from torch import nn

if TYPE_CHECKING:
    from earthmark.frontier.instance_model import Conv2dLike

IN_CHANNELS: Final[int] = 10
ARCH_NAME: Final[str] = "small_structure_unet_v1"
DEFAULT_THRESHOLDS: Final[dict[str, float]] = {
    "fg": 0.20,
    "peak": 0.15,
    "min_distance": 2.0,
}
ENCODER_WIDTHS: Final[tuple[int, ...]] = (96, 192, 384, 768)


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, channels)


class _DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, *, dropout: float = 0.0) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _norm(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            _norm(out_channels),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        super().__init__(*layers)


class _Context(nn.Sequential):
    """Dilated full-resolution context without reducing detail."""

    def __init__(self, channels: int) -> None:
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1, bias=False),
            _norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, bias=False),
            _norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=4, dilation=4, bias=False),
            _norm(channels),
            nn.GELU(),
        )


class SmallStructureUNet(nn.Module):
    """ConvNeXt-T encoder + full-resolution HR U-Net decoder."""

    def __init__(
        self,
        *,
        in_channels: int = IN_CHANNELS,
        pretrained: bool = False,
        hr_channels: int = 40,
    ) -> None:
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

        hr = hr_channels
        # Stride-1 stem: two 3x3 convs keep 2--4 px walls intact.
        self.hr_full = nn.Sequential(
            nn.Conv2d(in_channels, hr, 3, padding=1, bias=False),
            _norm(hr),
            nn.GELU(),
            nn.Conv2d(hr, hr, 3, padding=1, bias=False),
            _norm(hr),
            nn.GELU(),
        )
        # Stride-2 stem: doubles the receptive field without touching detail.
        self.hr_half = nn.Sequential(
            nn.Conv2d(hr, hr * 2, 3, stride=2, padding=1, bias=False),
            _norm(hr * 2),
            nn.GELU(),
            nn.Conv2d(hr * 2, hr * 2, 3, padding=1, bias=False),
            _norm(hr * 2),
            nn.GELU(),
        )

        widths = ENCODER_WIDTHS
        self.reduce = nn.Conv2d(widths[3], 256, 1)
        # Decoder ladder follows encoder strides /32 -> /16 -> /8 -> /4.
        self.dec3 = _DoubleConv(256 + widths[2], 192, dropout=0.05)
        self.dec2 = _DoubleConv(192 + widths[1], 128, dropout=0.05)
        self.dec1 = _DoubleConv(128 + widths[0], 96, dropout=0.05)
        # High-resolution arm: /2 then /1.
        self.dec_half = _DoubleConv(96 + hr * 2, 64, dropout=0.05)
        self.dec_full = _DoubleConv(64 + hr, 48, dropout=0.05)
        self.context = _Context(48)

        self.fg = nn.Conv2d(48, 1, 1)
        self.dist = nn.Conv2d(48, 1, 1)
        self.center = nn.Conv2d(48, 1, 1)
        self.boundary = nn.Conv2d(48, 1, 1)
        # Deep supervision at /2 for the foreground only.
        self.fg_half = nn.Conv2d(64, 1, 1)

        nn.init.constant_(cast("torch.Tensor", self.fg.bias), -2.94)
        nn.init.constant_(cast("torch.Tensor", self.boundary.bias), -2.94)
        nn.init.constant_(cast("torch.Tensor", self.center.bias), -2.19)
        nn.init.constant_(cast("torch.Tensor", self.fg_half.bias), -2.94)

    @override
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        hr = self.hr_full(x)
        half = self.hr_half(hr)

        out = self.reduce(features[-1])
        out = F.interpolate(out, size=features[-2].shape[-2:], mode="bilinear", align_corners=False)
        out = self.dec3(torch.cat([out, features[-2]], dim=1))
        out = F.interpolate(out, size=features[-3].shape[-2:], mode="bilinear", align_corners=False)
        out = self.dec2(torch.cat([out, features[-3]], dim=1))
        out = F.interpolate(out, size=features[-4].shape[-2:], mode="bilinear", align_corners=False)
        out = self.dec1(torch.cat([out, features[-4]], dim=1))

        out = F.interpolate(out, size=half.shape[-2:], mode="bilinear", align_corners=False)
        out = self.dec_half(torch.cat([out, half], dim=1))
        fg_half = self.fg_half(out)

        out = F.interpolate(out, size=hr.shape[-2:], mode="bilinear", align_corners=False)
        out = self.dec_full(torch.cat([out, hr], dim=1))
        out = self.context(out)
        return {
            "fg": self.fg(out),
            "dist": self.dist(out),
            "center": self.center(out),
            "boundary": self.boundary(out),
            "fg_half": fg_half,
        }


def build_small_structure_localizer(
    *,
    in_channels: int = IN_CHANNELS,
    pretrained: bool = False,
    hr_channels: int = 40,
) -> SmallStructureUNet:
    return SmallStructureUNet(
        in_channels=in_channels, pretrained=pretrained, hr_channels=hr_channels
    )


def load_small_structure_localizer(path: Any, *, device: str | None = None) -> SmallStructureUNet:
    """Load an arm checkpoint; mirrors ``load_instance_localizer``'s contract."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    arch = checkpoint.get("arch")
    if arch != ARCH_NAME:
        msg = (
            f"checkpoint {path} is not a {ARCH_NAME} checkpoint "
            f"(arch={arch!r}); refusing to score mismatched weights"
        )
        raise ValueError(msg)
    config = checkpoint.get("config", {})
    model = build_small_structure_localizer(
        in_channels=int(config.get("in_channels", IN_CHANNELS)),
        pretrained=False,
        hr_channels=int(config.get("hr_channels", 40)),
    )
    state = {
        key: value
        for key, value in checkpoint["model"].items()
        if not key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))
    }
    model.load_state_dict(state)
    device_name = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval().to(device_name)
    return model


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1.0,
) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    target = target.clamp(0.0, 1.0)
    dims = (0, 2, 3)
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def focal_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    target = target.clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability = torch.sigmoid(logits)
    p_t = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def small_structure_loss(
    output: dict[str, torch.Tensor],
    fg: torch.Tensor,
    dist: torch.Tensor,
    center: torch.Tensor,
    boundary: torch.Tensor,
    *,
    aux_weight: float = 0.25,
    pos_weight: float = 8.0,
    tversky_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dice + focal + Tversky foreground, peak-weighted center, distance and boundary."""
    from earthmark.frontier.instance_model import batch_focal_tversky

    positive_weight = torch.tensor(float(pos_weight), device=output["fg"].device)
    bce = F.binary_cross_entropy_with_logits(output["fg"], fg, pos_weight=positive_weight)
    fg_loss = (
        0.4 * bce
        + 0.3 * soft_dice_loss(output["fg"], fg)
        + 0.2 * focal_bce(output["fg"], fg, alpha=0.75, gamma=2.0)
        + tversky_weight * batch_focal_tversky(output["fg"], fg, alpha=0.3, beta=0.7, gamma=0.75)
    )
    aux_target = F.interpolate(fg, size=output["fg_half"].shape[-2:], mode="area")
    aux_bce = F.binary_cross_entropy_with_logits(
        output["fg_half"], aux_target, pos_weight=positive_weight
    )
    aux_loss = 0.5 * aux_bce + 0.5 * soft_dice_loss(output["fg_half"], aux_target)

    dist_probability = torch.sigmoid(output["dist"])
    dist_weight = 1.0 + 4.0 * fg
    dist_loss = (F.smooth_l1_loss(dist_probability, dist, reduction="none") * dist_weight).mean()

    center_target = center.clamp(0.0, 1.0)
    center_probability = torch.sigmoid(output["center"])
    center_weight = 1.0 + 50.0 * center_target
    center_bce = F.binary_cross_entropy_with_logits(
        output["center"], center_target, reduction="none"
    )
    center_loss = (
        2.0 * (center_bce * center_weight).mean()
        + (center_probability - center_target).pow(2).mul(center_weight).mean()
        + 0.5 * soft_dice_loss(output["center"], (center_target > 0.05).float())
    )

    boundary_loss = focal_bce(output["boundary"], boundary, alpha=0.8, gamma=2.0)
    total = fg_loss + dist_loss + center_loss + 1.5 * boundary_loss + aux_weight * aux_loss
    return total, {
        "fg": fg_loss.detach(),
        "aux": aux_loss.detach(),
        "dist": dist_loss.detach(),
        "center": center_loss.detach(),
        "boundary": boundary_loss.detach(),
    }
