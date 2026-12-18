"""Terrain candidate models and windowed inference primitives.

Two stages make up the detector:

* :class:`PatchClassifier` scores 112 m terrain crops for "structure present".
* :class:`ContextUNet` localises structures on 512 m context chips and gives the
  website/verification mask.

The inference helpers here are deliberately chunked: a 3 km AOI at 5 m stride is
hundreds of thousands of crops, so windows are batched and written straight into
an accumulator grid instead of being materialised. Every function works on CPU,
CUDA, or Apple MPS; ``resolve_device`` prefers MPS but never requires it.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Final, cast, override

import numpy as np
import segmentation_models_pytorch as smp
import timm
import torch
from pyproj import Transformer
from scipy import ndimage
from torch import nn

from earthmark.types import Candidate, Rank

if TYPE_CHECKING:
    from pathlib import Path

    from affine import Affine

LOGGER = logging.getLogger(__name__)

PATCH_SIZE: Final = 112
UNET_SIZE: Final = 512
UNET_SIZE_MULTIPLE: Final = 32
PATCH_THRESHOLD: Final = 0.55
UNET_LOW_THRESHOLD: Final = 0.2
NODATA_VALUE: Final = -9999.0
MIN_WINDOW_VALID_FRACTION: Final = 0.95
MIN_COMPONENT_CELLS: Final = 2
RANK_I_FRACTION: Final = 0.1
RANK_II_FRACTION: Final = 0.4
MAX_BAND_VALUE: Final = 1.0
RGB_CHANNELS: Final = 3
STACK_DIMS: Final = 3
CONV_DIMS: Final = 4
SENTINEL_TOLERANCE: Final = 0.5
PROB_BATCH_SIZE: Final = 128

_NPZ_STATE_KEYS: Final = ("model", "state_dict", "model_state_dict")


def resolve_device(prefer: str | torch.device | None = None) -> torch.device:
    """Return an explicit device, or MPS > CUDA > CPU when none is given."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _adapt_first_conv(model: nn.Module, in_channels: int) -> None:
    """Replace the first Conv2d for a non-RGB band count, preserving weights."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == RGB_CHANNELS:
            weight = module.weight.detach()
            new_weight = weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
            new_conv = nn.Conv2d(
                in_channels,
                module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
                padding_mode=module.padding_mode,
            )
            new_conv.weight.data.copy_(new_weight * (3.0 / in_channels))
            if module.bias is not None and new_conv.bias is not None:
                new_conv.bias.data.copy_(module.bias.data)
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, new_conv)
            return


class PatchClassifier(nn.Module):
    """timm patch encoder with one logit over an arbitrary band count."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        encoder: str = "resnet18",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.net = timm.create_model(encoder, pretrained=pretrained, num_classes=1)
        if in_channels != RGB_CHANNELS:
            _adapt_first_conv(self.net, in_channels)
        self.in_channels = in_channels

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per crop, shape ``(batch,)``."""
        # cast: timm's create_model returns an untyped nn.Module.
        return cast("torch.Tensor", self.net(x).reshape(x.shape[0]))


class ContextUNet(nn.Module):
    """smp U-Net with a configurable encoder and band count."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        encoder: str = "efficientnet-b0",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        encoder_weights = "imagenet" if pretrained else None
        self.net = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1,
        )
        self.in_channels = in_channels

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits, shape ``(batch, 1, height, width)``."""
        # cast: smp.Unet's forward is untyped in the installed stubs.
        return cast("torch.Tensor", self.net(x))


def _move(model: nn.Module, device: torch.device | str | None) -> nn.Module:
    if device is None:
        return model
    return model.to(resolve_device(device))


def build_patch(
    *,
    pretrained: bool = True,
    device: torch.device | str | None = None,
    encoder: str = "resnet18",
    in_channels: int = 3,
) -> PatchClassifier:
    """Build the patch classifier; ``pretrained`` downloads ImageNet weights."""
    model = PatchClassifier(pretrained=pretrained, encoder=encoder, in_channels=in_channels)
    if device is not None:
        model = cast("PatchClassifier", _move(model, device))
    return model.eval()


def build_unet(
    *,
    pretrained: bool = True,
    device: torch.device | str | None = None,
    encoder: str = "efficientnet-b0",
    in_channels: int = 3,
) -> ContextUNet:
    """Build the context U-Net; ``pretrained`` downloads ImageNet encoder weights."""
    model = ContextUNet(pretrained=pretrained, encoder=encoder, in_channels=in_channels)
    if device is not None:
        model = cast("ContextUNet", _move(model, device))
    return model.eval()


def _extract_state_dict(blob: object) -> dict[str, torch.Tensor]:
    """Pull a model state dict out of our checkpoint envelope (or a bare dict)."""
    if not isinstance(blob, dict):
        msg = "checkpoint must be a mapping"
        raise TypeError(msg)
    mapping = cast("dict[str, object]", blob)
    for key in _NPZ_STATE_KEYS:
        nested = mapping.get(key)
        if isinstance(nested, dict):
            nested_mapping = cast("dict[str, object]", nested)
            tensor_values = {
                str(name): value
                for name, value in nested_mapping.items()
                if isinstance(value, torch.Tensor)
            }
            if tensor_values:
                return tensor_values
    if mapping and all(isinstance(value, torch.Tensor) for value in mapping.values()):
        return {str(name): cast("torch.Tensor", value) for name, value in mapping.items()}
    msg = "checkpoint does not contain model weights"
    raise ValueError(msg)


def _strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "module."
    if state and all(key.startswith(prefix) for key in state):
        return {key[len(prefix) :]: value for key, value in state.items()}
    return state


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    return _strip_module_prefix(_extract_state_dict(blob))


def checkpoint_config(path: Path) -> dict[str, object]:
    """Read the training config envelope stored with a checkpoint, if any."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except OSError, RuntimeError:
        return {}
    if isinstance(payload, dict):
        config = payload.get("config")
        if isinstance(config, dict):
            return {str(key): value for key, value in config.items()}
    return {}


def checkpoint_channels(path: Path, *, fallback: int) -> int:
    """Infer the input-channel count from a checkpoint's first convolution."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except OSError, RuntimeError:
        return fallback
    if not isinstance(state, dict):
        return fallback
    for value in state.values():
        if isinstance(value, dict):
            for tensor in value.values():
                if isinstance(tensor, torch.Tensor) and tensor.ndim == CONV_DIMS:
                    return int(tensor.shape[1])
    for tensor in state.values():
        if isinstance(tensor, torch.Tensor) and tensor.ndim == CONV_DIMS:
            return int(tensor.shape[1])
    return fallback


def _checkpoint_encoder(path: Path, *, section: str, default: str) -> str:
    raw = checkpoint_config(path).get(section)
    if isinstance(raw, dict):
        encoder = raw.get("encoder")
        if isinstance(encoder, str) and encoder:
            return encoder
    return default


def load_patch(
    path: Path,
    device: torch.device | str | None = None,
    *,
    encoder: str | None = None,
    in_channels: int | None = None,
) -> PatchClassifier:
    """Load a patch checkpoint; never downloads weights.

    When omitted, the encoder and channel count come from the checkpoint
    envelope and weights instead of silently defaulting to a 3-band ResNet.
    """
    resolved_encoder = (
        encoder
        if encoder is not None
        else _checkpoint_encoder(path, section="patch", default="resnet18")
    )
    resolved_channels = (
        in_channels if in_channels is not None else checkpoint_channels(path, fallback=RGB_CHANNELS)
    )
    model = PatchClassifier(
        pretrained=False, encoder=resolved_encoder, in_channels=resolved_channels
    )
    model.load_state_dict(_load_state(path))
    model.eval()
    return cast("PatchClassifier", _move(model, device))


def load_unet(
    path: Path,
    device: torch.device | str | None = None,
    *,
    encoder: str | None = None,
    in_channels: int | None = None,
) -> ContextUNet:
    """Load a U-Net checkpoint; never downloads weights.

    When omitted, the encoder and channel count come from the checkpoint
    envelope and weights instead of silently defaulting to a 3-band EfficientNet.
    """
    resolved_encoder = (
        encoder
        if encoder is not None
        else _checkpoint_encoder(path, section="unet", default="efficientnet-b0")
    )
    resolved_channels = (
        in_channels if in_channels is not None else checkpoint_channels(path, fallback=RGB_CHANNELS)
    )
    model = ContextUNet(pretrained=False, encoder=resolved_encoder, in_channels=resolved_channels)
    model.load_state_dict(_load_state(path))
    model.eval()
    return cast("ContextUNet", _move(model, device))


def load_checkpoint_models(
    patch_path: Path,
    unet_path: Path,
    device: torch.device | str | None = None,
    *,
    fallback_channels: int = RGB_CHANNELS,
) -> tuple[PatchClassifier, ContextUNet]:
    """Load both checkpoints with their configured encoders and band counts."""
    patch = load_patch(
        patch_path,
        device,
        encoder=_checkpoint_encoder(patch_path, section="patch", default="resnet18"),
        in_channels=checkpoint_channels(patch_path, fallback=fallback_channels),
    )
    unet = load_unet(
        unet_path,
        device,
        encoder=_checkpoint_encoder(unet_path, section="unet", default="efficientnet-b0"),
        in_channels=checkpoint_channels(unet_path, fallback=fallback_channels),
    )
    return patch, unet


def _prepare_stack(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clamp a (C, H, W) stack to [0, 1] and return an all-band validity mask."""
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim != STACK_DIMS or arr.shape[0] < 1:
        msg = f"stack must be (C, H, W); got {arr.shape}"
        raise ValueError(msg)
    finite = np.isfinite(arr)
    nodata_mask = np.abs(arr - NODATA_VALUE) < SENTINEL_TOLERANCE
    valid = finite.all(axis=0) & ~nodata_mask.any(axis=0)
    clean = np.where(finite, arr, 0.0)
    clean = np.clip(clean, 0.0, MAX_BAND_VALUE)
    clean[:, ~valid] = 0.0
    return clean.astype(np.float32, copy=False), valid


def _window_positions(length: int, size: int, stride: int) -> np.ndarray:
    """Top-left offsets covering ``length``; the final window hugs the edge."""
    if length <= size:
        return np.zeros(1, dtype=np.int64)
    positions = np.arange(0, length - size + 1, stride, dtype=np.int64)
    last = length - size
    if positions[-1] != last:
        positions = np.append(positions, np.int64(last))
    return positions


def _cell_centers(positions: np.ndarray, size: int, length: int) -> np.ndarray:
    centers = np.minimum(positions + size // 2, max(length - 1, 0))
    return centers.astype(np.float64, copy=False)


def _crs_transformer(crs: str) -> Transformer | None:
    normalised = crs.upper().replace(" ", "")
    if normalised in {"EPSG:4326", "OGC:CRS84", "WGS84"}:
        return None
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True)


def _to_lonlat(transformer: Transformer | None, x: float, y: float) -> tuple[float, float]:
    if transformer is None:
        return x, y
    lon, lat = transformer.transform(x, y)
    return float(lon), float(lat)


def _grid_bbox(
    transform: Affine,
    transformer: Transformer | None,
    *,
    col_min: float,
    col_max: float,
    row_min: float,
    row_max: float,
    half_cell: float,
) -> tuple[float, float, float, float]:
    corners = [
        (col_min - half_cell, row_min - half_cell),
        (col_min - half_cell, row_max + half_cell),
        (col_max + half_cell, row_min - half_cell),
        (col_max + half_cell, row_max + half_cell),
    ]
    lonlats = []
    for col, row in corners:
        x, y = transform @ (col, row)
        lonlats.append(_to_lonlat(transformer, float(x), float(y)))
    lons = [pair[0] for pair in lonlats]
    lats = [pair[1] for pair in lonlats]
    return (min(lons), min(lats), max(lons), max(lats))


def rank_candidates(candidates: list[Candidate]) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda cand: cand.score, reverse=True)
    total = len(ordered)
    if total == 0:
        return ordered
    cut_one = max(1, math.ceil(total * RANK_I_FRACTION))
    cut_two = max(cut_one, math.ceil(total * RANK_II_FRACTION))
    ranked: list[Candidate] = []
    for index, cand in enumerate(ordered):
        if index < cut_one:
            rank: Rank = "I"
        elif index < cut_two:
            rank = "II"
        else:
            rank = "III"
        ranked.append(cand.model_copy(update={"rank": rank}))
    return ranked


def _candidates_from_grid(
    grid: np.ndarray,
    *,
    row_centers: np.ndarray,
    col_centers: np.ndarray,
    threshold: float,
    stride: int,
    resolution_m: float,
    transform: Affine | None,
    crs: str,
    aoi: str,
    model_run_id: str,
) -> list[Candidate]:
    mask = grid >= threshold
    if not mask.any():
        return []
    # cast: scipy's ndimage.label stub loses its tuple return type.
    labels, count = cast(
        "tuple[np.ndarray, int]", ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    )
    transformer: Transformer | None = None
    if transform is not None:
        transformer = _crs_transformer(crs)
    cell_area_m2 = (stride * resolution_m) ** 2
    found: list[Candidate] = []
    for label in range(1, count + 1):
        cells = np.argwhere(labels == label)
        if cells.shape[0] < MIN_COMPONENT_CELLS:
            continue
        probs = grid[labels == label]
        rows = row_centers[cells[:, 0]]
        cols = col_centers[cells[:, 1]]
        center_row = float(rows.mean())
        center_col = float(cols.mean())
        area_m2 = float(cells.shape[0]) * cell_area_m2
        score = float(probs.mean()) * math.sqrt(area_m2)
        if transform is None:
            lon, lat = center_col, center_row
            bbox = (
                float(cols.min()),
                float(rows.min()),
                float(cols.max()),
                float(rows.max()),
            )
            source = "patch_grid:pixel"
        else:
            x, y = transform @ (center_col + 0.5, center_row + 0.5)
            lon, lat = _to_lonlat(transformer, float(x), float(y))
            bbox = _grid_bbox(
                transform,
                transformer,
                col_min=float(cols.min()),
                col_max=float(cols.max()),
                row_min=float(rows.min()),
                row_max=float(rows.max()),
                half_cell=stride / 2.0,
            )
            source = "patch_grid"
        found.append(
            Candidate(
                candidate_id="pending",
                aoi=aoi,
                lon=lon,
                lat=lat,
                score=score,
                patch_score=float(probs.mean()),
                unet_score=0.0,
                area_m2=area_m2,
                bbox=bbox,
                source=source,
                model_run_id=model_run_id,
            )
        )
    ranked = rank_candidates(found)
    return [
        cand.model_copy(update={"candidate_id": f"{aoi or 'grid'}-{index:05d}"})
        for index, cand in enumerate(ranked)
    ]


@torch.inference_mode()
def predict_patch_grid(
    model: PatchClassifier,
    stack: np.ndarray,
    *,
    size: int = PATCH_SIZE,
    stride: int = 5,
    threshold: float = PATCH_THRESHOLD,
    device: torch.device | str | None = None,
    batch_size: int = PROB_BATCH_SIZE,
    resolution_m: float = 1.0,
    transform: Affine | None = None,
    crs: str = "EPSG:4326",
    aoi: str = "",
    model_run_id: str = "",
) -> tuple[np.ndarray, list[Candidate]]:
    """Slide ``size`` windows at ``stride``, average overlaps, and extract candidates.

    ``stack`` must be ``(C, H, W)`` with bands already normalised to ``[0, 1]``
    (the terrain ``stack.tif`` contract) and ``-9999``/NaN for nodata. Returns a
    float32 probability grid on the ``stride`` lattice plus ranked candidates.
    Without ``transform`` candidates carry pixel coordinates and source
    ``patch_grid:pixel``; with it they are geographic.
    """
    if size < 1 or stride < 1:
        msg = "size and stride must be positive"
        raise ValueError(msg)
    if not aoi:
        aoi = "tile"
    arr, valid = _prepare_stack(stack)
    height, width = valid.shape
    pad_rows = max(0, size - height)
    pad_cols = max(0, size - width)
    if pad_rows or pad_cols:
        arr = np.pad(arr, ((0, 0), (0, pad_rows), (0, pad_cols)), mode="edge")
        valid = np.pad(valid, ((0, pad_rows), (0, pad_cols)), mode="edge")
    height, width = arr.shape[1], arr.shape[2]
    row_positions = _window_positions(height, size, stride)
    col_positions = _window_positions(width, size, stride)
    grid = np.zeros((row_positions.size, col_positions.size), dtype=np.float32)
    counts = np.zeros_like(grid, dtype=np.int32)

    device_obj = resolve_device(device)
    model = model.to(device_obj)
    model.eval()

    crop_buffer: list[np.ndarray] = []
    cell_buffer: list[tuple[int, int]] = []

    def flush() -> None:
        if not crop_buffer:
            return
        batch = np.stack(crop_buffer).astype(np.float32, copy=False)
        tensor = torch.from_numpy(batch).to(device_obj)
        probs = torch.sigmoid(model(tensor)).detach().cpu().numpy().reshape(-1)
        for probability, (row_idx, col_idx) in zip(probs, cell_buffer, strict=True):
            grid[row_idx, col_idx] += float(probability)
            counts[row_idx, col_idx] += 1
        crop_buffer.clear()
        cell_buffer.clear()

    for row_idx, row in enumerate(row_positions):
        for col_idx, col in enumerate(col_positions):
            window_valid = valid[row : row + size, col : col + size]
            if window_valid.size == 0:
                continue
            if float(window_valid.mean()) < MIN_WINDOW_VALID_FRACTION:
                continue
            crop_buffer.append(arr[:, row : row + size, col : col + size])
            cell_buffer.append((row_idx, col_idx))
            if len(crop_buffer) >= batch_size:
                flush()
    flush()

    covered = counts > 0
    np.divide(grid, counts, out=grid, where=covered)
    grid[~covered] = 0.0
    np.clip(grid, 0.0, 1.0, out=grid)

    row_centers = _cell_centers(row_positions, size, height)
    col_centers = _cell_centers(col_positions, size, width)
    candidates = _candidates_from_grid(
        grid,
        row_centers=row_centers,
        col_centers=col_centers,
        threshold=threshold,
        stride=stride,
        resolution_m=resolution_m,
        transform=transform,
        crs=crs,
        aoi=aoi,
        model_run_id=model_run_id,
    )
    LOGGER.debug(
        "patch grid %dx%d, %d windows, %d candidates",
        grid.shape[0],
        grid.shape[1],
        int(covered.sum()),
        len(candidates),
    )
    return grid, candidates


@torch.inference_mode()
def predict_unet(
    model: ContextUNet,
    chip: np.ndarray,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Run the U-Net on one ``(3, H, W)`` chip and return a same-size heatmap."""
    arr = np.asarray(chip, dtype=np.float32)
    if arr.ndim == STACK_DIMS and arr.shape[-1] in {3, 6} and arr.shape[0] not in {3, 6}:
        arr = np.moveaxis(arr, -1, 0)
    if arr.ndim != STACK_DIMS or arr.shape[0] < 1:
        msg = f"chip must be (C, H, W); got {arr.shape}"
        raise ValueError(msg)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(arr, 0.0, MAX_BAND_VALUE, out=arr)
    height, width = arr.shape[1], arr.shape[2]
    pad_rows = (-height) % UNET_SIZE_MULTIPLE
    pad_cols = (-width) % UNET_SIZE_MULTIPLE
    if pad_rows or pad_cols:
        arr = np.pad(arr, ((0, 0), (0, pad_rows), (0, pad_cols)), mode="edge")
    device_obj = resolve_device(device)
    model = model.to(device_obj)
    model.eval()
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(device_obj)
    probability = torch.sigmoid(model(tensor))[0, 0, :height, :width]
    return probability.detach().cpu().numpy().astype(np.float32, copy=False)


def extract_chip(
    stack: np.ndarray,
    *,
    row: int,
    col: int,
    size: int = UNET_SIZE,
) -> tuple[np.ndarray, int, int]:
    """Return a ``size`` chip centred on ``(row, col)``, edge-padded if needed.

    Returns ``(chip, top, left)`` where ``top``/``left`` are the chip's origin in
    the original array (negative if padding was needed).
    """
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim != STACK_DIMS or arr.shape[0] < 1:
        msg = f"stack must be (C, H, W); got {arr.shape}"
        raise ValueError(msg)
    half = size // 2
    top = row - half
    left = col - half
    origin_top, origin_left = top, left
    bottom = top + size
    right = left + size
    pad_top = max(0, -top)
    pad_left = max(0, -left)
    pad_bottom = max(0, bottom - arr.shape[1])
    pad_right = max(0, right - arr.shape[2])
    if pad_top or pad_left or pad_bottom or pad_right:
        arr = np.pad(
            arr,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
            mode="edge",
        )
        top += pad_top
        left += pad_left
        bottom += pad_top
        right += pad_left
    return np.ascontiguousarray(arr[:, top:bottom, left:right]), origin_top, origin_left


def peak_probability(probability: np.ndarray, *, row: int, col: int, radius_px: int) -> float:
    """Maximum heatmap value within a square window around ``(row, col)``."""
    height, width = probability.shape
    row_start = max(0, row - radius_px)
    row_stop = min(height, row + radius_px + 1)
    col_start = max(0, col - radius_px)
    col_stop = min(width, col + radius_px + 1)
    window = probability[row_start:row_stop, col_start:col_stop]
    if window.size == 0:
        return 0.0
    return float(np.max(window))


def combine_scores(patch_score: float, unet_score: float) -> float:
    """Final candidate score used by inference and screening (0.7 / 0.3)."""
    return 0.7 * patch_score + 0.3 * unet_score
