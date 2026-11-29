"""Frozen V-JEPA 2 inspection with a small trained masked-view predictor.

The encoder is never fine-tuned. Each of the eight terrain views is encoded as a
short clip; a two-layer transformer predicts a held-out view from the other
seven. The residual measures whether the candidate remains a coherent latent
cause when one representation is removed. A deterministic local encoder is
provided so tests and CPU smoke runs never require a multi-GB download; the
backend is recorded and a V-JEPA run is never claimed when it was not used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..model import resolve_device

EMBED_DIM: Final[int] = 1024
VIEW_TOKEN_DIM: Final[int] = 1024
CLIP_FRAMES: Final[int] = 2
CLIP_PX: Final[int] = 256
VJEPA_ID: Final[str] = "facebook/vjepa2-vitl-fpc64-256"


class TinyViewEncoder(nn.Module):
    """Deterministic CPU/MPS fallback encoder; not a foundation model."""

    def __init__(self, out_dim: int = VIEW_TOKEN_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, out_dim),
        )
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        # clips: (B,T,3,H,W); average the short temporal clip.
        return self.net(clips.mean(dim=1))


class MaskedViewPredictor(nn.Module):
    """Predict one view token from the other seven."""

    def __init__(self, dim: int = VIEW_TOKEN_DIM, layers: int = 2, heads: int = 8) -> None:
        super().__init__()
        self.position = nn.Parameter(torch.zeros(8, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.out = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, mask_index: int = 0) -> torch.Tensor:
        # tokens: (B,8,D); replace the held-out token with a learned zero and
        # predict it from the visible set.
        visible = tokens.clone()
        visible[:, mask_index] = 0.0
        output = self.encoder(visible + self.position[None, :, :])
        return self.out(output[:, mask_index])


@dataclass(frozen=True, slots=True)
class WorldModelResult:
    embedding: np.ndarray
    per_view: np.ndarray
    residual: float
    view_residuals: np.ndarray
    backend: str
    predictive: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "embedding_shape": list(self.embedding.shape),
            "residual": self.residual,
            "view_residuals": self.view_residuals.tolist(),
            "backend": self.backend,
        }


def _rgb_clip(views: np.ndarray) -> np.ndarray:
    """Turn terrain views into a deterministic 3-channel clip."""
    if views.ndim != 3:
        msg = f"views must be (8,H,W), got {views.shape}"
        raise ValueError(msg)
    dem = views[0]
    relief = views[1] if views.shape[0] > 1 else dem
    shade = views[5] if views.shape[0] > 5 else dem
    rgb = np.stack([dem, relief, shade], axis=0)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


class WorldModel:
    """V-JEPA 2 or deterministic fallback, with a trainable masked predictor."""

    def __init__(
        self,
        *,
        model_id: str = VJEPA_ID,
        device: str | None = None,
        prefer_vjepa: bool = False,
        predictor: MaskedViewPredictor | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self.backend = "fallback"
        self.encoder: nn.Module
        self.processor = None
        self.predictor = predictor or MaskedViewPredictor()
        self.predictor.to(self.device).eval()
        self.token_mean = np.zeros(VIEW_TOKEN_DIM, dtype=np.float32)
        self.token_std = np.ones(VIEW_TOKEN_DIM, dtype=np.float32)
        self.predictive = False
        self.encoder = TinyViewEncoder().to(self.device).eval()
        if prefer_vjepa:
            try:
                from transformers import AutoModel, AutoVideoProcessor  # noqa: PLC0415

                self.processor = AutoVideoProcessor.from_pretrained(model_id)
                self.encoder = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32)
                self.encoder.to(self.device).eval()
                self.backend = "vjepa2"
            except Exception:
                self.backend = "fallback"

    @torch.no_grad()
    def _encode_views(self, views: np.ndarray) -> torch.Tensor:
        dem = np.clip(np.nan_to_num(views[0], nan=0.0), 0.0, 1.0)
        shade = np.clip(np.nan_to_num(views[5], nan=0.0), 0.0, 1.0)
        clips_list = []
        for index in range(views.shape[0]):
            current = np.clip(np.nan_to_num(views[index], nan=0.0), 0.0, 1.0)
            rgb = np.stack([dem, current, shade])
            rgb = np.stack(
                [
                    cv2.resize(channel, (CLIP_PX, CLIP_PX), interpolation=cv2.INTER_AREA)
                    for channel in rgb
                ]
            )
            clips_list.append(np.repeat(rgb[None, :, :, :], CLIP_FRAMES, axis=0))
        clips = torch.from_numpy(np.stack(clips_list)).to(self.device)
        if self.backend == "vjepa2" and self.processor is not None:
            inputs = self.processor(list(clips.cpu().numpy()), return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            output = self.encoder(**inputs, skip_predictor=True)
            hidden = output.last_hidden_state
            return hidden.mean(dim=1)
        return self.encoder(clips)

    def inspect(self, views: np.ndarray) -> WorldModelResult:
        """Return mean embedding and normalized masked-view residual."""
        self.predictor.eval()
        views = np.asarray(views, dtype=np.float32)[:8]
        if views.shape[0] < 8:
            views = np.concatenate(
                [views, np.zeros((8 - views.shape[0], *views.shape[1:]), dtype=np.float32)],
                axis=0,
            )
        tokens = self._encode_views(views)
        mean = torch.from_numpy(self.token_mean).to(tokens.device)
        std = torch.from_numpy(self.token_std).to(tokens.device)
        normalized = (tokens - mean) / std
        with torch.no_grad():
            residuals = []
            for index in range(normalized.shape[0]):
                predicted = self.predictor(normalized[None], mask_index=index)[0]
                residuals.append(
                    float(torch.linalg.vector_norm(predicted - normalized[index]).cpu())
                )
            embedding = tokens.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        residual_array = np.asarray(residuals, dtype=np.float32)
        return WorldModelResult(
            embedding=embedding,
            per_view=tokens.detach().cpu().numpy().astype(np.float32),
            residual=float(residual_array.mean()),
            view_residuals=residual_array,
            backend=self.backend,
            predictive=self.predictive,
        )

    def save(self, path: Path, *, metadata: dict[str, Any] | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "predictor": self.predictor.state_dict(),
                "encoder": self.encoder.state_dict(),
                "model_id": self.model_id,
                "backend": self.backend,
                "token_mean": self.token_mean,
                "token_std": self.token_std,
                "metadata": metadata or {},
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        device: str | None = None,
        prefer_vjepa: bool = False,
    ) -> WorldModel:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        predictor = MaskedViewPredictor()
        predictor.load_state_dict(checkpoint["predictor"])
        backend = str(checkpoint.get("backend", "fallback"))
        model = cls(
            model_id=str(checkpoint.get("model_id", VJEPA_ID)),
            device=device,
            prefer_vjepa=prefer_vjepa or backend == "vjepa2",
            predictor=predictor,
        )
        metadata = checkpoint.get("metadata", {})
        model.predictive = str(metadata.get("world_model_status", "predictive")) != "not_predictive"
        if "token_mean" in checkpoint:
            model.token_mean = np.asarray(checkpoint["token_mean"], dtype=np.float32)
            model.token_std = np.asarray(checkpoint["token_std"], dtype=np.float32)
            model.token_std = np.maximum(model.token_std, 1e-6)
        if backend == "fallback" and "encoder" in checkpoint:
            model.encoder.load_state_dict(checkpoint["encoder"])
            model.encoder.eval()
        return model


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positive = scores[labels > 0.5]
    negative = scores[labels <= 0.5]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    comparisons = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(positive) * len(negative)))


def train_predictor(
    *,
    out_dir: Path,
    steps: int = 2000,
    batch: int = 4,
    seed: int = 42,
    device: str | None = None,
    prefer_vjepa: bool = False,
) -> dict[str, Any]:
    """Train the masked-view predictor on normalized synthetic features."""
    from .synthetic import generate  # noqa: PLC0415

    torch.manual_seed(seed)
    model = WorldModel(device=device, prefer_vjepa=prefer_vjepa)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    history: list[dict[str, float]] = []
    model.predictor.train()
    all_tokens = None
    for step in range(steps):
        tiles = [generate(seed + step * batch + index) for index in range(batch)]
        with torch.no_grad():
            all_tokens = torch.stack([model._encode_views(tile.views) for tile in tiles])
        mean = all_tokens.mean(dim=(0, 1), keepdim=True)
        std = all_tokens.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
        normalized = (all_tokens - mean) / std
        mask_index = int(np.random.default_rng(seed + step).integers(0, 8))
        predicted = model.predictor(normalized, mask_index=mask_index)
        target = normalized[:, mask_index]
        loss = F.mse_loss(predicted, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 0:
            model.token_mean = mean[0, 0].detach().cpu().numpy().astype(np.float32)
            model.token_std = std[0, 0].detach().cpu().numpy().astype(np.float32)
        elif all_tokens is not None and step % 50 == 0:
            # Keep normalization statistics current without a second encoder pass.
            model.token_mean = (
                0.99 * model.token_mean + 0.01 * mean[0, 0].detach().cpu().numpy()
            ).astype(np.float32)
            model.token_std = np.maximum(
                0.99 * model.token_std + 0.01 * std[0, 0].detach().cpu().numpy(), 1e-6
            ).astype(np.float32)
        if step % 10 == 0 or step == steps - 1:
            history.append({"step": float(step), "loss": float(loss.detach().cpu())})
    model.predictor.eval()
    structured: list[float] = []
    empty: list[float] = []
    for index in range(100):
        tile = generate(10_000 + index)
        if tile.category == "positive":
            structured.append(model.inspect(tile.views).residual)
        else:
            empty.append(model.inspect(tile.views).residual)
    residual_auc = float("nan")
    if structured and empty:
        scores = np.asarray([-value for value in structured] + [-value for value in empty])
        labels = np.asarray([1.0] * len(structured) + [0.0] * len(empty))
        residual_auc = _auc(scores, labels)
    predictive = bool(np.isfinite(residual_auc) and residual_auc >= 0.75)
    status = "predictive" if predictive else "not_predictive"
    model.predictive = predictive
    path = model.save(
        out_dir / "jepa_predictor.pt",
        metadata={
            "steps": steps,
            "batch": batch,
            "seed": seed,
            "residual_auc": residual_auc,
            "world_model_status": status,
        },
    )
    metrics = {
        "backend": model.backend,
        "steps": steps,
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": history[-1]["loss"] if history else float("nan"),
        "residual_auc": residual_auc,
        "world_model_status": status,
        "structured_samples": len(structured),
        "empty_samples": len(empty),
        "history": history,
        "checkpoint": str(path),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def world_model_smoke(*, device: str | None = None) -> dict[str, Any]:
    """Prove embedding shape, residual positivity, and structure sensitivity."""
    from .synthetic import generate  # noqa: PLC0415

    model = WorldModel(device=device)
    structured = generate(1)
    empty = generate(4)
    first = model.inspect(structured.views)
    second = model.inspect(empty.views)
    return {
        "embedding_shape": list(first.embedding.shape),
        "finite": bool(np.isfinite(first.embedding).all()),
        "structured_residual": first.residual,
        "empty_residual": second.residual,
        "residual_positive": first.residual > 0.0,
        "residual_differs": abs(first.residual - second.residual) > 1e-6,
        "backend": first.backend,
    }
