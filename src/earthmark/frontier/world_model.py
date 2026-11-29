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
        """Return mean embedding and masked-view residual for one candidate."""
        self.predictor.eval()
        tokens = self._encode_views(views)
        with torch.no_grad():
            residuals = []
            for index in range(tokens.shape[0]):
                predicted = self.predictor(tokens[None], mask_index=index)[0]
                residuals.append(float(torch.linalg.vector_norm(predicted - tokens[index]).cpu()))
            embedding = tokens.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        residual_array = np.asarray(residuals, dtype=np.float32)
        return WorldModelResult(
            embedding=embedding,
            per_view=tokens.detach().cpu().numpy().astype(np.float32),
            residual=float(residual_array.mean()),
            view_residuals=residual_array,
            backend=self.backend,
        )

    def save(self, path: Path, *, metadata: dict[str, Any] | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "predictor": self.predictor.state_dict(),
                "encoder": self.encoder.state_dict(),
                "model_id": self.model_id,
                "backend": self.backend,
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
        if backend == "fallback" and "encoder" in checkpoint:
            model.encoder.load_state_dict(checkpoint["encoder"])
            model.encoder.eval()
        return model


def train_predictor(
    *,
    out_dir: Path,
    steps: int = 100,
    batch: int = 4,
    seed: int = 42,
    device: str | None = None,
    prefer_vjepa: bool = False,
) -> dict[str, Any]:
    """Train the masked-view predictor on deterministic synthetic terrain."""
    from .synthetic import generate  # noqa: PLC0415

    torch.manual_seed(seed)
    model = WorldModel(device=device, prefer_vjepa=prefer_vjepa)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=1e-3)
    history: list[dict[str, float]] = []
    model.predictor.train()
    for step in range(steps):
        tiles = [generate(seed + step * batch + index) for index in range(batch)]
        views = np.stack([tile.views for tile in tiles])
        with torch.no_grad():
            all_tokens = torch.stack([model._encode_views(view) for view in views])
        predicted = model.predictor(all_tokens, mask_index=step % 8)
        target = all_tokens[:, step % 8]
        loss = F.mse_loss(predicted, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps - 1:
            history.append({"step": float(step), "loss": float(loss.detach().cpu())})
    model.predictor.eval()
    path = model.save(out_dir / "jepa_predictor.pt", metadata={"steps": steps, "seed": seed})
    metrics = {
        "backend": model.backend,
        "steps": steps,
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": history[-1]["loss"] if history else float("nan"),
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
