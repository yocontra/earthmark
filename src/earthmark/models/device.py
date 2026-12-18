"""Device selection for local Apple Silicon and CUDA training."""

from __future__ import annotations

import torch

_AUTO_TOKENS = frozenset({"", "auto"})


def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(prefer: str | None = None) -> torch.device:
    """Resolve an explicit device preference, falling back CUDA -> MPS -> CPU."""
    if prefer is not None:
        token = prefer.strip().lower()
        if token not in _AUTO_TOKENS:
            device = torch.device(token)
            if device.type == "cuda" and not torch.cuda.is_available():
                return _auto_device()
            if device.type == "mps" and not torch.backends.mps.is_available():
                return _auto_device()
            return device
    return _auto_device()
