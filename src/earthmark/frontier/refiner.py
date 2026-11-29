"""Optional SAM 2.1 mask refinement with a deterministic morphology fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_ID = "facebook/sam2.1-hiera-base-plus"


@dataclass(frozen=True, slots=True)
class Refinement:
    mask: np.ndarray
    backend: str
    error: str = ""


class SamRefiner:
    """Try frozen SAM 2.1 box prompts; never hallucinate a successful refinement."""

    def __init__(self, *, model_id: str = MODEL_ID, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = device
        self._model: Any = None
        self._processor: Any = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from transformers import Sam2Model, Sam2Processor  # noqa: PLC0415

            self._processor = Sam2Processor.from_pretrained(self.model_id)
            self._model = Sam2Model.from_pretrained(self.model_id)
            if self.device:
                self._model.to(self.device)
        except Exception:
            self._model = None
            self._processor = None

    def refine(self, image: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> Refinement:
        """Refine one binary component; return source mask if SAM is unavailable."""
        self._load()
        if self._model is None or self._processor is None:
            return Refinement(mask=mask, backend="morphology", error="sam2_unavailable")
        try:
            import torch  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            rgb = np.repeat((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)[..., None], 3, axis=2)
            pil = Image.fromarray(rgb)
            inputs = self._processor(images=pil, input_boxes=[[list(box)]], return_tensors="pt")
            inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs, multimask_output=False)
            refined = torch.sigmoid(outputs.pred_masks).cpu().numpy()[0, 0] > 0.5
            refined = cv2.resize(refined.astype(np.uint8), (mask.shape[1], mask.shape[0])) > 0
            return Refinement(mask=refined.astype(np.uint8), backend="sam2.1", error="")
        except Exception as exc:
            return Refinement(mask=mask, backend="morphology", error=f"{type(exc).__name__}: {exc}")
