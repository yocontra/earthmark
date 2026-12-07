"""Frontier VLM teachers and optional TypeSafe Jev teacher.

The runtime decision is local (Micro-Jev). These classes are only teacher
oracles for public/external and synthetic candidates; they never receive the
Arizona evaluation crops. A missing or failed backend is recorded as
``unavailable`` rather than converted into a fake positive.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import httpx
import numpy as np

from earthmark.frontier.config import TYPE_NAMES
from earthmark.frontier.views import montage

if TYPE_CHECKING:
    from pathlib import Path

AGENT_CLASSES = (*TYPE_NAMES, "modern", "natural")

JEV_ENDPOINT: Final[str] = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL: Final[str] = "jev-1.14.0"
JEV_INPUT_RATE_PER_MTOK: Final[float] = 0.042  # output-token pricing is not published
MAX_JEV_USD: Final[float] = 25.0
OLLAMA_URL: Final[str] = "http://127.0.0.1:11434/api/generate"
PROMPT: Final[str] = (
    """You are a terrain-only archaeological analyst.
The image is a multi-view terrain montage (SVF, openness, LRM, hillshade).
Decide whether an ancient built structure is present. Ignore modern buildings,
roads, parking lots, fences, vehicles and other modern infrastructure. Look for
filled outer footprints, wall lines, compounds, room blocks, mounds and canals.
Do not guess a location and do not mention coordinates.
Return ONLY compact JSON with exactly:
"""
    '{"archaeological": true|false, "class": '
    '"enclosure|compound|mound|linear|hydrology|modern|natural", '
    '"confidence": 0.0-1.0, "evidence": "one short sentence"}\n'
)
JSON_RE: Final[re.Pattern[str]] = re.compile(r"\{.*\}", re.DOTALL)


class TeacherUnavailable(RuntimeError):  # ruff: ignore[error-suffix-on-exception-name] - public name imported by cli and tests
    """Raised when a teacher backend cannot produce a valid answer."""


@dataclass(frozen=True, slots=True)
class Verdict:
    archaeological: bool
    class_name: str
    confidence: float
    evidence: str
    backend: str
    raw: str = ""

    @property
    def probability(self) -> float:
        return self.confidence if self.archaeological else 1.0 - self.confidence

    def as_dict(self) -> dict[str, Any]:
        return {
            "archaeological": self.archaeological,
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "backend": self.backend,
        }


@dataclass(frozen=True, slots=True)
class JevVerdict:
    archaeological: float
    modern: float
    class_name: str
    class_confidence: float
    boundary_quality: float
    boundary_confidence: float
    model: str
    input_tokens: int
    output_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "archaeological": self.archaeological,
            "modern": self.modern,
            "class": self.class_name,
            "class_confidence": self.class_confidence,
            "boundary_quality": self.boundary_quality,
            "boundary_confidence": self.boundary_confidence,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def parse_json(raw: str) -> dict[str, Any]:
    """Extract and validate a single strict verdict object."""
    match = JSON_RE.search(raw)
    if match is None:
        msg = "teacher returned no JSON object"
        raise TeacherUnavailable(msg)
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        msg = f"invalid teacher JSON: {exc}"
        raise TeacherUnavailable(msg) from exc
    if not isinstance(data, dict):
        msg_0 = "teacher JSON is not an object"
        raise TeacherUnavailable(msg_0)
    arch = data.get("archaeological")
    cls = str(data.get("class", "natural")).lower()
    confidence = data.get("confidence")
    if not isinstance(arch, bool) or cls not in AGENT_CLASSES:
        msg = "teacher JSON missing valid archaeological/class"
        raise TeacherUnavailable(msg)
    try:
        confidence_float = float(confidence)
    except (TypeError, ValueError) as exc:
        msg = "teacher confidence is not numeric"
        raise TeacherUnavailable(msg) from exc
    confidence_float = max(0.0, min(1.0, confidence_float))
    return {
        "archaeological": arch,
        "class": cls,
        "confidence": confidence_float,
        "evidence": str(data.get("evidence", ""))[:500],
    }


def _png_bytes(views: np.ndarray) -> bytes:
    import cv2

    array = np.asarray(views)
    image = (
        array if array.ndim == 3 and array.shape[2] == 3 and array.shape[0] > 3 else montage(views)
    )
    if image.dtype != np.uint8:
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        msg = "could not encode montage"
        raise TeacherUnavailable(msg)
    return encoded.tobytes()


def candidate_montage(views: np.ndarray, polygon: Any) -> np.ndarray:
    """Render the standard terrain montage with one candidate outline."""
    import cv2

    image = montage(views).copy()
    coordinates = np.asarray(polygon.exterior.coords[:-1], dtype=np.float32)
    if coordinates.size:
        height, width = views.shape[-2:]
        scale_x = image.shape[1] / max(width, 1)
        scale_y = image.shape[0] / max(height, 1)
        points = np.rint(coordinates * np.asarray([scale_x, scale_y])).astype(np.int32)
        cv2.polylines(
            image, [points.reshape(-1, 1, 2)], isClosed=True, color=(255, 255, 255), thickness=2
        )
        cv2.polylines(
            image, [points.reshape(-1, 1, 2)], isClosed=True, color=(220, 60, 40), thickness=1
        )
    return image


class QwenVerifier:
    """Frozen Qwen3-VL/Gemma verifier; backend is selected lazily."""

    def __init__(
        self,
        *,
        model: str = "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        backend: str = "auto",
        cache_path: Path | None = None,
    ) -> None:
        self.model = model
        self.backend = backend
        self.cache_path = cache_path
        self._cache = self._load_cache()
        self._lock = threading.Lock()
        self._mlx_model: Any = None
        self._mlx_processor: Any = None

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path is None or not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except OSError, json.JSONDecodeError:
            return {}

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def verify(self, views: np.ndarray, *, extra: str = "") -> Verdict:
        image = _png_bytes(views)
        key = hashlib.sha256(image + self.model.encode() + extra.encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                cached = self._cache[key]
                return Verdict(
                    archaeological=bool(cached["archaeological"]),
                    class_name=str(cached.get("class_name", cached.get("class", "natural"))),
                    confidence=float(cached["confidence"]),
                    evidence=str(cached.get("evidence", "")),
                    backend=str(cached.get("backend", self.backend)),
                    raw=str(cached.get("raw", "")),
                )
        prompt = PROMPT + ("\nContext: " + extra if extra else "")
        errors: list[str] = []
        parsed = None
        raw = ""
        for attempt in range(2):
            raw = self._generate(
                image, prompt if attempt == 0 else prompt + "\nReturn ONLY the JSON object."
            )
            try:
                parsed = parse_json(raw)
                break
            except TeacherUnavailable as exc:
                errors.append(f"{exc}; raw={raw[:400]!r}")
        if parsed is None:
            raise TeacherUnavailable("; ".join(errors))
        verdict = Verdict(
            archaeological=bool(parsed["archaeological"]),
            class_name=str(parsed["class"]),
            confidence=float(parsed["confidence"]),
            evidence=str(parsed["evidence"]),
            backend=self.backend,
            raw=raw[:2000],
        )
        with self._lock:
            self._cache[key] = {
                "archaeological": verdict.archaeological,
                "class_name": verdict.class_name,
                "confidence": verdict.confidence,
                "evidence": verdict.evidence,
                "backend": verdict.backend,
                "raw": verdict.raw,
            }
            self._save_cache()
        return verdict

    def _generate(self, image: bytes, prompt: str) -> str:
        mode = self.backend
        if mode in {"auto", "ollama"}:
            try:
                return self._ollama(image, prompt)
            except Exception as exc:
                if mode == "ollama":
                    raise TeacherUnavailable(str(exc)) from exc
        if mode in {"auto", "mlx"}:
            try:
                return self._mlx(image, prompt)
            except Exception as exc:
                if mode == "mlx":
                    raise TeacherUnavailable(str(exc)) from exc
        if mode in {"auto", "transformers"}:
            try:
                return self._transformers(image, prompt)
            except Exception as exc:
                if mode == "transformers":
                    raise TeacherUnavailable(str(exc)) from exc
        msg = "no Qwen/Gemma backend available"
        raise TeacherUnavailable(msg)

    def _ollama(self, image: bytes, prompt: str) -> str:
        payload = {
            "model": self.model.split("/")[-1].replace("-Instruct-4bit", ""),
            "prompt": prompt,
            "images": [base64.b64encode(image).decode("ascii")],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 220},
        }
        response = httpx.post(OLLAMA_URL, json=payload, timeout=120.0)
        response.raise_for_status()
        data = response.json()
        text = str(data.get("response", ""))
        if not text:
            msg = "Ollama returned an empty response"
            raise TeacherUnavailable(msg)
        return text

    def _mlx(self, image: bytes, prompt: str) -> str:
        import tempfile
        from pathlib import Path as _Path

        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template

        if self._mlx_model is None or self._mlx_processor is None:
            self._mlx_model, self._mlx_processor = load(self.model)
        model: Any = self._mlx_model
        processor: Any = self._mlx_processor
        formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(image)
            path = _Path(handle.name)
        try:
            result = generate(
                model,
                processor,
                cast("str", formatted),
                image=str(path),
                max_tokens=220,
                temperature=0.0,
            )
        finally:
            path.unlink(missing_ok=True)
        return str(getattr(result, "text", result))

    def _transformers(self, image: bytes, prompt: str) -> str:
        from io import BytesIO

        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model)
        assert processor is not None  # transformers stubs model the optional tokenizer fallback
        model = AutoModelForImageTextToText.from_pretrained(
            self.model, torch_dtype=torch.float32, device_map="auto"
        )
        image_obj = Image.open(BytesIO(image)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = processor.apply_chat_template(
            cast("Any", messages), tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image_obj], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1] :]
        return str(processor.batch_decode(generated, skip_special_tokens=True)[0])


class JevTeacher:
    """Typed Noul/Choice/Score teacher for public/synthetic data only."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = JEV_MODEL,
        cache_path: Path | None = None,
        budget_path: Path | None = None,
        max_usd: float = MAX_JEV_USD,
        endpoint: str = JEV_ENDPOINT,
    ) -> None:
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        self.model = model
        self.cache_path = cache_path
        self.budget_path = budget_path
        self.max_usd = max_usd
        self.endpoint = endpoint
        self._cache = self._load_json(cache_path)
        self._usage = self._load_json(budget_path, strict=True) or {
            "input_tokens": 0,
            "output_tokens": 0,
            "usd": 0.0,
        }
        self._lock = threading.Lock()

    @staticmethod
    def _load_json(path: Path | None, *, strict: bool = False) -> dict[str, Any]:
        if path is None or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except OSError, json.JSONDecodeError:
            if strict:
                raise
            return {}

    def _persist(self) -> None:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._cache, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if self.budget_path is not None:
            self.budget_path.parent.mkdir(parents=True, exist_ok=True)
            self.budget_path.write_text(
                json.dumps(self._usage, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def verify(self, views: np.ndarray, *, rotate: bool = False) -> JevVerdict:
        if not self.api_key:
            msg = "TYPESAFE_API_KEY is not set"
            raise TeacherUnavailable(msg)
        image = _png_bytes(np.rot90(views, 2, axes=(1, 2)) if rotate else views)
        key = hashlib.sha256(image + self.model.encode()).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
            if cached:
                return JevVerdict(**cached)
            if float(self._usage.get("usd", 0.0)) >= self.max_usd:
                msg = f"Jev budget exhausted at ${self.max_usd:.2f}"
                raise TeacherUnavailable(msg)
        questions = {
            "is_archaeological": {
                "type": "noul",
                "instructions": (
                    "Is this an ancient built structure rather than modern or natural terrain? IMG0"
                ),
            },
            "is_modern": {
                "type": "noul",
                "instructions": (
                    "Does this show a modern building, road, parking lot, or earthwork? IMG0"
                ),
            },
            "structure_type": {
                "type": "choice",
                "instructions": "What kind of structure is visible?",
                "criteria": {name: name.replace("_", " ") for name in TYPE_NAMES},
            },
            "boundary_quality": {
                "type": "score",
                "instructions": "How clear is the outer footprint?",
                "criteria": [
                    "outer footprint clear",
                    "outer footprint mostly clear",
                    "outer footprint partial",
                    "outer footprint ambiguous",
                    "no reliable outer footprint",
                ],
            },
        }
        payload = {
            "model": self.model,
            "state": {"image": "IMG0", "task": "terrain archaeology candidate"},
            "questions": questions,
            "assets": {
                "IMG0": {
                    "type": "image",
                    "format": "png",
                    "data_base64": base64.b64encode(image).decode("ascii"),
                }
            },
        }
        response = httpx.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "TypeSafe-Danger-Zone-Images": "true",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120.0,
        )
        if response.status_code >= 400:
            msg = f"Jev HTTP {response.status_code}: {response.text[:300]}"
            raise TeacherUnavailable(msg)
        body = response.json()
        answers = body.get("answers", {})
        usage = body.get("usage", {})
        try:
            arch = float(answers["is_archaeological"]["noul"])
            modern = float(answers["is_modern"]["noul"])
            choice = answers["structure_type"]
            boundary = answers["boundary_quality"]
            verdict = JevVerdict(
                archaeological=arch,
                modern=modern,
                class_name=str(choice.get("choice", "none")),
                class_confidence=float(choice.get("confidence", 0.0)),
                boundary_quality=float(boundary.get("score", 0.0)),
                boundary_confidence=float(boundary.get("confidence", 0.0)),
                model=str(body.get("model", self.model)),
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"invalid Jev response: {exc}"
            raise TeacherUnavailable(msg) from exc
        with self._lock:
            self._cache[key] = verdict.as_dict()
            self._usage["input_tokens"] = (
                int(self._usage.get("input_tokens", 0)) + verdict.input_tokens
            )
            self._usage["output_tokens"] = (
                int(self._usage.get("output_tokens", 0)) + verdict.output_tokens
            )
            self._usage["usd"] = (
                float(self._usage.get("input_tokens", 0)) / 1e6 * JEV_INPUT_RATE_PER_MTOK
            )
            self._persist()
        return verdict


class TeacherEnsemble:
    """Qwen primary, Qwen-8B dispute, Gemma tie-break, optional Jev."""

    def __init__(
        self,
        *,
        primary: QwenVerifier | None = None,
        arbiter: QwenVerifier | None = None,
        tie_break: QwenVerifier | None = None,
        jev: JevTeacher | None = None,
    ) -> None:
        self.primary = primary
        self.arbiter = arbiter
        self.tie_break = tie_break
        self.jev = jev

    def decide(self, views: np.ndarray, *, context: str = "") -> dict[str, Any]:
        result: dict[str, Any] = {"primary": None, "arbiter": None, "tie_break": None, "jev": None}
        if self.primary is not None:
            try:
                primary = self.primary.verify(views, extra=context)
                result["primary"] = primary.as_dict()
                if 0.40 <= primary.confidence < 0.70 and self.arbiter is not None:
                    result["arbiter"] = self.arbiter.verify(views, extra=context).as_dict()
                    if (
                        result["arbiter"]["archaeological"] != primary.archaeological
                        and self.tie_break is not None
                    ):
                        result["tie_break"] = self.tie_break.verify(views, extra=context).as_dict()
            except TeacherUnavailable as exc:
                result["primary_error"] = str(exc)
        if self.jev is not None and self.jev.available:
            try:
                result["jev"] = self.jev.verify(views).as_dict()
            except TeacherUnavailable as exc:
                result["jev_error"] = str(exc)
        return result
