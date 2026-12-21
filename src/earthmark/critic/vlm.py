"""Local VLM critic (mlx-vlm / Ollama) and MLX-VLM SFT dataset export."""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import httpx
from pydantic import ValidationError

from earthmark.critic.hypotheses import (
    HYPOTHESIS_NAMES,
    CriticVerdict,
    is_verdict_consistent,
    parse_critic_verdict,
)
from earthmark.hashing import sha256_bytes, sha256_file

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

type CriticBackend = Literal["auto", "mlx", "ollama"]

OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"
DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
MLX_MEMORY_LIMIT_BYTES = 20_000_000_000
MLX_CACHE_LIMIT_BYTES = 2_000_000_000

CRITIC_SYSTEM_PROMPT = (
    """Earthmark Stage 3 multi-witness critic for US Southwest archaeology.
Inspect the attached six-panel terrain plate: Fixed-Metric LRM 6 m, Chiba Red Relief,
Multi-Azimuth Hillshade, NAIP RGB (or unavailable), Ground-Return Support density,
and Detrended Radial Cross-Section.

You must score ALL FIVE competing hypotheses in [0, 1]. Return STRICT JSON only, with no
markdown fences and no prose, with exactly these fields:
- "scores": object mapping each hypothesis name to <float in [0, 1]>, requiring all five keys:
  - archaeological_earthwork
  - natural_geology
  - modern_ranching_or_mining
  - hydrology_or_drainage
  - lidar_artifact
- "winning_hypothesis": one of the five hypothesis names above with the highest score
- "calibrated_arch_prob": <float in [0, 1]>, calibrated probability of an archaeological earthwork
- "evidence_observations": array of concrete visual and topographic observations from the six panels
- "falsifying_check": deterministic test that would overturn the verdict

Rules:
- All five hypothesis scores are required, each in [0, 1].
- winning_hypothesis must be the hypothesis with the highest score.
- calibrated_arch_prob is the calibrated probability of an archaeological earthwork, in [0, 1].
- evidence_observations lists concrete visual and topographic evidence from the six panels.
- falsifying_check names the deterministic test that would overturn the verdict.
"""
    "- Never output 0.0 for all five hypotheses; calibrated_arch_prob must be consistent "
    "with winning_hypothesis (>= 0.5 when archaeological_earthwork wins, < 0.5 otherwise).\n"
    "Write all observations and checks in concise English using only numbers "
    "present in the candidate context or visibly measured on the plate.\n"
)

CRITIC_USER_PROMPT = (
    "Score all five competing hypotheses for the attached six-panel terrain plate. "
    "Return strict JSON only."
)


class LocalVLMCritic:
    """Local multimodal critic with mlx-vlm/Ollama backends and SHA-256 plate caching."""

    def __init__(
        self,
        *,
        backend: CriticBackend = "auto",
        model: str = DEFAULT_OLLAMA_MODEL,
        mlx_model: str = DEFAULT_MLX_MODEL,
        ollama_url: str = OLLAMA_GENERATE_URL,
        cache_dir: Path | str | None = None,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        http_client: httpx.Client | None = None,
        adapter_path: Path | str | None = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self.mlx_model = mlx_model
        self.ollama_url = ollama_url
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.adapter_path = None if adapter_path is None else Path(adapter_path)
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self._http_client = http_client
        self._mlx_cache: tuple[str, str | None, object, object, object] | None = None

    def judge_plate(self, plate_path: Path | str, *, context: str = "") -> CriticVerdict:
        """Judge one six-panel plate, reusing the SHA-256-keyed cache when present."""
        path = Path(plate_path)
        digest = sha256_file(path)
        backend = self._resolve_backend()
        active_model = self._active_model(backend)
        cache_path = self._cache_path(digest, backend, active_model, context)
        if cache_path is not None and cache_path.is_file():
            return CriticVerdict.model_validate_json(cache_path.read_text(encoding="utf-8"))
        raw_text = self._generate(path, context=context, backend=backend)
        verdict = parse_critic_verdict(raw_text, backend=backend)
        if backend == "mlx" and not is_verdict_consistent(verdict):
            verdict = parse_critic_verdict(
                self._generate(path, context=context, backend=backend, temperature=0.2),
                backend=backend,
            )
        if max(verdict.scores.values()) <= 0.0:
            msg = "critic returned degenerate all-zero hypothesis scores"
            raise ValueError(msg)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                verdict.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        return verdict

    def _active_model(self, backend: Literal["mlx", "ollama"]) -> str:
        return self.mlx_model if backend == "mlx" else self.model

    def _cache_path(
        self,
        digest: str,
        backend: str,
        active_model: str,
        context: str,
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        material = json.dumps(
            {
                "plate_sha256": digest,
                "backend": backend,
                "model": active_model,
                "adapter_path": None if self.adapter_path is None else str(self.adapter_path),
                "context": context,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return self.cache_dir / f"{sha256_bytes(material)}.json"

    def _resolve_backend(self) -> Literal["mlx", "ollama"]:
        if self.backend == "mlx":
            return "mlx"
        if self.backend == "ollama":
            return "ollama"
        if importlib.util.find_spec("mlx_vlm") is None:
            return "ollama"
        return "mlx"

    def _generate(
        self,
        plate_path: Path,
        *,
        context: str = "",
        backend: Literal["mlx", "ollama"],
        temperature: float = 0.0,
    ) -> str:
        if backend == "ollama":
            return self._generate_ollama(plate_path, _build_critic_prompt(context=context))
        return self._generate_mlx(plate_path, context=context, temperature=temperature)

    def _generate_mlx(
        self,
        plate_path: Path,
        *,
        context: str = "",
        temperature: float = 0.0,
    ) -> str:
        # Lazy runtime import: mlx-vlm is optional and macOS-arm64 only.
        import mlx_vlm  # ruff: ignore[import-outside-top-level]
        from mlx_vlm.prompt_utils import apply_chat_template  # ruff: ignore[import-outside-top-level]
        from mlx_vlm.utils import load_config  # ruff: ignore[import-outside-top-level]

        mx = _load_mlx_core()
        if mx is not None:
            _configure_mlx_memory(mx)
        try:
            adapter_key = None if self.adapter_path is None else str(self.adapter_path)
            cached = self._mlx_cache
            if cached is not None and cached[0] == self.mlx_model and cached[1] == adapter_key:
                model, processor, config = cached[2], cached[3], cached[4]
            else:
                if self.adapter_path is None:
                    model, processor = mlx_vlm.load(self.mlx_model)
                else:
                    model, processor = mlx_vlm.load(
                        self.mlx_model, adapter_path=str(self.adapter_path)
                    )
                config = load_config(self.mlx_model)
                self._mlx_cache = (self.mlx_model, adapter_key, model, processor, config)
            messages = _build_critic_messages(context=context)
            formatted_prompt = apply_chat_template(processor, config, messages, num_images=1)
            logits_processor = _build_verdict_logits_processor(processor)
            generate_kwargs: dict[str, object] = {
                "max_tokens": self.max_tokens,
                "temperature": temperature,
                "verbose": False,
            }
            if logits_processor is not None:
                generate_kwargs["logits_processors"] = [logits_processor]
            mlx_generate = cast("Callable[..., object]", mlx_vlm.generate)
            if logits_processor is not None:
                try:
                    output = mlx_generate(
                        model,
                        processor,
                        formatted_prompt,
                        str(plate_path),
                        **generate_kwargs,
                    )
                except (RuntimeError, ValueError) as exc:
                    logger.warning(
                        "Structured logits processor failed (%s); retrying unconstrained", exc
                    )
                    generate_kwargs.pop("logits_processors", None)
                    output = mlx_generate(
                        model,
                        processor,
                        formatted_prompt,
                        str(plate_path),
                        **generate_kwargs,
                    )
            else:
                output = mlx_generate(
                    model,
                    processor,
                    formatted_prompt,
                    str(plate_path),
                    **generate_kwargs,
                )
            if isinstance(output, str):
                return output
            text = getattr(output, "text", None)
            if isinstance(text, str):
                return text
            return str(output)
        finally:
            if mx is not None:
                _clear_mlx_cache(mx)

    def _generate_ollama(self, plate_path: Path, prompt: str) -> str:
        if self._http_client is not None:
            return self._ollama_request(self._http_client, plate_path, prompt)
        with httpx.Client(timeout=self.timeout_s) as client:
            return self._ollama_request(client, plate_path, prompt)

    def _ollama_request(self, client: httpx.Client, plate_path: Path, prompt: str) -> str:
        image_b64 = base64.b64encode(plate_path.read_bytes()).decode("ascii")
        response = client.post(
            self.ollama_url,
            json={
                "model": self.model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            msg = f"unexpected Ollama response payload from {self.ollama_url}"
            raise TypeError(msg)
        text = body.get("response")
        if not isinstance(text, str) or not text.strip():
            msg = f"Ollama did not return critic text from {self.ollama_url}"
            raise ValueError(msg)
        return text


def _load_mlx_core() -> object | None:
    try:
        import mlx.core as mx  # ruff: ignore[import-outside-top-level]
    except ImportError:
        return None
    return mx


def _configure_mlx_memory(mx: object) -> None:
    set_memory_limit = getattr(mx, "set_memory_limit", None)
    if callable(set_memory_limit):
        cast("Callable[[int], object]", set_memory_limit)(MLX_MEMORY_LIMIT_BYTES)
    set_cache_limit = getattr(mx, "set_cache_limit", None)
    if callable(set_cache_limit):
        cast("Callable[[int], object]", set_cache_limit)(MLX_CACHE_LIMIT_BYTES)


def _clear_mlx_cache(mx: object) -> None:
    clear_cache = getattr(mx, "clear_cache", None)
    if callable(clear_cache):
        cast("Callable[[], object]", clear_cache)()


def _verdict_decoding_schema() -> dict[str, object]:
    """Return an explicit llguidance-compatible JSON schema for CriticVerdict.

    Pydantic emits ``propertyNames`` with a ``$ref`` for the ``dict`` key type,
    which llguidance rejects. Spell out every hypothesis property instead so
    decoding strictly enforces all scores and omits the derived ``backend``.
    """
    hypothesis_names = list(HYPOTHESIS_NAMES)
    unit_score_schema: dict[str, object] = {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
    }
    return {
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": {name: dict(unit_score_schema) for name in HYPOTHESIS_NAMES},
                "required": hypothesis_names,
                "additionalProperties": False,
            },
            "winning_hypothesis": {
                "type": "string",
                "enum": hypothesis_names,
            },
            "calibrated_arch_prob": dict(unit_score_schema),
            "evidence_observations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "string",
                    "maxLength": 220,
                    "pattern": r"^[\x20-\x7E]*$",
                },
            },
            "falsifying_check": {
                "type": "string",
                "maxLength": 260,
                "pattern": r"^[\x20-\x7E]*$",
            },
        },
        "required": [
            "scores",
            "winning_hypothesis",
            "calibrated_arch_prob",
            "evidence_observations",
            "falsifying_check",
        ],
        "additionalProperties": False,
    }


def _build_verdict_logits_processor(processor: object) -> object | None:
    """Build a JSON-schema logits processor for CriticVerdict, or None when unavailable."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return None
    try:
        importlib.import_module("llguidance")
        from mlx_vlm.structured import (  # ruff: ignore[import-outside-top-level]
            build_json_schema_logits_processor,
        )
    except ImportError:
        return None
    try:
        return build_json_schema_logits_processor(tokenizer, _verdict_decoding_schema())
    except ImportError:
        return None


def _build_user_prompt(*, context: str = "") -> str:
    content = CRITIC_USER_PROMPT
    stripped_context = context.strip()
    if stripped_context:
        content = f"{content}\n\nCandidate context:\n{stripped_context}"
    return content


def _build_critic_prompt(*, context: str = "") -> str:
    return f"{CRITIC_SYSTEM_PROMPT}\n\n{_build_user_prompt(context=context)}"


def _build_critic_messages(*, context: str = "") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(context=context)},
    ]


def _lookup_field(record: object, names: tuple[str, ...]) -> object | None:
    if isinstance(record, Mapping):
        mapping = cast("Mapping[str, object]", record)
        for name in names:
            if name in mapping:
                return mapping[name]
        return None
    for name in names:
        if hasattr(record, name):
            value: object = getattr(record, name)
            return value
    return None


def _extract_image_paths(record: object) -> tuple[str, ...]:
    value = _lookup_field(record, ("images", "plate_paths", "plate_path"))
    if value is None:
        msg = "adjudicated record must provide images, plate_paths, or plate_path"
        raise ValueError(msg)
    raw_items: tuple[object, ...]
    if isinstance(value, (str, Path)):
        raw_items = (value,)
    elif isinstance(value, Sequence):
        raw_items = tuple(cast("Sequence[object]", value))
    else:
        msg = f"unsupported image path specification: {type(value).__name__}"
        raise TypeError(msg)
    if not raw_items:
        msg = "adjudicated record must include at least one image path"
        raise ValueError(msg)
    paths: list[str] = []
    for item in raw_items:
        if not isinstance(item, (str, Path)):
            msg = f"image paths must be strings or Paths, got {type(item).__name__}"
            raise TypeError(msg)
        paths.append(str(item))
    return tuple(paths)


def _coerce_verdict(value: object) -> CriticVerdict:
    if isinstance(value, CriticVerdict):
        return value
    if isinstance(value, str):
        return parse_critic_verdict(value)
    if isinstance(value, Mapping):
        mapping = cast("Mapping[str, object]", value)
        try:
            return CriticVerdict.model_validate(dict(mapping))
        except ValidationError as exc:
            msg = f"invalid verdict in adjudicated record: {exc}"
            raise ValueError(msg) from exc
    msg = f"verdict must be CriticVerdict, mapping, or JSON string, got {type(value).__name__}"
    raise TypeError(msg)


def _build_user_content(record: object) -> str:
    custom = _lookup_field(record, ("user_prompt",))
    if isinstance(custom, str) and custom.strip():
        return custom.strip()
    context = _lookup_field(record, ("context", "candidate_context", "user_context"))
    return _build_user_prompt(context=context if isinstance(context, str) else "")


def _build_sft_entry(record: object) -> dict[str, object]:
    images = _extract_image_paths(record)
    verdict_input = _lookup_field(record, ("verdict", "critic_verdict"))
    if verdict_input is None:
        msg = "adjudicated record must provide a verdict"
        raise ValueError(msg)
    verdict = _coerce_verdict(verdict_input)
    return {
        "images": list(images),
        "messages": [
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_content(record)},
            {"role": "assistant", "content": verdict.model_dump_json()},
        ],
    }


def export_mlx_vlm_sft_dataset(
    adjudicated_records: Iterable[object],
    out_jsonl: Path | str,
) -> int:
    """Export adjudicated critic records as mlx-vlm LoRA JSONL.

    Each output line has the multimodal structure
    ``{"images": [path, ...], "messages": [system, user, assistant]}`` for
    ``critic/lora.py`` and ``mlx_vlm.train``. Returns the number of records
    written.
    """
    destination = Path(out_jsonl)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for record in adjudicated_records:
            entry = _build_sft_entry(record)
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1
    return count
