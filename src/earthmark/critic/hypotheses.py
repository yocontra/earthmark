"""Competing-hypothesis critic verdict model and strict JSON parsing."""

from __future__ import annotations

import json
import math
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

type HypothesisName = Literal[
    "archaeological_earthwork",
    "natural_geology",
    "modern_ranching_or_mining",
    "hydrology_or_drainage",
    "lidar_artifact",
]

HYPOTHESIS_NAMES: tuple[HypothesisName, ...] = (
    "archaeological_earthwork",
    "natural_geology",
    "modern_ranching_or_mining",
    "hydrology_or_drainage",
    "lidar_artifact",
)

type UnitScore = Annotated[float, Field(ge=0.0, le=1.0)]


class CriticVerdict(BaseModel):
    """Structured verdict scoring every competing earthwork hypothesis."""

    model_config = ConfigDict(extra="forbid")

    scores: dict[HypothesisName, UnitScore]
    winning_hypothesis: HypothesisName
    calibrated_arch_prob: UnitScore
    evidence_observations: list[str]
    falsifying_check: str
    backend: str = "unknown"

    @field_validator("scores", mode="after")
    @classmethod
    def validate_all_hypotheses(
        cls,
        value: dict[HypothesisName, float],
    ) -> dict[HypothesisName, float]:
        missing = [name for name in HYPOTHESIS_NAMES if name not in value]
        if missing:
            msg = f"missing hypothesis scores: {', '.join(missing)}"
            raise ValueError(msg)
        for name, score in value.items():
            if not math.isfinite(score):
                msg = f"score for {name!r} must be finite"
                raise ValueError(msg)
        return value


def _decode_json(text: str) -> tuple[bool, object]:
    try:
        return True, cast("object", json.loads(text))
    except json.JSONDecodeError:
        return False, None


def _require_json_object(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        msg = f"critic verdict JSON must be an object, got {type(payload).__name__}"
        raise TypeError(msg)
    return cast("dict[str, object]", payload)


def _fenced_blocks(raw_text: str) -> list[str]:
    parts = raw_text.split("```")
    blocks: list[str] = []
    for index in range(1, len(parts), 2):
        block = parts[index]
        first_line, separator, remainder = block.partition("\n")
        if separator and "{" not in first_line and "[" not in first_line:
            block = remainder
        blocks.append(block.strip())
    return blocks


def _extract_fenced_object(raw_text: str) -> dict[str, object] | None:
    for block in _fenced_blocks(raw_text):
        if not block:
            continue
        ok, payload = _decode_json(block)
        if ok:
            return _require_json_object(payload)
    return None


def _extract_prose_object(raw_text: str) -> dict[str, object] | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(raw_text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(raw_text, index)
        except json.JSONDecodeError:
            continue
        return _require_json_object(cast("object", candidate))
    return None


def _extract_json_object(raw_text: str) -> dict[str, object]:
    stripped = raw_text.strip()
    if not stripped:
        msg = "critic response is empty"
        raise ValueError(msg)
    ok, payload = _decode_json(stripped)
    if ok:
        return _require_json_object(payload)
    fenced = _extract_fenced_object(raw_text)
    if fenced is not None:
        return fenced
    prose = _extract_prose_object(raw_text)
    if prose is not None:
        return prose
    msg = "no JSON object found in critic response"
    raise ValueError(msg)


def parse_critic_verdict(raw_text: str, *, backend: str = "unknown") -> CriticVerdict:
    """Parse a critic response into a strict 5-hypothesis verdict.

    Extracts the JSON payload from bare JSON, markdown fences, or surrounding
    prose. Raises ``TypeError`` for non-object JSON and ``ValueError`` when no
    JSON object is present or the payload violates the verdict schema.
    """
    payload = _extract_json_object(raw_text)
    data = dict(payload)
    existing_backend = data.get("backend")
    if backend != "unknown" or not isinstance(existing_backend, str) or not existing_backend:
        data["backend"] = backend
    try:
        return CriticVerdict.model_validate(data)
    except ValidationError as exc:
        msg = f"invalid critic verdict schema: {exc}"
        raise ValueError(msg) from exc


def is_verdict_consistent(verdict: CriticVerdict) -> bool:
    """Return True when scores, winner, and calibrated probability agree."""
    highest = max(verdict.scores.values())
    if highest <= 0.0:
        return False
    if verdict.scores[verdict.winning_hypothesis] < highest - 1e-6:
        return False
    return (verdict.winning_hypothesis == "archaeological_earthwork") == (
        verdict.calibrated_arch_prob >= 0.5
    )
