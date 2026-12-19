"""Tests for Stage 3 critic hypotheses, plates, local VLM, and SFT export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
import numpy as np
import pytest
from PIL import Image

from earthmark.critic import (
    CRITIC_SYSTEM_PROMPT,
    HYPOTHESIS_NAMES,
    CriticVerdict,
    LocalVLMCritic,
    export_unsloth_mlx_sft_dataset,
    parse_critic_verdict,
    render_six_panel_plate,
)
from earthmark.critic.vlm import OLLAMA_GENERATE_URL

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


@dataclass(frozen=True)
class _CrossSection:
    distances_m: NDArray[np.float64]
    spokes_detrended_m: NDArray[np.float64]
    max_delta_z_m: float
    closure_ratio: float


def _sample_scores() -> dict[str, float]:
    scores: dict[str, float] = {}
    for name in HYPOTHESIS_NAMES:
        scores[name] = 0.1
    scores["archaeological_earthwork"] = 0.8
    scores["natural_geology"] = 0.05
    return scores


def _verdict_payload() -> dict[str, object]:
    return {
        "scores": _sample_scores(),
        "winning_hypothesis": "archaeological_earthwork",
        "calibrated_arch_prob": 0.72,
        "evidence_observations": ["closed circular ridge in LRM panel"],
        "falsifying_check": "ground-truth survey shows no compaction anomaly",
        "backend": "unknown",
    }


def _sample_dem() -> NDArray[np.float64]:
    rows, cols = np.mgrid[0:64, 0:64].astype(np.float64)
    return 0.4 * np.sin(cols / 4.0) + 0.3 * np.cos(rows / 5.0) + 0.01 * cols + 0.02 * rows


def _sample_cross_section() -> _CrossSection:
    distances = np.linspace(0.0, 200.0, 101, dtype=np.float64)
    spokes = 0.15 * np.sin(distances / 15.0 + np.arange(8, dtype=np.float64)[:, None] * 0.2)
    return _CrossSection(
        distances_m=distances,
        spokes_detrended_m=spokes,
        max_delta_z_m=0.42,
        closure_ratio=0.87,
    )


def _validation_payload(scores: dict[str, float] | None = None) -> dict[str, object]:
    payload = _verdict_payload()
    if scores is not None:
        payload["scores"] = scores
    return payload


def test_verdict_requires_all_five_hypotheses():
    valid = CriticVerdict.model_validate(_validation_payload())
    assert set(valid.scores) == set(HYPOTHESIS_NAMES)
    assert valid.winning_hypothesis == "archaeological_earthwork"
    assert valid.calibrated_arch_prob == 0.72

    missing = _sample_scores()
    del missing["lidar_artifact"]
    with pytest.raises(ValueError, match="missing hypothesis scores"):
        CriticVerdict.model_validate(_validation_payload(missing))

    over = _sample_scores()
    over["natural_geology"] = 1.25
    with pytest.raises(ValueError, match="less than or equal to 1"):
        CriticVerdict.model_validate(_validation_payload(over))

    negative = _sample_scores()
    negative["hydrology_or_drainage"] = -0.1
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        CriticVerdict.model_validate(_validation_payload(negative))


def test_critic_system_prompt_uses_placeholder_tokens():
    assert "concrete panel-by-panel observation" not in CRITIC_SYSTEM_PROMPT
    assert "deterministic check that would falsify the verdict" not in CRITIC_SYSTEM_PROMPT
    assert "<specific observation from the six panels>" in CRITIC_SYSTEM_PROMPT
    assert "<specific check that would overturn the verdict>" in CRITIC_SYSTEM_PROMPT


def test_critic_system_prompt_requires_concise_context_grounded_english():
    assert (
        "Write all observations and checks in concise English using only numbers present in the "
        "candidate context or visibly measured on the plate."
    ) in CRITIC_SYSTEM_PROMPT


def test_local_vlm_critic_default_max_tokens_is_512():
    critic = LocalVLMCritic(backend="mlx")
    assert critic.max_tokens == 512


def test_parse_critic_verdict_extracts_fenced_and_prose_json():
    payload = _verdict_payload()
    fenced = (
        "Weighing the six panels...\n```json\n" + json.dumps(payload) + "\n```\nEnd of analysis."
    )
    verdict = parse_critic_verdict(fenced, backend="ollama")
    assert verdict.backend == "ollama"
    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert verdict.scores["archaeological_earthwork"] == 0.8
    assert verdict.evidence_observations == ["closed circular ridge in LRM panel"]

    prose = "Verdict: " + json.dumps(payload) + " trailing words"
    default_backend = parse_critic_verdict(prose)
    assert default_backend.backend == "unknown"

    mismatch = parse_critic_verdict(json.dumps(payload), backend="mlx")
    assert mismatch.backend == "mlx"
    assert mismatch.calibrated_arch_prob == 0.72


def test_parse_critic_verdict_rejects_non_dict_and_invalid_schema():
    with pytest.raises(TypeError, match="must be an object"):
        parse_critic_verdict("[1, 2, 3]")
    with pytest.raises(TypeError, match="must be an object"):
        parse_critic_verdict("```json\n[1, 2, 3]\n```")
    with pytest.raises(ValueError, match="no JSON object"):
        parse_critic_verdict("no verdict here")
    with pytest.raises(ValueError, match="invalid critic verdict schema"):
        parse_critic_verdict(json.dumps({"scores": {}}))


def test_render_six_panel_plate_uses_fallbacks_without_optional_layers(tmp_path: Path):
    dem = _sample_dem()
    plate = render_six_panel_plate(
        dem,
        {},
        _sample_cross_section(),
        title="Fallback plate",
    )
    assert plate.ndim == 3
    assert plate.shape == (800, 1200, 3)
    assert plate.dtype == np.uint8
    assert int(plate.max()) > 0

    out_path = tmp_path / "plate_fallback.png"
    rendered = render_six_panel_plate(
        dem,
        {"slrm": dem - float(dem.mean())},
        _sample_cross_section(),
        out_path=out_path,
    )
    assert out_path.is_file()
    with Image.open(out_path) as opened:
        assert opened.mode == "RGB"
        saved = np.asarray(opened)
    assert saved.shape == rendered.shape


def test_render_six_panel_plate_with_precomputed_layers(tmp_path: Path):
    dem = _sample_dem()
    height, width = dem.shape
    red_relief = np.zeros((height, width, 3), dtype=np.uint8)
    red_relief[..., 0] = 200
    red_relief[..., 1] = 100
    hillshade = np.full((height, width, 3), 64, dtype=np.uint8)
    naip = np.zeros((height, width, 3), dtype=np.float32)
    naip[..., 1] = 0.5
    support = np.linspace(0.0, 5.0, height * width, dtype=np.float64).reshape(height, width)

    out_path = tmp_path / "nested" / "plate_full.png"
    plate = render_six_panel_plate(
        dem,
        {"slrm": dem - float(dem.mean()), "local_relief": np.zeros_like(dem)},
        _sample_cross_section(),
        naip_rgb=naip,
        support_pts_m2=support,
        red_relief=red_relief,
        hillshade=hillshade,
        resolution_m=0.5,
        title="Full plate",
        candidate_bbox_yx=(16, 20, 40, 48),
        out_path=out_path,
    )
    assert plate.shape == (800, 1200, 3)
    assert plate.dtype == np.uint8
    assert out_path.is_file()


def test_local_vlm_critic_caches_by_sha256_and_parses_mocked_ollama(tmp_path: Path):
    plate_path = tmp_path / "plate.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(plate_path, format="PNG")
    calls = 0
    system_prompt_seen = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, system_prompt_seen
        calls += 1
        assert str(request.url) == OLLAMA_GENERATE_URL
        payload = json.loads(request.read())
        assert payload["model"] == "qwen2.5vl:7b"
        assert payload["stream"] is False
        assert len(payload["images"]) == 1
        system_prompt_seen = CRITIC_SYSTEM_PROMPT in payload["prompt"]
        content = "```json\n" + json.dumps(_verdict_payload()) + "\n```"
        return httpx.Response(200, json={"response": content})

    cache_dir = tmp_path / "cache"
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        critic = LocalVLMCritic(backend="ollama", cache_dir=cache_dir, http_client=client)
        first = critic.judge_plate(plate_path, context="test site")
        second = critic.judge_plate(plate_path, context="test site")

    assert calls == 1
    assert system_prompt_seen is True
    assert first == second
    assert first.backend == "ollama"
    assert first.winning_hypothesis == "archaeological_earthwork"
    cache_files = sorted(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    assert CriticVerdict.model_validate_json(cache_files[0].read_text(encoding="utf-8")) == first


def test_local_vlm_critic_cache_misses_when_model_or_context_changes(tmp_path: Path):
    plate_path = tmp_path / "plate.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(plate_path, format="PNG")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.loads(request.read())
        assert payload["stream"] is False
        return httpx.Response(200, json={"response": json.dumps(_verdict_payload())})

    cache_dir = tmp_path / "cache"
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        critic = LocalVLMCritic(backend="ollama", cache_dir=cache_dir, http_client=client)
        first = critic.judge_plate(plate_path, context="context A")
        cached = critic.judge_plate(plate_path, context="context A")
        other_context = critic.judge_plate(plate_path, context="context B")
        other_model = LocalVLMCritic(
            backend="ollama",
            model="other-vlm:latest",
            cache_dir=cache_dir,
            http_client=client,
        )
        other_model_verdict = other_model.judge_plate(plate_path, context="context A")

    assert calls == 3
    assert cached == first
    assert other_context == first
    assert other_model_verdict == first
    assert len(list(cache_dir.glob("*.json"))) == 3


def test_export_unsloth_mlx_sft_dataset_structure(tmp_path: Path):
    plate_one = tmp_path / "plate_1.png"
    plate_two = tmp_path / "plate_2.png"
    verdict = parse_critic_verdict(json.dumps(_verdict_payload()), backend="ollama")
    records: list[dict[str, object]] = [
        {"plate_path": str(plate_one), "verdict": verdict, "context": "L-shaped wall"},
        {
            "images": [str(plate_one), str(plate_two)],
            "verdict": verdict.model_dump(),
            "user_prompt": "Custom instruction",
        },
    ]
    out_path = tmp_path / "sft" / "train.jsonl"
    count = export_unsloth_mlx_sft_dataset(records, out_path)
    assert count == 2
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert set(first) == {"images", "messages"}
    assert first["images"] == [str(plate_one)]
    messages = first["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == CRITIC_SYSTEM_PROMPT
    assert "L-shaped wall" in messages[1]["content"]
    assistant_one = json.loads(messages[2]["content"])
    assert assistant_one["backend"] == "ollama"
    assert set(assistant_one["scores"]) == set(HYPOTHESIS_NAMES)
    assert assistant_one["winning_hypothesis"] == verdict.winning_hypothesis
    assert assistant_one["calibrated_arch_prob"] == 0.72

    second = json.loads(lines[1])
    assert second["images"] == [str(plate_one), str(plate_two)]
    assert second["messages"][1]["content"] == "Custom instruction"
    assert json.loads(second["messages"][2]["content"])["backend"] == "ollama"
