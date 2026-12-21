"""Tests for Stage 3 critic hypotheses, plates, local VLM, and SFT export."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import numpy as np
import pytest
from PIL import Image

from earthmark.critic import (
    CRITIC_SYSTEM_PROMPT,
    HYPOTHESIS_NAMES,
    CriticVerdict,
    LocalVLMCritic,
    export_mlx_vlm_sft_dataset,
    parse_critic_verdict,
    render_six_panel_plate,
)
from earthmark.critic import vlm as critic_vlm
from earthmark.critic.hypotheses import is_verdict_consistent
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


def _all_zero_verdict_payload() -> dict[str, object]:
    payload = _verdict_payload()
    payload["scores"] = dict.fromkeys(HYPOTHESIS_NAMES, 0.0)
    payload["calibrated_arch_prob"] = 0.0
    return payload


def _install_fake_mlx_vlm(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[str | Exception],
) -> tuple[
    list[tuple[tuple[object, ...], dict[str, object]]],
    list[tuple[tuple[object, ...], dict[str, object]]],
]:
    template_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    generate_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    response_iter = iter(responses)

    def fake_load(model: str, **kwargs: object) -> tuple[object, object]:
        del model, kwargs
        return object(), object()

    def fake_generate(*args: object, **kwargs: object) -> SimpleNamespace:
        generate_calls.append((args, dict(kwargs)))
        response = next(response_iter)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(text=response)

    def fake_apply_chat_template(*args: object, **kwargs: object) -> str:
        template_calls.append((args, dict(kwargs)))
        return "formatted prompt"

    def fake_load_config(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        return {"model_type": "qwen2_5_vl"}

    fake_pkg = ModuleType("mlx_vlm")
    fake_pkg.__path__ = []
    setattr(fake_pkg, "load", fake_load)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "generate", fake_generate)  # ruff: ignore[set-attr-with-constant] - module stub
    prompt_module = ModuleType("mlx_vlm.prompt_utils")
    setattr(prompt_module, "apply_chat_template", fake_apply_chat_template)  # ruff: ignore[set-attr-with-constant] - module stub
    utils_module = ModuleType("mlx_vlm.utils")
    setattr(utils_module, "load_config", fake_load_config)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "prompt_utils", prompt_module)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "utils", utils_module)  # ruff: ignore[set-attr-with-constant] - module stub
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_module)
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils_module)
    return template_calls, generate_calls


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


def test_critic_system_prompt_avoids_zero_placeholders():
    assert ": 0.0" not in CRITIC_SYSTEM_PROMPT
    for name in HYPOTHESIS_NAMES:
        assert name in CRITIC_SYSTEM_PROMPT
    for field in (
        "winning_hypothesis",
        "calibrated_arch_prob",
        "evidence_observations",
        "falsifying_check",
    ):
        assert field in CRITIC_SYSTEM_PROMPT
    assert "Never output 0.0 for all five hypotheses" in CRITIC_SYSTEM_PROMPT
    assert "concise English" in CRITIC_SYSTEM_PROMPT


def test_build_critic_messages_matches_sft_entry():
    sample_verdict = CriticVerdict.model_validate(_verdict_payload())
    messages = critic_vlm._build_critic_messages(context="max_delta_z_m=1.0")
    entry = critic_vlm._build_sft_entry(
        {
            "images": ["p.png"],
            "context": "max_delta_z_m=1.0",
            "verdict": sample_verdict,
        }
    )
    assert messages == cast("list[dict[str, str]]", entry["messages"])[:2]
    assert len(messages) == 2
    assert [message["role"] for message in messages] == ["system", "user"]


def test_is_verdict_consistent_accepts_valid_verdicts():
    assert is_verdict_consistent(CriticVerdict.model_validate(_verdict_payload()))

    payload = _verdict_payload()
    scores = _sample_scores()
    scores["archaeological_earthwork"] = 0.2
    scores["natural_geology"] = 0.9
    payload["scores"] = scores
    payload["winning_hypothesis"] = "natural_geology"
    payload["calibrated_arch_prob"] = 0.1
    assert is_verdict_consistent(CriticVerdict.model_validate(payload))


def test_is_verdict_consistent_rejects_degenerate_and_mismatched_verdicts():
    zero = CriticVerdict.model_validate(_all_zero_verdict_payload())
    assert is_verdict_consistent(zero) is False

    wrong_winner = _verdict_payload()
    scores = _sample_scores()
    scores["archaeological_earthwork"] = 0.2
    scores["natural_geology"] = 0.9
    wrong_winner["scores"] = scores
    assert is_verdict_consistent(CriticVerdict.model_validate(wrong_winner)) is False

    low_arch = _verdict_payload()
    low_arch["calibrated_arch_prob"] = 0.2
    assert is_verdict_consistent(CriticVerdict.model_validate(low_arch)) is False

    high_non_arch = _verdict_payload()
    scores = _sample_scores()
    scores["archaeological_earthwork"] = 0.2
    scores["natural_geology"] = 0.9
    high_non_arch["scores"] = scores
    high_non_arch["winning_hypothesis"] = "natural_geology"
    high_non_arch["calibrated_arch_prob"] = 0.8
    assert is_verdict_consistent(CriticVerdict.model_validate(high_non_arch)) is False


def test_generate_mlx_passes_messages_and_temperature_to_chat_template(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    template_calls, generate_calls = _install_fake_mlx_vlm(monkeypatch, [json.dumps({})])
    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model")

    raw = critic._generate_mlx(plate, context="max_delta_z_m=1.0", temperature=0.2)

    assert raw == "{}"
    assert len(template_calls) == 1
    template_args, template_kwargs = template_calls[0]
    messages = template_args[2]
    assert isinstance(messages, list)
    typed_messages = cast("list[dict[str, str]]", messages)
    assert typed_messages == critic_vlm._build_critic_messages(context="max_delta_z_m=1.0")
    assert len(typed_messages) == 2
    assert [message["role"] for message in typed_messages] == ["system", "user"]
    assert template_kwargs["num_images"] == 1
    assert generate_calls[0][1]["temperature"] == 0.2
    assert generate_calls[0][1]["max_tokens"] == 512


def test_generate_mlx_falls_back_without_logits_processor_on_structured_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    processor_sentinel = object()

    def fake_build_processor(processor: object) -> object:
        del processor
        return processor_sentinel

    monkeypatch.setattr(critic_vlm, "_build_verdict_logits_processor", fake_build_processor)
    _, generate_calls = _install_fake_mlx_vlm(
        monkeypatch,
        [
            RuntimeError("LLGuidance matcher error: failed to build matcher"),
            json.dumps(_verdict_payload()),
        ],
    )
    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model", max_tokens=768)

    raw = critic._generate_mlx(plate, context="max_delta_z_m=1.0", temperature=0.3)

    assert len(generate_calls) == 2
    first_args, first_kwargs = generate_calls[0]
    assert first_kwargs["logits_processors"] == [processor_sentinel]
    assert first_args[3] == str(plate)
    second_args, second_kwargs = generate_calls[1]
    assert second_args == first_args
    assert "logits_processors" not in second_kwargs
    assert second_kwargs["max_tokens"] == 768
    assert second_kwargs["temperature"] == 0.3
    assert second_kwargs["verbose"] is False
    verdict = parse_critic_verdict(raw, backend="mlx")
    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert verdict.scores["archaeological_earthwork"] == 0.8
    assert verdict.calibrated_arch_prob == 0.72


def test_local_vlm_critic_mlx_retries_degenerate_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    _, generate_calls = _install_fake_mlx_vlm(
        monkeypatch,
        [json.dumps(_all_zero_verdict_payload()), json.dumps(_verdict_payload())],
    )
    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model")

    verdict = critic.judge_plate(plate, context="max_delta_z_m=1.0")

    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert verdict.scores["archaeological_earthwork"] == 0.8
    assert len(generate_calls) == 2
    assert generate_calls[0][1]["temperature"] == 0.0
    assert generate_calls[1][1]["temperature"] == 0.2


def test_local_vlm_critic_mlx_retries_inconsistent_winner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    inconsistent = _verdict_payload()
    scores = _sample_scores()
    scores["archaeological_earthwork"] = 0.2
    scores["natural_geology"] = 0.9
    inconsistent["scores"] = scores
    _, generate_calls = _install_fake_mlx_vlm(
        monkeypatch,
        [json.dumps(inconsistent), json.dumps(_verdict_payload())],
    )
    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model")

    verdict = critic.judge_plate(plate)

    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert len(generate_calls) == 2
    assert generate_calls[0][1]["temperature"] == 0.0
    assert generate_calls[1][1]["temperature"] == 0.2


def test_local_vlm_critic_mlx_raises_when_retry_stays_all_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    _, generate_calls = _install_fake_mlx_vlm(
        monkeypatch,
        [json.dumps(_all_zero_verdict_payload()), json.dumps(_all_zero_verdict_payload())],
    )
    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model")

    with pytest.raises(ValueError, match="degenerate all-zero hypothesis scores"):
        critic.judge_plate(plate)
    assert len(generate_calls) == 2


def test_render_six_panel_plate_uses_fallbacks_without_optional_layers(tmp_path: Path):
    dem = _sample_dem()
    plate = render_six_panel_plate(
        dem,
        {},
        _sample_cross_section(),
        title="Fallback plate",
    )
    assert plate.ndim == 3
    assert plate.shape == (512, 768, 3)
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
    assert plate.shape == (512, 768, 3)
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


def test_export_mlx_vlm_sft_dataset_structure(tmp_path: Path):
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
    count = export_mlx_vlm_sft_dataset(records, out_path)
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
