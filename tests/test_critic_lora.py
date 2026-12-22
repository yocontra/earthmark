"""Offline tests for mlx-vlm LoRA SFT preparation, commands, and adapter caching."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from earthmark.critic import (
    CRITIC_SYSTEM_PROMPT,
    HYPOTHESIS_NAMES,
    CriticVerdict,
    LocalVLMCritic,
    MlxVlmLoraConfig,
    build_mlx_vlm_train_command,
    export_mlx_vlm_sft_dataset,
    lora_runner,
    prepare_mlx_vlm_dataset,
    run_mlx_vlm_lora_sft,
)
from earthmark.critic import vlm as critic_vlm


def _verdict_payload() -> dict[str, object]:
    scores: dict[str, float] = dict.fromkeys(HYPOTHESIS_NAMES, 0.1)
    scores["archaeological_earthwork"] = 0.8
    scores["natural_geology"] = 0.05
    return {
        "scores": scores,
        "winning_hypothesis": "archaeological_earthwork",
        "calibrated_arch_prob": 0.72,
        "evidence_observations": ["closed circular ridge in LRM panel"],
        "falsifying_check": "ground-truth survey shows no compaction anomaly",
        "backend": "unknown",
    }


def _schema_contains_key(value: object, key: str) -> bool:
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        return key in mapping or any(_schema_contains_key(item, key) for item in mapping.values())
    if isinstance(value, list):
        return any(_schema_contains_key(item, key) for item in cast("list[object]", value))
    return False


def _make_sft(tmp_path: Path, count: int) -> tuple[Path, list[Path]]:
    plates_dir = tmp_path / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    verdict = CriticVerdict.model_validate(_verdict_payload())
    records: list[dict[str, object]] = []
    for index in range(count):
        image = plates_dir / f"plate_{index}.png"
        image.write_bytes(b"png")
        images.append(image)
        records.append(
            {
                "images": [str(image)],
                "verdict": verdict,
                "context": f"candidate {index}",
            }
        )
    out = tmp_path / "sft.jsonl"
    export_mlx_vlm_sft_dataset(records, out)
    return out, images


def test_prepare_mlx_vlm_dataset_converts_and_splits_deterministically(tmp_path: Path):
    sft, images = _make_sft(tmp_path, 5)
    out_a = tmp_path / "data_a"
    train_a, valid_a, n_train, n_valid = prepare_mlx_vlm_dataset(
        sft, out_a, val_fraction=0.2, seed=42
    )
    assert train_a == out_a / "train.jsonl"
    assert valid_a == out_a / "validation.jsonl"
    assert (n_train, n_valid) == (4, 1)

    train_rows = [json.loads(line) for line in train_a.read_text(encoding="utf-8").splitlines()]
    valid_rows = [json.loads(line) for line in valid_a.read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) == 4
    assert len(valid_rows) == 1

    all_rows = train_rows + valid_rows
    seen_images: set[str] = set()
    for row in all_rows:
        assert set(row) == {"images", "messages"}
        assert len(row["images"]) == 1
        image_path = Path(row["images"][0])
        assert image_path.is_absolute()
        assert image_path.is_file()
        seen_images.add(str(image_path))
        messages = row["messages"]
        assert [message["role"] for message in messages] == [
            "system",
            "user",
            "assistant",
        ]
        assert messages[0]["content"] == CRITIC_SYSTEM_PROMPT
        assert "candidate" in messages[1]["content"]
        assert json.loads(messages[2]["content"])["winning_hypothesis"] == (
            "archaeological_earthwork"
        )
    assert seen_images == {str(image.resolve()) for image in images}

    out_b = tmp_path / "data_b"
    train_b, valid_b, n_train_b, n_valid_b = prepare_mlx_vlm_dataset(
        sft, out_b, val_fraction=0.2, seed=42
    )
    assert (n_train_b, n_valid_b) == (n_train, n_valid)
    assert train_a.read_text(encoding="utf-8") == train_b.read_text(encoding="utf-8")
    assert valid_a.read_text(encoding="utf-8") == valid_b.read_text(encoding="utf-8")


def test_prepare_mlx_vlm_dataset_single_row(tmp_path: Path):
    sft, _ = _make_sft(tmp_path, 1)
    train_path, valid_path, n_train, n_valid = prepare_mlx_vlm_dataset(
        sft, tmp_path / "data", val_fraction=0.2, seed=42
    )
    assert (n_train, n_valid) == (1, 0)
    assert len(train_path.read_text(encoding="utf-8").splitlines()) == 1
    assert not valid_path.read_text(encoding="utf-8")


def test_prepare_mlx_vlm_dataset_two_rows_keeps_validation_nonempty(tmp_path: Path):
    sft, _ = _make_sft(tmp_path, 2)
    _, _, n_train, n_valid = prepare_mlx_vlm_dataset(
        sft, tmp_path / "data", val_fraction=0.01, seed=7
    )
    assert (n_train, n_valid) == (1, 1)


def test_prepare_mlx_vlm_dataset_rejects_missing_image(tmp_path: Path):
    sft = tmp_path / "bad.jsonl"
    row = {
        "images": [str(tmp_path / "missing.png")],
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
            {"role": "assistant", "content": "assistant"},
        ],
    }
    sft.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prepare_mlx_vlm_dataset(sft, tmp_path / "out")


def test_prepare_mlx_vlm_dataset_rejects_unexpected_roles(tmp_path: Path):
    image = tmp_path / "plate.png"
    image.write_bytes(b"png")
    sft = tmp_path / "bad_roles.jsonl"
    row = {
        "images": [str(image)],
        "messages": [
            {"role": "user", "content": "user"},
            {"role": "assistant", "content": "assistant"},
        ],
    }
    sft.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="roles"):
        prepare_mlx_vlm_dataset(sft, tmp_path / "out")


def _minimal_lora_runner_args() -> list[str]:
    return [
        "--model",
        "mlx-community/test-model",
        "--data-dir",
        "data",
        "--out-dir",
        "run",
    ]


def test_build_mlx_vlm_train_command_maps_config_fields(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"

    default_config = MlxVlmLoraConfig()
    default_command = build_mlx_vlm_train_command(default_config, data_dir, out_dir)
    assert default_command[:3] == [
        sys.executable,
        "-m",
        "earthmark.critic.lora_runner",
    ]
    for legacy_flag in (
        "--task",
        "--algorithm",
        "--data",
        "--train-split",
        "--validation-split",
        "--train-type",
        "--quantization-bits",
        "--output-path",
        "--clear-cache-threshold",
        "--gradient-accumulation-steps",
    ):
        assert legacy_flag not in default_command
    assert "--train-vision" not in default_command
    assert "--resume-adapter-file" not in default_command

    default_args = lora_runner.parse_args(default_command[3:])
    assert default_args.model == default_config.model
    assert default_args.data_dir == data_dir
    assert default_args.out_dir == out_dir
    assert default_args.iters == default_config.max_iters
    assert default_args.batch_size == default_config.batch_size
    assert default_args.lr == default_config.learning_rate
    assert default_args.lora_rank == default_config.lora_rank
    assert default_args.lora_alpha == default_config.lora_alpha
    assert default_args.lora_dropout == default_config.lora_dropout
    assert default_args.seed == default_config.seed
    assert default_args.max_memory_gb == default_config.max_memory_gb
    assert default_args.cache_limit_bytes == default_config.clear_cache_threshold_bytes
    assert default_args.grad_clip == default_config.grad_clip
    assert default_args.grad_checkpoint is True
    assert default_args.train_on_completions is True
    assert default_args.grad_accum == default_config.gradient_accumulation_steps
    assert default_args.lr_schedule == default_config.lr_schedule
    assert default_args.train_vision is False
    assert default_args.resume_adapter_file is None

    enabled = MlxVlmLoraConfig(
        train_vision=True,
        resume_adapter_file=tmp_path / "prev",
    )
    enabled_command = build_mlx_vlm_train_command(enabled, data_dir, out_dir)
    enabled_args = lora_runner.parse_args(enabled_command[3:])
    assert enabled_args.train_vision is True
    assert enabled_args.resume_adapter_file == tmp_path / "prev"

    disabled = MlxVlmLoraConfig(
        grad_checkpoint=False,
        train_on_completions=False,
        lr_schedule=None,
    )
    disabled_command = build_mlx_vlm_train_command(disabled, data_dir, out_dir)
    assert "--grad-checkpoint" not in disabled_command
    assert "--train-on-completions" not in disabled_command
    assert "--lr-schedule" not in disabled_command
    disabled_args = lora_runner.parse_args(disabled_command[3:])
    assert disabled_args.grad_checkpoint is False
    assert disabled_args.train_on_completions is False
    assert disabled_args.lr_schedule is None

    custom = MlxVlmLoraConfig(max_memory_gb=12.5, clear_cache_threshold_bytes=500_000_000)
    custom_command = build_mlx_vlm_train_command(custom, data_dir, out_dir)
    assert custom_command[custom_command.index("--max-memory-gb") + 1] == "12.5"
    assert custom_command[custom_command.index("--cache-limit-bytes") + 1] == "500000000"
    custom_args = lora_runner.parse_args(custom_command[3:])
    assert custom_args.max_memory_gb == 12.5
    assert custom_args.cache_limit_bytes == 500_000_000


def test_lora_runner_parse_args_defaults():
    args = lora_runner.parse_args(_minimal_lora_runner_args())
    assert args.model == "mlx-community/test-model"
    assert args.data_dir == Path("data")
    assert args.out_dir == Path("run")
    assert args.iters == 25
    assert args.batch_size == 1
    assert args.lr == 1e-4
    assert args.lora_rank == 8
    assert args.lora_alpha == 16.0
    assert args.lora_dropout == 0.0
    assert args.seed == 42
    assert args.max_memory_gb == 20.0
    assert args.cache_limit_bytes == 2_000_000_000
    assert args.grad_clip == 1.0
    assert args.grad_checkpoint is False
    assert args.train_on_completions is False
    assert args.grad_accum == 1
    assert args.lr_schedule is None
    assert args.train_vision is False
    assert args.resume_adapter_file is None
    assert args.max_seq_length == 2048
    assert args.val_batches == 25
    assert args.steps_per_report == 10
    assert args.steps_per_eval == 200
    assert args.steps_per_save == 100


def test_lora_runner_parse_args_accepts_full_validation_sweep():
    args = lora_runner.parse_args([*_minimal_lora_runner_args(), "--val-batches", "-1"])
    assert args.val_batches == -1


@pytest.mark.parametrize(
    ("flag", "value", "match"),
    [
        ("--model", "   ", "model"),
        ("--iters", "0", "iters"),
        ("--batch-size", "0", "batch_size"),
        ("--lr", "0", "learning_rate"),
        ("--lr", "-0.001", "learning_rate"),
        ("--lr", "nan", "learning_rate"),
        ("--lr", "inf", "learning_rate"),
        ("--lora-rank", "0", "lora_rank"),
        ("--lora-alpha", "0", "lora_alpha"),
        ("--lora-alpha", "nan", "lora_alpha"),
        ("--lora-dropout", "-0.1", "lora_dropout"),
        ("--lora-dropout", "1.0", "lora_dropout"),
        ("--max-memory-gb", "0", "max_memory_gb"),
        ("--max-memory-gb", "inf", "max_memory_gb"),
        ("--cache-limit-bytes", "-1", "cache_limit_bytes"),
        ("--grad-clip", "-0.1", "grad_clip"),
        ("--grad-clip", "nan", "grad_clip"),
        ("--grad-accum", "0", "grad_accum"),
        ("--max-seq-length", "0", "max_seq_length"),
        ("--val-batches", "0", "val_batches"),
        ("--val-batches", "-2", "val_batches"),
        ("--steps-per-report", "0", "steps_per_report"),
        ("--steps-per-eval", "0", "steps_per_eval"),
        ("--steps-per-save", "0", "steps_per_save"),
        ("--resume-adapter-file", "   ", "resume_adapter_file"),
    ],
)
def test_lora_runner_parse_args_rejects_invalid_values(flag: str, value: str, match: str):
    argv = [*_minimal_lora_runner_args(), flag, value]
    with pytest.raises(ValueError, match=match):
        lora_runner.parse_args(argv)


def test_lora_runner_parse_args_rejects_unknown_lr_schedule():
    with pytest.raises(SystemExit):
        lora_runner.parse_args([*_minimal_lora_runner_args(), "--lr-schedule", "linear"])


def test_lora_runner_parse_args_requires_model_data_and_out():
    with pytest.raises(SystemExit):
        lora_runner.parse_args([])


def test_lora_runner_resolve_adapter_dir_accepts_dir_or_weights_file(tmp_path: Path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    weights = adapter_dir / "adapters.safetensors"
    weights.write_bytes(b"weights")
    assert lora_runner._resolve_adapter_dir(adapter_dir) == adapter_dir
    assert lora_runner._resolve_adapter_dir(weights) == adapter_dir
    with pytest.raises(FileNotFoundError, match="does not exist"):
        lora_runner._resolve_adapter_dir(tmp_path / "missing")


def test_lora_runner_load_jsonl_rows_parses_objects(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        '{"images": ["a"], "messages": []}\n\n{"images": ["b"], "messages": []}\n',
        encoding="utf-8",
    )
    rows = lora_runner._load_jsonl_rows(path)
    assert [row["images"] for row in rows] == [["a"], ["b"]]


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_mlx_vlm_lora_config_rejects_invalid_max_memory_gb(value: float):
    with pytest.raises(ValueError, match="max_memory_gb"):
        MlxVlmLoraConfig(max_memory_gb=value)


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_mlx_vlm_lora_config_rejects_invalid_grad_clip(value: float):
    with pytest.raises(ValueError, match="grad_clip"):
        MlxVlmLoraConfig(grad_clip=value)


def test_build_mlx_vlm_train_command_maps_zero_grad_clip(tmp_path: Path):
    config = MlxVlmLoraConfig(grad_clip=0.0)
    command = build_mlx_vlm_train_command(config, tmp_path / "data", tmp_path / "run")
    assert command[command.index("--grad-clip") + 1] == "0.0"
    args = lora_runner.parse_args(command[3:])
    assert args.grad_clip == 0.0


def test_build_mlx_vlm_train_command_maps_zero_cache_limit(tmp_path: Path):
    config = MlxVlmLoraConfig(clear_cache_threshold_bytes=0)
    command = build_mlx_vlm_train_command(config, tmp_path / "data", tmp_path / "run")
    assert command[command.index("--cache-limit-bytes") + 1] == "0"
    args = lora_runner.parse_args(command[3:])
    assert args.cache_limit_bytes == 0


def test_mlx_vlm_lora_config_rejects_negative_clear_cache_threshold():
    with pytest.raises(ValueError, match="clear_cache_threshold_bytes"):
        MlxVlmLoraConfig(clear_cache_threshold_bytes=-1)


def test_build_mlx_vlm_train_command_maps_disabled_completion_options(tmp_path: Path):
    config = MlxVlmLoraConfig(
        train_on_completions=False,
        gradient_accumulation_steps=1,
        lr_schedule=None,
    )
    command = build_mlx_vlm_train_command(config, tmp_path / "data", tmp_path / "run")
    assert "--train-on-completions" not in command
    assert command[command.index("--grad-accum") + 1] == "1"
    assert "--lr-schedule" not in command
    assert "--resume-adapter-file" not in command
    args = lora_runner.parse_args(command[3:])
    assert args.grad_accum == 1


def test_build_mlx_vlm_train_command_emits_resume_adapter_file(tmp_path: Path):
    adapter = tmp_path / "prev" / "adapters.safetensors"
    config = MlxVlmLoraConfig(resume_adapter_file=adapter)
    command = build_mlx_vlm_train_command(config, tmp_path / "data", tmp_path / "run")
    assert command[command.index("--resume-adapter-file") + 1] == str(adapter)


def test_build_mlx_vlm_train_command_emits_string_resume_adapter_file(tmp_path: Path):
    config = MlxVlmLoraConfig(resume_adapter_file="/tmp/prev/adapters.safetensors")
    command = build_mlx_vlm_train_command(config, tmp_path / "data", tmp_path / "run")
    assert command[command.index("--resume-adapter-file") + 1] == ("/tmp/prev/adapters.safetensors")


def test_mlx_vlm_lora_config_rejects_invalid_gradient_accumulation_steps():
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        MlxVlmLoraConfig(gradient_accumulation_steps=0)


def test_mlx_vlm_lora_config_rejects_blank_lr_schedule():
    with pytest.raises(ValueError, match="lr_schedule"):
        MlxVlmLoraConfig(lr_schedule="  ")


def test_mlx_vlm_lora_config_rejects_blank_resume_adapter_file():
    with pytest.raises(ValueError, match="resume_adapter_file"):
        MlxVlmLoraConfig(resume_adapter_file="  ")


def test_run_mlx_vlm_lora_sft_with_mock_runner(tmp_path: Path):
    sft, _ = _make_sft(tmp_path, 2)
    out_dir = tmp_path / "run"
    config = MlxVlmLoraConfig(max_iters=3, batch_size=1, seed=7)
    calls: list[list[str]] = []

    def fake_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        output_path = Path(command[command.index("--out-dir") + 1])
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "adapters.safetensors").write_bytes(b"adapter weights")
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="training stdout\n",
            stderr="training stderr\n",
        )

    summary = run_mlx_vlm_lora_sft(sft, out_dir=out_dir, config=config, runner=fake_runner)
    expected_command = build_mlx_vlm_train_command(config, out_dir / "data", out_dir)
    assert calls == [expected_command]
    assert summary["model"] == config.model
    assert summary["out_dir"] == str(out_dir)
    assert summary["adapter_path"] == str(out_dir / "adapters.safetensors")
    assert summary["n_train"] == 1
    assert summary["n_valid"] == 1
    assert summary["command"] == expected_command
    assert summary["returncode"] == 0
    log_text = (out_dir / "train.log").read_text(encoding="utf-8")
    assert "training stdout" in log_text
    assert "training stderr" in log_text
    assert (out_dir / "data" / "train.jsonl").is_file()
    assert (out_dir / "data" / "validation.jsonl").is_file()


def test_run_mlx_vlm_lora_sft_reports_failed_command(tmp_path: Path):
    sft, _ = _make_sft(tmp_path, 1)
    out_dir = tmp_path / "run"

    def failing_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        return subprocess.CompletedProcess(
            args=command,
            returncode=2,
            stdout="",
            stderr="model load failed\n",
        )

    summary = run_mlx_vlm_lora_sft(
        sft,
        out_dir=out_dir,
        config=MlxVlmLoraConfig(),
        runner=failing_runner,
    )
    assert summary["returncode"] == 2
    assert summary["adapter_path"] is None
    assert "model load failed" in (out_dir / "train.log").read_text(encoding="utf-8")


def _install_fake_mlx_vlm(
    monkeypatch: pytest.MonkeyPatch,
    verdict_json: str,
) -> tuple[
    list[tuple[tuple[object, ...], dict[str, object]]],
    list[int],
]:
    load_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    generate_calls: list[int] = []

    def fake_load(model: str, **kwargs: object) -> tuple[object, object]:
        load_calls.append(((model,), dict(kwargs)))
        return object(), object()

    def fake_generate(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        generate_calls.append(1)
        return SimpleNamespace(text=verdict_json)

    def fake_apply_chat_template(*args: object, **kwargs: object) -> str:
        del args, kwargs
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
    return load_calls, generate_calls


def test_local_vlm_critic_adapter_cache_isolation_and_load_forwarding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    verdict_json = json.dumps(_verdict_payload())
    load_calls, generate_calls = _install_fake_mlx_vlm(monkeypatch, verdict_json)
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")
    cache_dir = tmp_path / "cache"
    adapter_a = tmp_path / "adapter_a" / "adapters.safetensors"
    adapter_b = tmp_path / "adapter_b" / "adapters.safetensors"

    base = LocalVLMCritic(backend="mlx", mlx_model="fake/model", cache_dir=cache_dir)
    adapted = LocalVLMCritic(
        backend="mlx",
        mlx_model="fake/model",
        cache_dir=cache_dir,
        adapter_path=adapter_a,
    )
    adapted_str = LocalVLMCritic(
        backend="mlx",
        mlx_model="fake/model",
        cache_dir=cache_dir,
        adapter_path=str(adapter_a),
    )
    other = LocalVLMCritic(
        backend="mlx",
        mlx_model="fake/model",
        cache_dir=cache_dir,
        adapter_path=adapter_b,
    )

    base_verdict = base.judge_plate(plate)
    adapted_verdict = adapted.judge_plate(plate)
    other_verdict = other.judge_plate(plate)
    repeated_verdict = adapted_str.judge_plate(plate)

    assert base_verdict == adapted_verdict == other_verdict == repeated_verdict
    assert base_verdict.winning_hypothesis == "archaeological_earthwork"
    assert len(generate_calls) == 3
    assert len(load_calls) == 3
    assert load_calls[0] == (("fake/model",), {})
    assert load_calls[1] == (("fake/model",), {"adapter_path": str(adapter_a)})
    assert load_calls[2] == (("fake/model",), {"adapter_path": str(adapter_b)})
    assert len(list(cache_dir.glob("*.json"))) == 3


def test_local_vlm_critic_reuses_loaded_mlx_model_across_plates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    verdict_json = json.dumps(_verdict_payload())
    load_calls, generate_calls = _install_fake_mlx_vlm(monkeypatch, verdict_json)
    plate_a = tmp_path / "plate_a.png"
    plate_b = tmp_path / "plate_b.png"
    plate_a.write_bytes(b"plate a")
    plate_b.write_bytes(b"plate b")
    cache_dir = tmp_path / "cache"

    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model", cache_dir=cache_dir)
    first = critic.judge_plate(plate_a)
    second = critic.judge_plate(plate_b)

    assert first == second
    assert first.winning_hypothesis == "archaeological_earthwork"
    assert load_calls == [(("fake/model",), {})]
    assert len(generate_calls) == 2
    assert len(list(cache_dir.glob("*.json"))) == 2


def _install_fake_mlx_vlm_with_structured(
    monkeypatch: pytest.MonkeyPatch,
    verdict_json: str,
) -> SimpleNamespace:
    processor_tokenizer = object()
    processor = SimpleNamespace(tokenizer=processor_tokenizer)
    built_processor = object()
    generate_kwargs: list[dict[str, object]] = []
    builder_calls: list[tuple[object, object]] = []

    def fake_load(model: str, **kwargs: object) -> tuple[object, object]:
        del model, kwargs
        return object(), processor

    def fake_generate(*args: object, **kwargs: object) -> SimpleNamespace:
        del args
        generate_kwargs.append(dict(kwargs))
        return SimpleNamespace(text=verdict_json)

    def fake_apply_chat_template(*args: object, **kwargs: object) -> str:
        del args, kwargs
        return "formatted prompt"

    def fake_load_config(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        return {"model_type": "qwen2_5_vl"}

    def fake_build_logits_processor(tokenizer: object, schema: object) -> object:
        builder_calls.append((tokenizer, schema))
        return built_processor

    structured_module = ModuleType("mlx_vlm.structured")
    setattr(structured_module, "build_json_schema_logits_processor", fake_build_logits_processor)  # ruff: ignore[set-attr-with-constant] - module stub
    fake_pkg = ModuleType("mlx_vlm")
    fake_pkg.__path__ = []
    setattr(fake_pkg, "load", fake_load)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "generate", fake_generate)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "structured", structured_module)  # ruff: ignore[set-attr-with-constant] - module stub
    prompt_module = ModuleType("mlx_vlm.prompt_utils")
    setattr(prompt_module, "apply_chat_template", fake_apply_chat_template)  # ruff: ignore[set-attr-with-constant] - module stub
    utils_module = ModuleType("mlx_vlm.utils")
    setattr(utils_module, "load_config", fake_load_config)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "prompt_utils", prompt_module)  # ruff: ignore[set-attr-with-constant] - module stub
    setattr(fake_pkg, "utils", utils_module)  # ruff: ignore[set-attr-with-constant] - module stub
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_module)
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils_module)
    monkeypatch.setitem(sys.modules, "mlx_vlm.structured", structured_module)
    monkeypatch.setitem(sys.modules, "llguidance", ModuleType("llguidance"))
    return SimpleNamespace(
        processor_tokenizer=processor_tokenizer,
        built_processor=built_processor,
        generate_kwargs=generate_kwargs,
        builder_calls=builder_calls,
    )


def test_build_verdict_logits_processor_returns_none_without_tokenizer():
    assert critic_vlm._build_verdict_logits_processor(SimpleNamespace()) is None
    assert critic_vlm._build_verdict_logits_processor(SimpleNamespace(tokenizer=None)) is None


def test_build_verdict_logits_processor_returns_none_without_structured(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_pkg = ModuleType("mlx_vlm")
    fake_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_pkg)
    monkeypatch.delitem(sys.modules, "mlx_vlm.structured", raising=False)
    monkeypatch.setitem(sys.modules, "llguidance", ModuleType("llguidance"))
    processor = SimpleNamespace(tokenizer=object())
    assert critic_vlm._build_verdict_logits_processor(processor) is None


def test_build_verdict_logits_processor_returns_none_without_llguidance(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_fake_mlx_vlm_with_structured(monkeypatch, "{}")
    monkeypatch.setitem(sys.modules, "llguidance", None)
    processor = SimpleNamespace(tokenizer=object())
    assert critic_vlm._build_verdict_logits_processor(processor) is None


def test_verdict_decoding_schema_is_strict_and_llguidance_compatible():
    schema = critic_vlm._verdict_decoding_schema()

    assert not _schema_contains_key(schema, "propertyNames")
    assert not _schema_contains_key(schema, "$defs")
    assert not _schema_contains_key(schema, "$ref")

    properties = cast("dict[str, object]", schema["properties"])
    assert set(properties) == {
        "scores",
        "winning_hypothesis",
        "calibrated_arch_prob",
        "evidence_observations",
        "falsifying_check",
    }
    assert schema["required"] == [
        "scores",
        "winning_hypothesis",
        "calibrated_arch_prob",
        "evidence_observations",
        "falsifying_check",
    ]
    assert schema["additionalProperties"] is False
    assert "backend" not in properties

    scores = cast("dict[str, object]", properties["scores"])
    scores_properties = cast("dict[str, object]", scores["properties"])
    assert list(scores_properties) == list(HYPOTHESIS_NAMES)
    assert all(
        value == {"type": "number", "minimum": 0.0, "maximum": 1.0}
        for value in scores_properties.values()
    )
    assert scores["required"] == list(HYPOTHESIS_NAMES)
    assert scores["additionalProperties"] is False

    assert properties["winning_hypothesis"] == {
        "type": "string",
        "enum": list(HYPOTHESIS_NAMES),
    }
    assert properties["calibrated_arch_prob"] == {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
    }
    assert properties["evidence_observations"] == {
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "items": {
            "type": "string",
            "maxLength": 220,
            "pattern": r"^[\x20-\x7E]*$",
        },
    }
    assert properties["falsifying_check"] == {
        "type": "string",
        "maxLength": 260,
        "pattern": r"^[\x20-\x7E]*$",
    }


def test_verdict_decoding_schema_compiles_with_llguidance():
    llguidance = pytest.importorskip("llguidance")
    schema = critic_vlm._verdict_decoding_schema()
    compiler = llguidance.JsonCompiler(separators=(", ", ": "), whitespace_pattern="")
    grammar = compiler.compile(json.dumps(schema))

    assert grammar
    assert not llguidance.LLMatcher.validate_grammar(grammar, None)
    assert all(name in grammar for name in HYPOTHESIS_NAMES)


def test_build_verdict_logits_processor_uses_schema_and_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
):
    fake = _install_fake_mlx_vlm_with_structured(monkeypatch, "{}")
    processor = SimpleNamespace(tokenizer=fake.processor_tokenizer)
    built = critic_vlm._build_verdict_logits_processor(processor)
    assert built is fake.built_processor
    assert len(fake.builder_calls) == 1
    tokenizer, schema = fake.builder_calls[0]
    assert tokenizer is fake.processor_tokenizer
    assert schema == critic_vlm._verdict_decoding_schema()
    assert not _schema_contains_key(schema, "propertyNames")
    schema_properties = cast("dict[str, object]", cast("dict[str, object]", schema)["properties"])
    assert "backend" not in schema_properties
    assert cast("dict[str, object]", schema)["additionalProperties"] is False
    scores = cast("dict[str, object]", schema_properties["scores"])
    assert scores["required"] == list(HYPOTHESIS_NAMES)
    assert scores["additionalProperties"] is False


def test_local_vlm_critic_mlx_passes_structured_logits_processor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    verdict_json = json.dumps(_verdict_payload())
    fake = _install_fake_mlx_vlm_with_structured(monkeypatch, verdict_json)
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"plate")

    critic = LocalVLMCritic(backend="mlx", mlx_model="fake/model")
    verdict = critic.judge_plate(plate)

    assert verdict.winning_hypothesis == "archaeological_earthwork"
    assert len(fake.generate_kwargs) == 1
    assert fake.generate_kwargs[0]["max_tokens"] == 512
    assert fake.generate_kwargs[0]["logits_processors"] == [fake.built_processor]
    assert fake.builder_calls == [(fake.processor_tokenizer, critic_vlm._verdict_decoding_schema())]
