"""MLX-VLM LoRA supervised fine-tuning for the Stage 3 critic.

Dataset layout follows the installed ``mlx_vlm.train``: a local folder
containing ``train.jsonl`` and ``validation.jsonl`` rows of the form
``{"images": [path, ...], "messages": [{"role": ..., "content": ...}, ...]}``.
"""

from __future__ import annotations

import json
import math
import random
import subprocess  # ruff: ignore[suspicious-subprocess-import] - fixed local interpreter
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

EXPECTED_ROLES: tuple[str, ...] = ("system", "user", "assistant")
ADAPTER_FILENAME = "adapters.safetensors"
TRAIN_FILENAME = "train.jsonl"
VALIDATION_FILENAME = "validation.jsonl"


@dataclass(frozen=True, slots=True)
class MlxVlmLoraConfig:
    """LoRA SFT settings mapped onto the installed ``mlx_vlm.train`` flags."""

    model: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    max_iters: int = 25
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    learning_rate: float = 1e-4
    quantization_bits: int = 4
    batch_size: int = 1
    val_fraction: float = 0.2
    seed: int = 42
    train_vision: bool = False
    max_memory_gb: float = 20.0
    grad_clip: float = 1.0
    grad_checkpoint: bool = True
    clear_cache_threshold_bytes: int = 2_000_000_000
    train_on_completions: bool = True
    gradient_accumulation_steps: int = 4
    lr_schedule: str | None = "cosine_decay"
    resume_adapter_file: Path | str | None = None

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        if not self.model.strip():
            msg = "model must be a non-empty model id or path"
            raise ValueError(msg)
        if self.max_iters < 1:
            msg = f"max_iters must be at least 1, got {self.max_iters}"
            raise ValueError(msg)
        if self.lora_rank < 1:
            msg = f"lora_rank must be at least 1, got {self.lora_rank}"
            raise ValueError(msg)
        if not math.isfinite(self.lora_alpha) or self.lora_alpha <= 0.0:
            msg = f"lora_alpha must be positive and finite, got {self.lora_alpha}"
            raise ValueError(msg)
        if not math.isfinite(self.lora_dropout) or not 0.0 <= self.lora_dropout < 1.0:
            msg = f"lora_dropout must be in [0, 1), got {self.lora_dropout}"
            raise ValueError(msg)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            msg = f"learning_rate must be positive and finite, got {self.learning_rate}"
            raise ValueError(msg)
        if self.quantization_bits not in {4, 8}:
            msg = f"quantization_bits must be 4 or 8, got {self.quantization_bits}"
            raise ValueError(msg)
        if self.batch_size < 1:
            msg = f"batch_size must be at least 1, got {self.batch_size}"
            raise ValueError(msg)
        if not math.isfinite(self.val_fraction) or not 0.0 < self.val_fraction < 1.0:
            msg = f"val_fraction must be in (0, 1), got {self.val_fraction}"
            raise ValueError(msg)
        _validate_completion_config(self)
        _validate_memory_config(self)


def _validate_completion_config(config: MlxVlmLoraConfig) -> None:
    if config.gradient_accumulation_steps < 1:
        msg = (
            "gradient_accumulation_steps must be at least 1, got "
            f"{config.gradient_accumulation_steps}"
        )
        raise ValueError(msg)
    if config.lr_schedule is not None and not config.lr_schedule.strip():
        msg = f"lr_schedule must be non-empty or None, got {config.lr_schedule!r}"
        raise ValueError(msg)
    if config.resume_adapter_file is not None and not str(config.resume_adapter_file).strip():
        msg = (
            "resume_adapter_file must be a non-empty path or None, got "
            f"{config.resume_adapter_file!r}"
        )
        raise ValueError(msg)


def _validate_memory_config(config: MlxVlmLoraConfig) -> None:
    if not math.isfinite(config.max_memory_gb) or config.max_memory_gb <= 0.0:
        msg = f"max_memory_gb must be positive and finite, got {config.max_memory_gb}"
        raise ValueError(msg)
    if not math.isfinite(config.grad_clip) or config.grad_clip < 0.0:
        msg = f"grad_clip must be nonnegative and finite, got {config.grad_clip}"
        raise ValueError(msg)
    if config.clear_cache_threshold_bytes < 0:
        msg = (
            "clear_cache_threshold_bytes must be nonnegative, got "
            f"{config.clear_cache_threshold_bytes}"
        )
        raise ValueError(msg)


def _resolve_image_path(value: object, base_dir: Path, line_no: int) -> str:
    if not isinstance(value, (str, Path)):
        msg = f"image paths must be strings or Paths on line {line_no}, got {type(value).__name__}"
        raise TypeError(msg)
    raw = Path(value).expanduser()
    candidate = raw if raw.is_absolute() else base_dir / raw
    if not candidate.is_file() and not raw.is_absolute():
        candidate = raw
    if not candidate.is_file():
        msg = f"image path does not exist on line {line_no}: {value}"
        raise FileNotFoundError(msg)
    return str(candidate.resolve())


def _normalize_messages(value: object, line_no: int) -> list[dict[str, str]]:
    if not isinstance(value, list):
        msg = f"messages must be a list on line {line_no}, got {type(value).__name__}"
        raise TypeError(msg)
    raw_messages = cast("list[object]", value)
    normalized: list[dict[str, str]] = []
    for message in raw_messages:
        if not isinstance(message, Mapping):
            msg = f"each message must be an object on line {line_no}"
            raise TypeError(msg)
        row = cast("Mapping[str, object]", message)
        role = row.get("role")
        content = row.get("content")
        if not isinstance(role, str) or not role:
            msg = f"message role must be a non-empty string on line {line_no}"
            raise ValueError(msg)
        if not isinstance(content, str) or not content:
            msg = f"message content must be a non-empty string on line {line_no}"
            raise ValueError(msg)
        normalized.append({"role": role, "content": content})
    roles = tuple(message["role"] for message in normalized)
    if roles != EXPECTED_ROLES:
        msg = f"messages on line {line_no} must have roles {EXPECTED_ROLES}, got {roles}"
        raise ValueError(msg)
    return normalized


def _normalize_row(
    row: Mapping[str, object],
    *,
    line_no: int,
    base_dir: Path,
) -> dict[str, object]:
    images_raw = row.get("images")
    if isinstance(images_raw, (str, Path)):
        raw_images: list[object] = [images_raw]
    elif isinstance(images_raw, list):
        raw_images = list(cast("list[object]", images_raw))
    else:
        msg = f"images must be a path or list of paths on line {line_no}"
        raise TypeError(msg)
    if not raw_images:
        msg = f"images must not be empty on line {line_no}"
        raise ValueError(msg)
    images = [_resolve_image_path(item, base_dir, line_no) for item in raw_images]
    messages = _normalize_messages(row.get("messages"), line_no)
    return {"images": images, "messages": messages}


def _load_sft_rows(sft_path: Path) -> list[dict[str, object]]:
    if not sft_path.is_file():
        msg = f"SFT dataset does not exist: {sft_path}"
        raise FileNotFoundError(msg)
    rows: list[dict[str, object]] = []
    with sft_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                msg = f"invalid JSON on line {line_no} of {sft_path}: {exc}"
                raise ValueError(msg) from exc
            if not isinstance(parsed, dict):
                msg = f"row {line_no} of {sft_path} must be a JSON object"
                raise TypeError(msg)
            rows.append(
                _normalize_row(
                    cast("Mapping[str, object]", parsed),
                    line_no=line_no,
                    base_dir=sft_path.parent,
                )
            )
    if not rows:
        msg = f"SFT dataset contains no rows: {sft_path}"
        raise ValueError(msg)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_mlx_vlm_dataset(
    sft_jsonl: Path | str,
    out_dir: Path | str,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[Path, Path, int, int]:
    """Convert exported SFT JSONL into ``mlx_vlm.train`` train/validation files.

    Rows are validated, image paths are resolved to absolute paths, and the
    split is shuffled deterministically with ``seed``. A single-row dataset
    yields one train row and an empty validation split; any dataset with at
    least two rows yields at least one row in each split.
    """
    if not math.isfinite(val_fraction) or not 0.0 < val_fraction < 1.0:
        msg = f"val_fraction must be in (0, 1), got {val_fraction}"
        raise ValueError(msg)
    source = Path(sft_jsonl)
    destination = Path(out_dir)
    rows = _load_sft_rows(source)

    indices = list(range(len(rows)))
    # ruff: ignore[suspicious-non-cryptographic-random-usage] - deterministic dataset split
    random.Random(seed).shuffle(indices)
    n_valid = 0 if len(rows) == 1 else max(1, min(len(rows) - 1, int(len(rows) * val_fraction)))
    valid_rows = [rows[index] for index in indices[:n_valid]]
    train_rows = [rows[index] for index in indices[n_valid:]]

    destination.mkdir(parents=True, exist_ok=True)
    train_path = destination / TRAIN_FILENAME
    valid_path = destination / VALIDATION_FILENAME
    _write_jsonl(train_path, train_rows)
    _write_jsonl(valid_path, valid_rows)
    return train_path, valid_path, len(train_rows), len(valid_rows)


def build_mlx_vlm_train_command(
    config: MlxVlmLoraConfig,
    data_dir: Path,
    out_dir: Path,
) -> list[str]:
    """Build the installed ``mlx_vlm.train`` command for VLM SFT LoRA.

    ``config.max_iters`` maps to ``--iters`` (the training iteration count).
    The installed parser's ``--max-iters`` is a usage cap, not an iteration
    count, so it is intentionally never emitted.
    """
    command = [
        sys.executable,
        "-m",
        "mlx_vlm.train",
        "--task",
        "vlm",
        "--algorithm",
        "sft",
        "--model",
        config.model,
        "--data",
        str(data_dir),
        "--train-split",
        "train",
        "--validation-split",
        "validation",
        "--train-type",
        "lora",
        "--iters",
        str(config.max_iters),
        "--batch-size",
        str(config.batch_size),
        "--learning-rate",
        str(config.learning_rate),
        "--lora-rank",
        str(config.lora_rank),
        "--lora-alpha",
        str(config.lora_alpha),
        "--lora-dropout",
        str(config.lora_dropout),
        "--quantization-bits",
        str(config.quantization_bits),
        "--seed",
        str(config.seed),
        "--max-memory-gb",
        str(config.max_memory_gb),
        "--output-path",
        str(out_dir),
    ]
    if config.clear_cache_threshold_bytes > 0:
        command.extend(["--clear-cache-threshold", str(config.clear_cache_threshold_bytes)])
    if config.grad_clip > 0.0:
        command.extend(["--grad-clip", str(config.grad_clip)])
    if config.grad_checkpoint:
        command.append("--grad-checkpoint")
    if config.train_vision:
        command.append("--train-vision")
    if config.train_on_completions:
        command.append("--train-on-completions")
    if config.gradient_accumulation_steps > 1:
        command.extend(["--gradient-accumulation-steps", str(config.gradient_accumulation_steps)])
    if config.lr_schedule is not None:
        command.extend(["--lr-schedule", config.lr_schedule])
    if config.resume_adapter_file is not None:
        command.extend(["--resume-adapter-file", str(config.resume_adapter_file)])
    return command


def _write_train_log(path: Path, stdout: str, stderr: str) -> None:
    chunks = [chunk.rstrip("\n") for chunk in (stdout, stderr) if chunk]
    text = "\n".join(chunks)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def _locate_adapter(out_dir: Path) -> Path | None:
    expected = out_dir / ADAPTER_FILENAME
    if expected.is_file():
        return expected
    top_level = sorted(path for path in out_dir.glob("*.safetensors") if path.is_file())
    if top_level:
        return top_level[0]
    nested = sorted(path for path in out_dir.glob(f"*/{ADAPTER_FILENAME}") if path.is_file())
    if nested:
        return nested[0]
    return None


def run_mlx_vlm_lora_sft(
    sft_jsonl: Path | str,
    *,
    out_dir: Path | str,
    config: MlxVlmLoraConfig | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Prepare the dataset, run mlx-vlm LoRA SFT, and summarize the result."""
    active_config = config if config is not None else MlxVlmLoraConfig()
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    data_dir = destination / "data"
    _, _, n_train, n_valid = prepare_mlx_vlm_dataset(
        sft_jsonl,
        data_dir,
        val_fraction=active_config.val_fraction,
        seed=active_config.seed,
    )
    command = build_mlx_vlm_train_command(active_config, data_dir, destination)
    if runner is None:
        # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    else:
        completed = runner(command, capture_output=True, text=True, check=False)
    _write_train_log(destination / "train.log", completed.stdout or "", completed.stderr or "")
    adapter = _locate_adapter(destination)
    return {
        "model": active_config.model,
        "out_dir": str(destination),
        "adapter_path": None if adapter is None else str(adapter),
        "n_train": n_train,
        "n_valid": n_valid,
        "command": command,
        "returncode": completed.returncode,
    }
