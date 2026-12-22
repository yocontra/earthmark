"""Native mlx-vlm 0.7.6 zero-``datasets`` LoRA SFT runner for the Stage 3 critic.

Run as ``python -m earthmark.critic.lora_runner``. The runner wraps the
``mlx-vlm`` trainer APIs over local ``train.jsonl`` and ``validation.jsonl``
files, so fine-tuning no longer needs the ``datasets`` extra or the removed
``mlx_vlm.train`` entry point.

Argument parsing and validation stay pure Python (no ``mlx``/``mlx_vlm``
imports) so they can be unit-tested without model downloads or Metal.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

TRAIN_FILENAME = "train.jsonl"
VALIDATION_FILENAME = "validation.jsonl"
ADAPTER_FILENAME = "adapters.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
RESULT_FILENAME = "result.json"
LR_SCHEDULES: tuple[str, ...] = ("cosine_decay",)
VISION_MODULE_PATTERNS: tuple[str, ...] = (
    "vision_model",
    "vision_tower",
    "mm_projector",
    "multi_modal_projector",
    "aligner",
    "connector",
    "vision_resampler",
)
DEFAULT_MAX_SEQ_LENGTH = 2048
DEFAULT_VAL_BATCHES = 25
DEFAULT_STEPS_PER_REPORT = 10
DEFAULT_STEPS_PER_EVAL = 200
DEFAULT_STEPS_PER_SAVE = 100


def build_parser() -> argparse.ArgumentParser:
    """Build the runner CLI parser without importing mlx or mlx_vlm."""
    parser = argparse.ArgumentParser(
        prog="python -m earthmark.critic.lora_runner",
        description="LoRA SFT for the Stage 3 critic using native mlx-vlm 0.7.6 trainers.",
    )
    parser.add_argument("--model", type=str, required=True, help="Model id or local path.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl and validation.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for adapters and result.json.",
    )
    parser.add_argument("--iters", type=int, default=25, help="Training iterations.")
    parser.add_argument("--batch-size", type=int, default=1, help="Minibatch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout in [0, 1).")
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for deterministic train shuffling."
    )
    parser.add_argument(
        "--max-memory-gb", type=float, default=20.0, help="MLX memory limit in GiB."
    )
    parser.add_argument(
        "--cache-limit-bytes",
        type=int,
        default=2_000_000_000,
        help="MLX cache limit in bytes.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping value; 0 disables clipping.",
    )
    parser.add_argument(
        "--grad-checkpoint", action="store_true", help="Enable gradient checkpointing."
    )
    parser.add_argument(
        "--train-on-completions",
        action="store_true",
        help="Mask the loss to assistant completions.",
    )
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default=None,
        help="Optional learning rate schedule.",
    )
    parser.add_argument(
        "--train-vision",
        action="store_true",
        help="Unfreeze vision towers and projectors.",
    )
    parser.add_argument(
        "--resume-adapter-file",
        type=Path,
        default=None,
        help="Adapter directory or adapters.safetensors path to resume from.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help="Maximum token sequence length.",
    )
    parser.add_argument(
        "--val-batches",
        type=int,
        default=DEFAULT_VAL_BATCHES,
        help="Validation batches per eval; -1 evaluates the whole validation set.",
    )
    parser.add_argument(
        "--steps-per-report",
        type=int,
        default=DEFAULT_STEPS_PER_REPORT,
        help="Training steps between loss reports.",
    )
    parser.add_argument(
        "--steps-per-eval",
        type=int,
        default=DEFAULT_STEPS_PER_EVAL,
        help="Training steps between validations.",
    )
    parser.add_argument(
        "--steps-per-save",
        type=int,
        default=DEFAULT_STEPS_PER_SAVE,
        help="Training steps between checkpoint saves.",
    )
    return parser


def _validate_model_args(args: argparse.Namespace) -> None:
    if not args.model.strip():
        msg = "model must be a non-empty model id or path"
        raise ValueError(msg)
    if args.iters < 1:
        msg = f"iters must be at least 1, got {args.iters}"
        raise ValueError(msg)
    if args.batch_size < 1:
        msg = f"batch_size must be at least 1, got {args.batch_size}"
        raise ValueError(msg)
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        msg = f"learning_rate must be positive and finite, got {args.lr}"
        raise ValueError(msg)
    if args.lora_rank < 1:
        msg = f"lora_rank must be at least 1, got {args.lora_rank}"
        raise ValueError(msg)


def _validate_lora_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.lora_alpha) or args.lora_alpha <= 0.0:
        msg = f"lora_alpha must be positive and finite, got {args.lora_alpha}"
        raise ValueError(msg)
    if not math.isfinite(args.lora_dropout) or not 0.0 <= args.lora_dropout < 1.0:
        msg = f"lora_dropout must be in [0, 1), got {args.lora_dropout}"
        raise ValueError(msg)
    if args.lr_schedule is not None and args.lr_schedule not in LR_SCHEDULES:
        msg = f"lr_schedule must be one of {LR_SCHEDULES} or None, got {args.lr_schedule!r}"
        raise ValueError(msg)


def _validate_memory_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.max_memory_gb) or args.max_memory_gb <= 0.0:
        msg = f"max_memory_gb must be positive and finite, got {args.max_memory_gb}"
        raise ValueError(msg)
    if args.cache_limit_bytes < 0:
        msg = f"cache_limit_bytes must be nonnegative, got {args.cache_limit_bytes}"
        raise ValueError(msg)
    if not math.isfinite(args.grad_clip) or args.grad_clip < 0.0:
        msg = f"grad_clip must be nonnegative and finite, got {args.grad_clip}"
        raise ValueError(msg)


def _validate_training_args(args: argparse.Namespace) -> None:
    if args.grad_accum < 1:
        msg = f"grad_accum must be at least 1, got {args.grad_accum}"
        raise ValueError(msg)
    if args.max_seq_length < 1:
        msg = f"max_seq_length must be at least 1, got {args.max_seq_length}"
        raise ValueError(msg)
    if args.val_batches != -1 and args.val_batches < 1:
        msg = f"val_batches must be -1 or at least 1, got {args.val_batches}"
        raise ValueError(msg)


def _validate_reporting_args(args: argparse.Namespace) -> None:
    if args.steps_per_report < 1:
        msg = f"steps_per_report must be at least 1, got {args.steps_per_report}"
        raise ValueError(msg)
    if args.steps_per_eval < 1:
        msg = f"steps_per_eval must be at least 1, got {args.steps_per_eval}"
        raise ValueError(msg)
    if args.steps_per_save < 1:
        msg = f"steps_per_save must be at least 1, got {args.steps_per_save}"
        raise ValueError(msg)
    if args.resume_adapter_file is not None and not str(args.resume_adapter_file).strip():
        msg = (
            "resume_adapter_file must be a non-empty path or None, got "
            f"{args.resume_adapter_file!r}"
        )
        raise ValueError(msg)


def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    """Validate parsed runner arguments and return them unchanged."""
    _validate_model_args(args)
    _validate_lora_args(args)
    _validate_memory_args(args)
    _validate_training_args(args)
    _validate_reporting_args(args)
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate runner arguments without importing mlx or mlx_vlm."""
    return validate_args(build_parser().parse_args(argv))


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        msg = f"dataset file does not exist: {path}"
        raise FileNotFoundError(msg)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                msg = f"invalid JSON on line {line_no} of {path}: {exc}"
                raise ValueError(msg) from exc
            if not isinstance(parsed, dict):
                msg = f"row {line_no} of {path} must be a JSON object"
                raise TypeError(msg)
            rows.append(cast("dict[str, Any]", parsed))
    return rows


def _resolve_adapter_dir(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    if not candidate.is_dir():
        msg = f"adapter path does not exist: {path}"
        raise FileNotFoundError(msg)
    return candidate


def _write_result(out_dir: Path, result: dict[str, Any]) -> Path:
    path = out_dir / RESULT_FILENAME
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run native mlx-vlm LoRA SFT and write ``result.json``."""
    # Runtime imports: mlx/mlx_vlm are optional and macOS-arm64 only.
    import mlx.core as mx  # ruff: ignore[import-outside-top-level]
    import mlx.optimizers as optim  # ruff: ignore[import-outside-top-level]
    from mlx_vlm.trainer.datasets import (  # ruff: ignore[import-outside-top-level]
        VisionDataset,
    )
    from mlx_vlm.trainer.sft_trainer import (  # ruff: ignore[import-outside-top-level]
        TrainingArgs,
        train,
    )
    from mlx_vlm.trainer.utils import (  # ruff: ignore[import-outside-top-level]
        apply_lora_layers,
        find_all_linear_names,
        get_peft_model,
        unfreeze_modules,
    )
    from mlx_vlm.utils import load  # ruff: ignore[import-outside-top-level]

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl_rows(data_dir / TRAIN_FILENAME)
    valid_rows = _load_jsonl_rows(data_dir / VALIDATION_FILENAME)
    if not train_rows:
        msg = f"training dataset contains no rows: {data_dir / TRAIN_FILENAME}"
        raise ValueError(msg)
    if len(train_rows) < args.batch_size:
        msg = (
            f"training dataset has {len(train_rows)} rows, fewer than batch_size {args.batch_size}"
        )
        raise ValueError(msg)
    # ruff: ignore[suspicious-non-cryptographic-random-usage] - deterministic training order
    random.Random(args.seed).shuffle(train_rows)

    mx.set_memory_limit(int(args.max_memory_gb * 1024**3))
    mx.set_cache_limit(args.cache_limit_bytes)

    loaded_model, loaded_processor = load(args.model, processor_config={"trust_remote_code": True})
    model = cast("Any", loaded_model)
    processor = cast("Any", loaded_processor)

    if args.resume_adapter_file is not None:
        resume_dir = _resolve_adapter_dir(Path(args.resume_adapter_file))
        model = cast("Any", apply_lora_layers(model, str(resume_dir)))
        model.config.lora = json.loads(
            (resume_dir / ADAPTER_CONFIG_FILENAME).read_text(encoding="utf-8")
        )
    else:
        modules = find_all_linear_names(model.language_model)
        model = get_peft_model(
            model,
            modules,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            verbose=True,
        )
    if args.train_vision:
        unfreeze_modules(model, list(VISION_MODULE_PATTERNS))

    config = cast("dict[str, Any]", model.config.__dict__)
    train_dataset = VisionDataset(
        train_rows,
        config,
        processor,
        train_on_completions=args.train_on_completions,
    )
    val_dataset: Any = None
    if valid_rows:
        if len(valid_rows) < args.batch_size:
            logger.warning(
                "Skipping validation: %d validation rows fewer than batch_size %d",
                len(valid_rows),
                args.batch_size,
            )
        else:
            val_dataset = VisionDataset(
                valid_rows,
                config,
                processor,
                train_on_completions=args.train_on_completions,
            )

    learning_rate: Any = args.lr
    if args.lr_schedule == "cosine_decay":
        learning_rate = optim.cosine_decay(args.lr, args.iters)
    optimizer = optim.AdamW(learning_rate=learning_rate)

    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.steps_per_save,
        max_seq_length=args.max_seq_length,
        adapter_file=str(out_dir / ADAPTER_FILENAME),
        grad_checkpoint=args.grad_checkpoint,
        learning_rate=args.lr,
        # 0.0 disables clipping; TrainingArgs skips clipping when grad_clip is None.
        grad_clip=cast("float", None if args.grad_clip <= 0.0 else args.grad_clip),
        gradient_accumulation_steps=args.grad_accum,
    )
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        args=training_args,
        train_on_completions=args.train_on_completions,
    )

    peak_memory_bytes = int(mx.get_peak_memory())
    result: dict[str, Any] = {
        "model": args.model,
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "adapter_file": str(out_dir / ADAPTER_FILENAME),
        "adapter_config_file": str(out_dir / ADAPTER_CONFIG_FILENAME),
        "n_train": len(train_rows),
        "n_validation": len(valid_rows),
        "iters": args.iters,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "train_vision": args.train_vision,
        "resume_adapter_file": (
            None if args.resume_adapter_file is None else str(args.resume_adapter_file)
        ),
        "peak_memory_bytes": peak_memory_bytes,
        "peak_memory_gb": peak_memory_bytes / 1024**3,
    }
    _write_result(out_dir, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run LoRA SFT, write ``result.json``, and exit cleanly."""
    args = parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
