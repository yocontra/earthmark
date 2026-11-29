"""Train Micro-Jev with float init, QAT, and site-disjoint validation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import TYPE_NAMES
from .jev_data import build_synthetic_jevs, load_jev_dataset, site_split
from .micro_jev import (
    FEATURES,
    STEPS,
    FeatureSpec,
    MicroJev,
    _train_loss,
    brier,
    expected_calibration_error,
)

SPLIT_NAMES = ("train", "cal", "val", "test")


@dataclass(frozen=True, slots=True)
class JevBatch:
    sequence: torch.Tensor
    arch: torch.Tensor
    modern: torch.Tensor
    natural: torch.Tensor
    type: torch.Tensor
    boundary: torch.Tensor
    uncertainty: torch.Tensor
    teacher_arch: torch.Tensor
    teacher_modern: torch.Tensor
    teacher_natural: torch.Tensor


def _batch(data: dict[str, np.ndarray], indices: np.ndarray) -> JevBatch:
    sequence = torch.from_numpy(data["sequence"][indices].astype(np.float32))
    return JevBatch(
        sequence=sequence,
        arch=torch.from_numpy(data["arch"][indices].astype(np.float32)),
        modern=torch.from_numpy(data["modern"][indices].astype(np.float32)),
        natural=torch.from_numpy(data["natural"][indices].astype(np.float32)),
        type=torch.from_numpy(data["type"][indices].astype(np.int64)),
        boundary=torch.from_numpy(data["boundary"][indices].astype(np.int64)),
        uncertainty=torch.from_numpy(data["uncertainty"][indices].astype(np.float32)),
        teacher_arch=torch.from_numpy(data["teacher_arch"][indices].astype(np.float32)),
        teacher_modern=torch.from_numpy(data["teacher_modern"][indices].astype(np.float32)),
        teacher_natural=torch.from_numpy(data["teacher_natural"][indices].astype(np.float32)),
    )


def _batch_dict(batch: JevBatch) -> dict[str, torch.Tensor]:
    return {
        "sequence": batch.sequence,
        "arch": batch.arch,
        "modern": batch.modern,
        "natural": batch.natural,
        "type": batch.type,
        "boundary": batch.boundary,
        "uncertainty": batch.uncertainty,
        "teacher_arch": batch.teacher_arch,
        "teacher_modern": batch.teacher_modern,
        "teacher_natural": batch.teacher_natural,
    }


def _subset(batch: JevBatch, indices: np.ndarray) -> JevBatch:
    def take(tensor: torch.Tensor) -> torch.Tensor:
        return tensor[torch.from_numpy(indices)]

    return JevBatch(**{field: take(getattr(batch, field)) for field in batch.__dataclass_fields__})


def train_micro_jev(
    *,
    run_dir: Path,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 3e-3,
    qat_from_epoch: int = 4,
    seed: int = 42,
    data_path: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train float first, then quantize activations/weights with STE."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = load_jev_dataset(data_path) if data_path and data_path.is_file() else build_synthetic_jevs(
        2048 if smoke else 8192, seed=seed
    )
    if "site" not in data:
        data["site"] = np.asarray([f"site_{index // 500}" for index in range(len(data["sequence"]))])
    splits = site_split(data["site"], seed=seed)
    indices = {name: np.where(splits == index)[0] for index, name in enumerate(SPLIT_NAMES)}
    if len(indices["train"]) == 0 or len(indices["val"]) == 0:
        msg = "Micro-Jev split has no train/val rows"
        raise RuntimeError(msg)
    model = MicroJev()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    history: list[dict[str, float]] = []
    best_brier = float("inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    started = time.time()
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        shuffled = indices["train"].copy()
        rng.shuffle(shuffled)
        losses: list[float] = []
        for start in range(0, len(shuffled), batch_size):
            chosen = shuffled[start : start + batch_size]
            batch = _batch(data, chosen)
            output = model(batch.sequence, quantize=epoch >= qat_from_epoch)
            loss = _train_loss(output, _batch_dict(batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_batch = _batch(data, indices["val"])
        model.eval()
        with torch.no_grad():
            val_output = model(val_batch.sequence, quantize=epoch >= qat_from_epoch)
            val_arch = val_output["archaeological"].cpu().numpy()
            val_brier = brier(val_arch, data["arch"][indices["val"]])
        row = {"epoch": float(epoch + 1), "loss": float(np.mean(losses)), "val_brier": val_brier}
        history.append(row)
        print(
            f"epoch={epoch + 1} loss={row['loss']:.4f} val_brier={val_brier:.4f}",
            flush=True,
        )
        if val_brier < best_brier:
            best_brier = val_brier
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    calibrate_batch = _batch(data, indices["cal"])
    with torch.no_grad():
        output = model(calibrate_batch.sequence)
        arch = output["archaeological"].cpu().numpy()
    calibration_ece = expected_calibration_error(arch, data["arch"][indices["cal"]])
    checkpoint = run_dir / "micro_jev.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "features": FEATURES,
            "steps": STEPS,
            "qat_from_epoch": qat_from_epoch,
            "data_path": str(data_path) if data_path else "",
            "history": history,
        },
        checkpoint,
    )
    FeatureSpec.default().save(run_dir / "jev_feature_spec.json")
    metrics = {
        "rows": int(len(data["sequence"])),
        "splits": {name: int(len(value)) for name, value in indices.items()},
        "epochs": epochs,
        "qat_from_epoch": qat_from_epoch,
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": history[-1]["loss"] if history else float("nan"),
        "best_val_brier": best_brier,
        "calibration_ece": calibration_ece,
        "checkpoint": str(checkpoint),
        "elapsed_s": time.time() - started,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def load_micro_jev(path: Path) -> MicroJev:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MicroJev()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def load_training_data(path: Path) -> dict[str, np.ndarray]:
    data = load_jev_dataset(path)
    if "site" not in data:
        data["site"] = np.asarray([f"site_{index // 500}" for index in range(len(data["sequence"]))])
    return data


def split_indices(sites: np.ndarray, *, seed: int = 42) -> dict[str, np.ndarray]:
    splits = site_split(sites, seed=seed)
    return {name: np.where(splits == index)[0] for index, name in enumerate(SPLIT_NAMES)}
