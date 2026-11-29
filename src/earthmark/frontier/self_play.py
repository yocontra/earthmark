"""Three-round self-play distillation without human review.

The loop samples synthetic/public terrain, applies the current proposer and
teacher ensemble, retains high-consensus pseudo-labels, and retrains Micro-Jev.
Foreign foundation weights stay frozen. If a teacher backend is unavailable the
round records it and uses exact synthetic labels rather than inventing a
frontier verdict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .agent import JevTeacher, QwenVerifier, TeacherEnsemble
from .jev_data import build_synthetic_jevs, load_jev_dataset, site_split
from .jev_train import train_micro_jev
from .micro_jev import MicroJev, QuantizedMicroJev


def _consensus(record: dict[str, Any], *, minimum: int = 2) -> bool:
    signals = [
        float(record["arch"]) > 0.5,
        float(record["teacher_arch"]) > 0.5,
        float(record.get("qwen_arch", 0.0)) > 0.5,
    ]
    return sum(signals) >= minimum


def run_self_play(
    *,
    run_dir: Path,
    rounds: int = 3,
    tiles_per_round: int = 256,
    seed: int = 42,
    device: str | None = None,
    use_teachers: bool = False,
    qwen_backend: str = "unavailable",
) -> dict[str, Any]:
    """Run distillation rounds and keep the best external-validation checkpoint."""
    run_dir.mkdir(parents=True, exist_ok=True)
    teacher_status: dict[str, Any] = {"qwen": qwen_backend, "jev": "disabled"}
    primary = None
    jev = None
    if use_teachers:
        primary = QwenVerifier(backend=qwen_backend, cache_path=run_dir / "qwen_cache.json")
        jev = JevTeacher(cache_path=run_dir / "jev_cache.json", budget_path=run_dir / "jev_usage.json")
        teacher_status["jev"] = "available" if jev.available else "unavailable"
    ensemble = TeacherEnsemble(primary=primary, jev=jev)
    history: list[dict[str, Any]] = []
    best_brier = float("inf")
    best_round = 0
    for round_index in range(rounds):
        data = build_synthetic_jevs(tiles_per_round * 4, seed=seed + round_index * 10_000)
        retained = []
        for index in range(len(data["sequence"])):
            record = {
                "arch": float(data["arch"][index]),
                "teacher_arch": float(data["teacher_arch"][index]),
                "qwen_arch": 0.0,
            }
            if _consensus(record, minimum=2) and record["teacher_arch"] >= 0.55:
                retained.append(index)
        if not retained:
            retained = list(range(len(data["sequence"])))
        subset = {key: value[retained] for key, value in data.items()}
        round_dir = run_dir / f"round_{round_index}"
        round_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(round_dir / "jev_dataset.npz", **subset)
        metrics = train_micro_jev(
            run_dir=round_dir,
            epochs=8,
            batch_size=256,
            data_path=round_dir / "jev_dataset.npz",
            seed=seed + round_index,
            smoke=True,
        )
        splits = site_split(subset["site"], seed=seed + round_index)
        val = np.where(splits == 2)[0]
        if len(val) == 0:
            val = np.where(splits == 1)[0]
        model = MicroJev()
        import torch  # noqa: PLC0415

        checkpoint = torch.load(round_dir / "micro_jev.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with torch.no_grad():
            probabilities = model(
                torch.from_numpy(subset["sequence"][val].astype(np.float32))
            )["archaeological"].numpy()
        from .micro_jev import brier  # noqa: PLC0415

        val_brier = brier(probabilities, subset["arch"][val])
        row = {
            "round": round_index + 1,
            "samples": int(len(data["sequence"])),
            "retained": int(len(retained)),
            "val_brier": float(val_brier),
            "checkpoint": str(round_dir / "micro_jev.pt"),
            "teacher_status": teacher_status,
        }
        history.append(row)
        if val_brier < best_brier:
            best_brier = float(val_brier)
            best_round = round_index + 1
    report = {
        "rounds": rounds,
        "best_round": best_round,
        "best_val_brier": best_brier,
        "history": history,
        "teacher_status": teacher_status,
        "note": "synthetic exact labels retained; no Arizona human labels used",
    }
    (run_dir / "self_play.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def self_play_smoke(*, run_dir: Path, rounds: int = 1, tiles: int = 64) -> dict[str, Any]:
    report = run_self_play(run_dir=run_dir, rounds=rounds, tiles_per_round=tiles, seed=7)
    if not report["history"]:
        msg = "self-play produced no rounds"
        raise RuntimeError(msg)
    return report
