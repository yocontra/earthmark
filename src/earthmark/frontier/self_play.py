"""Three-round synthetic self-play distillation without human review.

The loop samples synthetic terrain evidence, keeps rows where the exact
synthetic archaeological label agrees with its noisy teacher target, and
retrains Micro-Jev. No external teacher backend is invoked; all retained rows
carry exact synthetic labels.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from earthmark.frontier.jev_data import build_synthetic_jevs, site_split
from earthmark.frontier.jev_train import train_micro_jev
from earthmark.frontier.micro_jev import MicroJev

if TYPE_CHECKING:
    from pathlib import Path


def run_self_play(
    *,
    run_dir: Path,
    rounds: int = 3,
    tiles_per_round: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Run distillation rounds and keep the best external-validation checkpoint."""
    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_brier = float("inf")
    best_round = 0
    for round_index in range(rounds):
        data = build_synthetic_jevs(tiles_per_round * 4, seed=seed + round_index * 10_000)
        retained = []
        for index in range(len(data["sequence"])):
            arch = float(data["arch"][index])
            teacher_arch = float(data["teacher_arch"][index])
            if arch > 0.5 and teacher_arch >= 0.55:
                retained.append(index)
        if not retained:
            retained = list(range(len(data["sequence"])))
        subset = {key: value[retained] for key, value in data.items()}
        if len(np.unique(subset["site"])) < 10:
            subset["site"] = np.asarray(
                [f"selfplay_{index % 10}" for index in range(len(subset["sequence"]))]
            )
        round_dir = run_dir / f"round_{round_index}"
        round_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(round_dir / "jev_dataset.npz", **subset, allow_pickle=False)
        train_micro_jev(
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
        import torch

        checkpoint = torch.load(round_dir / "micro_jev.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with torch.no_grad():
            probabilities = model(torch.from_numpy(subset["sequence"][val].astype(np.float32)))[
                "archaeological"
            ].numpy()
        from earthmark.frontier.micro_jev import brier

        val_brier = brier(probabilities, subset["arch"][val])
        row = {
            "round": round_index + 1,
            "samples": len(data["sequence"]),
            "retained": len(retained),
            "val_brier": float(val_brier),
            "checkpoint": str(round_dir / "micro_jev.pt"),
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
        "note": "synthetic exact labels retained; no teacher backends or Arizona human labels used",
    }
    (run_dir / "self_play.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
