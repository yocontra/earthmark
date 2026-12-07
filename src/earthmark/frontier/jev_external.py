"""Build Micro-Jev evidence from public Chactún candidates and exact masks.

The proposer, SAM/morphology merging, world model, and optional Qwen teacher
are the same components used by inference. No Arizona row is accepted.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from earthmark.frontier.agent import QwenVerifier, candidate_montage
from earthmark.frontier.config import TYPE_NAMES
from earthmark.frontier.corpus import read_manifest, verify_no_human
from earthmark.frontier.dataset import ChactunLocalizerDataset
from earthmark.frontier.jev_data import sequence
from earthmark.frontier.localizer import load_localizer, predict_probability
from earthmark.frontier.micro_jev import FEATURES, STEPS
from earthmark.frontier.proposals import (
    candidate_features,
    localizer_candidates,
    merge_candidates,
    morphology_candidates,
)
from earthmark.frontier.world_model import WorldModel

if TYPE_CHECKING:
    from pathlib import Path

TYPE_LOOKUP = {name: index for index, name in enumerate(TYPE_NAMES)}


def _as_eight(views: np.ndarray) -> np.ndarray:
    array = np.asarray(views, dtype=np.float32)
    if array.shape[0] >= 8:
        return array[:8]
    if array.shape[0] == 6:
        return np.concatenate([array, array[[0, 1]]], axis=0)
    return np.concatenate(
        [array, np.zeros((8 - array.shape[0], *array.shape[1:]), dtype=np.float32)], axis=0
    )


def _threshold(localizer_path: Path) -> float:
    sibling = localizer_path.parent / "localizer_threshold.json"
    if sibling.is_file():
        try:
            return float(json.loads(sibling.read_text(encoding="utf-8"))["threshold"])
        except KeyError, TypeError, ValueError, OSError:
            return 0.45
    return 0.45


def _sample_rows(
    *,
    manifest: Path,
    limit: int,
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in read_manifest(manifest)
        if row.get("source") == "chactun" and row.get("split") in {"train", "val"}
    ][:limit]
    if not rows:
        msg = "no Chactún train/val rows for external Jev evidence"
        raise RuntimeError(msg)
    return rows


def build_external_jevs(
    *,
    manifest: Path,
    localizer_path: Path,
    out: Path,
    limit: int = 120,
    device: str | None = None,
    world_path: Path | None = None,
    use_qwen: bool = True,
    qwen_limit: int = 500,
) -> dict[str, Any]:
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"external Jev build refused: {guard.violations[:3]}"
        raise RuntimeError(msg)
    rows = _sample_rows(manifest=manifest, limit=limit)
    dataset = ChactunLocalizerDataset(rows)
    model = load_localizer(localizer_path, device=device)
    world = (
        WorldModel.load(world_path, device=device)
        if world_path is not None and world_path.is_file()
        else WorldModel(device=device)
    )
    qwen = (
        QwenVerifier(cache_path=out.parent / "qwen_cache.json", backend="auto")
        if use_qwen
        else None
    )
    threshold = _threshold(localizer_path)
    sequences: list[np.ndarray] = []
    targets: list[dict[str, float]] = []
    sites: list[str] = []
    qwen_used = 0
    qwen_skipped = 0
    qwen_failures = 0
    candidate_total = 0
    for tile_index in range(len(dataset)):
        sample = dataset[tile_index]
        views = sample["image"].numpy()
        reference = sample["mask"][0].numpy().astype(bool)
        probability = predict_probability(model, views, device=device, tta=True)
        candidates = merge_candidates(
            [
                localizer_candidates(probability, threshold=threshold, resolution_m=0.5),
                morphology_candidates(_as_eight(views), resolution_m=0.5),
            ]
        )
        if reference.any() and not any(
            float(
                np.logical_and(candidate.mask > 0, reference).sum()
                / max(float(np.logical_or(candidate.mask > 0, reference).sum()), 1.0)
            )
            >= 0.30
            for candidate in candidates
        ):
            # Public exact mask components keep positive evidence in the
            # training distribution when the early proposer misses a tile.
            # This is Chactún supervision, never an Arizona label.
            fallback = localizer_candidates(
                reference.astype(np.float32), threshold=0.5, resolution_m=0.5
            )
            candidates = merge_candidates([candidates, fallback])
        world_result = world.inspect(_as_eight(views))
        candidates.sort(key=lambda item: (-item.score, -item.area_m2))
        for candidate_index, candidate in enumerate(candidates):
            candidate_total += 1
            iou = float(np.logical_and(candidate.mask > 0, reference).sum()) / max(
                float(np.logical_or(candidate.mask > 0, reference).sum()), 1.0
            )
            arch = 1.0 if iou >= 0.30 else 0.0
            verdict = None
            if qwen is not None and qwen_used < qwen_limit and candidate_index < 8:
                try:
                    verdict = qwen.verify(candidate_montage(views, candidate.polygon))
                    qwen_used += 1
                except Exception:  # ruff: ignore[blind-except]
                    qwen_failures += 1
                    verdict = None
            elif qwen is not None:
                qwen_skipped += 1
            features = candidate_features(
                candidate,
                probability,
                world=world_result,
                qwen=verdict,
            )
            sequences.append(sequence(features, seed=tile_index * 100 + candidate_index))
            sites.append(str(sample["tile_id"]))
            teacher_arch = float(verdict.probability) if verdict is not None else arch
            targets.append(
                {
                    "arch": arch,
                    "modern": 0.0,
                    "natural": 1.0 - arch,
                    "type": float(TYPE_LOOKUP["enclosure"] if arch > 0.5 else TYPE_LOOKUP["none"]),
                    "boundary": 3.0 if arch > 0.5 else 0.0,
                    "uncertainty": 0.12 if verdict is None else 0.08,
                    "teacher_arch": teacher_arch,
                    "teacher_modern": 0.0,
                    "teacher_natural": 1.0 - teacher_arch,
                }
            )
    if not sequences:
        msg = "external Jev evidence production yielded no candidates"
        raise RuntimeError(msg)
    data = {
        "sequence": np.stack(sequences).astype(np.float32),
        "arch": np.asarray([target["arch"] for target in targets], dtype=np.float32),
        "modern": np.asarray([target["modern"] for target in targets], dtype=np.float32),
        "natural": np.asarray([target["natural"] for target in targets], dtype=np.float32),
        "type": np.asarray([target["type"] for target in targets], dtype=np.int64),
        "boundary": np.asarray([target["boundary"] for target in targets], dtype=np.int64),
        "uncertainty": np.asarray([target["uncertainty"] for target in targets], dtype=np.float32),
        "teacher_arch": np.asarray(
            [target["teacher_arch"] for target in targets], dtype=np.float32
        ),
        "teacher_modern": np.asarray(
            [target["teacher_modern"] for target in targets], dtype=np.float32
        ),
        "teacher_natural": np.asarray(
            [target["teacher_natural"] for target in targets], dtype=np.float32
        ),
        "site": np.asarray(sites),
    }
    assert data["sequence"].shape[1:] == (STEPS, FEATURES)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data, allow_pickle=False)
    summary = {
        "rows": len(sequences),
        "positives": int((data["arch"] > 0.5).sum()),
        "negatives": int((data["arch"] <= 0.5).sum()),
        "tiles": len(dataset),
        "candidates": int(candidate_total),
        "source": "chactun_train_val",
        "calibration_scope": "external_public",
        "qwen_used": int(qwen_used),
        "qwen_skipped": int(qwen_skipped),
        "qwen_failures": int(qwen_failures),
        "qwen_backend": "requested" if qwen is not None else "disabled",
        "path": str(out),
    }
    (out.with_suffix(".json")).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
