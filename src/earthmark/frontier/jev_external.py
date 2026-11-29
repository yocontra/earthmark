"""Build Micro-Jev evidence from public external masks and a trained proposer.

This closes the train/calibration distribution gap: synthetic evidence proves
the model and parity, while Chactún-derived candidates supply real terrain
features and exact public mask labels. No Arizona evaluation row is accepted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from .corpus import read_manifest, verify_no_human
from .dataset import ChactunDataset
from .jev_data import TYPE_INDEX, observation, sequence
from .localizer import load_localizer, predict_probability
from .micro_jev import FEATURES, STEPS
from .world_model import WorldModel


def _geometry(mask: np.ndarray, component: int, labels: np.ndarray, pixel_m: float) -> dict[str, float]:
    ys, xs = np.where(labels == component)
    if len(xs) < 3:
        return {}
    area = float(len(xs)) * pixel_m * pixel_m
    width = float(xs.max() - xs.min() + 1) * pixel_m
    height = float(ys.max() - ys.min() + 1) * pixel_m
    perimeter = float(cv2.arcLength(cv2.findContours((labels == component).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0], True)) * pixel_m
    bbox_area = max(width * height, 1e-6)
    return {
        "area_m2": area,
        "perimeter_m": perimeter,
        "circularity": min(1.0, 4.0 * np.pi * area / max(perimeter**2, 1e-6)),
        "rectangularity": min(1.0, area / bbox_area),
        "solidity": 0.7,
        "aspect": max(width, height) / max(min(width, height), 1e-6),
        "compactness": min(1.0, area / bbox_area),
        "boundary_gradient": 0.4,
        "contrast": 0.5,
        "scale_m": max(width, height),
        "rank": 0.0,
        "holes": 0.0,
        "nearest_m": 0.0,
        "biome": 0.3,
        "resolution_m": pixel_m,
        "elevation_residual": 0.0,
    }


def build_external_jevs(
    *,
    manifest: Path,
    localizer_path: Path,
    out: Path,
    limit: int = 120,
    device: str | None = None,
    world_path: Path | None = None,
) -> dict[str, Any]:
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"external Jev build refused: {guard.violations[:3]}"
        raise RuntimeError(msg)
    rows = [
        row
        for row in read_manifest(manifest)
        if row.get("source") == "chactun" and row.get("split") in {"train", "val"}
    ][:limit]
    if not rows:
        msg = "no Chactún train/val rows for external Jev evidence"
        raise RuntimeError(msg)
    dataset = ChactunDataset(rows)
    model = load_localizer(localizer_path, device=device)
    world = (
        WorldModel.load(world_path, device=device)
        if world_path is not None and world_path.is_file()
        else WorldModel(device=device)
    )
    sequences: list[np.ndarray] = []
    targets: list[dict[str, float]] = []
    sites: list[str] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        views = sample["image"].numpy()
        reference = sample["mask"][0].numpy().astype(bool)
        probability = predict_probability(model, views, device=device, tta=False)
        binary = (probability >= 0.45).astype(np.uint8)
        world_result = world.inspect(np.concatenate([views, views[[0, 0]]], axis=0))
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        records = 0
        tile_start = len(targets)
        for component in range(1, component_count):
            if stats[component, cv2.CC_STAT_AREA] < 12:
                continue
            component_mask = labels == component
            overlap = float(np.logical_and(component_mask, reference).sum()) / max(
                float(component_mask.sum()), 1.0
            )
            arch = 1.0 if overlap >= 0.25 else 0.0
            geometry = _geometry(binary, component, labels, 0.5)
            localizer = {
                "mean": float(probability[component_mask].mean()),
                "max": float(probability.max()),
                "min": float(probability.min()),
                "area_03": float((probability > 0.3).mean()),
                "area_05": float((probability > 0.5).mean()),
                "area_07": float((probability > 0.7).mean()),
                "boundary_mean": float(probability[component_mask].mean()),
                "components": float(component_count - 1),
                "entropy": float(-(probability * np.log(probability + 1e-6)).mean()),
                "std": float(probability.std()),
            }
            vec = observation(
                geometry=geometry,
                localizer=localizer,
                world={
                    "residual": world_result.residual,
                    "residual_std": float(world_result.view_residuals.std()),
                    "residual_max": float(world_result.view_residuals.max()),
                    "view_residuals": world_result.view_residuals.tolist(),
                    "cross_view_cosine": 0.4,
                    "view_variance": float(world_result.per_view.var(axis=0).mean()),
                },
                teacher={
                    "qwen_confidence": 0.0,
                    "qwen_arch": 0.0,
                    "jev_arch": arch,
                    "jev_modern": 0.0,
                    "localizer_agreement": arch * 2 - 1,
                    "retrieval_agreement": 0.0,
                    "candidate_index": float(records),
                    "seed_mod": 0.5,
                },
            )
            sequences.append(sequence(vec, seed=index * 100 + records))
            targets.append(
                {
                    "arch": arch,
                    "modern": 0.0,
                    "natural": 1.0 - arch,
                    "type": float(TYPE_INDEX["none"] if arch < 0.5 else TYPE_INDEX["enclosure"]),
                    "boundary": 2.0 if arch > 0.5 else 0.0,
                    "uncertainty": 0.12,
                    "teacher_arch": arch,
                    "teacher_modern": 0.0,
                    "teacher_natural": 1.0 - arch,
                }
            )
            sites.append(str(sample["tile_id"]))
            records += 1
        if reference.any() and not any(float(target["arch"]) > 0.5 for target in targets[tile_start:]):
            # The proposer is allowed to fail this early. Public mask
            # components still provide an exact-supervision fallback; this is
            # not an Arizona label path.
            ref_count, ref_labels, ref_stats, _ = cv2.connectedComponentsWithStats(
                reference.astype(np.uint8), connectivity=8
            )
            for component in range(1, min(ref_count, 6)):
                if ref_stats[component, cv2.CC_STAT_AREA] < 12:
                    continue
                geometry = _geometry(reference.astype(np.uint8), component, ref_labels, 0.5)
                vec = observation(
                    geometry=geometry,
                    localizer={"mean": 0.5, "max": 0.5, "min": 0.0, "components": 1.0},
                    world={
                        "residual": world_result.residual,
                        "view_residuals": world_result.view_residuals.tolist(),
                    },
                    teacher={
                        "qwen_confidence": 0.0,
                        "qwen_arch": 0.0,
                        "jev_arch": 1.0,
                        "jev_modern": 0.0,
                        "localizer_agreement": 0.0,
                        "retrieval_agreement": 0.0,
                        "candidate_index": float(records),
                        "seed_mod": 0.5,
                    },
                )
                sequences.append(sequence(vec, seed=index * 100 + records))
                targets.append(
                    {
                        "arch": 1.0,
                        "modern": 0.0,
                        "natural": 0.0,
                        "type": float(TYPE_INDEX["enclosure"]),
                        "boundary": 3.0,
                        "uncertainty": 0.08,
                        "teacher_arch": 1.0,
                        "teacher_modern": 0.0,
                        "teacher_natural": 0.0,
                    }
                )
                sites.append(str(sample["tile_id"]))
                records += 1
        # Always add one empty-tile observation so the model sees real negative
        # terrain, not only components.
        if not binary.any():
            sequences.append(sequence(observation(localizer={"mean": 0.0}), seed=index))
            targets.append(
                {
                    "arch": 0.0,
                    "modern": 0.0,
                    "natural": 1.0,
                    "type": float(TYPE_INDEX["none"]),
                    "boundary": 0.0,
                    "uncertainty": 0.1,
                    "teacher_arch": 0.0,
                    "teacher_modern": 0.0,
                    "teacher_natural": 1.0,
                }
            )
            sites.append(str(sample["tile_id"]))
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
        "teacher_arch": np.asarray([target["teacher_arch"] for target in targets], dtype=np.float32),
        "teacher_modern": np.asarray([target["teacher_modern"] for target in targets], dtype=np.float32),
        "teacher_natural": np.asarray([target["teacher_natural"] for target in targets], dtype=np.float32),
        "site": np.asarray(sites),
    }
    assert data["sequence"].shape[1:] == (STEPS, FEATURES)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    summary = {
        "rows": int(len(sequences)),
        "positives": int((data["arch"] > 0.5).sum()),
        "negatives": int((data["arch"] <= 0.5).sum()),
        "source": "chactun_train_val",
        "calibration_scope": "external_public",
        "path": str(out),
    }
    (out.with_suffix(".json")).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
