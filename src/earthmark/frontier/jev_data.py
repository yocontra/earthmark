"""Feature construction and typed targets for Micro-Jev."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import TYPE_NAMES
from .corpus import read_manifest, verify_no_human
from .micro_jev import FEATURES, STEPS, FeatureSpec

FEATURE_GROUPS: tuple[tuple[str, int], ...] = (
    ("geometry", 16),
    ("localizer", 16),
    ("world_model", 16),
    ("retrieval", 8),
    ("teacher", 8),
)
TYPE_INDEX = {name: index for index, name in enumerate(TYPE_NAMES)}


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _norm(value: float, low: float, high: float) -> float:
    span = max(high - low, 1e-6)
    return _clip((float(value) - low) / span * 2.0 - 1.0)


def geometry_features(values: dict[str, Any]) -> list[float]:
    return [
        _norm(values.get("area_m2", 0.0), 0.0, 50_000.0),
        _norm(values.get("perimeter_m", 0.0), 0.0, 2_000.0),
        _norm(values.get("circularity", 0.0), 0.0, 1.0),
        _norm(values.get("rectangularity", 0.0), 0.0, 1.0),
        _norm(values.get("solidity", 0.0), 0.0, 1.0),
        _norm(values.get("aspect", 1.0), 1.0, 12.0),
        _norm(values.get("compactness", 0.0), 0.0, 1.0),
        _norm(values.get("boundary_gradient", 0.0), 0.0, 1.0),
        _norm(values.get("contrast", 0.0), 0.0, 1.0),
        _norm(values.get("scale_m", 0.0), 0.0, 512.0),
        _norm(values.get("rank", 0.0), 0.0, 50.0),
        _norm(values.get("holes", 0.0), 0.0, 20.0),
        _norm(values.get("nearest_m", 0.0), 0.0, 512.0),
        _norm(values.get("biome", 0.0), 0.0, 1.0),
        _norm(values.get("resolution_m", 0.5), 0.05, 2.0),
        _norm(values.get("elevation_residual", 0.0), -3.0, 3.0),
    ]


def localizer_features(values: dict[str, Any]) -> list[float]:
    base = [
        _norm(values.get("mean", 0.0), 0.0, 1.0),
        _norm(values.get("max", 0.0), 0.0, 1.0),
        _norm(values.get("min", 0.0), 0.0, 1.0),
        _norm(values.get("area_03", 0.0), 0.0, 1.0),
        _norm(values.get("area_05", 0.0), 0.0, 1.0),
        _norm(values.get("area_07", 0.0), 0.0, 1.0),
        _norm(values.get("boundary_mean", 0.0), 0.0, 1.0),
        _norm(values.get("components", 1.0), 0.0, 30.0),
        _norm(values.get("entropy", 0.0), 0.0, 8.0),
        _norm(values.get("std", 0.0), 0.0, 1.0),
    ]
    while len(base) < 16:
        base.append(0.0)
    return base


def world_features(values: dict[str, Any]) -> list[float]:
    residuals = list(values.get("view_residuals", []))[:8]
    base = [
        _norm(values.get("residual", 0.0), 0.0, 80.0),
        _norm(values.get("residual_std", 0.0), 0.0, 40.0),
        _norm(values.get("residual_max", 0.0), 0.0, 100.0),
        _norm(values.get("cross_view_cosine", 0.0), -1.0, 1.0),
        _norm(values.get("view_variance", 0.0), 0.0, 1.0),
        _norm(values.get("scale_025_residual", 0.0), 0.0, 100.0),
        _norm(values.get("scale_05_residual", 0.0), 0.0, 100.0),
        _norm(values.get("scale_10_residual", 0.0), 0.0, 100.0),
    ]
    base.extend(_norm(value, 0.0, 100.0) for value in residuals)
    while len(base) < 16:
        base.append(0.0)
    return base[:16]


def retrieval_features(values: dict[str, Any]) -> list[float]:
    return [
        _norm(values.get("top1_pos", 0.0), -1.0, 1.0),
        _norm(values.get("top1_neg", 0.0), -1.0, 1.0),
        _norm(values.get("top5_pos", 0.0), -1.0, 1.0),
        _norm(values.get("top5_neg", 0.0), -1.0, 1.0),
        _norm(values.get("margin", 0.0), -2.0, 2.0),
        _norm(values.get("rank", 0.0), 0.0, 50.0),
        _norm(values.get("pos_count", 0.0), 0.0, 10.0),
        _norm(values.get("neg_count", 0.0), 0.0, 10.0),
    ]


def teacher_features(values: dict[str, Any]) -> list[float]:
    return [
        _norm(values.get("qwen_confidence", 0.0), 0.0, 1.0),
        _norm(values.get("qwen_arch", 0.0), 0.0, 1.0),
        _norm(values.get("jev_arch", 0.0), 0.0, 1.0),
        _norm(values.get("jev_modern", 0.0), 0.0, 1.0),
        _norm(values.get("localizer_agreement", 0.0), -1.0, 1.0),
        _norm(values.get("retrieval_agreement", 0.0), -1.0, 1.0),
        _norm(values.get("candidate_index", 0.0), 0.0, 100.0),
        _norm(values.get("seed_mod", 0.0), 0.0, 1.0),
    ]


def observation(
    *,
    geometry: dict[str, Any] | None = None,
    localizer: dict[str, Any] | None = None,
    world: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    teacher: dict[str, Any] | None = None,
) -> np.ndarray:
    vector = np.asarray(
        geometry_features(geometry or {})
        + localizer_features(localizer or {})
        + world_features(world or {})
        + retrieval_features(retrieval or {})
        + teacher_features(teacher or {}),
        dtype=np.float32,
    )
    if vector.shape != (FEATURES,):
        msg = f"feature vector shape {vector.shape} != ({FEATURES},)"
        raise ValueError(msg)
    return np.clip(vector, -1.0, 1.0)


def sequence(observation_vector: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Four recurrent observations with deterministic small perturbations."""
    rng = np.random.default_rng(seed)
    out = np.repeat(observation_vector[None, :], STEPS, axis=0).astype(np.float32)
    out += rng.normal(0.0, 0.015, size=out.shape).astype(np.float32)
    out[[1, 2]] *= np.asarray([0.97, 1.03], dtype=np.float32)[:, None]
    return np.clip(out, -1.0, 1.0)


def synthetic_evidence(seed: int, label: int | None = None) -> dict[str, Any]:
    """Generate evidence with known typed targets for smoke/training tests."""
    rng = np.random.default_rng(seed + 10_007)
    roll = rng.random()
    if roll < 0.70:
        category = "positive"
        primitive = str(rng.choice(["ring", "compound", "room_block", "mound", "linear", "hydrology"]))
    elif roll < 0.90:
        category = "hard_negative"
        primitive = str(rng.choice(["pad", "road", "parking", "tank", "quarry", "lava", "tree_throw", "pipeline"]))
    else:
        category = "empty"
        primitive = "none"
    if label is None:
        label = 0 if category == "empty" else 1
    positive = category == "positive"
    hard_negative = category == "hard_negative"
    empty = category == "empty"
    if label == 1 and positive:
        arch, modern, natural = 1.0, 0.0, 0.0
        type_name = primitive if primitive in TYPE_INDEX else "enclosure"
        boundary = 3
        uncertainty = float(rng.uniform(0.02, 0.12))
    elif label == 1 and hard_negative:
        arch, modern, natural = 0.0, 1.0, 0.0
        type_name = "none"
        boundary = 1
        uncertainty = float(rng.uniform(0.04, 0.18))
    else:
        arch, modern, natural = 0.0, 0.0, 1.0
        type_name = "none"
        boundary = 0
        uncertainty = float(rng.uniform(0.03, 0.20))

    strength = 0.72 if arch > 0.5 else 0.18
    geometry = {
        "area_m2": float(rng.uniform(300, 6000)) if positive else float(rng.uniform(5, 900)),
        "perimeter_m": float(rng.uniform(50, 700)),
        "circularity": float(rng.uniform(0.3, 0.95)) if positive else float(rng.uniform(0.0, 0.5)),
        "rectangularity": float(rng.uniform(0.35, 0.98)),
        "solidity": float(rng.uniform(0.4, 0.98)),
        "aspect": float(rng.uniform(1.0, 5.0)),
        "compactness": float(rng.uniform(0.3, 0.95)),
        "boundary_gradient": float(rng.uniform(0.3, 0.95)) if positive else float(rng.uniform(0.0, 0.4)),
        "contrast": strength + float(rng.normal(0, 0.08)),
        "scale_m": float(rng.uniform(10, 250)),
        "rank": float(rng.integers(0, 30)),
        "holes": float(rng.integers(0, 4)),
        "nearest_m": float(rng.uniform(10, 400)),
        "biome": float(rng.random()),
        "resolution_m": 0.5,
        "elevation_residual": float(rng.normal(0, 0.4)),
    }
    localizer = {
        "mean": float(np.clip(strength + rng.normal(0, 0.06), 0, 1)),
        "max": float(np.clip(strength + 0.18 + rng.normal(0, 0.05), 0, 1)),
        "min": float(np.clip(rng.random() * 0.25, 0, 1)),
        "area_03": float(np.clip(strength * rng.uniform(0.6, 1.1), 0, 1)),
        "area_05": float(np.clip(strength * rng.uniform(0.3, 0.8), 0, 1)),
        "area_07": float(np.clip(strength * rng.uniform(0.1, 0.4), 0, 1)),
        "boundary_mean": float(np.clip(strength * rng.uniform(0.5, 1.0), 0, 1)),
        "components": float(rng.integers(1, 8)),
        "entropy": float(rng.uniform(1, 5)),
        "std": float(rng.uniform(0.05, 0.3)),
    }
    world = {
        "residual": 20.0 + 12.0 * strength + float(rng.normal(0, 1.5)),
        "residual_std": 4.0 + 2.0 * strength,
        "residual_max": 35.0 + 20.0 * strength,
        "cross_view_cosine": float(0.2 + 0.6 * strength),
        "view_variance": float(0.1 + 0.3 * strength),
        "scale_025_residual": 20.0 + 10.0 * strength,
        "scale_05_residual": 25.0 + 10.0 * strength,
        "scale_10_residual": 18.0 + 10.0 * strength,
        "view_residuals": (np.linspace(10, 30, 8) * (0.6 + strength)).tolist(),
    }
    retrieval = {
        "top1_pos": 0.3 + 0.5 * strength,
        "top1_neg": 0.2 + 0.1 * (1 - strength),
        "top5_pos": 0.25 + 0.4 * strength,
        "top5_neg": 0.15 + 0.1 * (1 - strength),
        "margin": 0.1 + 0.35 * strength,
        "rank": float(rng.integers(0, 20)),
        "pos_count": float(rng.integers(0, 5)),
        "neg_count": float(rng.integers(0, 5)),
    }
    teacher = {
        "qwen_confidence": 0.55 + 0.3 * strength,
        "qwen_arch": arch * 0.9 + 0.05,
        "jev_arch": float(np.clip(arch * 0.9 + rng.normal(0, 0.03), 0, 1)),
        "jev_modern": float(np.clip(modern * 0.9 + rng.normal(0, 0.03), 0, 1)),
        "localizer_agreement": strength * 2 - 1,
        "retrieval_agreement": strength * 2 - 1,
        "candidate_index": float(rng.integers(0, 50)),
        "seed_mod": (seed % 100) / 100.0,
    }
    vector = observation(
        geometry=geometry,
        localizer=localizer,
        world=world,
        retrieval=retrieval,
        teacher=teacher,
    )
    return {
        "sequence": sequence(vector, seed=seed),
        "arch": arch,
        "modern": modern,
        "natural": natural,
        "type": TYPE_INDEX[type_name],
        "boundary": boundary,
        "uncertainty": uncertainty,
        "teacher_arch": float(np.clip(arch * 0.88 + rng.normal(0, 0.07), 0, 1)),
        "teacher_modern": float(np.clip(modern * 0.88 + rng.normal(0, 0.07), 0, 1)),
        "teacher_natural": float(np.clip(natural * 0.88 + rng.normal(0, 0.07), 0, 1)),
        "site": f"synthetic_{seed // 32}",
        "tile_id": f"synthetic_{seed}",
    }


def build_synthetic_jevs(count: int = 4096, *, seed: int = 1) -> dict[str, np.ndarray]:
    records = [synthetic_evidence(seed + index) for index in range(count)]
    keys = (
        "sequence",
        "arch",
        "modern",
        "natural",
        "type",
        "boundary",
        "uncertainty",
        "teacher_arch",
        "teacher_modern",
        "teacher_natural",
    )
    out: dict[str, np.ndarray] = {
        key: np.stack([record[key] for record in records]) for key in keys
    }
    out["site"] = np.asarray([record["site"] for record in records])
    out["tile_id"] = np.asarray([record["tile_id"] for record in records])
    return out


def build_jev_dataset(
    *,
    run_dir: Path,
    manifest: Path | None,
    count: int = 4096,
    seed: int = 1,
) -> dict[str, Any]:
    """Persist deterministic evidence and reject any human-derived manifest."""
    if manifest is not None:
        report = verify_no_human(manifest)
        if not report.ok:
            msg = f"manifest failed no-human guard: {report.violations[:3]}"
            raise RuntimeError(msg)
    data = build_synthetic_jevs(count, seed=seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "jev_dataset.npz", **data)
    FeatureSpec.default().save(run_dir / "jev_feature_spec.json")
    summary = {
        "rows": int(len(data["sequence"])),
        "shape": list(data["sequence"].shape),
        "positives": int((data["arch"] > 0.5).sum()),
        "modern": int((data["modern"] > 0.5).sum()),
        "natural": int((data["natural"] > 0.5).sum()),
        "seed": seed,
        "manifest": str(manifest) if manifest else "",
    }
    (run_dir / "jev_dataset.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def load_jev_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def site_split(sites: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Return family/site-disjoint split labels train/cal/val/test."""
    unique = sorted(set(str(site) for site in sites))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    mapping: dict[str, int] = {}
    if len(unique) < 4:
        for index, site in enumerate(unique):
            mapping[site] = min(index, 3)
    else:
        for index, site in enumerate(unique):
            fraction = index / max(len(unique), 1)
            mapping[site] = (
                0 if fraction < 0.70 else 1 if fraction < 0.82 else 2 if fraction < 0.92 else 3
            )
    return np.asarray([mapping[str(site)] for site in sites], dtype=np.int8)


def site_hash(site: str, salt: str = "") -> str:
    return hashlib.sha256((salt + site).encode()).hexdigest()[:16]


def merge_jev_datasets(paths: list[Path], out: Path) -> dict[str, Any]:
    """Merge synthetic and real-feature evidence without changing labels.

    Site prefixes are made unique so a site-disjoint split remains meaningful.
    """
    parts = [load_jev_dataset(path) for path in paths]
    keys = (
        "sequence",
        "arch",
        "modern",
        "natural",
        "type",
        "boundary",
        "uncertainty",
        "teacher_arch",
        "teacher_modern",
        "teacher_natural",
    )
    merged: dict[str, np.ndarray] = {}
    for key in keys:
        merged[key] = np.concatenate([part[key] for part in parts], axis=0)
    merged["site"] = np.concatenate(
        [
            np.asarray([f"{path.stem}_{site}" for site in part["site"]])
            for path, part in zip(paths, parts, strict=True)
        ]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **merged)
    summary = {
        "rows": int(len(merged["sequence"])),
        "positives": int((merged["arch"] > 0.5).sum()),
        "sources": [str(path) for path in paths],
        "path": str(out),
    }
    (out.with_suffix(".json")).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
