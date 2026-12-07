"""Uncertainty ranking for the next Arizona labeling round."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

import geopandas as gpd
import numpy as np

from earthmark.frontier.crops import (
    build_crop_views,
    build_naip_bands,
    crop_meta,
    projected_bounds,
)
from earthmark.frontier.instance_data import (
    INSTANCE_GSD_M,
    INSTANCE_STATS_NAME,
    SAMPLE_CROPS,
    SAMPLE_PATH,
    apply_instance_stats,
)
from earthmark.frontier.instance_eval import _predict_maps, load_model

if TYPE_CHECKING:
    from pathlib import Path

REQUIRED_BOUNDS: Final = ("west", "east", "south", "north")


def _crop_names(path: Path, columns: tuple[str, ...]) -> set[str]:
    """Read crop names from a labels file, tolerating a missing file or column."""
    if not path.is_file():
        return set()
    try:
        frame = gpd.read_file(path, layer="features", engine="pyogrio")
    except Exception:  # ruff: ignore[blind-except]
        return set()
    for column in columns:
        if column in frame.columns:
            return {str(value) for value in frame[column].dropna().unique()}
    return set()


def rank_unlabeled_crops(
    *,
    root: Path,
    model_path: Path,
    out_path: Path,
    limit: int = 20,
    max_candidates: int = 40,
    device: str | None = None,
) -> dict[str, Any]:
    """Rank annotation crops by foreground entropy and predicted instance count."""
    labels_dir = root / "data_hires" / "labels"
    known = _crop_names(labels_dir / "human.gpkg", ("crop",))
    known |= _crop_names(labels_dir / "reviewed_labels.gpkg", ("crop",))
    known |= _crop_names(root / SAMPLE_PATH, ("site_id", "crop", "feature_id"))
    known |= set(SAMPLE_CROPS)
    stats_path = root / "data/frontier/raw/arizona" / INSTANCE_STATS_NAME
    if not stats_path.is_file():
        msg = f"pinned instance stats missing: {stats_path}"
        raise FileNotFoundError(msg)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    model = load_model(model_path, device=device)
    records: list[dict[str, Any]] = []
    candidates = [
        path
        for path in sorted((root / "data_hires" / "annotation_crops").glob("*.json"))
        if path.stem not in known
    ]
    for path in candidates[:max_candidates]:
        crop = path.stem
        meta = crop_meta(root, crop)
        if not meta or any(key not in meta for key in REQUIRED_BOUNDS):
            continue
        try:
            bounds = projected_bounds(meta)
        except KeyError, TypeError, ValueError:
            continue
        width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
        if not np.isfinite(width) or width <= 0.0:
            continue
        size = max(64, round(width / INSTANCE_GSD_M))
        try:
            terrain, _ = build_crop_views(root, crop, out_px=size, fast=True)
            views = np.concatenate(
                [terrain[:6], build_naip_bands(root, crop, bounds, size=size)], axis=0
            )
            views = apply_instance_stats(views, stats)
            fg, _, _, _ = _predict_maps(model, views, device=device)
        except FileNotFoundError, ValueError:
            continue
        fg = np.nan_to_num(np.asarray(fg, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        probability = np.clip(fg, 1e-4, 1.0 - 1e-4)
        entropy = float(
            -(
                probability * np.log(probability) + (1.0 - probability) * np.log(1.0 - probability)
            ).mean()
        )
        peak_count = int((fg >= 0.5).sum())
        records.append(
            {
                "crop": crop,
                "entropy": entropy,
                "fg_pixels": peak_count,
                "fov_m": float(width),
                "score": entropy + 0.001 * peak_count,
            }
        )
    records.sort(key=lambda row: (-row["score"], row["crop"]))
    payload = {
        "model": str(model_path),
        "known_crops": sorted(known),
        "ranked": records[:limit],
        "all": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
