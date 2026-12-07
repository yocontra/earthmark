#!/usr/bin/env python
"""Score saved site candidates with cheap archaeological-plausibility features.

The learned fg score fires on natural terrain in blind spots. These features are
computed from the saved candidate box and the public crop image only; no model
inference. Known archaeological labels are positives, visually reviewed blind
spots are negatives. The output is a ranking aid, not a site classifier.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POSITIVE_SOURCES = {"sample", "heldout", "human", "reviewed"}
MODERN_CROPS = {
    "heldout_01",  # Bullhead City commercial strip
    "heldout_23",  # Fry Pioneer Cemetery
    "heldout_24",  # Phoenix Homesteads historic district
    "heldout_06",  # Tubac Presidio / modern town
    "heldout_22",  # Initial Point monument
    "heldout_11",  # Painted Rocks historic site
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _features(row: dict[str, Any]) -> dict[str, float]:
    return cast("dict[str, float]", row["features"])


def _patch_features(image: np.ndarray, bbox: np.ndarray) -> dict[str, float]:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = [round(value) for value in bbox]
    margin = max(4, round(0.08 * max(x1 - x0, y1 - y0)))
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(width, x1 + margin), min(height, y1 + margin)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return {}
    rgb = patch.astype(np.float32) / 255.0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 40, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=18, minLineLength=12, maxLineGap=3)
    line_count = 0
    line_length = 0.0
    orient = np.zeros(12, dtype=np.float64)
    orthogonal = 0
    max_line = 0.0
    if lines is not None:
        for x_start, y_start, x_end, y_end in np.asarray(lines).reshape(-1, 4):
            length = float(math.hypot(x_end - x_start, y_end - y_start))
            line_count += 1
            line_length += length
            max_line = max(max_line, length)
            angle = math.degrees(math.atan2(y_end - y_start, x_end - x_start)) % 180.0
            orient[min(11, int(angle // 15.0))] += 1
            if min(angle % 90.0, 90.0 - angle % 90.0) <= 12.0:
                orthogonal += 1
    orient_sum = float(orient.sum())
    entropy = 0.0
    if orient_sum:
        probabilities = orient[orient > 0] / orient_sum
        entropy = float(-(probabilities * np.log2(probabilities)).sum() / math.log2(12))
    exg = 2.0 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    brightness = hsv[:, :, 2].astype(np.float32) / 255.0
    return {
        "brightness_mean": float(brightness.mean()),
        "brightness_std": float(brightness.std()),
        "saturation_mean": float(saturation.mean()),
        "saturation_std": float(saturation.std()),
        "exg_mean": float(exg.mean()),
        "green_fraction": float((exg > 0.04).mean()),
        "bright_neutral_fraction": float(((brightness > 0.55) & (saturation < 0.12)).mean()),
        "edge_density": float((edges > 0).mean()),
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "line_count": float(line_count),
        "line_length": float(line_length),
        "line_density": float(line_length / max(1, patch.shape[0] * patch.shape[1])),
        "line_max": float(max_line),
        "line_orientation_entropy": entropy,
        "line_orthogonal_fraction": float(orthogonal / max(1, line_count)),
    }


def _terrain_for_crop(crop: str, size: int, cache: dict[str, np.ndarray]) -> np.ndarray | None:
    if crop in cache:
        return cache[crop]
    try:
        import sys

        sys.path.insert(0, str(ROOT / "src"))
        from earthmark.frontier.crops import build_crop_views

        terrain, _ = build_crop_views(ROOT, crop, out_px=size, fast=True)
        cache[crop] = np.asarray(terrain, dtype=np.float32)
        return cache[crop]
    except FileNotFoundError, ValueError, ImportError:
        return None


def _candidate_features(
    row: dict[str, Any],
    image_cache: dict[str, np.ndarray],
    terrain_cache: dict[str, np.ndarray],
    *,
    terrain_features: bool,
) -> dict[str, float]:
    crop = str(row["crop"])
    image = image_cache.get(crop)
    if image is None:
        path = ROOT / "data_hires" / "annotation_crops" / f"{crop}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return {}
        image_cache[crop] = image
    image_size = float(row.get("image_size", 1024))
    scale = image.shape[0] / image_size
    bbox = np.asarray(row["bbox_px"], dtype=np.float64) * scale
    features = _patch_features(image, bbox)
    x0, y0, x1, y1 = [float(value) for value in row["bbox_px"]]
    terrain = _terrain_for_crop(crop, int(image_size), terrain_cache) if terrain_features else None
    if terrain is not None and terrain.shape[-1] == int(image_size):
        sx0, sy0, sx1, sy1 = [round(value) for value in row["bbox_px"]]
        sx0, sy0 = max(0, sx0), max(0, sy0)
        sx1, sy1 = min(terrain.shape[-1], sx1), min(terrain.shape[-2], sy1)
        if sx1 > sx0 and sy1 > sy0:
            for label, index in (("slope", 4), ("lrm", 1), ("svf", 2), ("openness", 3)):
                patch = terrain[index, sy0:sy1, sx0:sx1]
                finite = patch[np.isfinite(patch)]
                features[f"{label}_mean"] = float(finite.mean()) if finite.size else 0.0
                features[f"{label}_std"] = float(finite.std()) if finite.size else 0.0
    features["border_distance_fraction"] = float(
        min(x0, y0, image_size - x1, image_size - y1) / image_size
    )
    features["bbox_side_min_px"] = float(min(x1 - x0, y1 - y0))
    features["bbox_side_max_px"] = float(max(x1 - x0, y1 - y0))
    bbox_area = max(1.0, (x1 - x0) * (y1 - y0))
    features.update(
        {
            "fg_mean": float(row.get("mean_fg", 0.0)),
            "fg_max": float(row.get("max_fg", 0.0)),
            "fg_area_fraction": float(row.get("area_fraction", 0.0)),
            "fg_log_area": float(math.log1p(float(row.get("area_px", 0.0)))),
            "fg_components": float(row.get("components", 0.0)),
            "bbox_fill": float(row.get("area_px", 0.0) / bbox_area),
            "bbox_aspect": float(max(x1 - x0, y1 - y0) / max(1.0, min(x1 - x0, y1 - y0))),
            "bbox_image_fraction": float(bbox_area / (image_size * image_size)),
            "raw_score": float(row.get("score", 0.0)),
        }
    )
    return features


def _label(row: dict[str, Any]) -> str:
    crop = str(row["crop"])
    source = str(row.get("known_source", ""))
    if crop.startswith("blind_"):
        return "negative"
    if crop in MODERN_CROPS:
        return "negative"
    if source in POSITIVE_SOURCES:
        return "positive"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/discovery/candidate_features.json")
    parser.add_argument(
        "--terrain-features",
        action="store_true",
        help="add slope/LRM/openness features (rejected in LOO; off by default)",
    )
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for path in args.candidates:
        payload = _read_json(Path(path))
        entries = payload.get("candidates", []) if isinstance(payload, dict) else payload
        rows.extend(row for row in entries if isinstance(row, dict) and "error" not in row)
    image_cache: dict[str, np.ndarray] = {}
    terrain_cache: dict[str, np.ndarray] = {}
    records = []
    for row in rows:
        features = _candidate_features(
            row,
            image_cache,
            terrain_cache,
            terrain_features=args.terrain_features,
        )
        if not features:
            continue
        record = {
            "crop": row["crop"],
            "center_lat": row["center_lat"],
            "center_lon": row["center_lon"],
            "known_name": row.get("known_name", ""),
            "known_source": row.get("known_source", ""),
            "label": _label(row),
            "features": features,
        }
        records.append(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    positives = [row for row in records if row["label"] == "positive"]
    negatives = [row for row in records if row["label"] == "negative"]
    print(f"records={len(records)} positives={len(positives)} negatives={len(negatives)}")
    keys = sorted(_features(positives[0])) if positives else []
    for key in keys:
        pos = np.array([_features(row)[key] for row in positives])
        neg = np.array([_features(row)[key] for row in negatives])
        print(
            f"{key:28s} pos {pos.mean():10.4f} +/- {pos.std():8.4f} "
            f"neg {neg.mean():10.4f} +/- {neg.std():8.4f}"
        )

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import LeaveOneOut
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("sklearn unavailable; features only")
        return
    labeled = positives + negatives
    y = np.array([1 if row["label"] == "positive" else 0 for row in labeled])
    x = np.array([[_features(row)[key] for key in keys] for row in labeled])
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=2,
            random_state=0,
            class_weight="balanced",
        ),
    )
    predictions = np.zeros(len(y))
    for train, test in LeaveOneOut().split(x):
        model.fit(x[train], y[train])
        predictions[test] = model.predict_proba(x[test])[:, 1]
    threshold = 0.5
    accuracy = float(((predictions >= threshold) == y).mean())
    tp = int(((predictions >= threshold) & (y == 1)).sum())
    fn = int(((predictions < threshold) & (y == 1)).sum())
    fp = int(((predictions >= threshold) & (y == 0)).sum())
    print(f"loo accuracy={accuracy:.3f} tp={tp} fn={fn} fp={fp}")
    model.fit(x, y)
    for row in records:
        vector = np.array([[_features(row)[key] for key in keys]])
        row["plausibility"] = float(model.predict_proba(vector)[0, 1])
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    unknown = [row for row in records if row["label"] == "unknown"]
    print("\nTop unknown by plausibility:")
    for row in sorted(unknown, key=lambda item: -cast("float", item["plausibility"]))[:15]:
        print(f"{row['plausibility']:.3f} {row['crop']:32s} {row['known_name']}")


if __name__ == "__main__":
    main()
