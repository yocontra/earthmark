"""Honest external and Arizona evaluation for the Omni frontier stack."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import cv2
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

from .config import FrontierConfig
from .corpus import read_manifest, verify_no_human
from .localizer import load_localizer, predict_probability, predict_views
from .views import build_views_from_aoi

AZ_SAMPLE: Final[Path] = Path("data_hires/labels/sample_frozen.gpkg")
AZ_HUMAN: Final[Path] = Path("data_hires/labels/human.gpkg")
CROP_SIZE: Final[int] = 1024
MATCH_IOU: Final[float] = 0.30
SAMPLE_IOU: Final[float] = 0.50
SAMPLE_CENTER_M: Final[float] = 10.0
CODEX_PRECISION: Final[float] = 0.31
CODEX_RECALL: Final[float] = 0.41


@dataclass(frozen=True, slots=True)
class Gate:
    name: str
    value: float
    threshold: float
    comparator: str
    passed: bool
    evidence: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "gate": self.name,
            "value": None if not np.isfinite(self.value) else round(float(self.value), 4),
            "threshold": self.threshold,
            "comparator": self.comparator,
            "passed": bool(self.passed),
            "evidence": self.evidence,
        }


def _metric_polygon_iou(reference: Polygon, candidate: Polygon, pixel_m: float) -> float:
    if reference.is_empty or candidate.is_empty:
        return 0.0
    intersection = reference.intersection(candidate).area
    union = reference.union(candidate).area
    return float(intersection / union) if union > 0 else 0.0


def _mask_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    intersection = np.logical_and(reference, candidate).sum()
    union = np.logical_or(reference, candidate).sum()
    return float(intersection / union) if union else 1.0


def _average_precision(reference: np.ndarray, probability: np.ndarray) -> float:
    """Threshold-sweep AP for one binary mask (pixel-level)."""
    truth = np.asarray(reference).astype(bool).ravel()
    scores = np.asarray(probability, dtype=np.float32).ravel()
    if truth.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    truth_sorted = truth[order]
    tp = np.cumsum(truth_sorted)
    fp = np.cumsum(~truth_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / truth.sum()
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def _crop_meta(root: Path, crop: str) -> dict[str, Any]:
    path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _geometry_to_mask(geometry: Any, meta: dict[str, Any], size: int = CROP_SIZE) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    if not meta:
        return mask
    west, east = float(meta["west"]), float(meta["east"])
    south, north = float(meta["south"]), float(meta["north"])
    geoms = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    for geom in geoms:
        if geom.geom_type != "Polygon":
            continue
        coords = []
        for lon, lat in geom.exterior.coords:
            x = (float(lon) - west) / max(east - west, 1e-12) * size
            y = (north - float(lat)) / max(north - south, 1e-12) * size
            coords.append([int(round(x)), int(round(y))])
        if len(coords) >= 3:
            cv2.fillPoly(mask, [np.asarray(coords, dtype=np.int32)], 1)
    return mask


def _reference_frames(path: Path, crop: str, meta: dict[str, Any]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    frame = gpd.read_file(path, layer="features", engine="pyogrio")
    if "crop" in frame.columns:
        frame = frame[frame["crop"].astype(str) == crop]
    else:
        frame = frame[frame["feature_id"].astype(str) == crop]
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        geometry = row.geometry
        if geometry is None:
            continue
        records.append(
            {
                "feature_id": str(row.get("feature_id", "")),
                "mask": _geometry_to_mask(geometry, meta),
                "geometry": geometry,
            }
        )
    return records


def _predict_crop(root: Path, crop: str, model: Any, *, device: str | None = None) -> np.ndarray:
    views, _ = build_views_from_aoi(root, crop, out_px=512)
    mask = predict_views(model, views, device=device, tta=False)
    return cv2.resize(mask, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_NEAREST)


def _bootstrap_ci(values: list[float], *, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(values, dtype=float), size=(2000, len(values)), replace=True)
    means = samples.mean(axis=1)
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))  # type: ignore[return-value]


def evaluate_chactun(
    manifest: Path,
    localizer_path: Path,
    *,
    limit: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    rows = [row for row in read_manifest(manifest) if row.get("source") == "chactun" and row.get("split") == "test"]
    if limit:
        rows = rows[:limit]
    model = load_localizer(localizer_path, device=device)
    from .dataset import ChactunDataset  # noqa: PLC0415

    dataset = ChactunDataset(rows)
    ious: list[float] = []
    aps: list[float] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        views = sample["image"].numpy()
        probability = predict_probability(model, views, device=device, tta=False)
        reference = sample["mask"][0].numpy().astype(bool)
        ious.append(_mask_iou(reference, probability >= 0.45))
        aps.append(_average_precision(reference, probability))
    return {
        "suite": "chactun",
        "tiles": len(ious),
        "mask_iou_mean": float(np.mean(ious)) if ious else float("nan"),
        "mask_ap_mean": float(np.nanmean(aps)) if aps else float("nan"),
        "iou_ci": _bootstrap_ci(ious),
        "ap_ci": _bootstrap_ci([value for value in aps if np.isfinite(value)]),
        "rows": len(rows),
    }


def evaluate_arizona(
    *,
    root: Path,
    localizer_path: Path,
    device: str | None = None,
) -> dict[str, Any]:
    model = load_localizer(localizer_path, device=device)
    sample_records: list[dict[str, Any]] = []
    sample_scores: list[float] = []
    sample_centres: list[float] = []
    if AZ_SAMPLE.is_file():
        sample_frame = gpd.read_file(AZ_SAMPLE, layer="features", engine="pyogrio")
        for _, row in sample_frame.iterrows():
            crop = str(row.get("site_id", row.get("feature_id", "")))
            meta = _crop_meta(root, crop)
            if not meta:
                continue
            prediction = _predict_crop(root, crop, model, device=device)
            reference = _geometry_to_mask(row.geometry, meta)
            iou = _mask_iou(reference > 0, prediction > 0)
            ref_y, ref_x = np.where(reference > 0)
            pred_y, pred_x = np.where(prediction > 0)
            centre = float("inf")
            if len(ref_x) and len(pred_x):
                centre = float(np.hypot(ref_x.mean() - pred_x.mean(), ref_y.mean() - pred_y.mean()) * 0.5)
            sample_scores.append(iou)
            sample_centres.append(centre)
            sample_records.append(
                {
                    "feature_id": str(row.get("feature_id", "")),
                    "crop": crop,
                    "iou": iou,
                    "centre_m": centre,
                    "passed": iou >= SAMPLE_IOU and centre <= SAMPLE_CENTER_M,
                }
            )
    human_ious: list[float] = []
    human_fp: list[float] = []
    matched_components = 0
    predicted_components = 0
    if AZ_HUMAN.is_file():
        human_frame = gpd.read_file(AZ_HUMAN, layer="features", engine="pyogrio")
        grouped = human_frame.groupby("crop")
        for crop, group in grouped:
            crop_name = str(crop)
            meta = _crop_meta(root, crop_name)
            if not meta:
                continue
            prediction = _predict_crop(root, crop_name, model, device=device)
            references = [_geometry_to_mask(row.geometry, meta) > 0 for _, row in group.iterrows()]
            for reference in references:
                human_ious.append(_mask_iou(reference, prediction > 0))
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
                prediction.astype(np.uint8), connectivity=8
            )
            for component in range(1, component_count):
                if stats[component, cv2.CC_STAT_AREA] < 4:
                    continue
                predicted_components += 1
                component_mask = labels == component
                if any(_mask_iou(reference, component_mask) >= MATCH_IOU for reference in references):
                    matched_components += 1
            half_m = float(meta.get("half_m", 512.0))
            area_km2 = (2.0 * half_m / 1000.0) ** 2
            human_fp.append(float(prediction.sum()) * 0.25 / max(area_km2, 1e-6))
    recall = float(np.mean([value >= MATCH_IOU for value in human_ious])) if human_ious else float("nan")
    precision_proxy = (
        float(matched_components / predicted_components) if predicted_components else 0.0
    )
    return {
        "suite": "arizona",
        "sample_count": len(sample_scores),
        "sample_iou_mean": float(np.mean(sample_scores)) if sample_scores else float("nan"),
        "sample_passed": int(sum(record["passed"] for record in sample_records)),
        "sample_records": sample_records,
        "human_count": len(human_ious),
        "human_iou_mean": float(np.mean(human_ious)) if human_ious else float("nan"),
        "recall_iou30": recall,
        "precision_proxy": precision_proxy,
        "matched_components": matched_components,
        "predicted_components": predicted_components,
        "fp_per_km2_mean": float(np.mean(human_fp)) if human_fp else float("nan"),
        "recall_ci": _bootstrap_ci([float(value) for value in human_ious]),
    }


def gate_table(
    *,
    config: FrontierConfig,
    chactun: dict[str, Any],
    arizona: dict[str, Any],
    mikro_jev: dict[str, Any],
) -> list[Gate]:
    gates: list[Gate] = []
    ap = float(chactun.get("mask_ap_mean", float("nan")))
    iou = float(chactun.get("mask_iou_mean", float("nan")))
    gates.append(Gate("chactun_ap", ap, config.gate("chactun_ap"), ">=", ap >= config.gate("chactun_ap")))
    gates.append(Gate("chactun_iou", iou, 0.55, ">=", iou >= 0.55))
    recall = float(arizona.get("recall_iou30", float("nan")))
    fp = float(arizona.get("fp_per_km2_mean", float("nan")))
    gates.append(
        Gate(
            "arizona_recall",
            recall,
            config.gate("az_recall"),
            ">=",
            np.isfinite(recall) and recall >= config.gate("az_recall") and fp <= config.gate("az_fp_per_km2"),
            f"fp_per_km2={fp:.3f}",
        )
    )
    sample = int(arizona.get("sample_passed", 0))
    gates.append(Gate("arizona_sample_4_4", float(sample), 4.0, ">=", sample >= 4))
    ece = float(mikro_jev.get("after", {}).get("ece", float("nan")))
    brier = float(mikro_jev.get("after", {}).get("brier", float("nan")))
    calibration_note = str(mikro_jev.get("calibration_scope", "synthetic_only"))
    external_calibration = calibration_note == "external_public"
    gates.append(
        Gate(
            "micro_jev_ece",
            ece,
            0.03,
            "<=",
            external_calibration and np.isfinite(ece) and ece <= 0.03,
            f"scope={calibration_note}",
        )
    )
    gates.append(
        Gate(
            "micro_jev_brier",
            brier,
            0.10,
            "<=",
            external_calibration and np.isfinite(brier) and brier <= 0.10,
            f"scope={calibration_note}",
        )
    )
    gates.append(
        Gate(
            "beats_codex_precision",
            float(arizona.get("precision_proxy", float("nan"))),
            CODEX_PRECISION + 0.10,
            ">=",
            float(arizona.get("precision_proxy", 0.0)) >= CODEX_PRECISION + 0.10,
        )
    )
    gates.append(
        Gate(
            "beats_codex_recall",
            recall,
            CODEX_RECALL + 0.10,
            ">=",
            np.isfinite(recall) and recall >= CODEX_RECALL + 0.10,
        )
    )
    gates.append(Gate("uk_recall", float("nan"), 0.50, ">=", False, "UK LiDAR/labels unavailable"))
    gates.append(Gate("ireland_recall", float("nan"), 0.40, ">=", False, "Ireland labels/LiDAR unavailable"))
    return gates


def evaluate_all(
    *,
    root: Path,
    run_dir: Path,
    config: FrontierConfig,
    localizer_path: Path,
    manifest: Path,
    chactun_limit: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    guard = verify_no_human(manifest)
    if not guard.ok:
        msg = f"no-human guard failed: {guard.violations[:2]}"
        raise RuntimeError(msg)
    chactun = evaluate_chactun(manifest, localizer_path, limit=chactun_limit, device=device)
    arizona = evaluate_arizona(root=root, localizer_path=localizer_path, device=device)
    calibration_path = run_dir / "calibration.json"
    mikro = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.is_file() else {}
    gates = gate_table(config=config, chactun=chactun, arizona=arizona, mikro_jev=mikro)
    acceptance = {
        "run_dir": str(run_dir),
        "no_human": guard.as_dict(),
        "chactun": chactun,
        "arizona": arizona,
        "micro_jev_calibration": mikro,
        "gates": [gate.as_dict() for gate in gates],
        "passed": all(gate.passed for gate in gates),
        "baseline": {"codex_precision": CODEX_PRECISION, "codex_recall": CODEX_RECALL},
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(acceptance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "acceptance.json").write_text(
        json.dumps(
            {"passed": acceptance["passed"], "gates": acceptance["gates"]},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return acceptance
