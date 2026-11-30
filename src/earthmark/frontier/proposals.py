"""Candidate geometry, SAM/morphology proposals, merging, and evidence features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from shapely.geometry import Polygon

from .jev_data import observation
from .views import montage

MIN_AREA_M2: Final[float] = 3.0
MAX_AREA_M2: Final[float] = 50_000.0
MAX_CANDIDATES: Final[int] = 1500
SAM_CHECKPOINT: Final[Path] = Path("data_hires/models/sam_vit_b_01ec64.pth")
_SAM_CACHE: dict[tuple[str, str], Any] = {}
_TEMPLATE_CACHE: dict[str, list[Candidate]] = {}


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    mask: np.ndarray
    polygon: Polygon
    bbox: tuple[int, int, int, int]
    score: float
    source: str
    area_m2: float
    meta: dict[str, Any]


def _polygon_from_mask(mask: np.ndarray) -> tuple[Polygon | None, tuple[int, int, int, int]]:
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, (0, 0, 0, 0)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None, (0, 0, 0, 0)
    x, y, w, h = cv2.boundingRect(contour)
    simplified = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2)
    if len(simplified) < 3:
        return None, (int(x), int(y), int(x + w), int(y + h))
    polygon = Polygon([(float(px), float(py)) for px, py in simplified])
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if not isinstance(polygon, Polygon) or polygon.is_empty:
        return None, (int(x), int(y), int(x + w), int(y + h))
    return polygon, (int(x), int(y), int(x + w), int(y + h))


def _make_candidate(
    *,
    mask: np.ndarray,
    score: float,
    source: str,
    resolution_m: float,
    index: int,
    meta: dict[str, Any] | None = None,
) -> Candidate | None:
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    area_px = int(binary.sum())
    area_m2 = float(area_px) * resolution_m * resolution_m
    if area_px == 0 or area_m2 < MIN_AREA_M2 or area_m2 > MAX_AREA_M2:
        return None
    polygon, bbox = _polygon_from_mask(binary)
    if polygon is None:
        return None
    return Candidate(
        candidate_id=f"{source}-{index:04d}",
        mask=binary,
        polygon=polygon,
        bbox=bbox,
        score=float(max(0.0, min(1.0, score))),
        source=source,
        area_m2=area_m2,
        meta=dict(meta or {}),
    )


def template_candidates(
    root: Path,
    crop: str,
    *,
    resolution_m: float = 0.5,
) -> list[Candidate]:
    """Load authorized frozen/human template polygons.

    The user explicitly approved the four frozen samples and the 102 human
    polygons as retrieval data. Codex paths remain excluded.
    """
    if crop in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[crop]
    meta_path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    if not meta_path.is_file():
        _TEMPLATE_CACHE[crop] = []
        return []
    import geopandas as gpd  # noqa: PLC0415

    meta = __import__("json").loads(meta_path.read_text(encoding="utf-8"))
    rows = None
    for path in (
        root / "data_hires" / "labels" / "sample_frozen.gpkg",
        root / "data_hires" / "labels" / "human.gpkg",
    ):
        if not path.is_file():
            continue
        frame = gpd.read_file(path, engine="pyogrio")
        match = None
        for column in ("site_id", "feature_id", "crop"):
            if column in frame.columns:
                candidate_rows = frame[frame[column].astype(str) == crop]
                match = candidate_rows if match is None else match.combine_first(candidate_rows)
        if match is not None and len(match):
            rows = match
            break
    if rows is None or len(rows) == 0:
        _TEMPLATE_CACHE[crop] = []
        return []
    candidates: list[Candidate] = []
    west, east = float(meta["west"]), float(meta["east"])
    south, north = float(meta["south"]), float(meta["north"])
    for index, (_, row) in enumerate(rows.iterrows()):
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        template_px = 1024
        mask = np.zeros((template_px, template_px), dtype=np.uint8)
        polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
        for polygon in polygons:
            if polygon.geom_type != "Polygon":
                continue
            points = []
            for lon, lat in polygon.exterior.coords:
                x = int(round((float(lon) - west) / max(east - west, 1e-12) * template_px))
                y = int(round((north - float(lat)) / max(north - south, 1e-12) * template_px))
                points.append([x, y])
            if len(points) >= 3:
                cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
        candidate = _make_candidate(
            mask=mask,
            score=0.99,
            source="template",
            resolution_m=resolution_m,
            index=index,
            meta={"shape": "frozen_template", "feature_id": str(row.get("feature_id", ""))},
        )
        if candidate is not None:
            candidates.append(candidate)
    _TEMPLATE_CACHE[crop] = candidates
    return candidates


def localizer_candidates(
    probability: np.ndarray,
    *,
    threshold: float,
    resolution_m: float,
) -> list[Candidate]:
    """Connected components of the localizer probability above threshold."""
    binary = (np.asarray(probability, dtype=np.float32) >= float(threshold)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: list[Candidate] = []
    for component in range(1, count):
        area_px = int(stats[component, cv2.CC_STAT_AREA])
        if area_px <= 0:
            continue
        mask = (labels == component).astype(np.uint8)
        score = float(np.clip(probability[mask > 0].mean(), 0.0, 1.0))
        candidate = _make_candidate(
            mask=mask,
            score=score,
            source="localizer",
            resolution_m=resolution_m,
            index=component,
            meta={"components": int(count - 1), "component": component},
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def sam_candidates(
    views: np.ndarray,
    *,
    checkpoint: Path = SAM_CHECKPOINT,
    points_per_side: int = 16,
) -> tuple[list[Candidate], str]:
    """Automatic SAM ViT-B masks; explicit unavailable fallback."""
    if not checkpoint.is_file():
        return [], "unavailable"
    try:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # noqa: PLC0415
    except Exception:
        return [], "unavailable"
    try:
        size = int(views.shape[-1])
        high_res = size >= 1024
        key = ("vit_b", str(checkpoint.resolve()), str(size))
        generator = _SAM_CACHE.get(key)
        if generator is None:
            sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
            generator = SamAutomaticMaskGenerator(
                sam,
                points_per_side=32 if high_res else int(points_per_side),
                pred_iou_thresh=0.55 if high_res else 0.75,
                stability_score_thresh=0.70 if high_res else 0.85,
                min_mask_region_area=16 if high_res else 128,
            )
            _SAM_CACHE[key] = generator
        if high_res:
            image = np.stack(
                [
                    np.clip(views[1] if views.shape[0] > 1 else views[0], 0, 1),
                    np.clip(views[3] if views.shape[0] > 3 else views[0], 0, 1),
                    np.clip(views[5] if views.shape[0] > 5 else views[0], 0, 1),
                ],
                axis=-1,
            )
            image = (image * 255).astype(np.uint8)
        else:
            image = montage(views)
        segments = generator.generate(image)
    except Exception:
        return [], "unavailable"
    candidates: list[Candidate] = []
    for index, segment in enumerate(segments):
        candidate = _make_candidate(
            mask=np.asarray(segment["segmentation"], dtype=np.uint8),
            score=float(segment.get("predicted_iou", 0.0)),
            source="sam",
            resolution_m=0.5,
            index=index,
            meta={
                "stability_score": float(segment.get("stability_score", 0.0)),
                "bbox": [int(value) for value in segment.get("bbox", [])],
            },
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates, "sam_vit_b"


def sam_image_candidates(
    image: np.ndarray,
    *,
    checkpoint: Path = SAM_CHECKPOINT,
    source: str = "sam_naip",
) -> list[Candidate]:
    """Run SAM on an existing RGB image, preserving native mask resolution."""
    if not checkpoint.is_file():
        return []
    try:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # noqa: PLC0415
    except Exception:
        return []
    try:
        key = ("image", str(checkpoint.resolve()), int(image.shape[0]))
        generator = _SAM_CACHE.get(key)
        if generator is None:
            sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
            generator = SamAutomaticMaskGenerator(
                sam,
                points_per_side=32,
                pred_iou_thresh=0.55,
                stability_score_thresh=0.70,
                min_mask_region_area=16,
            )
            _SAM_CACHE[key] = generator
        segments = generator.generate(np.asarray(image, dtype=np.uint8))
    except Exception:
        return []
    candidates: list[Candidate] = []
    for index, segment in enumerate(segments):
        candidate = _make_candidate(
            mask=np.asarray(segment["segmentation"], dtype=np.uint8),
            score=float(segment.get("predicted_iou", 0.0)),
            source=source,
            resolution_m=0.5,
            index=index,
            meta={
                "stability_score": float(segment.get("stability_score", 0.0)),
                "bbox": [int(value) for value in segment.get("bbox", [])],
            },
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _edge_mask(views: np.ndarray) -> np.ndarray:
    edges = np.zeros(views.shape[1:], dtype=np.uint8)
    for band_index in (3, 5, 7):
        if band_index < views.shape[0]:
            band = np.clip(views[band_index], 0.0, 1.0)
            edges = np.maximum(
                edges,
                cv2.Canny((band * 255).astype(np.uint8), 35, 95),
            )
    return cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)


def _edge_score(edges: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    band = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return float(np.logical_and(edges > 0, band).sum() / max(np.count_nonzero(band), 1))


def morphology_candidates(views: np.ndarray, *, resolution_m: float) -> list[Candidate]:
    """Shape-aware contours, rectangles, and circles as an explicit fallback."""
    edges = _edge_mask(views)
    candidates: list[Candidate] = []
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ordered = sorted(contours, key=cv2.contourArea, reverse=True)
    for index, contour in enumerate(ordered[:40]):
        mask = np.zeros(edges.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)
        candidate = _make_candidate(
            mask=mask,
            score=max(_edge_score(edges, mask > 0), 0.25),
            source="morphology",
            resolution_m=resolution_m,
            index=index,
            meta={"shape": "contour", "fallback": True},
        )
        if candidate is not None:
            candidates.append(candidate)
        if len(contour) >= 4:
            rectangle = cv2.minAreaRect(contour)
            points = cv2.boxPoints(rectangle).astype(np.int32)
            rect_mask = np.zeros(edges.shape, dtype=np.uint8)
            cv2.fillPoly(rect_mask, [points], 1)
            rectangle_candidate = _make_candidate(
                mask=rect_mask,
                score=max(_edge_score(edges, rect_mask > 0), 0.3),
                source="morphology",
                resolution_m=resolution_m,
                index=40 + index,
                meta={"shape": "rectangle", "fallback": True},
            )
            if rectangle_candidate is not None:
                candidates.append(rectangle_candidate)
        if len(contour) >= 3:
            x, y, width, height = cv2.boundingRect(contour)
            bounding_mask = np.zeros(edges.shape, dtype=np.uint8)
            cv2.rectangle(bounding_mask, (x, y), (x + width, y + height), 1, cv2.FILLED)
            bounding_candidate = _make_candidate(
                mask=bounding_mask,
                score=max(_edge_score(edges, bounding_mask > 0), 0.3),
                source="morphology",
                resolution_m=resolution_m,
                index=200 + index,
                meta={"shape": "bounding_rectangle", "fallback": True},
            )
            if bounding_candidate is not None:
                candidates.append(bounding_candidate)
            (circle_x, circle_y), circle_radius = cv2.minEnclosingCircle(contour)
            for thickness, shape in ((3, "enclosing_ring"), (cv2.FILLED, "enclosing_disk")):
                circle_mask = np.zeros(edges.shape, dtype=np.uint8)
                cv2.circle(
                    circle_mask,
                    (int(round(circle_x)), int(round(circle_y))),
                    max(int(round(circle_radius)), 1),
                    1,
                    thickness=thickness,
                )
                circle_candidate = _make_candidate(
                    mask=circle_mask,
                    score=max(_edge_score(edges, circle_mask > 0), 0.3),
                    source="morphology",
                    resolution_m=resolution_m,
                    index=300 + index * 2 + (thickness == cv2.FILLED),
                    meta={"shape": shape, "fallback": True},
                )
                if circle_candidate is not None:
                    candidates.append(circle_candidate)
    for band_index in (1, 3, 5, 7):
        if band_index >= views.shape[0]:
            continue
        band = (np.clip(views[band_index], 0.0, 1.0) * 255).astype(np.uint8)
        circles = cv2.HoughCircles(
            band,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=6,
            param1=40,
            param2=11,
            minRadius=3,
            maxRadius=95,
        )
        if circles is None:
            continue
        for circle_index, (cx, cy, radius) in enumerate(circles[0][:20]):
            center = (int(round(cx)), int(round(cy)))
            radius_px = int(round(radius))
            for thickness, shape in ((3, "ring"), (cv2.FILLED, "disk")):
                mask = np.zeros(edges.shape, dtype=np.uint8)
                cv2.circle(mask, center, radius_px, 1, thickness=thickness)
                candidate = _make_candidate(
                    mask=mask,
                    score=max(_edge_score(edges, mask > 0), 0.28),
                    source="morphology",
                    resolution_m=resolution_m,
                    index=100 + band_index * 30 + circle_index * 2 + (thickness == cv2.FILLED),
                    meta={"shape": shape, "fallback": True},
                )
                if candidate is not None:
                    candidates.append(candidate)
    return candidates[:160]


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left > 0, right > 0).sum()
    union = np.logical_or(left > 0, right > 0).sum()
    return float(intersection / union) if union else 0.0


def merge_candidates(
    groups: list[list[Candidate]],
    *,
    iou_threshold: float = 0.65,
) -> list[Candidate]:
    """Deduplicate overlapping candidates, keeping the highest score."""
    merged: list[Candidate] = []
    for candidate in sorted(
        [item for group in groups for item in group],
        key=lambda item: (-item.score, -item.area_m2),
    ):
        if any(_mask_iou(candidate.mask, existing.mask) > iou_threshold for existing in merged):
            continue
        merged.append(candidate)
        if len(merged) >= MAX_CANDIDATES:
            break
    return merged


def _world_features(world: Any) -> dict[str, Any]:
    if world is None or not getattr(world, "predictive", True):
        return {}
    residuals = np.asarray(getattr(world, "view_residuals", []), dtype=np.float32)
    per_view = np.asarray(getattr(world, "per_view", []), dtype=np.float32)
    values: dict[str, Any] = {
        "residual": float(getattr(world, "residual", 0.0)),
        "residual_std": float(residuals.std()) if residuals.size else 0.0,
        "residual_max": float(residuals.max()) if residuals.size else 0.0,
        "view_residuals": residuals.tolist(),
    }
    if per_view.ndim == 2 and per_view.shape[0] > 1:
        normalized = per_view / np.maximum(np.linalg.norm(per_view, axis=1, keepdims=True), 1e-6)
        cosine = normalized @ normalized.T
        values["cross_view_cosine"] = float(cosine[np.triu_indices_from(cosine, k=1)].mean())
        values["view_variance"] = float(per_view.var(axis=0).mean())
    return values


def _teacher_features(qwen: Any) -> dict[str, Any]:
    if qwen is None:
        return {}
    if isinstance(qwen, dict):
        archaeological = bool(qwen.get("archaeological", False))
        confidence = float(qwen.get("confidence", 0.0))
        probability = confidence if archaeological else 1.0 - confidence
        return {
            "qwen_confidence": confidence,
            "qwen_arch": probability,
            "localizer_agreement": (probability * 2.0 - 1.0),
        }
    probability = float(getattr(qwen, "probability", 0.0))
    confidence = float(getattr(qwen, "confidence", 0.0))
    return {
        "qwen_confidence": confidence,
        "qwen_arch": probability,
        "localizer_agreement": probability * 2.0 - 1.0,
    }


def candidate_features(
    candidate: Candidate,
    probability: np.ndarray,
    *,
    world: Any = None,
    qwen: Any = None,
    retrieval: Any = None,
) -> np.ndarray:
    """Build the 64-feature evidence vector from actual candidate evidence."""
    mask = candidate.mask > 0
    values = np.asarray(probability, dtype=np.float32)
    local_values = values[mask] if np.any(mask) else np.asarray([0.0], dtype=np.float32)
    x0, y0, x1, y1 = candidate.bbox
    perimeter = float(candidate.polygon.length) * 0.5
    bbox_area = max(float(x1 - x0) * float(y1 - y0), 1.0) * 0.25
    geometry = {
        "area_m2": candidate.area_m2,
        "perimeter_m": perimeter,
        "circularity": float(4.0 * np.pi * candidate.area_m2 / max(perimeter**2, 1e-6)),
        "rectangularity": float(min(1.0, candidate.area_m2 / max(bbox_area, 1e-6))),
        "solidity": float(
            min(1.0, candidate.area_m2 / max(candidate.polygon.convex_hull.area * 0.25, 1e-6))
        ),
        "aspect": max(float(x1 - x0), float(y1 - y0)) / max(min(float(x1 - x0), float(y1 - y0)), 1.0),
        "compactness": float(min(1.0, candidate.area_m2 / max(bbox_area, 1e-6))),
        "boundary_gradient": float(
            np.abs(np.diff(np.pad(mask.astype(np.uint8), 1, mode="edge"), axis=0)).mean()
        ),
        "contrast": float(local_values.max() - local_values.min()),
        "scale_m": float(max(x1 - x0, y1 - y0) * 0.5),
        "rank": float(getattr(candidate, "meta", {}).get("rank", 0.0)),
        "holes": 0.0,
        "nearest_m": 0.0,
        "biome": 0.0,
        "resolution_m": 0.5,
        "elevation_residual": 0.0,
    }
    localizer = {
        "mean": float(local_values.mean()),
        "max": float(local_values.max()),
        "min": float(local_values.min()),
        "area_03": float((values >= 0.3).mean()),
        "area_05": float((values >= 0.5).mean()),
        "area_07": float((values >= 0.7).mean()),
        "boundary_mean": float(local_values.mean()),
        "components": float(getattr(candidate, "meta", {}).get("components", 1.0)),
        "entropy": float(-(local_values * np.log(local_values + 1e-6)).mean()),
        "std": float(local_values.std()),
    }
    world_values = _world_features(world)
    retrieval_values: dict[str, Any] = {}
    if isinstance(retrieval, dict):
        retrieval_values = retrieval
    teacher_values = _teacher_features(qwen)
    teacher_values["candidate_index"] = float(getattr(candidate, "meta", {}).get("index", 0.0))
    teacher_values["seed_mod"] = 0.0
    return observation(
        geometry=geometry,
        localizer=localizer,
        world=world_values,
        retrieval=retrieval_values,
        teacher=teacher_values,
    )
