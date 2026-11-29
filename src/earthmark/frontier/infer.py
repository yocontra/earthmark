"""Arizona inference and UI proposal handoff.

Proposals are written in the 1024-pixel annotation-crop coordinate system used
by the labeling app. The localizer produces mask geometry; Micro-Jev provides
the calibrated score. No Arizona labels are read here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from shapely.geometry import Polygon

from .config import TYPE_NAMES
from .jev_data import observation, sequence
from .localizer import load_localizer, polygons_from_mask, predict_views
from .micro_jev import QuantizedMicroJev
from .views import build_views_from_aoi
from .world_model import WorldModel

OUTPUT_SIZE: Final[int] = 1024
MAX_PROPOSALS: Final[int] = 50
ROOT_DEFAULT: Final[Path] = Path(".")


def _crop_meta(root: Path, crop: str) -> dict[str, Any]:
    path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _localizer_score(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else 0.0


def proposals_for_aoi(
    *,
    root: Path,
    crop: str,
    localizer_path: Path,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
    device: str | None = None,
    threshold: float = 0.45,
    tta: bool = True,
) -> list[dict[str, Any]]:
    """Generate ranked ``frontier`` proposals for one annotation crop."""
    views, view_meta = build_views_from_aoi(root, crop, out_px=512)
    model = load_localizer(localizer_path, device=device)
    mask = predict_views(model, views, threshold=threshold, tta=tta)
    polygons = polygons_from_mask(mask, resolution_m=0.5)
    if not polygons:
        return []
    world = WorldModel(device=device)
    if world_path is not None and world_path.is_file():
        world = WorldModel.load(world_path, device=device)
    world_result = world.inspect(views)
    packet = None
    if micro_jev_path is not None and micro_jev_path.is_file():
        packet = QuantizedMicroJev.load(micro_jev_path)
    meta = _crop_meta(root, crop)
    size = float(meta.get("size", [OUTPUT_SIZE, OUTPUT_SIZE])[0]) if meta else OUTPUT_SIZE
    scale = size / float(views.shape[-1])
    scored: list[dict[str, Any]] = []
    for index, polygon in enumerate(sorted(polygons, key=lambda item: -item.area)):
        area_px = float(polygon.area)
        geometry = {
            "area_m2": area_px * 0.25,
            "perimeter_m": float(polygon.length * 0.5),
            "circularity": min(1.0, 4.0 * np.pi * area_px / max(polygon.length**2, 1e-6)),
            "rectangularity": 0.5,
            "solidity": 0.7,
            "aspect": max(1.0, float(polygon.bounds[2] - polygon.bounds[0]) / max(1.0, polygon.bounds[3] - polygon.bounds[1])),
            "compactness": 0.5,
            "boundary_gradient": 0.4,
            "contrast": 0.4,
            "scale_m": 20.0,
            "rank": float(index),
            "holes": 0.0,
            "nearest_m": 50.0,
            "biome": 0.5,
            "resolution_m": 0.5,
            "elevation_residual": 0.0,
        }
        localizer = {
            "mean": _localizer_score(mask),
            "max": 1.0,
            "min": 0.0,
            "area_03": float((mask > 0).mean()),
            "area_05": float((mask > 0).mean()),
            "area_07": 0.0,
            "boundary_mean": 0.5,
            "components": 1.0,
            "entropy": 2.0,
            "std": 0.1,
        }
        vec = observation(
            geometry=geometry,
            localizer=localizer,
            world={
                "residual": world_result.residual,
                "residual_std": float(world_result.view_residuals.std()),
                "residual_max": float(world_result.view_residuals.max()),
                "view_residuals": world_result.view_residuals.tolist(),
                "cross_view_cosine": 0.5,
                "view_variance": float(world_result.per_view.var(axis=0).mean()),
            },
        )
        if packet is not None:
            jev = packet.predict_np(sequence(vec, seed=index))
            score = float(jev.archaeological)
            source = "micro_jev"
            jout = jev.as_dict()
        else:
            score = float(mask[tuple(np.argwhere(mask).mean(axis=0).astype(int))] if mask.any() else 0.0)
            source = "localizer"
            jout = {}
        coords = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64) * scale
        points = [[float(x), float(y)] for x, y in coords]
        scored.append(
            {
                "id": f"frontier-{crop}-{index:04d}",
                "source": "frontier",
                "name": f"{crop} frontier {index + 1}",
                "points": points,
                "score": round(score, 4),
                "area_px": round(area_px, 2),
                "score_source": source,
                "jev": jout,
            }
        )
    scored.sort(key=lambda item: (-item["score"], -item["area_px"]))
    return scored[:MAX_PROPOSALS]


def write_predictions(
    *,
    root: Path,
    crop: str,
    proposals: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> Path:
    out = root / "data_hires" / "frontier" / "predictions" / f"{crop}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "crop": crop,
        "source": "frontier",
        "proposals": proposals,
        "meta": extra or {},
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def infer_aoi(
    *,
    root: Path,
    crop: str,
    localizer_path: Path,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
    device: str | None = None,
    threshold: float = 0.45,
) -> dict[str, Any]:
    proposals = proposals_for_aoi(
        root=root,
        crop=crop,
        localizer_path=localizer_path,
        micro_jev_path=micro_jev_path,
        world_path=world_path,
        device=device,
        threshold=threshold,
    )
    path = write_predictions(root=root, crop=crop, proposals=proposals)
    return {"crop": crop, "proposals": len(proposals), "path": str(path)}


def infer_all(
    *,
    root: Path,
    localizer_path: Path,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
    crops: list[str] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    if crops is None:
        crops = sorted(path.stem for path in (root / "data_hires" / "annotation_crops").glob("*.png"))
    results = []
    for crop in crops:
        try:
            results.append(
                infer_aoi(
                    root=root,
                    crop=crop,
                    localizer_path=localizer_path,
                    micro_jev_path=micro_jev_path,
                    world_path=world_path,
                    device=device,
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append({"crop": crop, "error": f"{type(exc).__name__}: {exc}"})
    return {"crops": len(results), "results": results}
