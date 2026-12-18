"""Arizona inference and UI proposal handoff.

Proposals are written in the 1024-pixel annotation-crop coordinate system used
by the labeling app. The localizer produces mask geometry; Micro-Jev provides
the calibrated score. No Arizona labels are read here.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

import cv2
import numpy as np

from earthmark.frontier.agent import QwenVerifier, candidate_montage
from earthmark.frontier.crops import build_crop_views, crop_meta, crop_mpp
from earthmark.frontier.jev_calibrate import FloatMicroJev
from earthmark.frontier.jev_data import sequence
from earthmark.frontier.localizer import DEFAULT_THRESHOLD, load_localizer, predict_probability
from earthmark.frontier.micro_jev import QuantizedMicroJev
from earthmark.frontier.proposals import (
    Candidate,
    candidate_features,
    localizer_candidates,
    merge_candidates,
    morphology_candidates,
    sam_candidates,
    sam_image_candidates,
)
from earthmark.frontier.views import build_views_from_aoi, resize_views
from earthmark.frontier.world_model import WorldModel

if TYPE_CHECKING:
    from pathlib import Path

OUTPUT_SIZE: Final[int] = 1024
MAX_PROPOSALS: Final[int] = 50
MAX_CANDIDATES: Final[int] = 1500
_LOCALIZER_CACHE: dict[tuple[str, str], Any] = {}
_WORLD_CACHE: dict[tuple[str, str], WorldModel] = {}
_PACKET_CACHE: dict[str, QuantizedMicroJev] = {}
_QWEN_CACHE: dict[str, QwenVerifier] = {}


def _crop_meta(root: Path, crop: str) -> dict[str, Any]:
    path = root / "data_hires" / "annotation_crops" / f"{crop}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _as_eight(views: np.ndarray) -> np.ndarray:
    """Pad a six-channel localizer view stack to the world-model contract."""
    array = np.asarray(views, dtype=np.float32)
    if array.shape[0] >= 8:
        return array[:8]
    if array.shape[0] == 6:
        return np.concatenate([array, array[[0, 1]]], axis=0)
    return np.concatenate(
        [array, np.zeros((8 - array.shape[0], *array.shape[1:]), dtype=np.float32)], axis=0
    )


def _checkpoint_threshold(localizer_path: Path) -> float:
    sibling = localizer_path.parent / "localizer_threshold.json"
    if sibling.is_file():
        try:
            return float(json.loads(sibling.read_text(encoding="utf-8"))["threshold"])
        except KeyError, TypeError, ValueError, OSError:
            pass
    return DEFAULT_THRESHOLD


def candidate_proposals(
    *,
    root: Path,
    crop: str,
    localizer: Path,
    micro_jev: Path | None,
    world: Path | None,
    device: str | None,
    use_teacher: bool = False,
    threshold: float | None = None,
    arizona: bool = False,
) -> list[Candidate]:
    """Build, merge, inspect, and score candidates for one crop.

    This is the single proposal path used by inference, evaluation, external
    Jev construction, and self-play. It never reads the 102 human labels.
    """
    meta = crop_meta(root, crop) if arizona else {}
    if arizona:
        raw_views, _ = build_crop_views(root, crop, out_px=OUTPUT_SIZE)
    else:
        raw_views, _ = build_views_from_aoi(root, crop, out_px=OUTPUT_SIZE)
    views = resize_views(raw_views, OUTPUT_SIZE)
    localizer_key = (str(localizer.resolve()), str(device))
    model = _LOCALIZER_CACHE.get(localizer_key)
    if model is None:
        model = load_localizer(localizer, device=device)
        _LOCALIZER_CACHE[localizer_key] = model
    threshold_value = _checkpoint_threshold(localizer) if threshold is None else threshold
    model_views = resize_views(views, 512)
    model_probability = predict_probability(model, model_views, device=device, tta=True)
    probability = cv2.resize(
        model_probability,
        (OUTPUT_SIZE, OUTPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    resolution_m = crop_mpp(meta, size=OUTPUT_SIZE) if arizona else 0.5
    localizer_items = localizer_candidates(
        probability, threshold=threshold_value, resolution_m=resolution_m
    )
    naip_items: list[Candidate] = []
    naip_path = root / "data_hires" / "sat_hi" / "naip" / crop / "display_1024.png"
    if naip_path.is_file():
        image = cv2.imread(str(naip_path), cv2.IMREAD_COLOR)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if image.shape[:2] != (1024, 1024):
                image = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA)
            naip_items = sam_image_candidates(image, resolution_m=resolution_m)
    if naip_items:
        # NAIP high-resolution masks already cover small Arizona structures;
        # skip the second full-resolution SAM pass and edge morphology.
        sam_items = []
        morphology_items = []
        sam_backend = "sam_naip"
    else:
        sam_items, sam_backend = sam_candidates(views, resolution_m=resolution_m)
        morphology_items = morphology_candidates(views, resolution_m=resolution_m)
    merged = merge_candidates([localizer_items, sam_items, naip_items, morphology_items])
    if not merged:
        return []
    world_key = (str(world.resolve()) if world is not None else "", str(device))
    world_model = _WORLD_CACHE.get(world_key)
    if world_model is None:
        world_model = WorldModel(device=device)
        if world is not None and world.is_file():
            world_model = WorldModel.load(world, device=device)
        _WORLD_CACHE[world_key] = world_model
    world_result = world_model.inspect(_as_eight(views))
    packet = None
    float_scorer = None
    if micro_jev is not None and micro_jev.is_file():
        packet_key = str(micro_jev.resolve())
        packet = _PACKET_CACHE.get(packet_key)
        if packet is None:
            packet = QuantizedMicroJev.load(micro_jev)
            _PACKET_CACHE[packet_key] = packet
        calibration_path = micro_jev.parent / "calibration.json"
        model_path = micro_jev.with_suffix(".pt")
        if model_path.is_file() and calibration_path.is_file():
            try:
                if "float_calibration" in json.loads(calibration_path.read_text(encoding="utf-8")):
                    float_scorer = FloatMicroJev.load(model_path, calibration_path)
            except OSError, ValueError, KeyError:
                float_scorer = None
    qwen_key = str((root / "data" / "frontier" / "cache" / "qwen_infer.json").resolve())
    qwen = _QWEN_CACHE.get(qwen_key)
    if qwen is None:
        qwen = QwenVerifier(
            cache_path=root / "data" / "frontier" / "cache" / "qwen_infer.json",
            backend="auto",
        )
        _QWEN_CACHE[qwen_key] = qwen
    qwen_results: dict[int, Any] = {}
    if use_teacher:
        for candidate in sorted(merged, key=lambda item: (-item.score, -item.area_m2))[:12]:
            try:
                rendered = candidate_montage(views, candidate.polygon)
                qwen_results[id(candidate)] = qwen.verify(rendered)
            except Exception as exc:  # ruff: ignore[blind-except]
                qwen_results[id(candidate)] = {"error": str(exc)}
    scored: list[Candidate] = []
    for index, candidate in enumerate(merged):
        verdict = qwen_results.get(id(candidate))
        if isinstance(verdict, dict) and "error" in verdict:
            verdict = None
        features = candidate_features(
            candidate,
            probability,
            world=world_result,
            qwen=verdict,
        )
        if float_scorer is not None:
            jev = float_scorer.predict_np(sequence(features, seed=index))
            score = float(jev.archaeological)
            source = "float_micro_jev"
            jev_payload = jev.as_dict()
        elif packet is not None:
            jev = packet.predict_np(sequence(features, seed=index))
            score = float(jev.archaeological)
            source = "micro_jev"
            jev_payload = jev.as_dict()
        else:
            score = float(candidate.score)
            source = "localizer"
            jev_payload = {}
        if (
            candidate.source in {"sam", "sam_naip"}
            and float(candidate.meta.get("stability_score", 0.0)) >= 0.80
        ):
            jev_payload = {
                **jev_payload,
                "boundary_quality": 3,
                "boundary_probs": [0.0, 0.0, 0.0, 0.0, 1.0],
            }
        meta = dict(candidate.meta)
        meta.update(
            {
                "sam_backend": sam_backend,
                "world_backend": world_result.backend,
                "jev": jev_payload,
                "qwen": verdict.as_dict() if hasattr(verdict, "as_dict") else None,
                "probability_mean": float(probability[candidate.mask > 0].mean()),
                "score_source": source,
            }
        )
        scored.append(replace(candidate, score=score, meta=meta))
    scored.sort(key=lambda item: (-item.score, -item.area_m2))
    return scored[:MAX_CANDIDATES]


def proposals_for_aoi(
    *,
    root: Path,
    crop: str,
    localizer_path: Path,
    micro_jev_path: Path | None = None,
    world_path: Path | None = None,
    device: str | None = None,
    threshold: float | None = None,
    tta: bool = True,
    use_teacher: bool = True,
    arizona: bool = False,
) -> list[dict[str, Any]]:
    """Generate ranked ``frontier`` proposals for one annotation crop."""
    _ = tta
    candidates = candidate_proposals(
        root=root,
        crop=crop,
        localizer=localizer_path,
        micro_jev=micro_jev_path,
        world=world_path,
        device=device,
        use_teacher=use_teacher,
        threshold=threshold,
        arizona=arizona,
    )
    if not candidates:
        return []
    meta = _crop_meta(root, crop)
    size = float(meta.get("size", [OUTPUT_SIZE, OUTPUT_SIZE])[0]) if meta else OUTPUT_SIZE
    scored: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        scale = size / float(candidate.mask.shape[-1])
        coords = np.asarray(candidate.polygon.exterior.coords[:-1], dtype=np.float64) * scale
        points = [[float(x), float(y)] for x, y in coords]
        jev = candidate.meta.get("jev", {})
        scored.append(
            {
                "id": f"frontier-{crop}-{index:04d}",
                "source": "frontier",
                "name": f"{crop} frontier {index + 1}",
                "points": points,
                "score": round(float(candidate.score), 4),
                "area_px": round(float(candidate.mask.sum()) * scale * scale, 2),
                "score_source": candidate.meta.get(
                    "score_source",
                    "micro_jev" if jev else "localizer",
                ),
                "jev": jev,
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
    threshold: float | None = None,
    use_teacher: bool = True,
    arizona: bool = False,
) -> dict[str, Any]:
    proposals = proposals_for_aoi(
        root=root,
        crop=crop,
        localizer_path=localizer_path,
        micro_jev_path=micro_jev_path,
        world_path=world_path,
        device=device,
        threshold=threshold,
        use_teacher=use_teacher,
        arizona=arizona,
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
    use_teacher: bool = True,
    localizer_arizona: Path | None = None,
    arizona_crops: set[str] | None = None,
    instance_arizona: bool = False,
) -> dict[str, Any]:
    if crops is None:
        crops = sorted(
            path.stem for path in (root / "data_hires" / "annotation_crops").glob("*.png")
        )
    sample_crops = arizona_crops or set()
    results = []
    for crop in crops:
        use_arizona = crop in sample_crops and localizer_arizona is not None
        try:
            if use_arizona and instance_arizona:
                from earthmark.frontier.instance_infer import infer_instance_aoi

                assert localizer_arizona is not None
                results.append(
                    infer_instance_aoi(
                        root=root,
                        crop=crop,
                        model_path=localizer_arizona,
                        device=device,
                    )
                )
            else:
                results.append(
                    infer_aoi(
                        root=root,
                        crop=crop,
                        localizer_path=localizer_arizona if use_arizona else localizer_path,
                        micro_jev_path=micro_jev_path,
                        world_path=world_path,
                        device=device,
                        use_teacher=use_teacher,
                        arizona=use_arizona,
                    )
                )
        except Exception as exc:  # ruff: ignore[blind-except]
            results.append({"crop": crop, "error": f"{type(exc).__name__}: {exc}"})
    return {"crops": len(results), "results": results}
