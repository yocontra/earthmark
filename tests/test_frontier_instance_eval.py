from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from earthmark.frontier.evaluate_instance import (
    evaluate_arizona_instance_cv,
    greedy_match_instances,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/frontier/raw/arizona/instance_manifest.json"


def test_instance_oracle_ceiling_is_above_gates(tmp_path: Path) -> None:
    if not MANIFEST.is_file():
        pytest.skip("local Arizona instance tiles absent")
    report = evaluate_arizona_instance_cv(
        root=ROOT,
        run_dir=tmp_path,
        device="cpu",
        oracle=True,
    )
    assert report["human_count"] == 54
    assert report["human_count_all"] == 100
    assert report["recall_iou30"] >= 0.60
    assert report["sample_passed"] == 4
    assert report["fp_per_km2_mean"] == 0.0


def test_instance_patch_sampling_keeps_center_targets() -> None:
    from earthmark.frontier.instance_data import InstancePatchDataset

    tile_dir = ROOT / "data/frontier/raw/arizona/instance_tiles"
    paths = sorted(tile_dir.glob("*.npz"))
    if not paths:
        pytest.skip("local Arizona instance tiles absent")
    dataset = InstancePatchDataset(paths, length=24)
    maxima = [float(dataset[index]["center"].max()) for index in range(24)]
    assert sum(value > 0.0 for value in maxima) >= 6
    assert max(maxima) > 0.9


def test_greedy_match_prevents_many_to_one_precision_inflation() -> None:
    reference = np.zeros((16, 16), dtype=bool)
    reference[2:10, 2:10] = True
    predictions = [reference.copy(), reference.copy(), reference.copy()]
    ref_ious, matched = greedy_match_instances([reference], predictions, iou_threshold=0.30)
    assert matched == 1
    assert len(ref_ious) == 1
    assert ref_ious[0] == pytest.approx(1.0)


def test_greedy_match_prevents_one_to_many_recall_inflation() -> None:
    ref_a = np.zeros((16, 16), dtype=bool)
    ref_a[2:6, 2:6] = True
    ref_b = np.zeros((16, 16), dtype=bool)
    ref_b[2:6, 10:14] = True
    merged = np.logical_or(ref_a, ref_b)
    ref_ious, matched = greedy_match_instances([ref_a, ref_b], [merged], iou_threshold=0.30)
    assert matched == 1
    assert sum(iou >= 0.30 for iou in ref_ious) == 1


def test_greedy_match_prefers_higher_iou_over_larger_area() -> None:
    reference = np.zeros((24, 24), dtype=bool)
    reference[2:12, 2:12] = True
    noisy_big = np.zeros((24, 24), dtype=bool)
    noisy_big[2:17, 2:17] = True
    exact = reference.copy()
    ref_ious, matched = greedy_match_instances(
        [reference], [noisy_big, exact], iou_threshold=0.30
    )
    assert matched == 1
    assert ref_ious == [pytest.approx(1.0)]


def test_infer_instance_aoi_uses_saved_thresholds_and_fg_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import earthmark.frontier.instance_infer as instance_infer

    model_dir = tmp_path / "run" / "localizer_arizona_instance_all"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "best.pt"
    model_path.write_bytes(b"stub")
    (model_dir / "instance_thresholds.json").write_text(
        json.dumps({"fg": 0.45, "peak": 0.30, "min_distance": 3}),
        encoding="utf-8",
    )

    fg = np.zeros((64, 64), dtype=np.float32)
    dist = np.zeros((64, 64), dtype=np.float32)
    center = np.zeros((64, 64), dtype=np.float32)
    boundary = np.zeros((64, 64), dtype=np.float32)
    fg[16:32, 16:32] = 0.72
    dist[18:30, 18:30] = 0.80
    center[23:25, 23:25] = 0.90

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        instance_infer,
        "crop_meta",
        lambda _root, _crop: {"size": [1024, 1024]},
    )
    monkeypatch.setattr(
        instance_infer,
        "projected_bounds",
        lambda _meta: (0.0, 0.0, 16.0, 16.0),
    )
    monkeypatch.setattr(
        instance_infer,
        "build_crop_views",
        lambda _root, _crop, out_px, fast=False: (np.zeros((8, out_px, out_px), dtype=np.float32), {}),
    )
    monkeypatch.setattr(
        instance_infer,
        "build_naip_bands",
        lambda _root, _crop, _bounds, size: np.zeros((4, size, size), dtype=np.float32),
    )
    monkeypatch.setattr(
        instance_infer,
        "load_instance_localizer",
        lambda _path, device=None: object(),
    )
    monkeypatch.setattr(
        instance_infer,
        "_predict_maps",
        lambda _model, _views, device=None: (fg, dist, center, boundary),
    )
    real_decode = instance_infer.decode_instances

    def spy_decode(
        arg_fg: np.ndarray,
        arg_dist: np.ndarray,
        arg_center: np.ndarray,
        arg_boundary: np.ndarray,
        *,
        fg_threshold: float,
        peak_threshold: float,
        min_distance: int,
    ) -> list[np.ndarray]:
        captured["thresholds"] = {
            "fg": fg_threshold,
            "peak": peak_threshold,
            "min_distance": min_distance,
        }
        return real_decode(
            arg_fg,
            arg_dist,
            arg_center,
            arg_boundary,
            fg_threshold=fg_threshold,
            peak_threshold=peak_threshold,
            min_distance=min_distance,
        )

    monkeypatch.setattr(instance_infer, "decode_instances", spy_decode)

    result = instance_infer.infer_instance_aoi(
        root=tmp_path,
        crop="circlestone",
        model_path=model_path,
        device="cpu",
    )
    assert captured["thresholds"] == {"fg": 0.45, "peak": 0.30, "min_distance": 3}
    assert result["detector"] == "instance_localizer"
    assert result["proposals"] == 1

    payload = json.loads(
        (tmp_path / "data_hires" / "frontier" / "predictions" / "circlestone.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["meta"]["detector"] == "instance_localizer"
    assert payload["meta"]["sam_used"] is False
    proposal = payload["proposals"][0]
    assert proposal["id"].startswith("frontier-circlestone-")
    assert proposal["source"] == "frontier"
    assert proposal["name"] == "circlestone frontier 1"
    assert len(proposal["points"]) >= 3
    assert proposal["area_px"] > 0
    assert proposal["score"] == pytest.approx(0.72)


def test_infer_all_routes_arizona_crops_to_instance_detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import earthmark.frontier.infer as infer_mod
    import earthmark.frontier.instance_infer as instance_infer

    calls: list[tuple[str, str]] = []
    az_model = tmp_path / "localizer_arizona_instance_all" / "best.pt"
    az_model.parent.mkdir(parents=True)
    az_model.write_bytes(b"az")
    default_model = tmp_path / "localizer_terrain" / "best.pt"
    default_model.parent.mkdir(parents=True)
    default_model.write_bytes(b"ter")

    def fake_instance_aoi(*, root: Path, crop: str, model_path: Path, device: str | None = None) -> dict[str, object]:
        calls.append(("instance", crop))
        return {"crop": crop, "proposals": 0}

    def fake_aoi(**kwargs: object) -> dict[str, object]:
        calls.append(("legacy", str(kwargs["crop"])))
        return {"crop": kwargs["crop"], "proposals": 0}

    monkeypatch.setattr(instance_infer, "infer_instance_aoi", fake_instance_aoi)
    monkeypatch.setattr(infer_mod, "infer_aoi", fake_aoi)

    infer_mod.infer_all(
        root=tmp_path,
        localizer_path=default_model,
        crops=["circlestone", "chactun_demo"],
        localizer_arizona=az_model,
        arizona_crops={"circlestone"},
        instance_arizona=True,
    )
    assert calls == [("instance", "circlestone"), ("legacy", "chactun_demo")]
