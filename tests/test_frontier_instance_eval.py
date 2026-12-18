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
    assert report["fp_per_km2_mean"] <= 1e-12


def test_instance_manifest_is_native_resolution_with_fixed_stats() -> None:
    if not MANIFEST.is_file():
        pytest.skip("local Arizona instance tiles absent")
    from earthmark.frontier.instance_data import INSTANCE_GSD_M

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["gsd_m"] == INSTANCE_GSD_M
    assert manifest["stats"].endswith("instance_stats.json")
    for row in manifest["tiles"]:
        assert row["mpp"] == pytest.approx(INSTANCE_GSD_M, abs=0.002)
    stats = json.loads(Path(manifest["stats"]).read_text(encoding="utf-8"))
    assert len(stats["low"]) == 10
    assert len(stats["high"]) == 10
    assert all(high > low for low, high in zip(stats["low"], stats["high"], strict=True))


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
    ref_ious, matched = greedy_match_instances([reference], [noisy_big, exact], iou_threshold=0.30)
    assert matched == 1
    assert ref_ious == [pytest.approx(1.0)]


def test_infer_instance_aoi_uses_saved_thresholds_and_fg_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from earthmark.frontier import instance_infer

    stats_dir = tmp_path / "data" / "frontier" / "raw" / "arizona"
    stats_dir.mkdir(parents=True)
    (stats_dir / "instance_stats.json").write_text(
        json.dumps({"low": [0.0] * 10, "high": [1.0] * 10}),
        encoding="utf-8",
    )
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
        lambda _root, _crop, out_px, fast=False: (
            np.zeros((8, out_px, out_px), dtype=np.float32),
            {},
        ),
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
    from earthmark.frontier import instance_infer

    calls: list[tuple[str, str]] = []
    az_model = tmp_path / "localizer_arizona_instance_all" / "best.pt"
    az_model.parent.mkdir(parents=True)
    az_model.write_bytes(b"az")
    default_model = tmp_path / "localizer_terrain" / "best.pt"
    default_model.parent.mkdir(parents=True)
    default_model.write_bytes(b"ter")

    def fake_instance_aoi(
        *, root: Path, crop: str, model_path: Path, device: str | None = None
    ) -> dict[str, object]:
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


def test_synthetic_filter_drops_fold0_source_terrain(tmp_path: Path) -> None:
    from earthmark.frontier.small_structure_train import _synthetic_paths  # ruff: ignore[import-private-name]

    synthetic_dir = tmp_path / "instance_synthetic"
    synthetic_dir.mkdir()
    for name in ("synthetic_000.npz", "synthetic_017.npz"):
        (synthetic_dir / name).write_bytes(b"stub")
    (tmp_path / "instance_synthetic_manifest.json").write_text(
        json.dumps(
            {
                "records": [
                    {
                        "tile": "synthetic_000.npz",
                        "source": "data_hires/derived/flagstaff/dem_1m.tif",
                    },
                    {
                        "tile": "synthetic_017.npz",
                        "source": "data_hires/derived/perry_mesa/dem_1m.tif",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    selected = _synthetic_paths(synthetic_dir, set())
    assert [path.name for path in selected] == ["synthetic_000.npz"]


def test_synthetic_filter_requires_manifest(tmp_path: Path) -> None:
    from earthmark.frontier.small_structure_train import _synthetic_paths  # ruff: ignore[import-private-name]

    synthetic_dir = tmp_path / "instance_synthetic"
    synthetic_dir.mkdir()
    (synthetic_dir / "synthetic_000.npz").write_bytes(b"stub")
    with pytest.raises(FileNotFoundError, match="instance_synthetic_manifest"):
        _synthetic_paths(synthetic_dir, set())


def test_fold0_split_excludes_inner_validation_and_dedupes(tmp_path: Path) -> None:
    from earthmark.frontier.small_structure_train import _split_fit_val  # ruff: ignore[import-private-name]

    casa = tmp_path / "casa_grande.npz"
    casa.write_bytes(b"stub")
    fit, val = _split_fit_val(
        [casa, casa, tmp_path / "tuzigoot.npz"], inner_val_sites=("casa_grande",)
    )
    assert [path.stem for path in val] == ["casa_grande"]
    assert [path.stem for path in fit] == ["tuzigoot"]


def test_fold0_split_rejects_holdout_in_fit(tmp_path: Path) -> None:
    from earthmark.frontier.small_structure_train import _split_fit_val  # ruff: ignore[import-private-name]

    with pytest.raises(ValueError, match="fold-0 holdout"):
        _split_fit_val(
            [tmp_path / "perry_mesa_s1.npz", tmp_path / "tuzigoot.npz"],
            inner_val_sites=(),
        )


def test_suppress_duplicate_instances_keeps_highest_score() -> None:
    from earthmark.frontier.instance_eval import suppress_duplicate_instances

    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    other = np.zeros((8, 8), dtype=bool)
    other[2:6, 2:6] = True
    kept = suppress_duplicate_instances([mask, other], scores=[0.2, 0.9], iou_threshold=0.5)
    assert len(kept) == 1
    assert kept[0].sum() == mask.sum()
    assert suppress_duplicate_instances([mask], max_area_px=4) == []


def test_decode_instances_rejects_unknown_seed_mode() -> None:
    from earthmark.frontier.instance_eval import decode_instances

    maps = [np.zeros((16, 16), dtype=np.float32) for _ in range(4)]
    with pytest.raises(ValueError, match="seed mode"):
        decode_instances(*maps, seed_mode="not-a-mode")


def test_decode_ensemble_returns_a_single_object_mask() -> None:
    from earthmark.frontier.instance_eval import decode_ensemble

    shape = (32, 32)
    fg = np.zeros(shape, dtype=np.float32)
    dist = np.zeros(shape, dtype=np.float32)
    center = np.zeros(shape, dtype=np.float32)
    boundary = np.zeros(shape, dtype=np.float32)
    fg[8:24, 8:24] = 0.95
    dist[8:24, 8:24] = 0.9
    center[15, 15] = 0.95
    boundary[8:24, 8] = 0.9
    boundary[8:24, 23] = 0.9
    maps = (fg, dist, center, boundary)
    instances = decode_ensemble(maps, maps, fg_threshold=0.5, peak_threshold=0.1)
    assert instances
    assert instances[0][15, 15]
    assert instances[0].sum() >= 36


def test_instance_stats_digest_detects_normalization_change() -> None:
    from earthmark.frontier.instance_data import instance_stats_digest

    base = {"low": [0.0] * 10, "high": [1.0] * 10}
    assert instance_stats_digest(base) == instance_stats_digest({**base, "tiles": ["x"]})
    changed = {"low": [0.0] * 10, "high": [1.0] * 9 + [2.0]}
    assert instance_stats_digest(base) != instance_stats_digest(changed)


def test_propose_site_bbox_returns_largest_component() -> None:
    from earthmark.frontier.instance_eval import propose_site_bbox

    fg = np.zeros((32, 32), dtype=np.float32)
    fg[4:12, 4:12] = 0.9
    fg[20:24, 20:24] = 0.8
    assert propose_site_bbox(fg, threshold=0.2) == (4, 4, 12, 12)
    assert propose_site_bbox(np.zeros_like(fg), threshold=0.2) is None
