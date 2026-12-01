from __future__ import annotations

from pathlib import Path

import pytest

from earthmark.frontier.evaluate_instance import evaluate_arizona_instance_cv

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
    assert report["human_count"] == 102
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
