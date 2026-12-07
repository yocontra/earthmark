from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio

from earthmark.frontier.dataset import _read_mask  # ruff: ignore[import-private-name] -- testing the private mask reader
from earthmark.frontier.proposals import (
    candidate_features,
    localizer_candidates,
    merge_candidates,
    sam_candidates,
)
from earthmark.frontier.synthetic import generate
from earthmark.frontier.views import derive_chactun_views

ROOT = Path(__file__).resolve().parents[1]
MASK_DIR = ROOT / "data/frontier/raw/chactun/masks/masks"


def test_chactun_mask_polarity_known_tiles() -> None:
    structure_path = MASK_DIR / "tile_220_mask_building.tif"
    if not structure_path.is_file():
        pytest.skip("Chactún mask tile absent")
    with rasterio.open(structure_path) as ds:
        raw = ds.read(1)
        shape = raw.shape
        zeros = int((raw == 0).sum())
        whites = int((raw == 255).sum())
    assert zeros == 7097
    assert whites == 223303
    mask = _read_mask(structure_path, shape)
    assert int(mask.sum()) == zeros


def test_derive_chactun_views_uses_all_panels() -> None:
    rng = np.random.default_rng(1)
    panels = rng.random((3, 64, 64)).astype(np.float32)
    views = derive_chactun_views(panels)
    assert views.shape == (6, 64, 64)
    assert np.isfinite(views).all()
    changed = panels.copy()
    changed[1] = np.clip(changed[1] + 0.25, 0.0, 1.0)
    assert not np.allclose(views, derive_chactun_views(changed))
    for panel in range(panels.shape[0]):
        changed = panels.copy()
        changed[panel] = np.clip(changed[panel] + 0.25, 0.0, 1.0)
        assert not np.allclose(views, derive_chactun_views(changed))


def test_synthetic_target_is_filled_footprint() -> None:
    tile = next(
        item
        for item in (generate(seed) for seed in range(1, 200))
        if item.category == "positive"
        and item.meta.get("primitive") in {"ring", "compound"}
        and item.mask.sum() >= 4 * int(item.meta.get("wall_pixels", 0))
    )
    assert tile.mask.sum() > 500
    assert int(tile.meta["wall_pixels"]) >= 1


def test_candidates_merge_and_features_are_finite() -> None:
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[10:30, 12:32] = 0.9
    first = localizer_candidates(probability, threshold=0.45, resolution_m=0.5)
    second = localizer_candidates(probability, threshold=0.45, resolution_m=0.5)
    assert len(first) == 1
    assert len(merge_candidates([first, second])) == 1
    candidate = first[0]
    vector = candidate_features(candidate, probability)
    assert vector.shape == (64,)
    assert np.isfinite(vector).all()
    assert candidate.area_m2 >= 3.0


def test_sam_missing_checkpoint_is_explicitly_unavailable(tmp_path: Path) -> None:
    views = np.zeros((8, 64, 64), dtype=np.float32)
    candidates, backend = sam_candidates(views, checkpoint=tmp_path / "missing.pth")
    assert candidates == []
    assert backend == "unavailable"


def test_npz_localizer_excludes_and_keeps_mask_channels(tmp_path: Path) -> None:
    from earthmark.frontier.dataset import NpzLocalizerDataset

    for name in ("keep", "drop"):
        np.savez_compressed(
            tmp_path / f"{name}.npz",
            views=np.zeros((8, 32, 32), dtype=np.float32),
            mask=np.zeros((32, 32), dtype=np.float32),
        )
    dataset = NpzLocalizerDataset(
        list(tmp_path.glob("*.npz")),
        size=16,
        exclude={"drop"},
    )
    assert [path.stem for path in dataset.paths] == ["keep"]
    sample = dataset[0]
    assert sample["image"].shape == (6, 16, 16)
    assert sample["mask"].shape == (1, 16, 16)
