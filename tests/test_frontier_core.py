from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from earthmark.frontier.agent import TeacherUnavailable, parse_json
from earthmark.frontier.corpus import (
    MANIFEST_COLUMNS,
    manifest_summary,
    verify_no_human,
    write_manifest,
)
from earthmark.frontier.localizer import build_localizer, polygons_from_mask
from earthmark.frontier.views import derive_views
from earthmark.frontier.world_model import world_model_smoke

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _load_suggestions() -> ModuleType:
    path = ROOT / "scripts" / "labeling" / "suggestions.py"
    spec = importlib.util.spec_from_file_location("frontier_labeling_suggestions", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


load_suggestions = _load_suggestions().load_suggestions


def _row(index: int, *, label_path: str = "data/frontier/raw/public/mask.tif") -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(MANIFEST_COLUMNS, "")
    row.update(
        {
            "tile_id": f"tile_{index}",
            "source": "synthetic",
            "region": "test",
            "biome": "test",
            "split": "train",
            "crs": "EPSG:32612",
            "gsd_m": 0.5,
            "fov_m": 240.0,
            "dem_path": "data/frontier/raw/public/dem.tif",
            "label_path": label_path,
            "label_kind": "public_external_mask",
            "license": "CC BY 4.0",
            "sha256": "0" * 64,
            "cached": True,
        }
    )
    return row


def test_manifest_guard_rejects_human_paths(tmp_path: Path) -> None:
    path = write_manifest([_row(1)], tmp_path / "manifest.parquet")
    report = verify_no_human(path)
    assert report.ok
    assert report.train_rows == 1
    with pytest.raises(ValueError, match="human-derived"):
        write_manifest(
            [_row(2, label_path="data_hires/labels/human_labels/x.json")], tmp_path / "bad.parquet"
        )

    table = pq.read_table(path)
    rows = table.to_pylist()
    rows[0]["label_path"] = "data_hires/labels/sample_frozen.gpkg"
    pq.write_table(pa.Table.from_pylist(rows), path)
    failed = verify_no_human(path)
    assert not failed.ok
    assert failed.human_rows == 1


def test_manifest_summary(tmp_path: Path) -> None:
    path = write_manifest([_row(1), _row(2)], tmp_path / "manifest.parquet")
    summary = manifest_summary(path)
    assert summary["rows"] == 2
    assert summary["splits"] == {"train": 2}
    assert summary["total_fov_km2"] == pytest.approx(2 * 240.0**2 / 1e6)


def test_derive_views_are_finite_and_metric() -> None:
    rng = np.random.default_rng(1)
    dem = rng.normal(0.0, 1.0, (64, 64)).astype(np.float32)
    views = derive_views(dem, 0.5, fast=True)
    assert views.shape == (8, 64, 64)
    assert np.isfinite(views).all()
    assert views.min() >= -0.001
    assert views.max() <= 1.001


def test_world_model_fallback_residual() -> None:
    result = world_model_smoke(device="cpu")
    assert result["embedding_shape"] == [1024]
    assert result["finite"]
    assert result["residual_positive"]
    assert result["residual_differs"]
    assert result["backend"] == "fallback"


def test_localizer_forward_shape() -> None:
    model = build_localizer(pretrained=False)
    with torch.no_grad():
        output = model(torch.zeros(1, 6, 128, 128))
    assert output.shape == (1, 1, 128, 128)


def test_polygonization_metric_filter() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    polygons = polygons_from_mask(mask, resolution_m=0.5)
    assert len(polygons) == 1
    assert polygons[0].area > 0


def test_parse_json_rejects_text_and_bad_class() -> None:
    parsed = parse_json(
        'Here: {"archaeological": true, "class": "enclosure", '
        '"confidence": 0.8, "evidence": "wall"}'
    )
    assert parsed["archaeological"] is True
    assert parsed["class"] == "enclosure"
    with pytest.raises(TeacherUnavailable):
        parse_json("no json")
    with pytest.raises(TeacherUnavailable):
        parse_json('{"archaeological": "yes", "class": "enclosure", "confidence": 0.8}')


def test_frontier_predictions_take_precedence(tmp_path: Path) -> None:
    root = tmp_path
    target = root / "data_hires" / "frontier" / "predictions" / "circlestone.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(
            {
                "crop": "circlestone",
                "proposals": [
                    {
                        "id": "frontier-circlestone-0001",
                        "points": [[10, 10], [30, 10], [30, 30], [10, 30]],
                        "score": 0.82,
                        "area_px": 400,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    meta = {"half_m": 100, "size": [1024, 1024]}
    suggestions = load_suggestions("circlestone", meta, root)
    assert len(suggestions) == 1
    assert suggestions[0]["source"] == "frontier"
    assert suggestions[0]["score"] == pytest.approx(0.82)
