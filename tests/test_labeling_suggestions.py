"""Focused tests for ``scripts.labeling.suggestions``.

These cover the postprocessor contract: merge fragments, reject slivers and
road/wall artifacts, emit valid pixel-space polygons, keep ids stable, and keep
a known pueblo from regressing into a wall of fragments.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]


def _load_module() -> ModuleType:
    path = ROOT / "scripts" / "labeling" / "suggestions.py"
    spec = importlib.util.spec_from_file_location("labeling_suggestions", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_SUGGESTIONS = _load_module()
MAX_SUGGESTIONS = _SUGGESTIONS.MAX_SUGGESTIONS
load_suggestions = _SUGGESTIONS.load_suggestions
META: dict[str, Any] = {"half_m": 100.0, "size": [1024, 1024]}


def _feature(
    points: list[list[float]],
    *,
    kind: str = "structure",
    description: str = "",
    geometry_type: str = "Polygon",
) -> dict[str, Any]:
    coordinates: Any = [points]
    if geometry_type == "MultiPolygon":
        coordinates = [[points]]
    return {
        "type": "Feature",
        "properties": {"kind": kind, "description": description},
        "geometry": {"type": geometry_type, "coordinates": coordinates},
    }


def _write_crop(
    tmp_path: Path,
    crops: list[dict[str, Any]],
    *,
    crop: str = "test_crop",
    red: tuple[int, int, int, int] | None = None,
) -> Path:
    directory = tmp_path / "data_hires" / "codex_fill" / crop
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"type": "FeatureCollection", "features": crops}
    (directory / "structures.geojson").write_text(json.dumps(payload), encoding="utf-8")
    if red is not None:
        image = Image.new("RGB", (1024, 1024), (70, 70, 60))
        ImageDraw.Draw(image).rectangle(red, fill=(255, 0, 0))
        image.save(directory / "filled.png")
    return tmp_path


def _square(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _load(
    root: Path, crop: str = "test_crop", meta: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    return load_suggestions(crop, meta or META, root)


def test_merges_adjacent_fragments_into_one_compound(tmp_path: Path) -> None:
    _write_crop(
        tmp_path,
        [
            _feature(_square(100, 100, 120, 120), kind="room", description="west room"),
            _feature(_square(121, 100, 141, 120), kind="room", description="east room"),
        ],
    )
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    item = suggestions[0]
    assert item["name"] == "compound"
    assert "west room" in item["description"]
    assert "east room" in item["description"]
    assert item["area_px"] > 20 * 40  # merged, not one of the halves
    assert item["source"] == "codex_fill"
    assert item["score"] == 0.0


def test_rejects_sub_five_square_metre_sliver(tmp_path: Path) -> None:
    # 40x40 px at 5.12 px/m is ~61 m²; the 2x20 px fragment is ~1.5 m².
    _write_crop(
        tmp_path,
        [
            _feature(_square(200, 200, 240, 240), description="compound"),
            _feature(_square(600, 600, 602, 620), description="sliver"),
        ],
    )
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    assert suggestions[0]["area_px"] > 1000


def test_rejects_long_thin_road_or_wall(tmp_path: Path) -> None:
    _write_crop(
        tmp_path,
        [
            _feature(_square(200, 200, 240, 240), description="compound"),
            # 3 px x 400 px = ~45 m², aspect ~133: a road/wall, not a compound.
            _feature(_square(500, 100, 503, 500), description="road"),
        ],
    )
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    assert "road" not in suggestions[0]["description"]


def test_rejects_slender_l_shaped_artifact(tmp_path: Path) -> None:
    # 160x12 px bar plus a 12x40 px foot: aspect ~4, fill ~0.35.
    bent_bar = [
        [100, 100],
        [260, 100],
        [260, 112],
        [252, 112],
        [252, 140],
        [240, 140],
        [240, 112],
        [100, 112],
    ]
    _write_crop(
        tmp_path,
        [
            _feature(_square(300, 300, 340, 340), description="compound"),
            _feature(bent_bar, description="bent artifact"),
        ],
    )
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    assert "bent artifact" not in suggestions[0]["description"]


def test_output_is_valid_pixel_space_and_ids_are_stable(tmp_path: Path) -> None:
    outside = _square(-10, -10, 40, 40)
    bowtie = [[300, 300], [360, 360], [360, 300], [300, 360]]
    multipolygon = _feature(_square(500, 500, 540, 540), geometry_type="MultiPolygon")
    _write_crop(
        tmp_path,
        [
            _feature(outside, description="partly outside"),
            _feature(bowtie, description="invalid bowtie"),
            multipolygon,
            _feature(_square(700, 700, 760, 760), description="east compound"),
        ],
    )
    first = _load(tmp_path)
    second = _load(tmp_path)
    assert first
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert len({item["id"] for item in first}) == len(first)

    areas = [item["area_px"] for item in first]
    assert areas == sorted(areas, reverse=True)
    for item in first:
        assert set(item) == {"id", "source", "name", "points", "score", "area_px", "description"}
        assert len(item["points"]) >= 3
        assert item["area_px"] > 0
        assert all(0.0 <= x <= 1024.0 and 0.0 <= y <= 1024.0 for x, y in item["points"])
        polygon = Polygon(item["points"])
        assert polygon.is_valid
        assert polygon.area > 0


def test_ids_survive_feature_reordering(tmp_path: Path) -> None:
    west = _feature(_square(100, 100, 140, 140), description="west")
    east = _feature(_square(500, 500, 540, 540), description="east")
    _write_crop(tmp_path, [west, east])
    before = [item["id"] for item in _load(tmp_path)]
    _write_crop(tmp_path, [east, west])
    after = [item["id"] for item in _load(tmp_path)]
    assert sorted(before) == sorted(after)


def test_red_paint_fallback_when_vector_file_is_empty(tmp_path: Path) -> None:
    _write_crop(tmp_path, [], red=(100, 100, 160, 160))
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    item = suggestions[0]
    assert item["points"]
    assert all(0.0 <= x <= 1024.0 and 0.0 <= y <= 1024.0 for x, y in item["points"])
    assert "filled.png" in item["description"]
    assert item["area_px"] > 2000


def test_red_fallback_rejects_whole_image_paint(tmp_path: Path) -> None:
    _write_crop(tmp_path, [], red=(0, 0, 1023, 1023))
    assert _load(tmp_path) == []


def test_empty_crop_returns_empty(tmp_path: Path) -> None:
    _write_crop(tmp_path, [])
    assert _load(tmp_path) == []


@pytest.mark.parametrize(
    ("crop", "low", "high"),
    [
        ("heldout_03", 3, 6),
        ("kinishba", 1, 3),
        ("perry_mesa_s1", 1, 3),
        ("perry_mesa_s2", 0, 0),
        ("perry_mesa_s3", 2, 5),
        ("perry_mesa_s4", 1, 3),
        ("pueblo_grande_s1", 10, 20),
        ("tuzigoot", 1, 4),
        ("wupatki_s4", 1, 3),
    ],
)
def test_labeled_crop_regression_counts(crop: str, low: int, high: int) -> None:
    meta_path = ROOT / "data_hires" / "annotation_crops" / f"{crop}.json"
    if not meta_path.exists():
        pytest.skip(f"local crop data absent: {crop}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    suggestions = load_suggestions(crop, meta, ROOT)
    assert low <= len(suggestions) <= high
    assert len(suggestions) < MAX_SUGGESTIONS
    for item in suggestions:
        assert len(item["points"]) >= 3
        assert all(0.0 <= x <= 1024.0 and 0.0 <= y <= 1024.0 for x, y in item["points"])
