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
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

if TYPE_CHECKING:
    from types import ModuleType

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
    assert item["score"] == 0.0  # ruff: ignore[float-equality-comparison] -- exact merged score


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
    bent_bar: list[list[float]] = [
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
    bowtie: list[list[float]] = [[300, 300], [360, 360], [360, 300], [300, 360]]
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
        ("heldout_03", 2, 2),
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


def test_frontier_line_proposals_survive_two_points_and_simplify(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    directory = root / "data_hires" / "frontier" / "predictions"
    directory.mkdir(parents=True)
    (directory / "test_crop.json").write_text(
        json.dumps(
            {
                "proposals": [
                    {
                        "id": "line-short",
                        "kind": "line",
                        "points": [[10, 10], [30, 40]],
                        "score": 0.2,
                    },
                    {
                        "id": "line-collinear",
                        "kind": "line",
                        "points": [[100, 100], [150, 100], [200, 100]],
                        "score": 0.3,
                    },
                    {
                        "id": "poly",
                        "kind": "polygon",
                        "points": _square(300, 300, 340, 340),
                        "score": 0.9,
                    },
                    {
                        "id": "line-one-point",
                        "kind": "line",
                        "points": [[0, 0]],
                        "score": 0.1,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    items = load_suggestions("test_crop", META, root)
    by_id = {item["id"]: item for item in items}
    assert by_id["line-short"]["kind"] == "line"
    assert by_id["line-short"]["points"] == [[10.0, 10.0], [30.0, 40.0]]
    assert by_id["line-collinear"]["kind"] == "line"
    assert by_id["line-collinear"]["points"] == [[100.0, 100.0], [200.0, 100.0]]
    assert by_id["poly"]["kind"] == "polygon"
    assert len(by_id["poly"]["points"]) >= 3
    assert "line-one-point" not in by_id


def test_frontier_dedupes_polygons_and_lines(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    directory = root / "data_hires" / "frontier" / "predictions"
    directory.mkdir(parents=True)
    (directory / "test_crop.json").write_text(
        json.dumps(
            {
                "proposals": [
                    {
                        "id": "poly-a",
                        "kind": "polygon",
                        "points": _square(100, 100, 200, 200),
                        "score": 0.8,
                    },
                    {
                        "id": "poly-b",
                        "kind": "polygon",
                        "points": _square(102, 102, 202, 202),
                        "score": 0.7,
                    },
                    {
                        "id": "line-a",
                        "kind": "line",
                        "points": [[0, 0], [10, 10]],
                        "score": 0.5,
                    },
                    {
                        "id": "line-b",
                        "kind": "line",
                        "points": [[10, 10], [0, 0]],
                        "score": 0.4,
                    },
                    {
                        "id": "line-c",
                        "kind": "line",
                        "points": [[0, 0], [20, 20]],
                        "score": 0.3,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    items = load_suggestions("test_crop", META, root)
    polygon_ids = [item["id"] for item in items if item["kind"] == "polygon"]
    line_ids = [item["id"] for item in items if item["kind"] == "line"]
    assert polygon_ids == ["poly-a"]
    assert line_ids == ["line-a", "line-c"]


def test_frontier_polygon_smoothing_removes_collinear_vertices(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    directory = root / "data_hires" / "frontier" / "predictions"
    directory.mkdir(parents=True)
    ring = [
        [100, 100],
        [150, 100],
        [200, 100],
        [200, 150],
        [200, 200],
        [150, 200],
        [100, 200],
        [100, 150],
    ]
    (directory / "test_crop.json").write_text(
        json.dumps(
            {
                "proposals": [
                    {
                        "id": "poly",
                        "kind": "polygon",
                        "points": ring,
                        "score": 0.9,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    (item,) = load_suggestions("test_crop", META, root)
    points = item["points"]
    assert len(points) < len(ring)
    assert all(points[index] != points[index + 1] for index in range(len(points) - 1))
    assert Polygon(points).is_valid


def test_refined_geojson_precedes_original_and_reads_reason(tmp_path: Path) -> None:
    _write_crop(
        tmp_path,
        [_feature(_square(100, 100, 200, 200), description="original outline")],
    )
    directory = tmp_path / "data_hires" / "codex_fill" / "test_crop"
    refined = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "A",
                "name": "refined room",
                "reason": "straight wall edges in satellite and lidar",
                "properties": {"confidence": 0.81},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[110, 110], [150, 110], [150, 150], [110, 150], [110, 110]]],
                },
            }
        ],
    }
    (directory / "structures.refined.geojson").write_text(json.dumps(refined), encoding="utf-8")
    suggestions = _load(tmp_path)
    assert len(suggestions) == 1
    assert suggestions[0]["name"] == "refined room"
    assert "satellite and lidar" in suggestions[0]["description"]
    assert 30 * 30 < suggestions[0]["area_px"] < 50 * 50
