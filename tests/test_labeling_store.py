"""Focused tests for the labeling store."""

from __future__ import annotations

import importlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

store_module = importlib.import_module("scripts.labeling.store")
app_module = importlib.import_module("scripts.labeling.app")
LabelStore = store_module.LabelStore
CropNotFoundError = store_module.CropNotFoundError
dedupe_polygons = store_module.dedupe_polygons

META = {
    "half_m": 60,
    "west": -111.0,
    "south": 33.0,
    "east": -110.999,
    "north": 33.001,
    "size": [1024, 1024],
}


def _square(x: float, y: float, size: float = 40.0) -> list[list[float]]:
    return [
        [float(x), float(y)],
        [float(x + size), float(y)],
        [float(x + size), float(y + size)],
        [float(x), float(y + size)],
    ]


def _root(
    tmp_path: Path,
    crops: list[str],
    *,
    roles: dict[str, dict[str, str]] | None = None,
    lidar: list[str] | None = None,
) -> Path:
    root = tmp_path / "repo"
    crops_dir = root / "data_hires" / "annotation_crops"
    crops_dir.mkdir(parents=True)
    for crop in crops:
        (crops_dir / f"{crop}.json").write_text(json.dumps(META), encoding="utf-8")
        (crops_dir / f"{crop}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "data_hires" / "lidar_crops").mkdir(parents=True)
    for crop in lidar or []:
        (root / "data_hires" / "lidar_crops" / f"{crop}.png").write_bytes(
            b"\x89PNG\r\n\x1a\n"
        )
    config_dir = root / "configs" / "regions"
    config_dir.mkdir(parents=True)
    config_dir.joinpath("az_hires.yaml").write_text(
        json.dumps({"aois": roles or {}}), encoding="utf-8"
    )
    return root


def _label_path(root: Path, crop: str) -> Path:
    return root / "data_hires" / "human_labels" / f"{crop}.json"


def test_reviewed_empty_is_persisted_atomically(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)

    result = store.save("alpha", {"polygons": [], "lines": [], "reviewed": True})

    assert result == {"saved": 0, "lines": 0, "reviewed": True}
    path = _label_path(root, "alpha")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["polygons"] == []
    assert payload["lines"] == []
    assert payload["reviewed"] is True
    assert payload["updated"]
    assert not list(path.parent.glob("*.tmp"))
    task = store.task("alpha")
    assert task["status"] == "reviewed-empty"
    assert task["labeled"] is True


def test_empty_unreviewed_removes_label_file(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    store.save("alpha", {"polygons": [_square(100, 100)]})
    path = _label_path(root, "alpha")
    assert path.is_file()

    result = store.save(
        "alpha", {"polygons": [], "lines": [], "reviewed": False}
    )

    assert result == {"saved": 0, "lines": 0, "reviewed": False}
    assert not path.exists()
    assert store.task("alpha")["status"] == "unreviewed"


def test_dedupe_containment_near_duplicate_and_point_cleanup(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    big = _square(100, 100, 100)
    small = _square(120, 120, 20)
    assert dedupe_polygons([big, small]) == [big]
    assert dedupe_polygons([small, big]) == [big]

    repeated = [
        [100, 100],
        [100, 100],
        [140, 100],
        [140, 140],
        [100, 140],
        [100, 100],
    ]
    result = store.save(
        "alpha",
        {
            "polygons": [repeated, _square(101, 101, 40), _square(500, 500, 40)],
            "lines": [[[10, 10], [10, 10], [30, 30]]],
        },
    )
    assert result["saved"] == 2
    payload = json.loads(_label_path(root, "alpha").read_text(encoding="utf-8"))
    assert payload["polygons"] == [_square(100, 100, 40), _square(500, 500, 40)]
    assert payload["lines"] == [[[10.0, 10.0], [30.0, 30.0]]]


def test_short_polygon_is_dropped(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    result = store.save("alpha", {"polygons": [[[0, 0], [10, 10]]]})
    assert result == {"saved": 0, "lines": 0, "reviewed": False}
    assert not _label_path(root, "alpha").exists()


def test_mixed_export_geometry_and_split_inheritance(tmp_path: Path) -> None:
    root = _root(
        tmp_path,
        ["site_s2", "reviewed_only"],
        roles={"site": {"role": "train"}},
    )
    store = LabelStore(root)
    store.save(
        "site_s2",
        {
            "polygons": [_square(100, 100)],
            "lines": [[[10, 10], [20, 20], [30, 10]]],
            "notes": "mixed crop",
        },
    )
    store.save("reviewed_only", {"reviewed": True})

    result = store.export()

    assert result["exported"] == 2
    assert result["by_geometry"] == {"LineString": 1, "Polygon": 1}
    assert store.gpkg_path.is_file()
    payload = json.loads(store.geojson_path.read_text(encoding="utf-8"))
    features = payload["features"]
    assert len(features) == 2
    by_type = {feature["properties"]["type"]: feature for feature in features}
    assert set(by_type) == {"structure", "linear_feature"}
    assert by_type["structure"]["geometry"]["type"] == "Polygon"
    assert by_type["linear_feature"]["geometry"]["type"] == "LineString"
    for feature in features:
        props = feature["properties"]
        assert props["site_id"] == "site_s2"
        assert props["crop"] == "site_s2"
        assert props["split"] == 2
        assert props["annotator"] == "human"
        assert props["confidence"] == "high"
        assert props["geometry_type"] in {"Polygon", "LineString"}


def test_concurrent_writes_do_not_collide_between_crops(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha", "beta"])
    store = LabelStore(root)

    def writer(crop: str, offset: float) -> None:
        for _ in range(20):
            store.save(crop, {"polygons": [_square(offset, offset)]})

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(writer, "alpha", 10.0),
            pool.submit(writer, "beta", 500.0),
        ]
        for future in futures:
            future.result()

    alpha = json.loads(_label_path(root, "alpha").read_text(encoding="utf-8"))
    beta = json.loads(_label_path(root, "beta").read_text(encoding="utf-8"))
    assert len(alpha["polygons"]) == 1
    assert len(beta["polygons"]) == 1
    assert alpha["polygons"][0][0] == [10.0, 10.0]
    assert beta["polygons"][0][0] == [500.0, 500.0]

    store.save("alpha", {"polygons": [_square(300, 300)]})
    alpha = json.loads(_label_path(root, "alpha").read_text(encoding="utf-8"))
    assert alpha["polygons"][0][0] == [300.0, 300.0]


def test_status_counts_and_listing_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crops = ["ai_reviewed", "plain", "labeled", "empty_reviewed"]
    root = _root(tmp_path, crops, lidar=["plain"])
    store = LabelStore(root)
    store.save("ai_reviewed", {"reviewed": True})
    store.save("labeled", {"polygons": [_square(100, 100)]})
    store.save("empty_reviewed", {"reviewed": True})

    proposal = {
        "id": "s1",
        "source": "codex_fill",
        "name": "compound",
        "points": _square(200, 200),
        "score": 0.7,
        "area_px": 1600.0,
    }

    def fake_suggestions(
        crop: str, meta: dict[str, object], repo_root: Path
    ) -> list[dict[str, object]]:
        assert repo_root == root
        return [proposal] if crop == "ai_reviewed" else []

    monkeypatch.setattr(store_module, "_load_suggestions", fake_suggestions)

    tasks = store.tasks()

    assert [task["crop"] for task in tasks] == [
        "ai_reviewed",
        "plain",
        "empty_reviewed",
        "labeled",
    ]
    counts = Counter(task["status"] for task in tasks)
    assert counts == {
        "reviewed-empty": 2,
        "unreviewed": 1,
        "labeled": 1,
    }
    first = tasks[0]
    assert first["ai"] == [proposal]
    assert first["labeled"] is True
    plain = next(task for task in tasks if task["crop"] == "plain")
    assert plain["lidar"] == "/lidar/plain.png"
    assert plain["image"] == "/images/plain.png"


def test_suppression_only_and_notes_only_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, ["alpha", "beta"])
    store = LabelStore(root)
    proposal = {
        "id": "codex_fill-a",
        "source": "codex_fill",
        "name": "a",
        "points": _square(10, 10),
        "score": 0.9,
        "area_px": 1600.0,
    }

    def fake_suggestions(
        crop: str, meta: dict[str, object], repo_root: Path
    ) -> list[dict[str, object]]:
        assert repo_root == root
        return [proposal] if crop == "alpha" else []

    monkeypatch.setattr(store_module, "_load_suggestions", fake_suggestions)

    suppression = store.save(
        "alpha", {"suppressed_ai": ["codex_fill-a"], "suppress_ai": False}
    )
    assert suppression == {"saved": 0, "lines": 0, "reviewed": False}
    assert _label_path(root, "alpha").is_file()
    task = store.task("alpha")
    assert task["human"]["suppressed_ai"] == ["codex_fill-a"]
    assert task["ai"] == []

    notes = store.save("beta", {"notes": "looked at it"})
    assert notes == {"saved": 0, "lines": 0, "reviewed": False}
    assert _label_path(root, "beta").is_file()
    assert store.human("beta")["notes"] == "looked at it"

    store.save("beta", {"notes": ""})
    assert not _label_path(root, "beta").exists()


def test_suppression_keeps_string_ids_and_legacy_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    proposals = [
        {
            "id": "codex_fill-a",
            "source": "codex_fill",
            "name": "a",
            "points": _square(10, 10),
            "score": 0.9,
            "area_px": 1600.0,
        },
        {
            "id": "codex_fill-b",
            "source": "codex_fill",
            "name": "b",
            "points": _square(100, 100),
            "score": 0.8,
            "area_px": 1600.0,
        },
        {
            "id": "codex_fill-c",
            "source": "codex_fill",
            "name": "c",
            "points": _square(300, 300),
            "score": 0.7,
            "area_px": 1600.0,
        },
    ]

    def fake_suggestions(
        crop: str, meta: dict[str, object], repo_root: Path
    ) -> list[dict[str, object]]:
        assert repo_root == root
        return proposals

    monkeypatch.setattr(store_module, "_load_suggestions", fake_suggestions)
    store.save(
        "alpha",
        {"reviewed": True, "suppressed_ai": ["codex_fill-b", 0]},
    )

    payload = json.loads(_label_path(root, "alpha").read_text(encoding="utf-8"))
    assert payload["suppressed_ai"] == ["codex_fill-b", 0]
    task = store.task("alpha")
    assert [item["id"] for item in task["ai"]] == ["codex_fill-c"]


def test_lidar_prefers_high_res_then_legacy(tmp_path: Path) -> None:
    root = _root(
        tmp_path,
        ["legacy", "high_res", "high_res_both", "no_lidar"],
        lidar=["legacy", "high_res_both"],
    )
    for crop in ("high_res", "high_res_both"):
        directory = root / "data_hires" / "lidar_hi" / crop
        directory.mkdir(parents=True)
        (directory / "lrm_0p5m.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    store = LabelStore(root)

    legacy = root / "data_hires" / "lidar_crops" / "legacy.png"
    high_res = root / "data_hires" / "lidar_hi" / "high_res" / "lrm_0p5m.png"
    high_res_both = (
        root / "data_hires" / "lidar_hi" / "high_res_both" / "lrm_0p5m.png"
    )

    assert store.image_path("legacy", lidar=True) == legacy
    assert store.image_path("high_res", lidar=True) == high_res
    assert store.image_path("high_res_both", lidar=True) == high_res_both
    assert store.task("high_res")["lidar"] == "/lidar/high_res.png"
    assert store.image_path("high_res") == (
        root / "data_hires" / "annotation_crops" / "high_res.png"
    )
    with pytest.raises(CropNotFoundError):
        store.image_path("no_lidar", lidar=True)


def test_app_routes_use_configured_store(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"], lidar=["alpha"])
    store = LabelStore(root)
    previous = app_module.app.state.store
    app_module.app.state.store = store
    try:
        client = TestClient(app_module.app)
        response = client.post(
            "/api/labels/alpha",
            json={
                "polygons": [_square(100, 100)],
                "lines": [_square(10, 10, 5)[:2]],
                "suppressed_ai": ["codex_fill-abc", 1],
            },
        )
        assert response.status_code == 200
        assert response.json()["saved"] == 1
        assert json.loads(_label_path(root, "alpha").read_text(encoding="utf-8"))[
            "suppressed_ai"
        ] == ["codex_fill-abc", 1]
        assert client.get("/api/tasks/alpha").json()["status"] == "labeled"
        assert client.get("/images/alpha.png").content.startswith(b"\x89PNG")
        assert client.get("/lidar/alpha.png").content.startswith(b"\x89PNG")
        exported = client.get("/api/export.geojson")
        assert exported.status_code == 200
        assert exported.json()["type"] == "FeatureCollection"
        assert client.get("/images/missing.png").status_code == 404
    finally:
        app_module.app.state.store = previous
