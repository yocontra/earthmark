"""Focused tests for the labeling store."""

from __future__ import annotations

import importlib
import json
import os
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
    audit: dict[str, str] | None = None,
) -> Path:
    root = tmp_path / "repo"
    crops_dir = root / "data_hires" / "annotation_crops"
    crops_dir.mkdir(parents=True)
    for crop in crops:
        (crops_dir / f"{crop}.json").write_text(json.dumps(META), encoding="utf-8")
        (crops_dir / f"{crop}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "data_hires" / "lidar_registered").mkdir(parents=True)
    for crop in lidar or []:
        (root / "data_hires" / "lidar_registered" / f"{crop}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    audit_dir = root / "data_hires" / "audit"
    audit_dir.mkdir(parents=True)
    statuses = dict.fromkeys(crops, "verified") if audit is None else audit
    audit_dir.joinpath("crop_audit.json").write_text(
        json.dumps({crop: {"status": status} for crop, status in statuses.items()}),
        encoding="utf-8",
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

    result = store.save("alpha", {"polygons": [], "lines": [], "reviewed": False})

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
    payload = store.geojson()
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

    proposal: dict[str, object] = {
        "id": "s1",
        "source": "codex_fill",
        "name": "compound",
        "kind": "polygon",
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
    assert plain["lidar"].startswith("/lidar/plain.png?v=")
    assert plain["image"].startswith("/images/plain.png?v=")


def test_suppression_only_and_notes_only_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, ["alpha", "beta"])
    store = LabelStore(root)
    proposal: dict[str, object] = {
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

    suppression = store.save("alpha", {"suppressed_ai": ["codex_fill-a"], "suppress_ai": False})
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
    proposals: list[dict[str, object]] = [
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


def test_lidar_prefers_high_res_then_registered(tmp_path: Path) -> None:
    root = _root(
        tmp_path,
        ["registered", "high_res", "high_res_both", "structure", "no_lidar"],
        lidar=["registered", "high_res_both"],
    )
    for crop in ("high_res", "high_res_both", "structure"):
        directory = root / "data_hires" / "lidar_hi" / crop
        directory.mkdir(parents=True)
        (directory / "lrm_0p5m.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "data_hires" / "lidar_hi" / "structure" / "structure_0p25m_preview.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
    )
    store = LabelStore(root)

    registered = root / "data_hires" / "lidar_registered" / "registered.png"
    assert store.task("registered")["lidar_label"] == "Registered terrain · 1 m"
    high_res = root / "data_hires" / "lidar_hi" / "high_res" / "lrm_0p5m.png"
    high_res_both = root / "data_hires" / "lidar_hi" / "high_res_both" / "lrm_0p5m.png"
    structure = root / "data_hires" / "lidar_hi" / "structure" / "structure_0p25m_preview.png"

    assert store.image_path("registered", lidar=True) == registered
    assert store.image_path("structure", lidar=True) == structure
    assert "structure view" in store.task("structure")["lidar_label"]
    assert store.image_path("high_res", lidar=True) == high_res
    assert store.image_path("high_res_both", lidar=True) == high_res_both
    assert store.task("high_res")["lidar"].startswith("/lidar/high_res.png?v=")
    assert store.image_path("high_res") == (
        root / "data_hires" / "annotation_crops" / "high_res.png"
    )
    with pytest.raises(CropNotFoundError):
        store.image_path("no_lidar", lidar=True)


def test_registered_dem_relief_serves_labeled_dem_fallback(tmp_path: Path) -> None:
    root = _root(tmp_path, ["dem_fallback"], lidar=["dem_fallback"])
    registered = root / "data_hires" / "lidar_registered" / "dem_fallback.png"
    registered.with_suffix(".json").write_text(
        json.dumps(
            {
                "kind": "dem_relief",
                "source": "USGS 3DEP",
                "native_resolution_m": 10,
            }
        ),
        encoding="utf-8",
    )
    store = LabelStore(root)

    assert store.image_path("dem_fallback", lidar=True) == registered
    task = store.task("dem_fallback")
    assert task["lidar"].startswith("/lidar/dem_fallback.png?v=")
    assert task["lidar_label"] == "3DEP DEM terrain · 10 m (no lidar)"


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
        labels_dir = root / "data_hires" / "labels"
        assert (labels_dir / "reviewed_labels.gpkg").is_file()
        assert not (labels_dir / "human.gpkg").exists()
        assert not (labels_dir / "human.geojson").exists()
        assert client.get("/images/missing.png").status_code == 404
    finally:
        app_module.app.state.store = previous


def test_task_serialization_preserves_two_point_line_proposals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    line: dict[str, object] = {
        "id": "frontier-alpha-wall-0",
        "source": "frontier",
        "name": "alpha wall 1",
        "kind": "line",
        "points": [[10.0, 10.0], [30.0, 40.0]],
        "score": 0.4,
        "area_px": 0.0,
    }
    polygon: dict[str, object] = {
        "id": "frontier-alpha-0",
        "source": "frontier",
        "name": "alpha structure",
        "kind": "polygon",
        "points": _square(100, 100),
        "score": 0.7,
        "area_px": 1600.0,
    }

    def fake_suggestions(
        crop: str, meta: dict[str, object], repo_root: Path
    ) -> list[dict[str, object]]:
        assert repo_root == root
        return [
            line,
            polygon,
            {"kind": "line", "points": [[0, 0]]},
            {"kind": "polygon", "points": [[0, 0], [10, 10]]},
            {"kind": None, "points": [[0, 0], [10, 0], [10, 10]]},
        ]

    monkeypatch.setattr(store_module, "_load_suggestions", fake_suggestions)

    task = store.task("alpha")

    assert [(item["kind"], len(item["points"])) for item in task["ai"]] == [
        ("line", 2),
        ("polygon", 4),
        ("polygon", 3),
    ]
    assert task["ai"][0]["points"] == [[10.0, 10.0], [30.0, 40.0]]
    assert task["ai"][0]["id"] == "frontier-alpha-wall-0"


def test_save_accepts_lines_and_rejects_non_verified_audits(tmp_path: Path) -> None:
    root = _root(
        tmp_path,
        ["verified_crop", "existing_crop", "unverified_crop", "excluded_crop", "no_entry"],
        audit={
            "verified_crop": "verified",
            "existing_crop": "existing_labels",
            "unverified_crop": "unverified",
            "excluded_crop": "excluded",
        },
    )
    store = LabelStore(root)
    previous = app_module.app.state.store
    app_module.app.state.store = store
    try:
        client = TestClient(app_module.app)
        accepted = client.post(
            "/api/labels/verified_crop",
            json={
                "polygons": [[[0, 0], [10, 10]]],
                "lines": [[[10, 10], [20, 20]]],
            },
        )
        assert accepted.status_code == 200
        assert accepted.json() == {"saved": 0, "lines": 1, "reviewed": False}
        saved = client.get("/api/labels/verified_crop").json()
        assert saved["polygons"] == []
        assert saved["lines"] == [[[10.0, 10.0], [20.0, 20.0]]]

        for crop in ("existing_crop", "unverified_crop", "excluded_crop", "no_entry"):
            rejected = client.post(
                "/api/labels/" + crop,
                json={"lines": [[[10, 10], [20, 20]]]},
            )
            assert rejected.status_code == 400, crop
            assert not _label_path(root, crop).exists()
    finally:
        app_module.app.state.store = previous


def test_task_list_filters_audit_status_by_default(tmp_path: Path) -> None:
    crops = ["verified_crop", "existing_crop", "unverified_crop", "excluded_crop", "no_entry"]
    root = _root(
        tmp_path,
        crops,
        audit={
            "verified_crop": "verified",
            "existing_crop": "existing_labels",
            "unverified_crop": "unverified",
            "excluded_crop": "excluded",
        },
    )
    previous = app_module.app.state.store
    app_module.app.state.store = LabelStore(root)
    try:
        client = TestClient(app_module.app)
        default_rows = client.get("/api/tasks").json()
        assert [row["crop"] for row in default_rows] == [
            "existing_crop",
            "verified_crop",
        ]
        assert {row["audit"]["status"] for row in default_rows} == {
            "verified",
            "existing_labels",
        }
        explicit_false = client.get("/api/tasks?include_unverified=false").json()
        assert [row["crop"] for row in explicit_false] == [
            "existing_crop",
            "verified_crop",
        ]
        all_rows = client.get("/api/tasks?include_unverified=true").json()
        assert sorted(row["crop"] for row in all_rows) == sorted(crops)
    finally:
        app_module.app.state.store = previous


def test_image_and_lidar_urls_are_cache_busted_independently(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"], lidar=["alpha"])
    store = LabelStore(root)

    first = store.task("alpha")
    assert first["image"].startswith("/images/alpha.png?v=")
    assert first["lidar"].startswith("/lidar/alpha.png?v=")
    first_image_version = int(first["image"].rsplit("=", 1)[1])
    first_lidar_version = int(first["lidar"].rsplit("=", 1)[1])
    assert first_image_version > 0
    assert first_lidar_version > 0

    image_path = root / "data_hires" / "annotation_crops" / "alpha.png"
    lidar_path = root / "data_hires" / "lidar_registered" / "alpha.png"
    for path in (image_path, lidar_path):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    second = store.task("alpha")
    assert int(second["image"].rsplit("=", 1)[1]) != first_image_version
    assert int(second["lidar"].rsplit("=", 1)[1]) != first_lidar_version

    third = store.task("alpha")
    assert third["image"] == second["image"]
    assert third["lidar"] == second["lidar"]


def test_reset_backs_up_labels_and_preserves_frozen_references(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha", "beta"])
    store = LabelStore(root)
    store.save("alpha", {"lines": [[[10, 10], [20, 20]]]})
    store.save("beta", {"reviewed": True})

    labels_dir = root / "data_hires" / "labels"
    labels_dir.mkdir(parents=True)
    human_gpkg = labels_dir / "human.gpkg"
    frozen_gpkg = labels_dir / "sample_frozen.gpkg"
    human_gpkg.write_bytes(b"human-gpkg")
    frozen_gpkg.write_bytes(b"sample-frozen")
    keep = store.human_dir / "keep.txt"
    keep.write_text("keep", encoding="utf-8")

    result = store.reset_labels()

    assert result["cleared"] == 2
    backup = Path(result["backup"])
    assert backup.is_dir()
    assert (backup / "alpha.json").is_file()
    assert (backup / "beta.json").is_file()
    assert (backup / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not list(store.human_dir.glob("*.json"))
    assert keep.is_file()
    assert human_gpkg.read_bytes() == b"human-gpkg"
    assert frozen_gpkg.read_bytes() == b"sample-frozen"

    second = store.reset_labels()
    assert second["cleared"] == 0
    assert second["backup"] != result["backup"]
    assert Path(second["backup"]).is_dir()
    assert human_gpkg.read_bytes() == b"human-gpkg"
    assert frozen_gpkg.read_bytes() == b"sample-frozen"


def test_export_writes_reviewed_gpkg_and_leaves_frozen_files_alone(tmp_path: Path) -> None:
    root = _root(tmp_path, ["alpha"])
    store = LabelStore(root)
    store.save("alpha", {"polygons": [_square(100, 100)]})

    labels_dir = root / "data_hires" / "labels"
    labels_dir.mkdir(parents=True)
    human_gpkg = labels_dir / "human.gpkg"
    human_geojson = labels_dir / "human.geojson"
    frozen_gpkg = labels_dir / "sample_frozen.gpkg"
    human_gpkg.write_bytes(b"human-gpkg")
    human_geojson.write_bytes(b"human-geojson")
    frozen_gpkg.write_bytes(b"sample-frozen")

    result = store.export()

    assert result["exported"] == 1
    assert store.gpkg_path == labels_dir / "reviewed_labels.gpkg"
    assert store.gpkg_path.is_file()
    assert result["path"] == str(store.gpkg_path.resolve())
    assert human_gpkg.read_bytes() == b"human-gpkg"
    assert human_geojson.read_bytes() == b"human-geojson"
    assert frozen_gpkg.read_bytes() == b"sample-frozen"

    payload = store.geojson()
    assert payload["type"] == "FeatureCollection"
    assert len(payload["features"]) == 1
    assert payload["features"][0]["properties"]["geometry_type"] == "Polygon"


def test_assert_safe_export_rejects_frozen_paths(tmp_path: Path) -> None:
    freeze_module = importlib.import_module("scripts.freeze_reference_data")
    root = _root(tmp_path, ["alpha"])
    labels_dir = root / "data_hires" / "labels"
    labels_dir.mkdir(parents=True)
    manifest = root / "data_hires" / "audit" / "reference_manifest.json"

    for name in ("human.gpkg", "human.geojson", "sample_frozen.gpkg"):
        with pytest.raises(freeze_module.FrozenWriteError):
            freeze_module.assert_safe_export(labels_dir / name, root=root, manifest_path=manifest)

    allowed = freeze_module.assert_safe_export(
        labels_dir / "reviewed_labels.gpkg", root=root, manifest_path=manifest
    )
    assert allowed == (labels_dir / "reviewed_labels.gpkg").resolve()
