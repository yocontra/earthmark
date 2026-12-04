from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from earthmark.frontier.crop_audit import (
    STATUS_EXCLUDED,
    STATUS_EXISTING_LABELS,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED,
    CropAuditError,
    filter_audited_crops,
    load_crop_audit,
    trainable_crops,
    verified_crops,
)
from earthmark.frontier.instance_data import (
    build_arizona_instance_tiles,
    build_bootstrap_instance_tiles,
)
from earthmark.frontier.instance_train import filter_training_tiles

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data_hires" / "audit" / "crop_audit.json"
VERIFIED = {
    "besh_ba_gowah",
    "casa_grande",
    "citadel",
    "elden_pueblo",
    "homolovi",
    "sears_kay",
    "wupatki_pueblo",
}


def _write_audit(root: Path, statuses: dict[str, str]) -> None:
    path = root / "data_hires" / "audit" / "crop_audit.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({crop: {"status": status} for crop, status in statuses.items()}),
        encoding="utf-8",
    )


def test_real_audit_lists_exact_verified_set() -> None:
    if not AUDIT.is_file():
        pytest.skip("crop audit absent")
    statuses = load_crop_audit(ROOT)
    assert verified_crops(ROOT) == VERIFIED
    assert statuses["lomaki"] == STATUS_UNVERIFIED
    assert statuses["heldout_03"] == STATUS_EXISTING_LABELS
    assert "heldout_03" in trainable_crops(ROOT)
    assert {"cane_spring", "circlestone", "queen_valley"} <= {
        crop for crop, status in statuses.items() if status == STATUS_EXCLUDED
    }


def test_missing_audit_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(CropAuditError, match="missing"):
        load_crop_audit(tmp_path)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        "{}",
        '{"crop": "verified"}',
        '{"crop": {}}',
        '{"crop": {"status": "approved"}}',
    ],
)
def test_malformed_audit_fails_closed(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "data_hires" / "audit" / "crop_audit.json"
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(CropAuditError, match="malformed"):
        load_crop_audit(tmp_path)


def test_filter_audited_crops_rejects_unverified_excluded_and_missing() -> None:
    statuses = {
        "ok": STATUS_VERIFIED,
        "human": STATUS_EXISTING_LABELS,
        "maybe": STATUS_UNVERIFIED,
        "no": STATUS_EXCLUDED,
    }
    eligible, rejected = filter_audited_crops(
        ["ok", "human", "maybe", "no", "absent"], statuses
    )
    assert eligible == ["human", "ok"]
    assert rejected == {"maybe": STATUS_UNVERIFIED, "no": STATUS_EXCLUDED, "absent": "missing"}


def test_filter_audited_crops_allowlist_bypasses_status() -> None:
    statuses = {"maybe": STATUS_UNVERIFIED, "no": STATUS_EXCLUDED}
    eligible, rejected = filter_audited_crops(
        ["maybe", "no", "absent"], statuses, allow=["maybe", "no"]
    )
    assert eligible == ["maybe", "no"]
    assert rejected == {"absent": "missing"}


def test_filter_audited_crops_can_require_verified_for_existing_labels() -> None:
    statuses = {"human": STATUS_EXISTING_LABELS, "ok": STATUS_VERIFIED}
    eligible, rejected = filter_audited_crops(
        ["human", "ok"], statuses, include_existing_labels=False
    )
    assert eligible == ["ok"]
    assert rejected == {"human": STATUS_EXISTING_LABELS}


def _tile_paths(tmp_path: Path, crops: list[str]) -> list[Path]:
    return [tmp_path / f"{crop}.npz" for crop in crops]


def test_training_tiles_drop_samples_and_keep_verified_or_existing(tmp_path: Path) -> None:
    statuses = {
        "ok": STATUS_VERIFIED,
        "human": STATUS_EXISTING_LABELS,
        "cane_spring": STATUS_VERIFIED,
    }
    paths = _tile_paths(tmp_path, ["ok", "human", "cane_spring"])
    kept = filter_training_tiles(paths, statuses=statuses)
    assert [path.stem for path in kept] == ["human", "ok"]


def test_training_tiles_reject_unverified_instead_of_skipping(tmp_path: Path) -> None:
    statuses = {"ok": STATUS_VERIFIED, "maybe": STATUS_UNVERIFIED}
    paths = _tile_paths(tmp_path, ["ok", "maybe"])
    with pytest.raises(CropAuditError, match="maybe=unverified"):
        filter_training_tiles(paths, statuses=statuses)


def test_training_tiles_allowlist_admits_unverified_but_never_samples(tmp_path: Path) -> None:
    statuses = {
        "maybe": STATUS_UNVERIFIED,
        "no": STATUS_EXCLUDED,
        "queen_valley": STATUS_VERIFIED,
    }
    paths = _tile_paths(tmp_path, ["maybe", "no", "queen_valley"])
    kept = filter_training_tiles(paths, statuses=statuses, allow={"maybe", "no", "queen_valley"})
    assert [path.stem for path in kept] == ["maybe", "no"]


def _load_bootstrap_module() -> object:
    name = "bootstrap_ai_labels_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "bootstrap_ai_labels.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_bootstrap_targets_are_verified_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_audit(
        tmp_path,
        {
            "alpha": STATUS_VERIFIED,
            "beta": STATUS_UNVERIFIED,
            "gamma": STATUS_EXCLUDED,
            "frozen": STATUS_VERIFIED,
        },
    )
    crops_dir = tmp_path / "data_hires" / "annotation_crops"
    crops_dir.mkdir(parents=True)
    for crop in ("alpha", "beta", "gamma", "frozen", "missing"):
        (crops_dir / f"{crop}.json").write_text("{}", encoding="utf-8")
        (crops_dir / f"{crop}.png").write_text("", encoding="utf-8")

    module = _load_bootstrap_module()
    monkeypatch.setattr(module, "forbidden_crops", lambda root: {"frozen"})

    assert module.eligible_unlabeled_crops(tmp_path) == ["alpha"]
    assert module.eligible_unlabeled_crops(tmp_path, allow_unverified=True) == [
        "alpha",
        "beta",
        "missing",
    ]


def test_bootstrap_schema_requires_structures_and_walls() -> None:
    module = _load_bootstrap_module()
    assert module.CODEX_SCHEMA["required"] == ["structures", "walls"]


def test_bootstrap_walls_emit_open_polyline_proposals(tmp_path: Path) -> None:
    module = _load_bootstrap_module()
    raw = {
        "structures": [],
        "walls": [
            {
                "points": [[100, 200], [300, 400], [500, 600]],
                "confidence": "high",
                "notes": "north wall",
            },
            {"points": [[0, 0]], "confidence": "low", "notes": "too short"},
        ],
    }
    blank = np.zeros((module.IMG_SIZE, module.IMG_SIZE, 3), dtype=np.uint8)
    rows, proposals = module.snap_crop_structures(
        tmp_path, "alpha", raw, blank, blank, predictor=None
    )
    assert rows == []
    assert len(proposals) == 1
    wall = proposals[0]
    assert wall["kind"] == "line"
    assert len(wall["points"]) == 3
    assert wall["points"][0] == [100.0 * module.IMG_SIZE / 1000.0, 200.0 * module.IMG_SIZE / 1000.0]
    assert wall["description"] == "north wall"


def _write_gpkg(path: Path, crops: list[str], geometries: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame({"crop": crops}, geometry=geometries, crs="EPSG:4326")
    frame.to_file(path, layer="features", driver="GPKG", engine="pyogrio")


def test_bootstrap_builder_rejects_unverified_positive(tmp_path: Path) -> None:
    _write_audit(tmp_path, {"alpha": STATUS_UNVERIFIED})
    _write_gpkg(tmp_path / "data_hires/labels/human.gpkg", [], [])
    _write_gpkg(
        tmp_path / "data_hires/labels/ai_bootstrap.gpkg",
        ["alpha"],
        [box(-110.0, 35.0, -109.999, 35.001)],
    )
    with pytest.raises(CropAuditError, match="alpha=unverified"):
        build_bootstrap_instance_tiles(
            root=tmp_path, out_dir=tmp_path / "tiles", min_area_m2=5.0
        )


def test_bootstrap_builder_never_emits_empty_positive_tile(tmp_path: Path) -> None:
    _write_audit(tmp_path, {"alpha": STATUS_VERIFIED})
    _write_gpkg(tmp_path / "data_hires/labels/human.gpkg", [], [])
    _write_gpkg(
        tmp_path / "data_hires/labels/ai_bootstrap.gpkg",
        ["alpha"],
        [box(-110.0, 35.0, -109.99999, 35.00001)],
    )
    summary = build_bootstrap_instance_tiles(
        root=tmp_path, out_dir=tmp_path / "tiles", min_area_m2=5.0
    )
    assert summary["tiles"] == []
    assert summary["empty_positives_skipped"] == ["alpha"]


def test_arizona_builder_rejects_unverified_human_positive(tmp_path: Path) -> None:
    _write_audit(tmp_path, {"alpha": STATUS_UNVERIFIED})
    _write_gpkg(
        tmp_path / "data_hires/labels/human.gpkg",
        ["alpha"],
        [box(-110.0, 35.0, -109.999, 35.001)],
    )
    with pytest.raises(CropAuditError, match="alpha=unverified"):
        build_arizona_instance_tiles(
            root=tmp_path,
            out_dir=tmp_path / "tiles",
            samples_dir=tmp_path / "samples",
        )
