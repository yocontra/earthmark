"""Tests for reference-data freezing and export protection."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.freeze_reference_data as freeze  # ruff: ignore[module-import-not-at-top-of-file]

HUMAN_CROPS = freeze.HUMAN_CROPS
SAMPLE_CROPS = freeze.SAMPLE_CROPS


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for _, relative, _ in freeze.CORE_FILES:
        _write(root / relative, f"core::{relative}".encode())

    audit = {
        crop: {"status": "verified", "site": crop.title(), "source": f"source::{crop}"}
        for crop in HUMAN_CROPS
    }
    audit.update(
        {
            crop: {
                "status": "excluded",
                "reason": "frozen evaluation sample; never label",
            }
            for crop in SAMPLE_CROPS
        }
    )
    _json(root / "data_hires" / "audit" / "crop_audit.json", audit)

    for crop in (*HUMAN_CROPS, *SAMPLE_CROPS):
        _write(root / "data_hires" / "annotation_crops" / f"{crop}.json", b'{"size":[10,10]}')
        _write(root / "data_hires" / "annotation_crops" / f"{crop}.png", f"png::{crop}".encode())

    for crop in HUMAN_CROPS:
        _write(root / "data/frontier/raw/arizona/tiles" / f"{crop}.npz", f"mask::{crop}".encode())
        _write(
            root / "data/frontier/raw/arizona/instance_tiles" / f"{crop}.npz",
            f"instance::{crop}".encode(),
        )
    for crop in SAMPLE_CROPS:
        _write(
            root / "data/frontier/raw/arizona/instance_samples" / f"{crop}.npz",
            f"sample::{crop}".encode(),
        )

    _json(
        root / "data/frontier/raw/uk/split.json",
        {"holdout": ["uk_28", "uk_29"], "protocol": "deterministic-tile-holdout"},
    )
    for tile in ("uk_28", "uk_29"):
        _write(root / "data/frontier/raw/uk/tiles" / f"{tile}.npz", f"uk::{tile}".encode())
    _json(
        root / "data/frontier/raw/ireland/split.json",
        {"holdout": ["ie_08"], "protocol": "tile-holdout"},
    )
    _write(root / "data/frontier/raw/ireland/tiles/ie_08.npz", b"ie::08")
    return root


def _manifest_path(root: Path) -> Path:
    return root / "data_hires" / "audit" / "reference_manifest.json"


def _freeze(root: Path) -> Path:
    manifest_path = _manifest_path(root)
    freeze.write_manifest(freeze.build_manifest(root), manifest_path)
    return manifest_path


def test_manifest_covers_every_required_reference(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest = freeze.build_manifest(root)
    paths = {record["path"] for record in manifest["files"]}

    assert "data_hires/labels/human.gpkg" in paths
    assert "data_hires/labels/sample_frozen.gpkg" in paths
    assert "data/frontier/raw/arizona/split.json" in paths
    assert "data_hires/labels/splits.json" in paths

    human_frames = {
        f"data_hires/annotation_crops/{crop}.{suffix}"
        for crop in HUMAN_CROPS
        for suffix in ("json", "png")
    }
    assert len(HUMAN_CROPS) == 9
    assert human_frames <= paths

    sample_frames = {
        f"data_hires/annotation_crops/{crop}.{suffix}"
        for crop in SAMPLE_CROPS
        for suffix in ("json", "png")
    }
    assert len(SAMPLE_CROPS) == 3
    assert sample_frames <= paths

    assert "data/frontier/raw/arizona/instance_tiles/wupatki_s4.npz" in paths
    assert "data/frontier/raw/arizona/instance_samples/cane_spring.npz" in paths
    assert "data/frontier/raw/uk/tiles/uk_28.npz" in paths
    assert "data/frontier/raw/uk/tiles/uk_29.npz" in paths
    assert "data/frontier/raw/ireland/tiles/ie_08.npz" in paths
    assert "data/frontier/raw/uk/tiles/uk_27.npz" not in paths
    assert _manifest_path(root).relative_to(root).as_posix() not in paths
    assert manifest["file_count"] == len(manifest["files"])
    assert manifest["total_bytes"] == sum(record["size"] for record in manifest["files"])
    assert manifest["reviewed_export"] == freeze.REVIEWED_LABELS_PATH
    datetime.fromisoformat(manifest["created_at"])

    record = next(item for item in manifest["files"] if item["path"].endswith("wupatki_s4.png"))
    expected = hashlib.sha256((root / record["path"]).read_bytes()).hexdigest()
    assert record["sha256"] == expected
    assert record["size"] == (root / record["path"]).stat().st_size
    assert record["group"] == "human_frame"
    assert "Wupatki_S4" in record["source"]
    datetime.fromisoformat(record["created_at"])
    datetime.fromisoformat(record["modified_at"])


def test_verify_passes_for_unchanged_tree(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)

    report = freeze.verify_manifest(manifest_path, root)

    assert report.ok
    assert report.issues == ()
    assert report.checked > 0


def test_verify_detects_changed_file(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)
    target = root / "data_hires/annotation_crops/wupatki_s4.png"
    target.write_bytes(b"tampered")

    report = freeze.verify_manifest(manifest_path, root)

    assert not report.ok
    statuses = {issue.status for issue in report.issues if issue.path.endswith("wupatki_s4.png")}
    assert "hash_changed" in statuses


def test_verify_detects_missing_file(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)
    (root / "data_hires/labels/sample_frozen.gpkg").unlink()

    report = freeze.verify_manifest(manifest_path, root)

    assert not report.ok
    assert any(
        issue.path == "data_hires/labels/sample_frozen.gpkg" and issue.status == "missing"
        for issue in report.issues
    )


def test_freeze_fails_when_reference_frame_is_missing(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "data_hires/annotation_crops/kinishba.png").unlink()

    with pytest.raises(freeze.MissingReferenceError) as excinfo:
        freeze.build_manifest(root)

    assert "data_hires/annotation_crops/kinishba.png" in excinfo.value.paths


def test_guard_rejects_frozen_export_destinations(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)

    for relative in (
        "data_hires/labels/human.gpkg",
        "data_hires/labels/human.geojson",
        "data_hires/labels/sample_frozen.gpkg",
        "data_hires/annotation_crops/heldout_03.png",
        "data/frontier/raw/arizona/instance_tiles/kinishba.npz",
    ):
        with pytest.raises(freeze.FrozenWriteError):
            freeze.assert_safe_export(root / relative, root=root, manifest_path=manifest_path)

    assert (
        freeze.assert_safe_export(
            root / freeze.REVIEWED_LABELS_PATH, root=root, manifest_path=manifest_path
        )
        == (root / freeze.REVIEWED_LABELS_PATH).resolve()
    )


def test_guard_protects_labels_without_a_manifest(tmp_path: Path) -> None:
    root = _repo(tmp_path)

    with pytest.raises(freeze.FrozenWriteError):
        freeze.assert_safe_export(
            root / "data_hires/labels/human.gpkg",
            root=root,
            manifest_path=root / "missing-manifest.json",
        )


def test_cli_verify_returns_nonzero_after_change(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)
    assert freeze.main(["--verify", "--root", str(root), "--manifest", str(manifest_path)]) == 0

    (root / "data_hires/labels/human.gpkg").write_bytes(b"changed")

    assert freeze.main(["--verify", "--root", str(root), "--manifest", str(manifest_path)]) == 1


def test_cli_guard_export(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    manifest_path = _freeze(root)

    frozen = freeze.main(
        [
            "--guard-export",
            str(root / "data_hires/labels/human.gpkg"),
            "--root",
            str(root),
            "--manifest",
            str(manifest_path),
        ]
    )
    reviewed = freeze.main(
        [
            "--guard-export",
            str(root / freeze.REVIEWED_LABELS_PATH),
            "--root",
            str(root),
            "--manifest",
            str(manifest_path),
        ]
    )

    assert frozen == 1
    assert reviewed == 0
