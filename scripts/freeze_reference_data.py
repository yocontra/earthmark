"""Freeze and verify Earthmark reference evaluation data.

The reference set is the authoritative input for evaluation.  It is frozen so a
model run, a crop rebuild, or a labeler export cannot silently change the
answers a reported score was computed against.

Usage::

    uv run python scripts/freeze_reference_data.py
    uv run python scripts/freeze_reference_data.py --verify
    uv run python scripts/freeze_reference_data.py --guard-export PATH

``--verify`` exits non-zero when a frozen file is missing, resized, or has a
different SHA-256.  ``--guard-export`` exits non-zero when ``PATH`` is one of
the frozen reference files (or its manifest); labeler export code must call
:func:`assert_safe_export` first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST: Final[Path] = ROOT / "data_hires" / "audit" / "reference_manifest.json"
SCHEMA: Final[str] = "earthmark.reference_manifest.v1"
REVIEWED_LABELS_PATH: Final[str] = "data_hires/labels/reviewed_labels.gpkg"
HASH_CHUNK: Final[int] = 1024 * 1024

# The nine crops with human oracle labels.  Every one is held out once by the
# three-fold leave-crop-out protocol in data/frontier/raw/arizona/split.json.
HUMAN_CROPS: Final[tuple[str, ...]] = (
    "heldout_03",
    "kinishba",
    "perry_mesa_s1",
    "perry_mesa_s2",
    "perry_mesa_s3",
    "perry_mesa_s4",
    "pueblo_grande_s1",
    "tuzigoot",
    "wupatki_s4",
)
SAMPLE_CROPS: Final[tuple[str, ...]] = ("cane_spring", "circlestone", "queen_valley")

CORE_FILES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "labels",
        "data_hires/labels/human.gpkg",
        "Authoritative human oracle labels for the nine Arizona evaluation crops; evaluator-only.",
    ),
    (
        "labels",
        "data_hires/labels/sample_frozen.gpkg",
        (
            "Four frozen Arizona sample polygons across circlestone, cane_spring, and "
            "queen_valley; evaluator-only."
        ),
    ),
    (
        "split",
        "data_hires/labels/splits.json",
        "Label split metadata for the frozen label packages.",
    ),
    (
        "split",
        "data/frontier/raw/arizona/split.json",
        "Three-fold leave-crop-out Arizona evaluation protocol and frozen sample crop list.",
    ),
    (
        "split",
        "data/frontier/raw/uk/split.json",
        "Deterministic UK tile-holdout protocol.",
    ),
    (
        "split",
        "data/frontier/raw/ireland/split.json",
        "Ireland tile-holdout protocol with GSI tile inventory.",
    ),
)


class FreezeError(RuntimeError):
    """Base error for reference-data freezing and verification."""


class MissingReferenceError(FreezeError):
    """Raised when a required reference file does not exist."""

    def __init__(self, paths: Sequence[str]) -> None:
        self.paths = tuple(paths)
        joined = "\n".join(f"  - {path}" for path in self.paths)
        super().__init__(f"missing reference files:\n{joined}")


class FrozenWriteError(FreezeError):
    """Raised when an export would overwrite frozen evaluation data."""


@dataclass(frozen=True, slots=True)
class Source:
    """A file that belongs to the frozen reference set."""

    group: str
    path: Path
    description: str


@dataclass(frozen=True, slots=True)
class Issue:
    """One verification failure."""

    path: str
    status: str
    detail: str


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Result of verifying a manifest against the current tree."""

    ok: bool
    checked: int
    issues: tuple[Issue, ...]


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _crop_audit(root: Path) -> dict[str, Any]:
    path = root / "data_hires" / "audit" / "crop_audit.json"
    if not path.is_file():
        return {}
    payload = _read_json(path)
    return payload if isinstance(payload, dict) else {}


def _frame_description(audit: dict[str, Any], crop: str) -> str:
    facts = audit.get(crop)
    if not isinstance(facts, dict):
        return f"Annotation frame for {crop}."
    parts: list[str] = []
    site = facts.get("site")
    if site:
        parts.append(str(site))
    source = facts.get("source")
    if source:
        parts.append(str(source))
    reason = facts.get("reason")
    if reason:
        parts.append(str(reason))
    if not parts:
        parts.append(str(facts.get("status", "annotation frame")))
    return f"Annotation frame for {crop}: " + "; ".join(parts)


def _manifest_rows(root: Path, relative: str, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    path = root / relative
    if not path.is_file():
        return {}
    payload = _read_json(path)
    if not isinstance(payload, dict):
        return {}
    for key in keys:
        rows = payload.get(key)
        if not isinstance(rows, list):
            continue
        indexed = {str(row["crop"]): row for row in rows if isinstance(row, dict) and "crop" in row}
        if indexed:
            return indexed
    return {}


def _tile_description(
    facts: dict[str, Any] | None,
    crop: str,
    kind: str,
    root: Path,
) -> str:
    if facts is None or len(facts) == 0:
        return f"{kind} for {crop}."
    details: list[str] = [kind]
    features = facts.get("features")
    if features is not None:
        details.append(f"{features} features")
    resolution = facts.get("mpp", facts.get("resolution_m"))
    if resolution is not None:
        details.append(f"{float(resolution):.3f} m/px")
    source = facts.get("source")
    if source:
        details.append(f"source {_relative(Path(str(source)), root)}")
    return f"{crop}: " + "; ".join(details) + "."


def _glob_sources(
    root: Path,
    relative: str,
    *,
    group: str,
    kind: str,
    index: dict[str, dict[str, Any]],
) -> list[Source]:
    directory = root / relative
    if not directory.is_dir():
        return []
    return [
        Source(
            group=group,
            path=path,
            description=_tile_description(index.get(path.stem), path.stem, kind, root),
        )
        for path in sorted(directory.glob("*.npz"))
    ]


def _holdout_sources(
    root: Path,
    *,
    suite: str,
    relative: str,
) -> list[Source]:
    split_path = root / "data" / "frontier" / "raw" / suite / "split.json"
    if not split_path.is_file():
        return []
    split = _read_json(split_path)
    holdout = [str(tile) for tile in split.get("holdout", [])]
    tile_dir = root / relative
    return [
        Source(
            group="evaluation_tile",
            path=tile_dir / f"{tile}.npz",
            description=f"{suite} deterministic holdout evaluation tile {tile}.",
        )
        for tile in holdout
    ]


def collect_sources(root: Path) -> list[Source]:
    """Return every file that must be frozen, in deterministic order."""
    root = root.resolve()
    audit = _crop_audit(root)
    sources = [
        Source(group, root / relative, description) for group, relative, description in CORE_FILES
    ]

    for crop in (*HUMAN_CROPS, *SAMPLE_CROPS):
        group = "human_frame" if crop in HUMAN_CROPS else "sample_frame"
        description = _frame_description(audit, crop)
        sources.extend(
            Source(
                group=group,
                path=root / "data_hires" / "annotation_crops" / f"{crop}{suffix}",
                description=description,
            )
            for suffix in (".json", ".png")
        )

    sources.extend(
        _glob_sources(
            root,
            "data/frontier/raw/arizona/tiles",
            group="evaluation_tile",
            kind="Arizona human-mask evaluation tile",
            index=_manifest_rows(
                root,
                "data/frontier/raw/arizona/tiles_manifest.json",
                ("records", "tiles"),
            ),
        )
    )
    sources.extend(
        _glob_sources(
            root,
            "data/frontier/raw/arizona/instance_tiles",
            group="evaluation_tile",
            kind="Arizona instance evaluation tile",
            index=_manifest_rows(
                root,
                "data/frontier/raw/arizona/instance_manifest.json",
                ("tiles",),
            ),
        )
    )
    sources.extend(
        _glob_sources(
            root,
            "data/frontier/raw/arizona/instance_samples",
            group="evaluation_tile",
            kind="Arizona frozen sample evaluation tile",
            index=_manifest_rows(
                root,
                "data/frontier/raw/arizona/instance_manifest.json",
                ("samples",),
            ),
        )
    )
    sources.extend(_holdout_sources(root, suite="uk", relative="data/frontier/raw/uk/tiles"))
    sources.extend(
        _holdout_sources(root, suite="ireland", relative="data/frontier/raw/ireland/tiles")
    )

    seen: set[Path] = set()
    unique: list[Source] = []
    for source in sources:
        resolved = source.path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(source)

    empty_directories = [
        relative
        for relative in (
            "data/frontier/raw/arizona/tiles",
            "data/frontier/raw/arizona/instance_tiles",
            "data/frontier/raw/arizona/instance_samples",
        )
        if not any((root / relative).glob("*.npz"))
    ]
    if empty_directories:
        raise MissingReferenceError([f"{relative}/*.npz" for relative in empty_directories])
    return unique


def _file_record(source: Source, root: Path) -> dict[str, Any]:
    path = source.path
    stat = path.stat()
    created = getattr(stat, "st_birthtime", 0.0) or stat.st_ctime
    return {
        "path": _relative(path, root),
        "group": source.group,
        "source": source.description,
        "size": stat.st_size,
        "sha256": _hash(path),
        "created_at": _iso(created),
        "modified_at": _iso(stat.st_mtime),
    }


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    """Build a manifest for the current tree without writing it."""
    root = root.resolve()
    sources = collect_sources(root)
    missing = [_relative(source.path, root) for source in sources if not source.path.is_file()]
    if missing:
        raise MissingReferenceError(missing)
    files = [_file_record(source, root) for source in sources]
    return {
        "schema": SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "description": (
            "Frozen Earthmark evaluation reference data. Re-freeze only through an "
            "explicit, reviewed update; never by exporting labels over these paths."
        ),
        "reviewed_export": REVIEWED_LABELS_PATH,
        "protected_paths": [
            "data_hires/labels/human.gpkg",
            "data_hires/labels/human.geojson",
            "data_hires/labels/sample_frozen.gpkg",
        ],
        "file_count": len(files),
        "total_bytes": sum(int(record["size"]) for record in files),
        "files": files,
    }


def write_manifest(manifest: dict[str, Any], path: Path = DEFAULT_MANIFEST) -> None:
    """Atomically write a manifest JSON file."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
    try:
        temporary.replace(path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def verify_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    root: Path = ROOT,
) -> VerificationReport:
    """Check every manifest record against the current tree."""
    root = root.resolve()
    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        return VerificationReport(
            ok=False,
            checked=0,
            issues=(Issue(str(manifest_path), "manifest_invalid", str(exc)),),
        )
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        return VerificationReport(
            ok=False,
            checked=0,
            issues=(Issue(str(manifest_path), "manifest_invalid", "unexpected manifest schema"),),
        )
    records = manifest.get("files")
    if not isinstance(records, list):
        return VerificationReport(
            ok=False,
            checked=0,
            issues=(Issue(str(manifest_path), "manifest_invalid", "missing files list"),),
        )

    issues: list[Issue] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            issues.append(Issue(str(manifest_path), "manifest_invalid", "malformed file record"))
            continue
        relative = record["path"]
        if relative in seen:
            issues.append(Issue(relative, "manifest_invalid", "duplicate manifest record"))
            continue
        seen.add(relative)
        path = root / relative
        if not path.is_file():
            issues.append(Issue(relative, "missing", "file does not exist"))
            continue
        size = path.stat().st_size
        expected_size = record.get("size")
        if size != expected_size:
            issues.append(
                Issue(relative, "size_changed", f"expected {expected_size} bytes, found {size}")
            )
        expected_hash = record.get("sha256")
        actual_hash = _hash(path)
        if actual_hash != expected_hash:
            issues.append(
                Issue(
                    relative,
                    "hash_changed",
                    f"expected {expected_hash}, found {actual_hash}",
                )
            )
    return VerificationReport(ok=not issues, checked=len(seen), issues=tuple(issues))


def protected_export_paths(
    root: Path = ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> frozenset[Path]:
    """Return resolved paths that a label export must never replace."""
    root = root.resolve()
    protected = {
        (root / "data_hires" / "labels" / "human.gpkg").resolve(),
        (root / "data_hires" / "labels" / "human.geojson").resolve(),
        (root / "data_hires" / "labels" / "sample_frozen.gpkg").resolve(),
        manifest_path.resolve(),
    }
    if manifest_path.is_file():
        try:
            manifest = _read_json(manifest_path)
        except OSError, json.JSONDecodeError:
            manifest = {}
        records = manifest.get("files") if isinstance(manifest, dict) else None
        if isinstance(records, list):
            for record in records:
                if isinstance(record, dict) and isinstance(record.get("path"), str):
                    protected.add((root / record["path"]).resolve())
    return frozenset(protected)


def assert_safe_export(
    target: Path | str,
    *,
    root: Path = ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> Path:
    """Refuse to export labels over frozen reference data.

    Returns the resolved target on success.  Labeler export code should call
    this before writing its output; the reviewed destination is
    ``data_hires/labels/reviewed_labels.gpkg``.
    """
    resolved = Path(target).resolve()
    if resolved in protected_export_paths(root, manifest_path):
        message = (
            f"refusing to write {resolved}: it is frozen evaluation data. "
            f"Export reviewed labels to {REVIEWED_LABELS_PATH} instead."
        )
        raise FrozenWriteError(message)
    return resolved


def _format_report(report: VerificationReport) -> str:
    if report.ok:
        return f"OK: {report.checked} reference files match the manifest."
    lines = [f"FAILED: {len(report.issues)} issue(s) across {report.checked} checked file(s)."]
    lines.extend(f"  [{issue.status}] {issue.path}: {issue.detail}" for issue in report.issues)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root (default: the directory containing this script)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"manifest path (default: {DEFAULT_MANIFEST})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="verify the current tree against the manifest; exit 1 on any change",
    )
    mode.add_argument(
        "--guard-export",
        type=Path,
        metavar="PATH",
        help="exit 1 if PATH is a frozen destination that an export must not replace",
    )
    args = parser.parse_args(argv)

    if args.guard_export is not None:
        try:
            resolved = assert_safe_export(
                args.guard_export, root=args.root, manifest_path=args.manifest
            )
        except FrozenWriteError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"OK: {resolved} is a permitted export destination.")
        return 0

    if args.verify:
        report = verify_manifest(args.manifest, args.root)
        print(_format_report(report))
        return 0 if report.ok else 1

    try:
        manifest = build_manifest(args.root)
    except MissingReferenceError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    write_manifest(manifest, args.manifest)
    print(
        f"Froze {manifest['file_count']} files ({manifest['total_bytes']} bytes) in {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
