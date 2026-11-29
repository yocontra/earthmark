"""Streaming corpus manifest and the non-negotiable no-human-label guard.

The manifest is the only training input contract. Every row names its DEM and
optional mask, licence, resolution, split, and checksum. The guard is applied
twice: when rows are added and again by ``verify-no-human`` before training.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

FORBIDDEN_PATH_PARTS: Final[tuple[str, ...]] = (
    "human_labels",
    "sample_frozen",
    "codex_",
    "review_hires",
)
FORBIDDEN_LABEL_KINDS: Final[tuple[str, ...]] = ("human", "human_label", "manual")
MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "tile_id",
    "source",
    "region",
    "biome",
    "split",
    "crs",
    "gsd_m",
    "fov_m",
    "dem_path",
    "label_path",
    "label_kind",
    "license",
    "sha256",
    "cached",
)


@dataclass(frozen=True, slots=True)
class NoHumanReport:
    manifest: Path
    train_rows: int
    human_rows: int
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.human_rows == 0 and not self.violations

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest": str(self.manifest),
            "train_rows": self.train_rows,
            "human_rows": self.human_rows,
            "violations": list(self.violations),
            "ok": self.ok,
        }


def write_manifest(rows: Iterable[dict[str, Any]], path: Path) -> Path:
    """Write rows to parquet, rejecting any human-derived path on the way in."""
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        missing = [name for name in MANIFEST_COLUMNS if name not in row]
        if missing:
            msg = f"manifest row missing {missing}: {row.get('tile_id')}"
            raise ValueError(msg)
        bad = path_violations(str(row.get("dem_path", "")), str(row.get("label_path", "")))
        if bad:
            msg = f"refusing human-derived manifest row {row['tile_id']}: {bad}"
            raise ValueError(msg)
        cleaned.append({str(key): value for key, value in row.items()})
    if not cleaned:
        msg = "refusing to write an empty manifest"
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(cleaned)
    pq.write_table(table, path)
    return path


def read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        msg = f"manifest not found: {path}"
        raise FileNotFoundError(msg)
    return pq.read_table(path).to_pylist()


def path_violations(*paths: str) -> tuple[str, ...]:
    hits: list[str] = []
    for value in paths:
        normalized = value.replace("\\", "/").lower()
        for part in FORBIDDEN_PATH_PARTS:
            if part in normalized:
                hits.append(part)
    return tuple(sorted(set(hits)))


def verify_no_human(path: Path, *, split: str | None = None) -> NoHumanReport:
    """Re-read a manifest and fail closed on any human-derived training row."""
    rows = read_manifest(path)
    focus = [row for row in rows if split is None or str(row.get("split")) == split]
    violations: list[str] = []
    human_rows = 0
    for row in focus:
        bad = path_violations(str(row.get("dem_path", "")), str(row.get("label_path", "")))
        kind = str(row.get("label_kind", "")).lower()
        if kind in FORBIDDEN_LABEL_KINDS or bad:
            human_rows += 1
            violations.append(
                f"{row.get('tile_id')}: kind={kind or 'blank'} paths={','.join(bad) or 'clean'}"
            )
    return NoHumanReport(
        manifest=path,
        train_rows=len(focus),
        human_rows=human_rows,
        violations=tuple(violations),
    )


def manifest_summary(path: Path) -> dict[str, Any]:
    rows = read_manifest(path)
    by_source = Counter(str(row.get("source")) for row in rows)
    by_split = Counter(str(row.get("split")) for row in rows)
    by_kind = Counter(str(row.get("label_kind")) for row in rows)
    return {
        "manifest": str(path),
        "rows": len(rows),
        "sources": dict(sorted(by_source.items())),
        "splits": dict(sorted(by_split.items())),
        "label_kinds": dict(sorted(by_kind.items())),
        "total_fov_km2": sum(float(row.get("fov_m", 0.0)) ** 2 for row in rows) / 1e6,
    }


def write_report(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
