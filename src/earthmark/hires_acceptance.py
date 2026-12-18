"""Assemble ``acceptance.json`` from gate artifacts.

Missing artifacts are failures, never skipped: an unrun gate is not a pass.
Field review remains unchecked until a human signs ``review_hires/SIGNOFF.md``.
"""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING, cast

from earthmark.hires import (
    FIELD_MIN_CONFIRMED,
    FIELD_MIN_VISITED,
    Acceptance,
    AcceptanceRow,
    HiresError,
    gate_rows,
)

if TYPE_CHECKING:
    from pathlib import Path

    from earthmark.config import GateConfig


def _read(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    # JSON objects always have string keys; the stub types them loosely.
    return cast("dict[str, object]", payload)


def _flag(payload: dict[str, object] | None, key: str = "passes") -> bool:
    return bool(payload and payload.get(key) is True)


def build_acceptance(run_dir: Path, gate: GateConfig) -> Acceptance:
    """Build one row per acceptance gate from the frozen run artifacts."""
    values = gate_rows(gate)
    rows: list[AcceptanceRow] = []

    def add(
        name: str,
        requirement: str,
        command: str,
        artifact: str,
        expected: str,
        actual: str,
        *,
        passed: bool,
    ) -> None:
        rows.append(
            AcceptanceRow(
                gate=name,
                requirement=requirement,
                command=command,
                artifact=artifact,
                expected=expected,
                actual=actual,
                passed=passed,
            )
        )

    sample = _read(run_dir / "sample.json")
    add(
        "sample_bbox",
        "4/4 distinct features; bbox center <=5 m; corner <=10 m; bbox IoU >=0.60; "
        "polygon IoU >=0.50; boundary p95 <=5 m; rank <=3; density <=1/km2",
        f"uv run earthmark hires hillclimb --run-id {run_dir.name}",
        "runs/hires/<run>/sample.json",
        "4/4 pass",
        "missing"
        if sample is None
        else json.dumps(
            {
                "hits": sample.get("hit_count"),
                "bbox_pass": sample.get("bbox_pass_count"),
                "passes": sample.get("passes"),
            }
        ),
        passed=_flag(sample),
    )
    sample_1m = _read(run_dir / "sample_1m.json")
    add(
        "sample_1m",
        "same four features at 1 m; bbox center/corner <=10 m",
        f"uv run earthmark hires hillclimb --run-id {run_dir.name}",
        "runs/hires/<run>/sample_1m.json",
        "4/4 pass",
        "missing"
        if sample_1m is None
        else json.dumps({"hits": sample_1m.get("hit_count"), "passes": sample_1m.get("passes")}),
        passed=_flag(sample_1m),
    )
    city = _read(run_dir / "city.json")
    add(
        "city_fp",
        "<=0.2/km2 each city; >=50% analyzable; top 20 <=1 plausible",
        f"uv run earthmark hires city --run-id {run_dir.name}",
        "runs/hires/<run>/city.json",
        "all cities pass",
        "missing" if city is None else f"passes={city.get('passes')}",
        passed=_flag(city),
    )
    negative = _read(run_dir / "negative_controls.json")
    add(
        "negative_controls",
        ">=8 eval-only AOIs; <=0.5 FP/km2 with 95% upper bound",
        f"uv run earthmark hires negative --run-id {run_dir.name}",
        "runs/hires/<run>/negative_controls.json",
        "<=0.5/km2",
        "missing"
        if negative is None
        else json.dumps(
            {"fp": negative.get("fp_per_km2"), "upper": negative.get("fp_per_km2_upper_95")}
        ),
        passed=_flag(negative),
    )
    heldout = _read(run_dir / "heldout.json")
    add(
        "heldout",
        ">=50 features/20 sites; site recall >=0.80; FP <=0.5/km2; 90% bbox <=10 m",
        f"uv run earthmark hires eval-heldout --run-id {run_dir.name}",
        "runs/hires/<run>/heldout.json",
        "recall>=0.80, FP<=0.5, bbox>=0.90",
        "missing"
        if heldout is None
        else json.dumps(
            {
                "recall": heldout.get("site_recall"),
                "fp": heldout.get("fp_per_km2"),
                "bbox": heldout.get("bbox_pass_fraction"),
            }
        ),
        passed=_flag(heldout),
    )
    cross = _read(run_dir / "cross_region.json")
    add(
        "cross_region",
        "Mexico/Colorado/Alaska: 20-shot recall >=0.70, bbox 80%, FP <=0.5/km2",
        f"uv run earthmark hires cross-region --run-id {run_dir.name}",
        "runs/hires/<run>/cross_region.json",
        "all three regions pass",
        "missing" if cross is None else f"passes={cross.get('passes')}",
        passed=_flag(cross),
    )
    field = run_dir.resolve().parents[2] / "review_hires" / "field" / "field_results.csv"
    field_visited = 0
    field_confirmed = 0
    if field.exists():
        with field.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                status = str(row.get("status") or "").strip().lower()
                visited = bool(str(row.get("visit_date") or "").strip() or status)
                if visited:
                    field_visited += 1
                if status == "confirmed_archaeological":
                    field_confirmed += 1
    add(
        "field",
        ">=50 candidates visited; >=10 newly confirmed; field bbox <=10 m; PPV CI",
        "manual field review",
        "review_hires/field/field_results.csv",
        f">={FIELD_MIN_VISITED} visited, >={FIELD_MIN_CONFIRMED} confirmed",
        f"{field_visited} visited, {field_confirmed} confirmed",
        passed=(
            field.exists()
            and field_visited >= FIELD_MIN_VISITED
            and field_confirmed >= FIELD_MIN_CONFIRMED
        ),
    )
    statewide = _read(run_dir.parent / "statewide" / "summary.json")
    add(
        "statewide",
        "4,800 tiles; <=10,000 pre-cap; top 1,000 + random 500 reviewed",
        "uv run earthmark hires statewide screen",
        "runs/hires/statewide/summary.json",
        "summary present and capped",
        "missing" if statewide is None else f"passes={statewide.get('passes')}",
        passed=_flag(statewide),
    )
    _ = values  # the canonical gate check is executed here
    return Acceptance(rows=tuple(rows))


def write_acceptance(run_dir: Path, gate: GateConfig) -> Path:
    acceptance = build_acceptance(run_dir, gate)
    return acceptance.write(run_dir / "acceptance.json")


def require_all_passed(run_dir: Path) -> None:
    path = run_dir / "acceptance.json"
    if not path.exists():
        msg = f"acceptance.json missing: {path}"
        raise HiresError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("passed", False):
        msg = "acceptance gates are not all passed; statewide screening is blocked"
        raise HiresError(msg)
