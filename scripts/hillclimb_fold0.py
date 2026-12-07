#!/usr/bin/env python
"""Record and rank clean fold-0 small-structure experiments.

This is the bookkeeping half of the hill-climb loop; training stays explicit.
Every recorded run is checked for the three leakage classes that invalidated
earlier numbers (inner-validation sites in fit, Perry-Mesa synthetic sources,
and Perry bootstrap tiles) before its score enters the leaderboard.

Examples:
    python scripts/hillclimb_fold0.py record --run-id clean1 --tag single
    python scripts/hillclimb_fold0.py record --run-id clean1 --tag ensemble \
        --thresholds runs/omni/clean1/localizer_arizona_instance_fold0/ensemble_thresholds.json
    python scripts/hillclimb_fold0.py leaderboard
"""

from __future__ import annotations

import argparse
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "runs" / "omni" / "hillclimb.json"
LEADERBOARD = ROOT / "runs" / "omni" / "hillclimb.md"
PERRY = "perry_mesa"
SAMPLES = {"circlestone", "cane_spring", "queen_valley"}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_sites(path: Path) -> set[str]:
    """Return path components that look like crop/site names."""
    return {part for part in path.parts if part and not part.endswith((".tif", ".npz"))}


def cleanliness(run_id: str) -> dict[str, Any]:
    """Check the current run metadata against the three known leak classes."""
    metrics_path = (
        ROOT / "runs" / "omni" / run_id / "localizer_arizona_instance_fold0" / "metrics.json"
    )
    if not metrics_path.is_file():
        return {"clean": False, "reason": "missing metrics.json"}
    metrics = _read_json(metrics_path)
    fit_tiles = set(metrics.get("fit_tiles", []))
    inner_val = set(metrics.get("inner_val_sites", []))
    issues: list[str] = []
    if metrics.get("diagnostic_leak"):
        issues.append("diagnostic_leak=true")
    if fit_tiles & inner_val:
        issues.append(f"inner-val in fit: {sorted(fit_tiles & inner_val)}")
    if any(PERRY in tile for tile in fit_tiles):
        issues.append(f"Perry tile in fit: {sorted(t for t in fit_tiles if 'perry' in t)}")
    manifest_path = (
        ROOT / "data" / "frontier" / "raw" / "arizona" / "instance_synthetic_manifest.json"
    )
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        by_tile = {
            str(row.get("tile", "")): str(row.get("source", ""))
            for row in manifest.get("records", [])
        }
        for name in metrics.get("synthetic_tile_names", []):
            source = by_tile.get(name, "")
            sites = _source_sites(Path(source))
            if PERRY in sites or sites & SAMPLES or "perry_mesa" in source:
                issues.append(f"synthetic source leak {name}: {source}")
    return {
        "clean": not issues,
        "issues": issues,
        "fit_tiles": sorted(fit_tiles),
        "inner_val_sites": sorted(inner_val),
    }


def record(*, run_id: str, tag: str, thresholds: Path | None, sample_match: str) -> dict[str, Any]:
    """Run the fold-0 evaluator, then append the result and cleanliness to the ledger."""
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "eval_small_structure_fold0.py"),
        "--run-id",
        run_id,
        "--tag",
        tag,
        "--sample-match",
        sample_match,
    ]
    if thresholds is not None:
        cmd.extend(["--thresholds", str(thresholds)])
    subprocess.run(cmd, check=True, cwd=ROOT)  # ruff: ignore[subprocess-without-shell-equals-true]
    summary_path = (
        ROOT / "runs" / "omni" / run_id / "eval" / tag / "small_structure_fold0_summary.json"
    )
    summary = _read_json(summary_path)
    entry = {
        "run_id": run_id,
        "tag": tag,
        "checkpoint": summary.get("checkpoint", ""),
        "thresholds": summary.get("results", {}).get("protocol", {}).get("thresholds", ""),
        "sample_match": sample_match,
        "protocol": summary.get("results", {}).get("protocol", {}),
        "selected": summary.get("results", {}).get("selected", {}),
        "cleanliness": cleanliness(run_id),
    }
    ledger = _read_json(LEDGER) if LEDGER.is_file() else {"entries": []}
    ledger["entries"] = [
        item for item in ledger["entries"] if not (item["run_id"] == run_id and item["tag"] == tag)
    ]
    ledger["entries"].append(entry)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return entry


def _best_result(entry: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Pick the checkpoint operating point when it beats the frozen protocol."""
    protocol = entry.get("protocol", {})
    selected = entry.get("selected", {})
    if not selected:
        return "protocol", protocol
    protocol_key = (
        float(protocol.get("recall_iou30") or 0.0),
        float(protocol.get("precision_proxy") or 0.0),
    )
    selected_key = (
        float(selected.get("recall_iou30") or 0.0),
        float(selected.get("precision_proxy") or 0.0),
    )
    return ("selected", selected) if selected_key > protocol_key else ("protocol", protocol)


def leaderboard() -> list[dict[str, Any]]:
    """Print and persist the clean entries ordered by recall, then precision."""
    ledger = _read_json(LEDGER) if LEDGER.is_file() else {"entries": []}
    rows = [
        entry for entry in ledger["entries"] if entry.get("cleanliness", {}).get("clean", False)
    ]
    rows.sort(
        key=lambda row: (
            -float(_best_result(row)[1].get("recall_iou30") or 0.0),
            -float(_best_result(row)[1].get("precision_proxy") or 0.0),
            float(_best_result(row)[1].get("fp_per_km2_mean") or 1e9),
        )
    )
    lines = [
        (
            "| rank | run | tag | operating point | recall | matched | preds | "
            "precision | fp area | clean |"
        ),
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(rows, start=1):
        source, result = _best_result(row)
        lines.append(
            f"| {index} | {row['run_id']} | {row['tag']} | {source} | "
            f"{float(result.get('recall_iou30') or 0.0):.4f} | "
            f"{int(result.get('matched_instances') or 0)}/26 | "
            f"{int(result.get('predicted_instances') or 0)} | "
            f"{float(result.get('precision_proxy') or 0.0):.3f} | "
            f"{float(result.get('fp_per_km2_mean') or 0.0):.4f} | "
            f"{row['cleanliness']['clean']} |"
        )
    text = "\n".join(lines) + "\n"
    LEADERBOARD.write_text(text, encoding="utf-8")
    print(text)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--run-id", required=True)
    rec.add_argument("--tag", required=True)
    rec.add_argument("--thresholds", type=Path, default=None)
    rec.add_argument("--sample-match", choices=["box", "mask"], default="mask")
    sub.add_parser("leaderboard")
    args = parser.parse_args()
    if args.command == "record":
        entry = record(
            run_id=args.run_id,
            tag=args.tag,
            thresholds=args.thresholds.resolve() if args.thresholds else None,
            sample_match=args.sample_match,
        )
        print(json.dumps(entry, indent=2, sort_keys=True))
    else:
        leaderboard()


if __name__ == "__main__":
    main()
