#!/usr/bin/env python
# ruff: file-ignore[import-private-name]
"""Automated per-tile candidate triage with the NAIP field gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # ruff: ignore[module-import-not-at-top-of-file]

from train_site_detector import _model  # ruff: ignore[module-import-not-at-top-of-file]
from triage_candidates import (  # ruff: ignore[module-import-not-at-top-of-file]
    CANDIDATES,
    MODEL,
    STATS,
    triage_tile,
)

TILES = CANDIDATES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=TILES / "triage")
    parser.add_argument("--min-probability", type=float, default=0.9)
    parser.add_argument("--max-orientation", type=float, default=1.8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    device = torch.device("cpu")
    model = _model().to(device)
    checkpoint = torch.load(MODEL, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    paths = sorted(TILES.glob("az_tile_*.json"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths):
        if index % args.shards != args.shard:
            continue
        out = args.out_dir / path.name
        if out.is_file() and not args.force:
            try:
                existing = json.loads(out.read_text(encoding="utf-8"))
            except OSError, json.JSONDecodeError:
                existing = None
            if isinstance(existing, list) and not any(
                isinstance(row, dict) and "error" in row for row in existing
            ):
                continue
        candidates = json.loads(path.read_text(encoding="utf-8"))
        records = triage_tile(
            candidates,
            tile=path.stem,
            top=args.top,
            device=device,
            model=model,
            stats=stats,
            min_probability=args.min_probability,
            max_orientation=args.max_orientation,
        )
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(f"{path.stem} {len(records)} candidates", flush=True)


if __name__ == "__main__":
    main()
