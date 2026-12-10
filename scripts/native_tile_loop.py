#!/usr/bin/env python
# ruff: file-ignore[suspicious-subprocess-import, subprocess-without-shell-equals-true]
"""Sequential native-resolution scan over all Arizona 1 m DEM tiles."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs/statewide"
TILES = STATE / "lidar_dem_tiles_unique.json"
CACHE = Path(os.environ.get("EARTHMARK_TILE_CACHE", ROOT / "runs/statewide/cache"))
THRESHOLD = "0.5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    tiles = json.loads(TILES.read_text(encoding="utf-8"))
    for index, tile in enumerate(tiles):
        if index % args.shards != args.shard:
            continue
        name = f"az_tile_{index:05d}"
        out = STATE / "tiles" / f"{name}.json"
        if out.is_file():
            continue
        print(f"[{index}/{len(tiles)}] {tile['title']}", flush=True)
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/native_tile_scan.py"),
                    "--url",
                    tile["url"],
                    "--name",
                    name,
                    "--threshold",
                    THRESHOLD,
                    "--device",
                    "cpu",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=1800,
            )
        except subprocess.TimeoutExpired:
            print(f"timeout {name}", flush=True)
            (CACHE / f"{name}.tif").unlink(missing_ok=True)
            (CACHE / f"{name}_naip.tif").unlink(missing_ok=True)
            continue
        native_out = STATE / f"{name}.json"
        if not native_out.is_file():
            print(f"failed {name}: {result.stderr[-300:]}", flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"tile": tile, "stdout": result.stdout[-4000:], "stderr": result.stderr[-2000:]},
                indent=2,
            )
            + "\n"
        )
        raw = CACHE / f"{name}.tif"
        raw.unlink(missing_ok=True)
        naip = CACHE / f"{name}_naip.tif"
        naip.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
