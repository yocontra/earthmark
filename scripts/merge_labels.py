#!/usr/bin/env python3
"""Merge label GeoPackages, de-duplicating by feature_id."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frames = [gpd.read_file(path, layer="features") for path in args.inputs]
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["feature_id"], keep="first")
    frame = gpd.GeoDataFrame(merged, geometry="geometry", crs="EPSG:4326")
    if args.out.exists():
        args.out.unlink()
    frame.to_file(args.out, layer="features", driver="GPKG", engine="pyogrio")
    print(f"{args.out}: {len(frame)} features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
