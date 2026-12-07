#!/usr/bin/env python3
"""Build centered 512 m U-Net chips around each polygon, plus local negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from affine import Affine
from shapely.geometry import Point

from earthmark.chips import _open_stack  # ruff: ignore[import-private-name] - internal script reusing private helper
from earthmark.geo import bbox_around
from earthmark.hires import AZIMUTHS
from earthmark.hires_chips import (
    CHIP_INDEX_COLUMNS,
    HiResLabel,
    _append_chip,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _crop,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _polygon_mask,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _project,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _resize_float,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _resize_mask,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _valid_mask,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    _window_polygon,  # ruff: ignore[import-private-name] - internal script reusing private chip helpers
    read_polygon_labels,
)

SIZE = 512
POSITIVES = 6
NEGATIVES = 6
NEGATIVE_CLEARANCE_M = 20.0
MAX_NODATA_FRACTION = 0.05


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data_hires/labels/codex_all.gpkg"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/chips_centered"))
    parser.add_argument("--region", default="az_hires")
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--positives", type=int, default=POSITIVES)
    parser.add_argument("--negatives", type=int, default=NEGATIVES)
    args = parser.parse_args()
    from earthmark.config import load_region

    cfg = __import__("asyncio").run(load_region(args.region))
    labels = read_polygon_labels(args.labels)
    rng = np.random.default_rng(42)
    by_aoi: dict[str, list[HiResLabel]] = {}
    for label in labels:
        if label.split < 0:
            continue
        point = label.geometry.representative_point()
        for name, aoi in cfg.aois.items():
            bbox = aoi.bbox
            if bbox is None and aoi.center is not None:
                bbox = bbox_around(aoi.center[0], aoi.center[1], aoi.buffer_m)
            if bbox is None:
                continue
            if bbox[0] <= point.x <= bbox[2] and bbox[1] <= point.y <= bbox[3]:
                by_aoi.setdefault(name, []).append(label)
                break
    args.out.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val"):
        (args.out / sub).mkdir(exist_ok=True)
    rows: list[dict[str, object]] = []
    counter = 0
    for aoi_name, aoi_labels in by_aoi.items():
        stack_path = Path(cfg.data_root) / "derived" / aoi_name / "stack_az315.tif"
        if not stack_path.exists():
            stack_path = Path(cfg.data_root) / "derived" / aoi_name / "stack.tif"
        if not stack_path.exists():
            continue
        stack = _open_stack(aoi_name, stack_path)
        all_geometries = [_project(item.geometry, stack.crs) for item in labels]
        pixel = args.size
        native = round(512.0 / abs(stack.transform.a))
        native = min(native, stack.height, stack.width)
        for label in aoi_labels:
            projected = _project(label.geometry, stack.crs)
            minx, miny, maxx, maxy = projected.bounds
            for _ in range(args.positives):
                px = float(rng.uniform(minx, maxx))
                py = float(rng.uniform(miny, maxy))
                if not projected.covers(Point(px, py)):
                    continue
                col_f, row_f = ~stack.transform @ (px, py)
                col = round(col_f - native / 2)
                row = round(row_f - native / 2)
                if row < 0 or col < 0 or row + native > stack.height or col + native > stack.width:
                    continue
                crop = _crop(stack, row, col, native)
                valid = _valid_mask(stack, row, col, native)
                mask = _polygon_mask(stack, [projected], row, col, native)
                if mask.max() <= 0:
                    continue
                if native != pixel:
                    crop = _resize_float(crop, pixel)
                    valid = _resize_float(valid, pixel)
                    mask = _resize_mask(mask, pixel)
                split = label.split
                sub = "val" if split == 1 else "train"
                shard = f"shard_{counter:05d}.npz"
                _append_chip(
                    args.out / sub / shard,
                    crop,
                    mask,
                    {
                        "aoi": aoi_name,
                        "row": row,
                        "col": col,
                        "split": split,
                        "positive": True,
                        "transform": tuple((stack.transform * Affine.translation(col, row))[:6]),
                        "crs": stack.crs,
                        "size": pixel,
                        "azimuth": AZIMUTHS[-1],
                        "fov_m": 512.0,
                    },
                )
                rows.append(
                    {
                        "path": f"{sub}/{shard}",
                        "kind": "chip",
                        "positive": 1,
                        "aoi": aoi_name,
                        "row": row,
                        "col": col,
                        "split": split,
                        "azimuth": AZIMUTHS[-1],
                        "fov_m": 512.0,
                        "transform": json.dumps(
                            list((stack.transform * Affine.translation(col, row))[:6])
                        ),
                        "shard": shard,
                    }
                )
                counter += 1
                # local negatives at random offsets in the same AOI
                for _ in range(args.negatives):
                    nr = int(rng.integers(0, max(1, stack.height - native)))
                    nc = int(rng.integers(0, max(1, stack.width - native)))
                    window_geom = _window_polygon(stack, nr, nc, native)
                    if any(
                        window_geom.distance(geometry) < NEGATIVE_CLEARANCE_M
                        for geometry in all_geometries
                    ):
                        continue
                    ncrop = _crop(stack, nr, nc, native)
                    nvalid = _valid_mask(stack, nr, nc, native)
                    if float((~nvalid.astype(bool)).mean()) > MAX_NODATA_FRACTION:
                        continue
                    if native != pixel:
                        ncrop = _resize_float(ncrop, pixel)
                        nvalid = _resize_float(nvalid, pixel)
                    nmask = np.zeros((pixel, pixel), dtype=np.float32)
                    shard = f"shard_{counter:05d}.npz"
                    _append_chip(
                        args.out / sub / shard,
                        ncrop,
                        nmask,
                        {
                            "aoi": aoi_name,
                            "row": nr,
                            "col": nc,
                            "split": split,
                            "positive": False,
                            "transform": tuple((stack.transform * Affine.translation(nc, nr))[:6]),
                            "crs": stack.crs,
                            "size": pixel,
                            "azimuth": AZIMUTHS[-1],
                            "fov_m": 512.0,
                        },
                    )
                    rows.append(
                        {
                            "path": f"{sub}/{shard}",
                            "kind": "chip",
                            "positive": 0,
                            "aoi": aoi_name,
                            "row": nr,
                            "col": nc,
                            "split": split,
                            "azimuth": AZIMUTHS[-1],
                            "fov_m": 512.0,
                            "transform": json.dumps(
                                list((stack.transform * Affine.translation(nc, nr))[:6])
                            ),
                            "shard": shard,
                        }
                    )
                    counter += 1
    pd.DataFrame(rows, columns=list(CHIP_INDEX_COLUMNS)).to_parquet(
        args.out / "index.parquet", index=False
    )
    print(f"{args.out}: {len(rows)} chips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
