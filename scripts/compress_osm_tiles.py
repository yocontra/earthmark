#!/usr/bin/env python
"""Center-crop OSM site tiles to a memory-safe fixed size."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/frontier/raw/arizona/osm_site_tiles"
OUT = ROOT / "data/frontier/raw/arizona/osm_site_tiles_600"
SIZE = 600


def _crop(array: np.ndarray, size: int) -> np.ndarray:
    height, width = array.shape[-2:]
    y0 = max(0, (height - size) // 2)
    x0 = max(0, (width - size) // 2)
    patch = array[..., y0 : y0 + size, x0 : x0 + size]
    pad_y = max(0, size - patch.shape[-2])
    pad_x = max(0, size - patch.shape[-1])
    if pad_y or pad_x:
        if array.ndim == 3:
            patch = np.pad(patch, ((0, 0), (0, pad_y), (0, pad_x)), mode="constant")
        else:
            patch = np.pad(patch, ((0, pad_y), (0, pad_x)), mode="constant")
    return patch


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for path in sorted(SRC.glob("*.npz")):
        with np.load(path) as data:
            payload = {key: data[key] for key in data.files}
        cropped = {key: _crop(value, SIZE) for key, value in payload.items()}
        out = OUT / path.name
        np.savez_compressed(
            out,
            views=cropped["views"],
            fg=cropped["fg"],
            dist=cropped["dist"],
            center=cropped["center"],
            boundary=cropped["boundary"],
            instance_ids=cropped["instance_ids"],
        )
        records.append(
            {
                "tile": path.stem,
                "path": str(out),
                "positive_px": int(cropped["fg"].sum()),
            }
        )
        print(f"[ok] {path.stem} fg={int(cropped['fg'].sum())}")
    (OUT.parent / "osm_site_600_manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(records)}")


if __name__ == "__main__":
    main()
