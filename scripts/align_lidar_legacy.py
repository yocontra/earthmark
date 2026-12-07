#!/usr/bin/env python3
"""Align native QL1 lidar relief to legacy annotation-crop pixel space.

The pre-fix annotation crops were fetched without ``adjustAspectRatio=false`` and
cover ~1.2x more ground N-S than their ``crop.json`` bounds. Existing human and
AI labels live in that stretched space. Native lidar covers the requested bounds
only. For review, paste the native relief into the legacy vertical extent so the
old labels and the new lidar agree; the bands outside the native extent are dark.

This is a display alignment only. The GeoTIFFs remain in true projected space and
must be used for measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LIDAR_DIR = ROOT / "data_hires" / "lidar_hi"
SAT_META = ROOT / "data_hires" / "sat_hi" / "naip"
DISPLAY_PX = 1024


def align(crop: str) -> dict[str, object] | None:
    source = LIDAR_DIR / crop / "lrm_0p25m_preview.png"
    if not source.is_file():
        source = LIDAR_DIR / crop / "lrm_0p5m.png"
    if not source.is_file():
        return None
    meta_path = SAT_META / crop / "meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    extent = meta.get("ab_vs_current", {}).get("current_actual_extent_m")
    native_size = meta.get("native_size")
    gsd = meta.get("source_gsd_m")
    if not extent or not native_size or not gsd:
        return None
    old_height = float(extent[1])
    new_height = float(native_size[1]) * float(gsd)
    target_height = max(1, min(DISPLAY_PX, round(DISPLAY_PX * new_height / old_height)))
    top = (DISPLAY_PX - target_height) // 2
    image = (
        Image.open(source)
        .convert("L")
        .resize((DISPLAY_PX, target_height), Image.Resampling.LANCZOS)
    )
    canvas = Image.new("L", (DISPLAY_PX, DISPLAY_PX), 32)
    canvas.paste(image, (0, top))
    output = LIDAR_DIR / crop / "lrm_legacy.png"
    canvas.save(output)
    manifest = {
        "source": str(source.relative_to(ROOT)),
        "output": str(output.relative_to(ROOT)),
        "old_extent_m": extent,
        "new_extent_m": [float(extent[0]), new_height],
        "target_height_px": target_height,
        "top_px": top,
        "note": "display alignment to legacy stretched annotation crop; not a measurement grid",
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", default="all")
    args = parser.parse_args()
    if args.crops == "all":
        crops = sorted(path.name for path in LIDAR_DIR.iterdir() if path.is_dir())
    else:
        crops = [item.strip() for item in args.crops.split(",") if item.strip()]
    for crop in crops:
        result = align(crop)
        print(f"{crop}: {'ok' if result is not None else 'skipped'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
