#!/usr/bin/env python
"""Render NAIP + hillshade + local-relief panels for candidate review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # ruff: ignore[module-import-not-at-top-of-file]
import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]

from earthmark.frontier.crops import build_crop_views  # ruff: ignore[module-import-not-at-top-of-file]

PANEL = 768


def _norm(band: np.ndarray) -> np.ndarray:
    band = np.asarray(band, dtype=np.float32)
    finite = band[np.isfinite(band)]
    if finite.size == 0:
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    scaled = np.clip((band - low) / max(high - low, 1e-6), 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def _panel(images: list[np.ndarray], bbox: list[int], size: int) -> np.ndarray:
    panels = []
    for image in images:
        resized = cv2.resize(image, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
        panels.append(resized)
    panel = np.hstack(panels)
    x0, y0, x1, y1 = bbox
    scale = PANEL / size
    for index in range(len(images)):
        offset = index * PANEL
        cv2.rectangle(
            panel,
            (offset + round(x0 * scale), round(y0 * scale)),
            (offset + round(x1 * scale), round(y1 * scale)),
            (0, 255, 255),
            3,
        )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/discovery/panels")
    parser.add_argument("--max", type=int, default=30)
    args = parser.parse_args()
    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    rows = payload.get("candidates", []) if isinstance(payload, dict) else payload
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows[: args.max]:
        crop = str(row["crop"])
        try:
            terrain, _ = build_crop_views(ROOT, crop, out_px=1024, fast=False)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[skip] {crop}: {exc}")
            continue
        hills = np.asarray(terrain[5], dtype=np.float32)
        relief = np.asarray(terrain[1], dtype=np.float32)
        openness = np.asarray(terrain[2], dtype=np.float32)
        hill = np.dstack([_norm(hills)] * 3)
        relief_img = np.dstack([_norm(relief)] * 3)
        open_img = np.dstack([_norm(openness)] * 3)
        panel = _panel(
            [hill, relief_img, open_img],
            [int(value) for value in row["bbox_px"]],
            int(row["image_size"]),
        )
        label = f"{crop} score={row.get('score', 0):.2f} plaus={row.get('plausibility', 0):.2f}"
        cv2.putText(
            panel,
            label,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out = args.out_dir / f"{crop}.png"
        cv2.imwrite(str(out), panel)
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
