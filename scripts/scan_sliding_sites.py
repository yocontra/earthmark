#!/usr/bin/env python
"""Sliding-window presence + bbox scan over candidate AOIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from typing import Any  # ruff: ignore[module-import-not-at-top-of-file]

import numpy as np  # ruff: ignore[module-import-not-at-top-of-file]
import torch  # ruff: ignore[module-import-not-at-top-of-file]
from pyproj import Transformer  # ruff: ignore[module-import-not-at-top-of-file]

import build_osm_presence_dataset as presence_builder  # ruff: ignore[module-import-not-at-top-of-file]
from earthmark.frontier.crops import crop_meta, projected_bounds  # ruff: ignore[module-import-not-at-top-of-file]
from train_bbox_regressor import _model as bbox_model  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]
from train_presence_classifier import _classifier  # ruff: ignore[module-import-not-at-top-of-file, import-private-name]

FETCH = ROOT / "runs/discovery/cluster_fetch_100.json"
STATS = ROOT / "data/frontier/raw/arizona/instance_stats.json"
PRESENCE = ROOT / "runs/osm_sites/presence_classifier.pt"
BBOX = ROOT / "runs/osm_sites/bbox_regressor.pt"
INPUT = 256
SIZE = 512
HALF_M = 64.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/osm_sites/sliding_scan.json")
    args = parser.parse_args()
    presence_builder.SIZE = SIZE
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    p_model = _classifier().to(device)
    p_ck = torch.load(PRESENCE, map_location=device, weights_only=False)
    p_model.load_state_dict(p_ck["model"])
    p_model.eval()
    b_model = bbox_model().to(device)
    b_ck = torch.load(BBOX, map_location=device, weights_only=False)
    b_model.load_state_dict(b_ck["model"])
    b_model.eval()
    rows = [r for r in json.loads(FETCH.read_text(encoding="utf-8")) if r.get("dem")]
    out = []
    for row in rows:
        crop = row["name"]
        try:
            views = presence_builder._crop_views(crop, stats)  # ruff: ignore[private-member-access]
        except (FileNotFoundError, ValueError) as exc:
            out.append({"crop": crop, "error": str(exc)})
            continue
        best: dict[str, Any] | None = None
        for y in (0, 128, 256):
            for x in (0, 128, 256):
                patch = views[:, y : y + INPUT, x : x + INPUT]
                tensor = torch.from_numpy(patch[None].astype(np.float32)).to(device)
                with torch.no_grad():
                    prob = float(torch.softmax(p_model(tensor), dim=1)[0, 1].cpu())
                    bbox = torch.sigmoid(b_model(tensor))[0].cpu().numpy()
                if best is None or prob > float(best["probability"]):
                    best = {"probability": prob, "window": [x, y], "bbox": bbox}
        meta = crop_meta(ROOT, crop)
        west, south, east, north = projected_bounds(meta)
        cx, cy = (west + east) / 2, (south + north) / 2
        left, top = cx - HALF_M, cy + HALF_M
        transformer = Transformer.from_crs(32612, 4326, always_xy=True)
        window = best["window"]
        x, y = int(window[0]), int(window[1])
        bx0, by0, bx1, by1 = [float(v) * INPUT for v in best["bbox"]]
        lon0, lat0 = transformer.transform(
            left + (x + bx0) / SIZE * 128, top - (y + by1) / SIZE * 128
        )
        lon1, lat1 = transformer.transform(
            left + (x + bx1) / SIZE * 128, top - (y + by0) / SIZE * 128
        )
        out.append(
            {
                "crop": crop,
                "probability": round(float(best["probability"]), 6),
                "window": best["window"],
                "bbox_px": [x + bx0, y + by0, x + bx1, y + by1],
                "image_size": SIZE,
                "bbox_lonlat": [lon0, lat0, lon1, lat1],
                "center_lat": meta["center_lat"],
                "center_lon": meta["center_lon"],
            }
        )
        print(f"{crop} {float(best['probability']):.3f} {best['window']}")
    out.sort(key=lambda item: -float(item.get("probability", 0.0)))  # ty: ignore[invalid-argument-type]
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
