"""AI bootstrap labeler for unlabeled real-LiDAR Arizona crops (Codex Vision + Frozen SAM)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] - codex CLI
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from segment_anything import SamPredictor, sam_model_registry
from shapely.geometry import MultiPolygon, Polygon, box

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

from earthmark.frontier.crop_audit import (
    STATUS_EXCLUDED,
    STATUS_VERIFIED,
    load_crop_audit,
)
from earthmark.frontier.crops import build_crop_views, crop_meta

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
SAMPLE_CROPS = frozenset({"circlestone", "cane_spring", "queen_valley"})
IMG_SIZE = 1024
SAM_CHECKPOINT_DEFAULT = Path("data_hires/models/sam_vit_b_01ec64.pth")
MIN_AREA_M2 = 5.0

CODEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "structures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "type": {
                        "type": "string",
                        "enum": [
                            "circular_enclosure",
                            "rectangular_compound",
                            "pueblo_roomblock",
                            "structure",
                            "mound",
                        ],
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium"]},
                    "notes": {"type": "string"},
                },
                "required": ["bbox", "type", "confidence", "notes"],
                "additionalProperties": False,
            },
        },
        "walls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "minItems": 2,
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium"]},
                    "notes": {"type": "string"},
                },
                "required": ["points", "confidence", "notes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["structures", "walls"],
    "additionalProperties": False,
}


def forbidden_crops(root: Path) -> set[str]:
    """Return all human-labeled and frozen-sample crops that must never be AI-labeled."""
    human_path = root / "data_hires" / "labels" / "human.gpkg"
    human = gpd.read_file(human_path, layer="features", engine="pyogrio")
    human_set = {str(crop) for crop in human["crop"]}
    return set(SAMPLE_CROPS) | human_set


def _has_real_dem(root: Path, crop: str) -> bool:
    return (root / "data_hires" / "lidar_hi" / crop / "dem_0p5m.tif").is_file() or (
        root / "data_hires" / "derived" / crop / "dem_1m.tif"
    ).is_file()


def eligible_unlabeled_crops(root: Path, *, allow_unverified: bool = False) -> list[str]:
    """Return sorted unlabeled crops that have annotation crops on disk.

    Default targets must be audit ``verified``. ``allow_unverified`` admits
    ``unverified``/unlisted crops for audit work but still refuses ``excluded``
    and every forbidden human/sample crop.
    """
    blocked = forbidden_crops(root)
    statuses = load_crop_audit(root)
    crops: list[str] = []
    for meta_path in sorted((root / "data_hires" / "annotation_crops").glob("*.json")):
        crop = meta_path.stem
        if crop in blocked:
            continue
        status = statuses.get(crop)
        if allow_unverified:
            if status == STATUS_EXCLUDED:
                continue
        elif status != STATUS_VERIFIED:
            continue
        has_png = (root / "data_hires" / "annotation_crops" / f"{crop}.png").is_file()
        if has_png:
            crops.append(crop)
    return crops


def _to_u8(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [2.0, 98.0])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)


def _draw_grid(panel_rgb: np.ndarray) -> np.ndarray:
    """Draw a readable 0..1000 coordinate grid on a 1024x1024 RGB image."""
    img = panel_rgb.copy()
    for tick in range(0, 1001, 100):
        px = min(IMG_SIZE - 1, max(0, round(tick * IMG_SIZE / 1000.0)))
        color = (255, 235, 59) if tick % 200 == 0 else (200, 200, 200)
        thickness = 1
        cv2.line(img, (px, 0), (px, IMG_SIZE - 1), color, thickness, lineType=cv2.LINE_AA)
        cv2.line(img, (0, px), (IMG_SIZE - 1, px), color, thickness, lineType=cv2.LINE_AA)
        if 0 < tick < 1000:
            label = str(tick)
            cv2.putText(
                img, label, (px + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                img,
                label,
                (px + 3, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img, label, (4, px - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                img,
                label,
                (4, px - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
    return img


def render_gridded_composite(
    root: Path,
    crop: str,
    out_png: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Render left=NAIP RGB, right=grayscale LiDAR Hillshade+SLRM or CLAHE relief."""
    meta = crop_meta(root, crop)
    half_m = float(meta.get("half_m", 120.0))
    naip_path = root / "data_hires" / "annotation_crops" / f"{crop}.png"
    naip_bgr = cv2.imread(str(naip_path), cv2.IMREAD_COLOR)
    if naip_bgr is None:
        raise FileNotFoundError(naip_path)
    naip_rgb = cv2.cvtColor(naip_bgr, cv2.COLOR_BGR2RGB)
    if naip_rgb.shape[:2] != (IMG_SIZE, IMG_SIZE):
        naip_rgb = cv2.resize(naip_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    has_dem = _has_real_dem(root, crop)
    if has_dem:
        views, _ = build_crop_views(root, crop, out_px=IMG_SIZE, fast=False)
        blend = 0.55 * _to_u8(views[5]).astype(np.float32) + 0.45 * _to_u8(views[1]).astype(
            np.float32
        )
        gray = _to_u8(blend)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        right_label = "RIGHT=LiDAR Grayscale (Hillshade+SLRM)"
    else:
        gray = cv2.cvtColor(naip_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        right_label = "RIGHT=NAIP Enhanced Grayscale (CLAHE)"
    enhanced = clahe.apply(gray)
    ter_rgb = np.repeat(enhanced[:, :, None], 3, axis=-1)

    left = _draw_grid(naip_rgb)
    right = _draw_grid(ter_rgb)
    divider = np.full((IMG_SIZE, 8, 3), 255, dtype=np.uint8)
    panels = np.hstack([left, divider, right])

    footer = np.zeros((56, panels.shape[1], 3), dtype=np.uint8)
    caption = (
        f"crop={crop} | width={2.0 * half_m:.0f}m (half_m={half_m:.0f}m) | "
        f"LEFT=NAIP RGB | {right_label} | grid coords 0..1000 per panel"
    )
    cv2.putText(
        footer, caption, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA
    )

    composite = np.vstack([panels, footer])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    return naip_rgb, ter_rgb, half_m


def label_crop_with_codex(
    composite_png: Path,
    *,
    crop: str,
    half_m: float,
    out_json: Path,
    schema_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Call Codex Vision once per crop and cache raw JSON predictions."""
    if out_json.is_file() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    prompt = (
        "You are producing DRAFT archaeology polygon-box annotations for human archaeologist "
        "review and fine-tuning "
        f"on Arizona archaeological site crop '{crop}' (total field of view = "
        f"{2.0 * half_m:.0f}m x {2.0 * half_m:.0f}m).\n"
        "LEFT panel: NAIP aerial RGB. RIGHT panel: high-contrast grayscale relief "
        "(LiDAR hillshade+SLRM or CLAHE relief) "
        "for the EXACT same area.\n"
        "Both panels share a 0..1000 coordinate grid (0=top/left edge of each 1024x1024 "
        "panel, "
        "1000=bottom/right edge of each panel).\n\n"
        "Goal (recall-oriented draft labels >= 5 m^2):\n"
        "- Identify ALL visible or plausible prehistoric masonry wall traces, dry-stone "
        "circular/oval enclosures, "
        "rectangular compounds, pueblo roomblocks, excavated wall foundations, ballcourts, "
        "terraced compounds, and mounds.\n"
        "- Arizona ruins are often subtle low stone alignments, soil marks, pale rubble "
        "scatters, or rectangular/curved "
        "relief signatures partially obscured by desert scrub — mark clear features with "
        "confidence='high' and subtle/partial "
        "prehistoric outlines with confidence='medium' so a human reviewer can refine "
        "them.\n"
        "- In `walls`, return open wall/room outlines as polylines of 2+ points in the "
        "0..1000 grid. Follow each "
        "visible wall centerline or room edge; do not put a box around every wall.\n"
        "- In `structures`, use boxes only for distinct closed compounds, circular "
        "enclosures, roomblocks, ballcourts, "
        "and mounds. Give each one tight, non-overlapping bounds.\n"
        "- Do not emit nested duplicate walls, duplicate room outlines, or a second "
        "drawing of the same wall.\n"
        "- IGNORE modern paved roads, parking lots, modern white/metal roofs and visitor "
        "centers, cars, wooden timber piles/lumber stacks/woodpiles, and natural desert "
        "shrubs/arroyos.\n"
        "- Do NOT run shell commands, search files, or inspect the workspace. Look ONLY "
        "at the attached image and output JSON immediately."
    )
    cmd = [
        "codex",
        "exec",
        "--ephemeral",
        "-c",
        'model_reasoning_effort="low"',
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "-i",
        str(composite_png),
        "--output-schema",
        str(schema_path),
        "-o",
        str(out_json),
        prompt,
    ]
    proc: subprocess.CompletedProcess[str] | None = None
    last_exc: subprocess.TimeoutExpired | None = None
    for _attempt in range(2):
        try:
            proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - argv literals
                cmd, capture_output=True, text=True, check=False, timeout=90
            )
            last_exc = None
            break
        except subprocess.TimeoutExpired as exc:
            last_exc = exc
    if last_exc is not None or proc is None:
        msg = f"codex exec timed out after 2 attempts (90s each) for {crop}"
        raise RuntimeError(msg) from last_exc
    if proc.returncode != 0:
        msg = (
            f"codex exec failed for {crop} (rc={proc.returncode}): "
            f"{proc.stderr[-600:] or proc.stdout[-600:]}"
        )
        raise RuntimeError(msg)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _fallback_shape(px_box: np.ndarray, stype: str) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in px_box]
    if stype in {"circular_enclosure", "mound"}:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        rx, ry = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        return np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=-1)
    return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _pts_px_to_lonlat(pts: np.ndarray, meta: dict[str, Any]) -> Polygon | None:
    west = float(meta["west"])
    east = float(meta["east"])
    south = float(meta["south"])
    north = float(meta["north"])
    coords = [
        (
            west + (float(px) / float(IMG_SIZE)) * (east - west),
            north - (float(py) / float(IMG_SIZE)) * (north - south),
        )
        for px, py in pts
    ]
    if len(coords) < 3:
        return None
    poly: BaseGeometry = Polygon(coords)
    if not poly.is_valid:
        poly = cast("BaseGeometry", poly.buffer(0))
    if poly.is_empty:
        return None
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    if not isinstance(poly, Polygon):
        return None
    return poly


def snap_crop_structures(
    root: Path,
    crop: str,
    raw: dict[str, Any],
    naip_rgb: np.ndarray,
    ter_rgb: np.ndarray,
    *,
    predictor: SamPredictor | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Snap Codex 0..1000 boxes to polygon masks with Frozen SAM (with safe geometry fallback)."""
    meta = crop_meta(root, crop)
    structures = raw.get("structures", [])
    walls = raw.get("walls", [])
    if not structures and not walls:
        return [], []

    sam_candidates: list[tuple[np.ndarray | None, float]] = []
    if predictor is not None:
        # Prepare predictor images once per crop
        pred_items: list[tuple[str, np.ndarray]] = [("naip", naip_rgb), ("terrain", ter_rgb)]
        raw_boxes_px = []
        valid_entries = []
        for entry in structures:
            b = [float(v) for v in entry["bbox"]]
            x0 = max(0.0, min(b[0], b[2]) * IMG_SIZE / 1000.0)
            y0 = max(0.0, min(b[1], b[3]) * IMG_SIZE / 1000.0)
            x1 = min(float(IMG_SIZE - 1), max(b[0], b[2]) * IMG_SIZE / 1000.0)
            y1 = min(float(IMG_SIZE - 1), max(b[1], b[3]) * IMG_SIZE / 1000.0)
            if x1 - x0 < 6.0 or y1 - y0 < 6.0:
                continue
            raw_boxes_px.append(np.asarray([x0, y0, x1, y1], dtype=np.float32))
            valid_entries.append(entry)

        if raw_boxes_px:
            per_box_best: list[tuple[np.ndarray | None, float]] = [(None, 0.0)] * len(raw_boxes_px)
            for _mname, img in pred_items:
                predictor.set_image(img)
                for idx, px_box in enumerate(raw_boxes_px):
                    bw = px_box[2] - px_box[0]
                    bh = px_box[3] - px_box[1]
                    pad = np.asarray(
                        [
                            max(0.0, px_box[0] - 0.15 * bw),
                            max(0.0, px_box[1] - 0.15 * bh),
                            min(float(IMG_SIZE - 1), px_box[2] + 0.15 * bw),
                            min(float(IMG_SIZE - 1), px_box[3] + 0.15 * bh),
                        ],
                        dtype=np.float32,
                    )
                    with torch.no_grad():
                        masks, ious, _ = predictor.predict(
                            box=px_box[None, :], multimask_output=True
                        )
                    # SAM annotates these as torch.Tensor but predict() returns numpy arrays.
                    mask_array = cast("NDArray[np.bool_]", masks)
                    for ki in range(mask_array.shape[0]):
                        seg = mask_array[ki].astype(bool)
                        ys, xs = np.where(seg)
                        if len(ys) < 16:
                            continue
                        mbox = np.asarray(
                            [xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32
                        )
                        # Reject runaway masks spilling way outside the Codex box
                        if (
                            mbox[0] < pad[0] - 4
                            or mbox[1] < pad[1] - 4
                            or mbox[2] > pad[2] + 4
                            or mbox[3] > pad[3] + 4
                        ):
                            continue
                        biou = _box_iou_xyxy(mbox, px_box)
                        if biou < 0.45:
                            continue
                        score = float(biou * float(ious[ki]))
                        if score > per_box_best[idx][1]:
                            per_box_best[idx] = (seg, score)
            structures = valid_entries
            sam_candidates = per_box_best
    else:
        filtered_entries = []
        for entry in structures:
            b = [float(v) for v in entry["bbox"]]
            x0 = max(0.0, min(b[0], b[2]) * IMG_SIZE / 1000.0)
            y0 = max(0.0, min(b[1], b[3]) * IMG_SIZE / 1000.0)
            x1 = min(float(IMG_SIZE - 1), max(b[0], b[2]) * IMG_SIZE / 1000.0)
            y1 = min(float(IMG_SIZE - 1), max(b[1], b[3]) * IMG_SIZE / 1000.0)
            if x1 - x0 < 6.0 or y1 - y0 < 6.0:
                continue
            filtered_entries.append(entry)
            sam_candidates.append((None, 0.0))
        structures = filtered_entries

    rows: list[dict[str, Any]] = []
    ui_proposals: list[dict[str, Any]] = []
    accepted_polys_utm: list[Any] = []
    today = dt.datetime.now(tz=dt.UTC).date().isoformat()

    for entry, (seg, sam_score) in zip(structures, sam_candidates, strict=False):
        b = [float(v) for v in entry["bbox"]]
        px_box = np.asarray(
            [
                max(0.0, min(b[0], b[2]) * IMG_SIZE / 1000.0),
                max(0.0, min(b[1], b[3]) * IMG_SIZE / 1000.0),
                min(float(IMG_SIZE - 1), max(b[0], b[2]) * IMG_SIZE / 1000.0),
                min(float(IMG_SIZE - 1), max(b[1], b[3]) * IMG_SIZE / 1000.0),
            ],
            dtype=np.float32,
        )
        pts_px: np.ndarray | None = None
        snapped = False
        if seg is not None:
            contours, _ = cv2.findContours(
                seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                largest = max(contours, key=cv2.contourArea)
                eps = 0.008 * cv2.arcLength(largest, closed=True)
                approx = cv2.approxPolyDP(largest, eps, closed=True)
                if len(approx) >= 3:
                    pts_px = approx.reshape(-1, 2).astype(np.float64)
                    snapped = True
        if pts_px is None:
            pts_px = _fallback_shape(px_box, str(entry["type"]))

        poly_wgs = _pts_px_to_lonlat(pts_px, meta)
        if poly_wgs is None:
            continue
        poly_utm = gpd.GeoSeries([poly_wgs], crs="EPSG:4326").to_crs(26912).iloc[0]
        area_m2 = float(poly_utm.area)
        if area_m2 < MIN_AREA_M2:
            continue

        # Dedup within crop if IoU >= 0.75
        dup = False
        for existing in accepted_polys_utm:
            inter = poly_utm.intersection(existing).area
            union = poly_utm.union(existing).area
            if union > 0.0 and (inter / union) >= 0.75:
                dup = True
                break
        if dup:
            continue
        accepted_polys_utm.append(poly_utm)

        conf_str = str(entry["confidence"])
        score_val = round(
            float(sam_score if snapped else (0.75 if conf_str == "high" else 0.55)), 4
        )
        fid = f"ai-{crop}-{len(rows):03d}"
        rows.append(
            {
                "feature_id": fid,
                "site_id": crop,
                "type": str(entry["type"]),
                "confidence": conf_str,
                "annotator": "codex_sam_bootstrap",
                "date": today,
                "notes": f"{entry['notes']} [sam_snapped={snapped}]".strip(),
                "split": -1,
                "sensitive": False,
                "crop": crop,
                "geometry_type": "Polygon",
                "area_m2": area_m2,
                "geometry": poly_wgs,
            }
        )
        ui_proposals.append(
            {
                "id": fid,
                "source": "frontier",
                "name": f"{crop} {entry['type']} {len(rows)}",
                "points": [[float(x), float(y)] for x, y in pts_px],
                "score": score_val,
                "area_px": round(
                    float(
                        box(*px_box).area
                        if not snapped
                        else cv2.contourArea(pts_px.astype(np.float32))
                    ),
                    2,
                ),
                "score_source": "codex_sam_bootstrap",
                "jev": {},
            }
        )

    for widx, wall in enumerate(walls):
        if not isinstance(wall, dict):
            continue
        raw_points = wall.get("points")
        if not isinstance(raw_points, list) or len(raw_points) < 2:
            continue
        pts = [
            [float(point[0]) * IMG_SIZE / 1000.0, float(point[1]) * IMG_SIZE / 1000.0]
            for point in raw_points
            if isinstance(point, list) and len(point) >= 2
        ]
        if len(pts) < 2:
            continue
        ui_proposals.append(
            {
                "id": f"ai-{crop}-wall-{widx}",
                "source": "frontier",
                "kind": "line",
                "name": f"{crop} wall {widx + 1}",
                "points": pts,
                "score": 0.0,
                "area_px": 0.0,
                "description": str(wall.get("notes", "")),
            }
        )
    return rows, ui_proposals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap AI labels on unlabeled real-LiDAR Arizona crops"
    )
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--run-id", type=str, default="v6")
    parser.add_argument("--crops", type=str, default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=SAM_CHECKPOINT_DEFAULT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-sam", action="store_true")
    parser.add_argument("--from-raw", action="store_true")
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="permit audit-unverified (never excluded) crops for audit work",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    blocked = forbidden_crops(root)
    statuses = load_crop_audit(root)
    if args.crops:
        targets = [c.strip() for c in args.crops.split(",") if c.strip()]
        bad = [c for c in targets if c in blocked]
        if bad:
            msg = f"Refusing to AI-label forbidden human/sample crop(s): {bad}"
            raise ValueError(msg)
        if args.allow_unverified:
            excluded = [c for c in targets if statuses.get(c) == STATUS_EXCLUDED]
            if excluded:
                msg = f"Refusing to AI-label excluded crop(s): {excluded}"
                raise ValueError(msg)
        else:
            unverified = [c for c in targets if statuses.get(c) != STATUS_VERIFIED]
            if unverified:
                msg = (
                    "Refusing to AI-label audit-unverified crop(s): "
                    f"{unverified}; pass --allow-unverified for audit work"
                )
                raise ValueError(msg)
    else:
        targets = eligible_unlabeled_crops(root, allow_unverified=args.allow_unverified)

    run_dir = root / "runs" / "omni" / args.run_id
    comp_dir = run_dir / "ai_bootstrap_composites"
    raw_dir = run_dir / "ai_bootstrap_raw"
    schema_path = run_dir / "ai_bootstrap_schema.json"
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(CODEX_SCHEMA, indent=2), encoding="utf-8")

    # Stage 1: Render composites + build terrain arrays sequentially (fast raster reads)
    rendered_data: dict[str, tuple[np.ndarray, np.ndarray, float, Path]] = {}
    for crop in targets:
        out_png = comp_dir / f"{crop}.png"
        naip_rgb, ter_rgb, half_m = render_gridded_composite(root, crop, out_png)
        rendered_data[crop] = (naip_rgb, ter_rgb, half_m, out_png)

    # Stage 2: Load pre-computed raw JSONs or call Codex Vision in parallel
    raw_results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    if args.from_raw:
        for crop in targets:
            out_json = raw_dir / f"{crop}.json"
            if not out_json.is_file():
                errors[crop] = f"missing raw file: {out_json}"
                continue
            try:
                raw_results[crop] = json.loads(out_json.read_text(encoding="utf-8"))
            except Exception as exc:  # ruff: ignore[blind-except]
                errors[crop] = f"{type(exc).__name__}: {exc}"
    else:

        def _run_one(crop: str) -> tuple[str, dict[str, Any]]:
            _, _, half_m, out_png = rendered_data[crop]
            out_json = raw_dir / f"{crop}.json"
            res = label_crop_with_codex(
                out_png,
                crop=crop,
                half_m=half_m,
                out_json=out_json,
                schema_path=schema_path,
                force=args.force,
            )
            return crop, res

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_run_one, c): c for c in targets}
            for fut in concurrent.futures.as_completed(futs):
                crop = futs[fut]
                try:
                    _, res = fut.result()
                    raw_results[crop] = res
                    print(
                        f"[codex] {crop:22s} raw_boxes={len(res.get('structures', [])):2d}",
                        flush=True,
                    )
                except Exception as exc:  # ruff: ignore[blind-except]
                    errors[crop] = f"{type(exc).__name__}: {exc}"
                    print(f"[codex ERROR] {crop}: {errors[crop]}", flush=True)

    # Stage 3: Frozen SAM snapping
    predictor: SamPredictor | None = None
    if not args.skip_sam:
        resolved_device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = root / args.checkpoint if not args.checkpoint.is_absolute() else args.checkpoint
        sam_model = sam_model_registry["vit_b"](checkpoint=str(ckpt)).to(resolved_device)
        predictor = SamPredictor(sam_model)

    all_rows: list[dict[str, Any]] = []
    prop_dir = root / "data_hires" / "frontier" / "bootstrap_proposals"
    prop_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = root / "data_hires" / "frontier" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    per_crop_counts: dict[str, int] = {}
    has_dem_map: dict[str, bool] = {}

    for crop in targets:
        if crop in blocked:
            msg_0 = f"Refusing to write proposals for forbidden crop: {crop}"
            raise RuntimeError(msg_0)
        if crop not in raw_results:
            continue
        naip_rgb, ter_rgb, _, _ = rendered_data[crop]
        rows, ui_props = snap_crop_structures(
            root,
            crop,
            raw_results[crop],
            naip_rgb,
            ter_rgb,
            predictor=predictor,
        )
        per_crop_counts[crop] = len(rows)
        has_dem_map[crop] = _has_real_dem(root, crop)
        all_rows.extend(rows)
        payload = (
            json.dumps({"crop": crop, "source": "frontier", "proposals": ui_props}, indent=2) + "\n"
        )
        (prop_dir / f"{crop}.json").write_text(payload, encoding="utf-8")
        (pred_dir / f"{crop}.json").write_text(payload, encoding="utf-8")

    out_gpkg = root / "data_hires" / "labels" / "ai_bootstrap.gpkg"
    if all_rows:
        gdf = gpd.GeoDataFrame(all_rows, geometry="geometry", crs="EPSG:4326")
    else:
        gdf = gpd.GeoDataFrame(
            columns=[
                "feature_id",
                "site_id",
                "type",
                "confidence",
                "annotator",
                "date",
                "notes",
                "split",
                "sensitive",
                "crop",
                "geometry_type",
                "area_m2",
                "geometry",
            ],
            geometry="geometry",
            crs="EPSG:4326",
        )
    # Double-check zero forbidden crops leaked into ai_bootstrap.gpkg
    if len(gdf) and set(gdf["crop"].astype(str)) & blocked:
        msg_0 = "Leak check failed: forbidden crop detected in output GeoDataFrame"
        raise RuntimeError(msg_0)
    gdf.to_file(out_gpkg, layer="features", driver="GPKG", engine="pyogrio")

    areas = pd.Series([r["area_m2"] for r in all_rows], dtype=float)
    summary = {
        "targets": len(targets),
        "completed": len(raw_results),
        "errors": errors,
        "total_polygons": len(all_rows),
        "crops_with_polygons": sum(v > 0 for v in per_crop_counts.values()),
        "forbidden_overlap": sorted(set(gdf["crop"].astype(str)) & blocked) if len(gdf) else [],
        "by_type": pd.Series([r["type"] for r in all_rows], dtype=str).value_counts().to_dict()
        if all_rows
        else {},
        "area_buckets_m2": {
            "5_to_50": int(((areas >= 5) & (areas < 50)).sum()) if len(areas) else 0,
            "50_to_250": int(((areas >= 50) & (areas < 250)).sum()) if len(areas) else 0,
            "250_to_1000": int(((areas >= 250) & (areas < 1000)).sum()) if len(areas) else 0,
            "ge_1000": int((areas >= 1000).sum()) if len(areas) else 0,
        },
        "per_crop_counts": per_crop_counts,
        "has_real_dem": has_dem_map,
        "gpkg": str(out_gpkg),
    }
    summary_path = run_dir / "ai_bootstrap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
