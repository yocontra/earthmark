#!/usr/bin/env python3
# ruff: file-ignore[line-too-long]
"""Local browser harness for human polygon labels over NAIP + lidar.

Run: `uv run python scripts/annotate_ui.py --port 8765`
Then open http://127.0.0.1:8765/
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "data_hires" / "annotation_crops"
LIDAR = ROOT / "data_hires" / "lidar_crops"
HUMAN = ROOT / "data_hires" / "human_labels"
AI_RECENTERED = ROOT / "data_hires" / "ai_recentered"
AI_DIRS = (
    ROOT / "data_hires" / "codex_fill",
    ROOT / "data_hires" / "codex_mm2_a",
    ROOT / "data_hires" / "codex_mm2_b",
    ROOT / "data_hires" / "codex_mm",
)
CONFIG = ROOT / "configs" / "regions" / "az_hires.yaml"
MIN_POLYGON_POINTS = 3
MIN_LINE_POINTS = 2
MIN_AI_AREA_M2 = 5.0
MAX_AI_ASPECT = 6.0
L_SHAPED_ASPECT = 3.5
L_SHAPED_MIN_FILL = 0.45
DEDUPE_IOU = 0.45
MAX_AI = 250
DEDUPE_SAVE_DISTANCE = 8.0
DEDUPE_SAVE_IOU = 0.6
AI_DEDUPE_DISTANCE = 10.0
AI_OVERLAP = 0.55

app = FastAPI(title="Earthmark labeling harness")


class SaveBody(BaseModel):
    polygons: list[list[list[float]]] = []
    lines: list[list[list[float]]] = []
    notes: str = ""
    suppress_ai: bool = False
    suppressed_ai: list[int] = []
    reviewed: bool = False


def _pixels_to_lonlat(
    pixels: list[list[float]],
    *,
    size: int,
    west: float,
    south: float,
    east: float,
    north: float,
) -> list[list[float]]:
    return [
        [
            west + (float(x) / size) * (east - west),
            north - (float(y) / size) * (north - south),
        ]
        for x, y in pixels
    ]


def _meta(crop: str) -> dict[str, Any]:
    path = CROPS / f"{crop}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"missing crop meta for {crop}")
    return json.loads(path.read_text(encoding="utf-8"))


def _ai_polygons(crop: str) -> list[dict[str, Any]]:
    recentered = AI_RECENTERED / f"{crop}.json"
    raw: list[dict[str, Any]] = []
    fill = AI_DIRS[0] / crop / "structures.geojson"
    fill_has_features = False
    if fill.exists():
        try:
            fill_payload = json.loads(fill.read_text(encoding="utf-8"))
            fill_has_features = bool(fill_payload.get("features"))
        except json.JSONDecodeError:
            fill_has_features = False
    if fill_has_features:
        directories = [AI_DIRS[0]]
    elif recentered.exists():
        directories = []
        payload = json.loads(recentered.read_text(encoding="utf-8"))
        raw = [
            {"source": "recentered", "name": "", "points": item["points"]}
            for item in payload.get("polygons", [])
            if len(item.get("points", [])) >= MIN_POLYGON_POINTS
        ]
    else:
        directories = list(AI_DIRS[1:])
    for directory in directories:
        base = directory / crop
        candidates = [base / "structures.geojson", base / "proposal.json"]
        for path in candidates:
            if not path.exists():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            for feature in payload.get("features", []):
                geometry = feature.get("geometry")
                if not isinstance(geometry, dict):
                    continue
                coords = geometry.get("coordinates")
                polygons = []
                if geometry.get("type") == "Polygon" and isinstance(coords, list):
                    polygons = [coords[0]] if coords else []
                elif geometry.get("type") == "MultiPolygon" and isinstance(coords, list):
                    polygons = [poly[0] for poly in coords if poly]
                raw.extend(
                    {
                        "source": str(directory.name),
                        "name": str(feature.get("properties", {}).get("name", "")),
                        "points": [[float(x), float(y)] for x, y in points],
                    }
                    for points in polygons
                    if len(points) >= MIN_POLYGON_POINTS
                )  # Prefer filled masks; then dedupe by centroid distance / IoU.
    meta = _meta(crop)
    px_per_m = 1024.0 / (2.0 * float(meta["half_m"]))
    min_area_px = MIN_AI_AREA_M2 * px_per_m * px_per_m
    raw.sort(key=lambda item: 0 if item["source"] == "codex_fill" else 1)
    if len(raw) > 1 and all(item["source"] == "codex_fill" for item in raw):
        merged: list[Polygon] = []
        for item in raw:
            try:
                poly = Polygon(item["points"])
            except ValueError, TypeError:
                continue
            if poly.is_empty or poly.area <= 0:
                continue
            merged.append(poly)
        if merged:
            union = unary_union([poly.buffer(1.0) for poly in merged]).buffer(-1.0)
            parts = [union] if union.geom_type == "Polygon" else list(union.geoms)
            raw = []
            for part in parts:
                if not isinstance(part, Polygon) or part.area < min_area_px:
                    continue
                rect = part.minimum_rotated_rectangle
                corners = list(rect.exterior.coords)[:4]
                sides = [
                    (
                        (corners[(i + 1) % 4][0] - corners[i][0]) ** 2
                        + (corners[(i + 1) % 4][1] - corners[i][1]) ** 2
                    )
                    ** 0.5
                    for i in range(4)
                ]
                aspect = max(sides) / max(min(sides), 1e-9)
                if aspect > MAX_AI_ASPECT:
                    continue
                if (
                    aspect > L_SHAPED_ASPECT
                    and part.area / max(rect.area, 1e-9) < L_SHAPED_MIN_FILL
                ):
                    continue
                points = [
                    [float(x), float(y)]
                    for x, y in part.simplify(0.6, preserve_topology=True).exterior.coords[:-1]
                ]
                if len(points) >= MIN_POLYGON_POINTS:
                    raw.append({"source": "codex_fill", "name": "compound", "points": points})
            raw.sort(
                key=lambda item: Polygon(item["points"]).area,
                reverse=True,
            )
    unique: list[dict[str, Any]] = []
    unique_polys: list[Polygon] = []
    for item in raw:
        try:
            poly = Polygon(item["points"])
        except ValueError, TypeError:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        duplicate = False
        for existing in unique_polys:
            if existing.covers(poly) and existing.area > poly.area * 1.05:
                duplicate = True
                break
            if poly.covers(existing) and poly.area > existing.area * 1.05:
                idx = unique_polys.index(existing)
                unique.pop(idx)
                unique_polys.pop(idx)  # ruff: ignore[loop-iterator-mutation] - legacy dedupe removes the absorbed polygon mid-scan
                continue
            if poly.centroid.distance(existing.centroid) < AI_DEDUPE_DISTANCE:
                duplicate = True
                break
            inter = poly.intersection(existing).area
            smaller = min(poly.area, existing.area)
            if smaller > 0 and inter / smaller > AI_OVERLAP:
                duplicate = True
                break
        if duplicate:
            continue
        unique.append(item)
        unique_polys.append(poly)
    for index, item in enumerate(unique[:MAX_AI]):
        item["idx"] = index
    return unique[:MAX_AI]


def _dedupe_pixels(polygons: list[list[list[float]]]) -> list[list[list[float]]]:
    unique: list[list[list[float]]] = []
    seen: list[Polygon] = []
    for polygon in polygons:
        if len(polygon) < MIN_POLYGON_POINTS:
            continue
        candidate = Polygon(polygon)
        if not candidate.is_valid:
            candidate = candidate.buffer(0)
        if candidate.is_empty:
            continue
        duplicate = False
        for existing in seen:
            if existing.covers(candidate) and existing.area > candidate.area * 1.05:
                duplicate = True
                break
            if candidate.covers(existing) and candidate.area > existing.area * 1.05:
                idx = seen.index(existing)
                seen.pop(idx)  # ruff: ignore[loop-iterator-mutation] - legacy dedupe removes the absorbed polygon mid-scan
                unique.pop(idx)
                continue
            if candidate.centroid.distance(existing.centroid) < DEDUPE_SAVE_DISTANCE:
                duplicate = True
                break
            inter = candidate.intersection(existing).area
            smaller = min(candidate.area, existing.area)
            if smaller > 0 and inter / smaller > DEDUPE_SAVE_IOU:
                duplicate = True
                break
        if duplicate:
            continue
        seen.append(candidate)
        unique.append(polygon)
    return unique


def _human(crop: str) -> dict[str, Any]:
    path = HUMAN / f"{crop}.json"
    if not path.exists():
        return {
            "crop": crop,
            "polygons": [],
            "lonlat": [],
            "lines": [],
            "notes": "",
            "reviewed": False,
            "updated": "",
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["polygons"] = _dedupe_pixels(payload.get("polygons", []))
    return payload


def _tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for meta_path in sorted(CROPS.glob("*.json")):
        crop = meta_path.stem
        if not (CROPS / f"{crop}.png").exists():
            continue
        human = _human(crop)
        suppressed = set(human.get("suppressed_ai", []))
        ai_items = (
            []
            if human.get("suppress_ai")
            else [item for index, item in enumerate(_ai_polygons(crop)) if index not in suppressed]
        )
        tasks.append(
            {
                "crop": crop,
                "half_m": json.loads(meta_path.read_text(encoding="utf-8"))["half_m"],
                "image": f"/image/{crop}.png",
                "lidar": f"/lidar/{crop}.png" if (LIDAR / f"{crop}.png").exists() else "",
                "ai": ai_items,
                "human": human,
                "labeled": bool(
                    human.get("polygons") or human.get("lines") or human.get("reviewed")
                ),
            }
        )
    tasks.sort(key=lambda item: (-len(item["ai"]), item["labeled"], item["crop"]))
    return tasks


@app.get("/api/tasks")
def tasks() -> list[dict[str, Any]]:
    return _tasks()


@app.get("/api/labels/{crop}")
def labels(crop: str) -> dict[str, Any]:
    return _human(crop)


@app.post("/api/labels/{crop}")
def save(crop: str, body: SaveBody) -> dict[str, Any]:
    meta = _meta(crop)
    if not body.polygons and not body.lines and not body.reviewed:
        HUMAN.mkdir(parents=True, exist_ok=True)
        path = HUMAN / f"{crop}.json"
        path.unlink(missing_ok=True)
        return {"saved": 0, "reviewed": False}
    size = int(meta["size"][0])
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    human_pixels = []
    lonlat = []
    seen: list[Polygon] = []
    for polygon in body.polygons:
        if len(polygon) < MIN_POLYGON_POINTS:
            continue
        pixels = [[float(x), float(y)] for x, y in polygon]
        candidate = Polygon(pixels)
        if not candidate.is_valid:
            candidate = candidate.buffer(0)
        if candidate.is_empty:
            continue
        duplicate = False
        for existing in seen:
            if existing.covers(candidate) and existing.area > candidate.area * 1.05:
                duplicate = True
                break
            if candidate.covers(existing) and candidate.area > existing.area * 1.05:
                idx = seen.index(existing)
                seen.pop(idx)  # ruff: ignore[loop-iterator-mutation] - legacy dedupe removes the absorbed polygon mid-scan
                human_pixels.pop(idx)
                if len(lonlat) > idx:
                    lonlat.pop(idx)
                continue
            if candidate.centroid.distance(existing.centroid) < DEDUPE_SAVE_DISTANCE:
                duplicate = True
                break
            inter = candidate.intersection(existing).area
            smaller = min(candidate.area, existing.area)
            if smaller > 0 and inter / smaller > DEDUPE_SAVE_IOU:
                duplicate = True
                break
        if duplicate:
            continue
        seen.append(candidate)
        human_pixels.append(pixels)
        lonlat.append(
            [
                [
                    west + (float(x) / size) * (east - west),
                    north - (float(y) / size) * (north - south),
                ]
                for x, y in polygon
            ]
        )
    line_pixels: list[list[list[float]]] = []
    line_lonlat: list[list[list[float]]] = []
    for line in body.lines:
        pixels = [[float(x), float(y)] for x, y in line]
        if len(pixels) < MIN_LINE_POINTS:
            continue
        line_pixels.append(pixels)
        line_lonlat.append(
            [
                [
                    west + (float(x) / size) * (east - west),
                    north - (float(y) / size) * (north - south),
                ]
                for x, y in pixels
            ]
        )
    payload = {
        "crop": crop,
        "polygons": human_pixels,
        "lonlat": lonlat,
        "lines": line_pixels,
        "lines_lonlat": line_lonlat,
        "notes": body.notes,
        "suppress_ai": body.suppress_ai,
        "suppressed_ai": body.suppressed_ai,
        "reviewed": bool(body.reviewed and not human_pixels and not line_pixels),
        "updated": datetime.now(UTC).isoformat(),
    }
    HUMAN.mkdir(parents=True, exist_ok=True)
    (HUMAN / f"{crop}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"saved": len(human_pixels), "lines": len(line_pixels)}


@app.get("/image/{name}")
def image(name: str) -> FileResponse:
    path = CROPS / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path)


@app.get("/lidar/{name}")
def lidar(name: str) -> FileResponse:
    path = LIDAR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="lidar not found")
    return FileResponse(path)


@app.post("/api/export")
def export() -> dict[str, Any]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for path in sorted(HUMAN.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        crop = path.stem
        role = cfg["aois"].get(crop, {}).get("role", "")
        if not role:
            parent = crop.rsplit("_s", 1)[0]
            role = cfg["aois"].get(parent, {}).get("role", "")
        split = 1 if role == "validation" else 2 if role in {"train", "sample"} else 0
        meta = _meta(crop)
        size = int(meta["size"][0])
        west, south = float(meta["west"]), float(meta["south"])
        east, north = float(meta["east"]), float(meta["north"])

        for index, pixels in enumerate(_dedupe_pixels(payload.get("polygons", []))):
            if len(pixels) < MIN_POLYGON_POINTS:
                continue
            rows.append(
                {
                    "feature_id": f"human-{crop}-{index:03d}",
                    "site_id": crop,
                    "type": "structure",
                    "confidence": "high",
                    "annotator": "human",
                    "date": datetime.now(UTC).date().isoformat(),
                    "notes": str(payload.get("notes", ""))[:500],
                    "split": split,
                    "sensitive": False,
                    "crop": crop,
                    "geometry_type": "Polygon",
                    "geometry": Polygon(
                        _pixels_to_lonlat(
                            pixels, size=size, west=west, south=south, east=east, north=north
                        )
                    ),
                }
            )
        for index, pixels in enumerate(payload.get("lines", [])):
            if len(pixels) < MIN_LINE_POINTS:
                continue
            rows.append(
                {
                    "feature_id": f"human-{crop}-line-{index:03d}",
                    "site_id": crop,
                    "type": "linear_feature",
                    "confidence": "high",
                    "annotator": "human",
                    "date": datetime.now(UTC).date().isoformat(),
                    "notes": str(payload.get("notes", ""))[:500],
                    "split": split,
                    "sensitive": False,
                    "crop": crop,
                    "geometry_type": "LineString",
                    "geometry": LineString(
                        _pixels_to_lonlat(
                            pixels, size=size, west=west, south=south, east=east, north=north
                        )
                    ),
                }
            )
    if not rows:
        return {"exported": 0}
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    output = ROOT / "data_hires" / "labels" / "reviewed_labels.gpkg"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    frame.to_file(output, layer="features", driver="GPKG", engine="pyogrio")
    geojson = output.with_suffix(".geojson")
    if geojson.exists():
        geojson.unlink()
    frame.to_file(geojson, driver="GeoJSON", engine="pyogrio")
    counts = frame["geometry_type"].value_counts().to_dict()
    return {
        "exported": len(frame),
        "path": str(output),
        "geojson": str(geojson),
        "by_geometry": {str(k): int(v) for k, v in counts.items()},
    }


@app.get("/api/export.geojson")
def export_geojson() -> FileResponse:
    result = export()
    if not result.get("geojson"):
        raise HTTPException(status_code=404, detail="no human labels")
    return FileResponse(
        result["geojson"],
        media_type="application/geo+json",
        filename="human.geojson",
    )


HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Earthmark labeling</title>
<style>
:root{color-scheme:dark;--bg:#0f1113;--panel:#181b1e;--fg:#e8eaed;--muted:#9aa0a6;--accent:#4c9ffe;--ok:#34a853;--bad:#ea4335;--warn:#fbbc04;--line:#30343a}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui}
header{display:flex;gap:12px;align-items:center;padding:8px 12px;background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:9;flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600} .pill{background:#24282d;border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:12px;color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;height:calc(100vh - 49px)}
#stage{position:relative;overflow:hidden;background:#000}
canvas{display:block;width:100%;height:100%;cursor:crosshair}
#toolbar{position:absolute;top:10px;left:10px;display:flex;gap:4px;background:rgba(24,27,30,.94);border:1px solid var(--line);border-radius:8px;padding:4px;z-index:4;box-shadow:0 4px 18px rgba(0,0,0,.35)}
#toolbar button{min-width:34px;height:34px;padding:0 10px;font-size:12px;background:transparent;border:1px solid transparent;border-radius:6px;color:var(--fg)}
#toolbar button:hover{background:#2a2f35;border-color:var(--line)} #toolbar button.active{background:var(--accent);color:#001}
#toolbar .sep{width:1px;background:var(--line);margin:4px 3px}
header .nav{display:flex;align-items:center;gap:4px}
header select{appearance:none;-webkit-appearance:none;min-width:300px;max-width:340px;background-color:#24282d;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 26px 4px 8px;font:inherit;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M0 0l5 6 5-6z' fill='%239aa0a6'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 8px center}
header .nav button{padding:2px 8px}
#save-state{font-size:12px;color:var(--muted);min-width:58px}
#save-state.dirty{color:var(--warn)} #save-state.ok{color:var(--ok)} #save-state.err{color:var(--bad)}
.card{background:#14171a;border:1px solid var(--line);border-radius:8px;padding:8px;margin-bottom:8px}
.section-head{display:flex;justify-content:space-between;align-items:center;gap:6px;margin:2px 0 6px}
.section-head h3{margin:0}
.seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;margin-bottom:6px}
.seg button{flex:1;border:0;border-radius:0;padding:5px}
.seg button.active{background:var(--accent);color:#001}
.switch{display:flex;align-items:center;gap:6px;font-size:13px;margin:6px 0;color:var(--fg)}
.quiet{background:transparent;border-color:var(--line);color:var(--muted);font-size:12px}
.quiet.active{background:var(--ok);border-color:var(--ok);color:#001}
.hidden{display:none}
.empty{color:var(--muted);font-size:12px;padding:6px 2px}
.footer{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px;margin-top:8px}
.footer a{color:var(--accent)}
details.card summary{cursor:pointer;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
@media (max-width:760px){main{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid var(--line);max-height:45vh}}
#hint{position:absolute;left:10px;bottom:10px;background:rgba(24,27,30,.92);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:12px;color:var(--muted);z-index:4}
aside{background:var(--panel);padding:10px;overflow:auto;border-left:1px solid var(--line)}
button{background:#24282d;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 8px;cursor:pointer;font:inherit}
button:hover{border-color:var(--accent)} button.primary{background:var(--accent);color:#001;border-color:var(--accent)}
button.small{padding:1px 6px;font-size:12px}
.row{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
.hint{color:var(--muted);font-size:12px;margin:6px 0}
#list div,#ailist div{padding:4px 6px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:6px;align-items:center;cursor:pointer}
#list div.sel{background:#1e3a5f}
#notes{width:100%;height:58px;background:#0c0e10;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}
h3{font-size:12px;margin:12px 0 4px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
kbd{background:#2a2f35;border:1px solid var(--line);padding:0 4px;border-radius:3px;font-size:11px}
</style></head><body>
<header><h1>Earthmark</h1>
  <div class="nav"><button id="prev" title="Previous crop">&#x2039;</button><select id="jump"></select><button id="next" title="Next crop">&#x203A;</button></div>
  <span id="progress" class="pill"></span><span id="save-state" class="ok">Saved</span>
</header>
<main>
<div id="stage">
  <div id="toolbar">
    <button id="tool-polygon" title="Draw a filled polygon (P)">Polygon</button>
    <button id="tool-line" title="Draw a linestring (L)">Line</button>
    <button id="tool-select" class="active" title="Select and edit (V)">Select</button>
    <button id="trash" title="Delete selection (Del)">Delete</button>
    <span class="sep"></span>
    <button id="undo" title="Undo (Ctrl+Z)">↶</button>
    <button id="redo" title="Redo (Ctrl+Shift+Z)">↷</button>
  </div>
  <canvas id="cv" width="1024" height="1024"></canvas>
  <div id="hint">Polygon: click corners, Enter to finish · Line: click points, Enter to finish · Select: drag to edit</div>
</div>
<aside>
  <section class="card">
    <div class="seg"><button id="sat" class="active">Satellite</button><button id="lid">Lidar</button></div>
    <label class="switch"><input type="checkbox" id="show-ai" checked> Show AI proposals</label>
    <button id="fit" class="quiet">Recenter view</button>
  </section>
  <section class="card">
    <div class="section-head"><h3>AI proposals <span id="ai-count" class="pill"></span></h3><button id="accept-all" class="primary">Accept all</button></div>
    <div id="ailist"></div>
  </section>
  <section class="card">
    <div class="section-head"><h3>Your labels <span id="label-count" class="pill"></span></h3><button id="mark-none" class="quiet">No structures</button></div>
    <div id="list"></div>
    <button id="clear" class="quiet hidden">Clear all labels</button>
  </section>
  <details class="card"><summary>Notes</summary><textarea id="notes" placeholder="confidence, ambiguity, source"></textarea></details>
  <div class="footer"><a href="/api/export.geojson">Download GeoJSON</a><span>Autosaves</span></div>
  <p class="hint">Green = your labels · red = AI. Shift/Alt-click an AI proposal to hide it. <kbd>[</kbd>/<kbd>]</kbd> prev/next.</p>
</aside></main>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let tasks=[],idx=0,task=null,base=new Image(),lidar=new Image(),showLidar=false,showAI=true;
let zoom=1,panX=0,panY=0,dragPan=null,drag=null,drawing=[],selected=-1,selectedLine=-1,selectedVertex=-1,human=[],lines=[],ai=[],allAI=[],tool='select',suppressAI=false,suppressedAI=[];
let historyStack=[],redoStack=[],reviewed=false,dirty=false,saveInFlight=false,saveQueued=false;
const MIN_POINTS=3, MIN_LINE_POINTS=2, VERTEX_R=7, MID_R=4;
function size(){const stage=document.getElementById('stage');const s=Math.min(stage.clientWidth,stage.clientHeight);cv.style.width=s+'px';cv.style.height=s+'px';cv.style.left=(stage.clientWidth-s)/2+'px';cv.style.top=(stage.clientHeight-s)/2+'px';cv.style.position='absolute';}
function stateJSON(){return JSON.stringify({human,lines});}
function restoreState(raw){const d=JSON.parse(raw);human=d.human||[];lines=d.lines||[];selected=-1;selectedLine=-1;selectedVertex=-1;}
function snapshot(){historyStack.push(stateJSON());if(historyStack.length>80)historyStack.shift();redoStack=[];}
function undo(){if(!historyStack.length)return;redoStack.push(stateJSON());restoreState(historyStack.pop());draw();renderLists();saveNow();}
function redo(){if(!redoStack.length)return;historyStack.push(stateJSON());restoreState(redoStack.pop());draw();renderLists();saveNow();}
function autoCenter(){if(!ai.length)return;const pts=ai.flatMap(p=>p.points);if(!pts.length)return;const c=pts.reduce((s,[x,y])=>[s[0]+x/pts.length,s[1]+y/pts.length],[0,0]);if(Math.hypot(c[0]-512,c[1]-512)>90){zoom=1;panX=512-c[0];panY=512-c[1];}}
function setTool(t){tool=t;for(const k of ['polygon','line','select']){const b=document.getElementById('tool-'+k);if(b)b.className=t===k?'active':'';}if(t!=='polygon'&&t!=='line'){drawing=[];}if(t!=='select'){selectedVertex=-1;}draw();}
function loadTask(i){
 idx=(i+tasks.length)%tasks.length;task=tasks[idx];
 human=JSON.parse(JSON.stringify(task.human.polygons||[]));lines=JSON.parse(JSON.stringify(task.human.lines||[]));
 reviewed=!!task.human.reviewed;suppressAI=!!task.human.suppress_ai;suppressedAI=(task.human.suppressed_ai||[]).slice();
 allAI=task.ai||[];ai=suppressAI?[]:allAI.filter(p=>!suppressedAI.includes(p.idx));showAI=!suppressAI;
 drawing=[];selected=-1;selectedLine=-1;selectedVertex=-1;historyStack=[];redoStack=[];setTool('select');
 const draft=JSON.parse(localStorage.getItem('earthmark:draft:'+task.crop)||'null');
 let restored=false;
 if(draft&&!human.length&&!lines.length&&((draft.polygons||[]).length||(draft.lines||[]).length)){human=draft.polygons||[];lines=draft.lines||[];reviewed=!!draft.reviewed;restored=true;}
 localStorage.setItem('earthmark:last',task.crop);
 document.getElementById('notes').value=task.human.notes||'';
 const showAIBox=document.getElementById('show-ai');if(showAIBox)showAIBox.checked=showAI;
 base=new Image();base.onload=()=>{autoCenter();draw();};base.src=task.image;
 if(task.lidar){lidar=new Image();lidar.src=task.lidar;}
 dirty=restored;setSaveState(restored?'Draft restored':'Saved',restored?'dirty':'ok');
 updateJump();renderLists();if(restored)setTimeout(save,100);
}
function updateJump(){
 const jump=document.getElementById('jump');if(!jump)return;
 jump.innerHTML=tasks.map((t,i)=>`<option value="${i}" ${i===idx?'selected':''}>${t.labeled?'✓':'•'} ${t.crop} (${t.ai.length} AI)</option>`).join('');
 document.getElementById('progress').textContent=`${tasks.filter(t=>t.labeled).length}/${tasks.length} reviewed`;
}
function renderLists(){
 const el=document.getElementById('list');el.innerHTML='';
 if(!human.length&&!lines.length){const e=document.createElement('div');e.className='empty';e.textContent=reviewed?'Reviewed — no structures found.':'No labels yet. Draw a polygon or line, or accept AI.';el.appendChild(e);}
 human.forEach((p,i)=>{const d=document.createElement('div');d.className=i===selected?'sel':'';
  const t=document.createElement('span');t.textContent=`${i+1}. polygon · ${p.length} pts`;t.onclick=()=>{selected=i;selectedLine=-1;selectedVertex=-1;setTool('select');draw();renderLists();};d.appendChild(t);
  const b=document.createElement('button');b.className='small';b.textContent='x';b.onclick=ev=>{ev.stopPropagation();snapshot();const removed=human[i];human.splice(i,1);suppressOverlapping(removed);reviewed=false;selected=-1;draw();renderLists();saveNow();};d.appendChild(b);el.appendChild(d);});
 lines.forEach((p,i)=>{const d=document.createElement('div');d.className=i===selectedLine?'sel':'';
  const t=document.createElement('span');t.textContent=`L${i+1}. line · ${p.length} pts`;t.onclick=()=>{selectedLine=i;selected=-1;selectedVertex=-1;setTool('select');draw();renderLists();};d.appendChild(t);
  const b=document.createElement('button');b.className='small';b.textContent='x';b.onclick=ev=>{ev.stopPropagation();snapshot();lines.splice(i,1);reviewed=false;selectedLine=-1;draw();renderLists();saveNow();};d.appendChild(b);el.appendChild(d);});
 const al=document.getElementById('ailist');al.innerHTML='';
 if(!ai.length){const e=document.createElement('div');e.className='empty';e.textContent='No AI proposals for this crop.';al.appendChild(e);}
 ai.forEach((p,i)=>{const d=document.createElement('div');const t=document.createElement('span');t.textContent=`${i+1}. ${p.source||'AI'} ${p.name||''} · ${Math.round(Math.abs(p.points.reduce((s,[x,y],j)=>s+x*p.points[(j+1)%p.points.length][1]-p.points[(j+1)%p.points.length][0]*y,0))/2)} px²`.trim();d.appendChild(t);
  const b=document.createElement('button');b.className='small';b.textContent='Use';b.onclick=()=>acceptAI(i);d.appendChild(b);
  const x=document.createElement('button');x.className='small';x.textContent='x';x.title='Hide this AI proposal';x.onclick=ev=>{ev.stopPropagation();suppressedAI.push(p.idx);ai=allAI.filter(q=>!suppressedAI.includes(q.idx));draw();renderLists();saveNow();};d.appendChild(x);al.appendChild(d);});
 document.getElementById('ai-count').textContent=String(ai.length);
 document.getElementById('label-count').textContent=String(human.length+lines.length);
 const mark=document.getElementById('mark-none');mark.textContent=reviewed?'Reviewed ✓':'No structures';mark.classList.toggle('active',reviewed);
 document.getElementById('clear').classList.toggle('hidden',!(human.length||lines.length||reviewed));
 updateJump();
}
function sameShape(a,b){const ca=a.reduce((s,[x,y])=>[s[0]+x/a.length,s[1]+y/a.length],[0,0]);const cb=b.reduce((s,[x,y])=>[s[0]+x/b.length,s[1]+y/b.length],[0,0]);return Math.hypot(ca[0]-cb[0],ca[1]-cb[1])<4;}
function acceptAI(i){const p=ai[i];if(!p)return;const pts=p.points.map(([x,y])=>[x,y]);if(human.some(h=>sameShape(h,pts)))return;snapshot();human.push(pts);reviewed=false;selected=human.length-1;selectedLine=-1;selectedVertex=-1;setTool('select');draw();renderLists();saveNow();}
function acceptAllAI(){if(!ai.length)return;snapshot();ai.forEach(p=>{const pts=p.points.map(([x,y])=>[x,y]);if(!human.some(h=>sameShape(h,pts)))human.push(pts);});reviewed=false;selected=human.length-1;selectedLine=-1;draw();renderLists();saveNow();}
function draw(){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,1024,1024);ctx.setTransform(zoom,0,0,zoom,panX,panY);ctx.drawImage(showLidar&&lidar.src?lidar:base,0,0,1024,1024);
 if(showAI&&tool!=='polygon'){
   ctx.save();
   ai.forEach((p,idx)=>{
     ctx.beginPath();p.points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
     ctx.fillStyle='rgba(255,45,85,.24)';ctx.fill();
     ctx.strokeStyle='rgba(255,255,255,.92)';ctx.lineWidth=4.5/zoom;ctx.stroke();
     ctx.strokeStyle='#ff2d55';ctx.lineWidth=2.2/zoom;ctx.setLineDash([7/zoom,4/zoom]);ctx.stroke();ctx.setLineDash([]);
     const xs=p.points.map(q=>q[0]), ys=p.points.map(q=>q[1]);
     const bw=Math.max(...xs)-Math.min(...xs), bh=Math.max(...ys)-Math.min(...ys);
     if(Math.max(bw,bh)*zoom>=60||ai.length<=8){
       const c=p.points.reduce((a,[x,y])=>[a[0]+x/p.points.length,a[1]+y/p.points.length],[0,0]);
       const label=String(idx+1), fs=13/zoom;
       ctx.font=`600 ${fs}px system-ui, sans-serif`;
       const w=ctx.measureText(label).width+8/zoom, h=17/zoom;
       ctx.fillStyle='rgba(12,14,16,.85)';ctx.fillRect(c[0]-w/2,c[1]-h/2,w,h);
       ctx.strokeStyle='#ff2d55';ctx.lineWidth=1.5/zoom;ctx.strokeRect(c[0]-w/2,c[1]-h/2,w,h);
       ctx.fillStyle='#fff';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(label,c[0],c[1]);
     }
   });
   ctx.restore();
 }
 human.forEach((p,i)=>{ctx.beginPath();p.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.strokeStyle=i===selected?'#fbbc04':'#34a853';ctx.lineWidth=(i===selected?3:2)/zoom;ctx.stroke();ctx.fillStyle=i===selected?'rgba(251,188,4,.18)':'rgba(52,168,83,.12)';ctx.fill();});
 lines.forEach((p,i)=>{ctx.beginPath();p.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.strokeStyle=i===selectedLine?'#fbbc04':'#00e5ff';ctx.lineWidth=(i===selectedLine?4:3)/zoom;ctx.stroke();});
 if(selectedLine>=0&&lines[selectedLine]){const p=lines[selectedLine];
  for(let i=0;i<p.length;i++){const [x,y]=p[i];ctx.beginPath();ctx.fillStyle=i===selectedVertex?'#fff':'#00e5ff';ctx.arc(x,y,VERTEX_R/zoom,0,7);ctx.fill();ctx.strokeStyle='#000';ctx.lineWidth=1/zoom;ctx.stroke();}
  for(let i=0;i<p.length-1;i++){const a=p[i],b=p[i+1];const mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2;ctx.beginPath();ctx.fillStyle='rgba(0,229,255,.55)';ctx.arc(mx,my,MID_R/zoom,0,7);ctx.fill();}
 }
 if(selected>=0&&human[selected]){const p=human[selected];
  for(let i=0;i<p.length;i++){const [x,y]=p[i];ctx.beginPath();ctx.fillStyle=i===selectedVertex?'#fff':'#fbbc04';ctx.arc(x,y,VERTEX_R/zoom,0,7);ctx.fill();ctx.strokeStyle='#000';ctx.lineWidth=1/zoom;ctx.stroke();}
  for(let i=0;i<p.length;i++){const a=p[i],b=p[(i+1)%p.length];const mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2;ctx.beginPath();ctx.fillStyle='rgba(251,188,4,.55)';ctx.arc(mx,my,MID_R/zoom,0,7);ctx.fill();}
 }
 if(drawing.length){ctx.beginPath();drawing.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.strokeStyle='#4c9ffe';ctx.lineWidth=2/zoom;ctx.stroke();drawing.forEach(([x,y],i)=>{ctx.fillStyle=i===0?'#fff':'#4c9ffe';ctx.beginPath();ctx.arc(x,y,(i===0?8:5)/zoom,0,7);ctx.fill();});}
 ctx.save();ctx.globalAlpha=.6;ctx.fillStyle='#000';ctx.fillRect(6,6,105,23);ctx.fillStyle='#fff';ctx.font='14px system-ui';ctx.fillText(`${Math.round(2*task.half_m)} m`,12,23);ctx.restore();}
function pt(ev){const r=cv.getBoundingClientRect();const x=(ev.clientX-r.left)*1024/r.width;const y=(ev.clientY-r.top)*1024/r.height;return [(x-panX)/zoom,(y-panY)/zoom];}
function hitVertex(p){if(selected<0||!human[selected])return -1;let best=-1,bd=10/zoom;human[selected].forEach(([x,y],i)=>{const d=Math.hypot(x-p[0],y-p[1]);if(d<bd){bd=d;best=i;}});return best;}
function hitMidpoint(p){if(selected<0||!human[selected])return -1;const poly=human[selected];let best=-1,bd=8/zoom;for(let i=0;i<poly.length;i++){const a=poly[i],b=poly[(i+1)%poly.length];const mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2;const d=Math.hypot(mx-p[0],my-p[1]);if(d<bd){bd=d;best=i;}}return best;}
function inPoly(p,poly){let inside=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const [xi,yi]=poly[i],[xj,yj]=poly[j];if(((yi>p[1])!==(yj>p[1]))&&(p[0]<(xj-xi)*(p[1]-yi)/(yj-yi)+xi))inside=!inside;}return inside;}
function distSeg(p,a,b){const dx=b[0]-a[0],dy=b[1]-a[1];const l=dx*dx+dy*dy;if(!l)return Math.hypot(p[0]-a[0],p[1]-a[1]);const t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/l));return Math.hypot(p[0]-(a[0]+t*dx),p[1]-(a[1]+t*dy));}
function findLine(p){for(let i=lines.length-1;i>=0;i--){const l=lines[i];for(let j=0;j<l.length-1;j++){if(distSeg(p,l[j],l[j+1])<8/zoom)return i;}}return -1;}
function hitLineVertex(p){if(selectedLine<0||!lines[selectedLine])return -1;let best=-1,bd=10/zoom;lines[selectedLine].forEach(([x,y],i)=>{const d=Math.hypot(x-p[0],y-p[1]);if(d<bd){bd=d;best=i;}});return best;}
function hitLineMidpoint(p){if(selectedLine<0||!lines[selectedLine])return -1;const l=lines[selectedLine];let best=-1,bd=8/zoom;for(let i=0;i<l.length-1;i++){const a=l[i],b=l[i+1];const d=distSeg(p,a,b);const mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2;if(d<bd&&Math.hypot(mx-p[0],my-p[1])<bd){bd=Math.hypot(mx-p[0],my-p[1]);best=i;}}return best;}
function findPoly(p){for(let i=human.length-1;i>=0;i--){if(inPoly(p,human[i]))return i;}return -1;}
function findAI(p){for(let i=ai.length-1;i>=0;i--){if(inPoly(p,ai[i].points))return i;}return -1;}
function suppressOverlapping(poly){ai.forEach(item=>{const c=item.points.reduce((s,[x,y])=>[s[0]+x/item.points.length,s[1]+y/item.points.length],[0,0]);if(inPoly(c,poly)||inPoly(poly[0],item.points)){if(!suppressedAI.includes(item.idx))suppressedAI.push(item.idx);}});ai=allAI.filter(p=>!suppressedAI.includes(p.idx));}
cv.addEventListener('contextmenu',ev=>ev.preventDefault());
cv.addEventListener('mousedown',ev=>{if(ev.button===2){dragPan={x:ev.clientX,y:ev.clientY,px:panX,py:panY};return;}if(ev.button!==0)return;const p=pt(ev);
 if(tool==='polygon'||tool==='line'){
   if(tool==='polygon'&&drawing.length>=3&&Math.hypot(p[0]-drawing[0][0],p[1]-drawing[0][1])<10/zoom){closeDrawing();return;}
   drawing.push(p);draw();return;
 }
 if(selected>=0&&human[selected]){
   const v=hitVertex(p);if(v>=0){snapshot();selectedVertex=v;drag={kind:'vertex',index:v};draw();return;}
   const m=hitMidpoint(p);if(m>=0){snapshot();human[selected].splice(m+1,0,p);selectedVertex=m+1;drag={kind:'vertex',index:m+1};draw();renderLists();return;}
 }
 if(selectedLine>=0&&lines[selectedLine]){
   const lv=hitLineVertex(p);if(lv>=0){snapshot();selectedVertex=lv;drag={kind:'linevertex',index:lv};draw();return;}
   const lm=hitLineMidpoint(p);if(lm>=0){snapshot();lines[selectedLine].splice(lm+1,0,p);selectedVertex=lm+1;drag={kind:'linevertex',index:lm+1};draw();renderLists();return;}
 }
 const li=findLine(p);
 if(li>=0){snapshot();selectedLine=li;selected=-1;selectedVertex=-1;drag={kind:'line',start:p,orig:lines[li].map(q=>[...q])};draw();renderLists();return;}
 const pi=findPoly(p);
 if(pi>=0){snapshot();selected=pi;selectedLine=-1;selectedVertex=-1;drag={kind:'poly',start:p,orig:human[pi].map(q=>[...q])};draw();renderLists();return;}
 for(let i=ai.length-1;i>=0;i--){if(inPoly(p,ai[i].points)){if(ev.shiftKey||ev.altKey){suppressedAI.push(ai[i].idx);ai=allAI.filter(x=>!suppressedAI.includes(x.idx));draw();renderLists();saveNow();}else{acceptAI(i);}return;}}
 selected=-1;selectedLine=-1;selectedVertex=-1;draw();renderLists();});
window.addEventListener('mousemove',ev=>{if(dragPan){panX=dragPan.px+(ev.clientX-dragPan.x);panY=dragPan.py+(ev.clientY-dragPan.y);draw();return;}
 if(!drag)return;const p=pt(ev);if(drag.kind==='vertex'){human[selected][drag.index]=p;}else if(drag.kind==='linevertex'){lines[selectedLine][drag.index]=p;}else if(drag.kind==='poly'){const dx=p[0]-drag.start[0],dy=p[1]-drag.start[1];human[selected]=drag.orig.map(([x,y])=>[x+dx,y+dy]);}else if(drag.kind==='line'){const dx=p[0]-drag.start[0],dy=p[1]-drag.start[1];lines[selectedLine]=drag.orig.map(([x,y])=>[x+dx,y+dy]);}draw();});
window.addEventListener('mouseup',()=>{if(drag)saveNow();drag=null;dragPan=null;});
cv.addEventListener('wheel',ev=>{ev.preventDefault();const p=pt(ev);const factor=ev.deltaY<0?1.15:0.87;const nz=Math.max(0.35,Math.min(8,zoom*factor));panX=p[0]*(zoom-nz)+panX;panY=p[1]*(zoom-nz)+panY;zoom=nz;draw();},{passive:false});
cv.addEventListener('dblclick',ev=>{ev.preventDefault();if(tool==='polygon'||tool==='line')closeDrawing();});
function closeDrawing(){const pts=drawing.filter((p,i)=>i===0||Math.hypot(p[0]-drawing[i-1][0],p[1]-drawing[i-1][1])>2);const min=tool==='line'?MIN_LINE_POINTS:MIN_POINTS;if(pts.length>=min){snapshot();if(tool==='line'){lines.push(pts.map(q=>[...q]));selectedLine=lines.length-1;selected=-1;}else{human.push(pts.map(q=>[...q]));selected=human.length-1;selectedLine=-1;}selectedVertex=-1;reviewed=false;drawing=[];setTool('select');renderLists();saveNow();}else{drawing=[];draw();}}
let saveTimer=null;
function setSaveState(text,cls){const el=document.getElementById('save-state');if(!el)return;el.textContent=text;el.className=cls||'';}
function savePayload(){return {polygons:human,lines,notes:document.getElementById('notes').value,suppress_ai:suppressAI,suppressed_ai:suppressedAI,reviewed};}
function writeDraft(){if(!task)return;try{localStorage.setItem('earthmark:draft:'+task.crop,JSON.stringify({...savePayload(),updated:new Date().toISOString()}));}catch(e){}}
function scheduleSave(){dirty=true;setSaveState('Unsaved','dirty');writeDraft();clearTimeout(saveTimer);saveTimer=setTimeout(save,350);}
function saveNow(){dirty=true;writeDraft();clearTimeout(saveTimer);save();}
async function save(){
 if(!task)return;
 if(saveInFlight){saveQueued=true;return;}
 saveInFlight=true;setSaveState('Saving…','');
 try{
  const r=await fetch(`/api/labels/${encodeURIComponent(task.crop)}`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(savePayload()),keepalive:true});
  if(!r.ok)throw new Error('save failed');
  task.human.polygons=JSON.parse(JSON.stringify(human));task.human.lines=JSON.parse(JSON.stringify(lines));
  task.human.suppress_ai=suppressAI;task.human.suppressed_ai=suppressedAI.slice();task.human.reviewed=reviewed;
  task.human.notes=document.getElementById('notes').value;
  task.labeled=human.length>0||lines.length>0||reviewed;
  dirty=false;localStorage.removeItem('earthmark:draft:'+task.crop);setSaveState('Saved','ok');renderLists();
 }catch(e){setSaveState('Not saved','err');}
 finally{saveInFlight=false;if(saveQueued){saveQueued=false;save();}}
}
function flushSave(){if(!task||!dirty)return;const body=JSON.stringify(savePayload());try{navigator.sendBeacon(`/api/labels/${encodeURIComponent(task.crop)}`,new Blob([body],{type:'application/json'}));}catch(e){}writeDraft();}
async function go(d){await save();loadTask(idx+d);}
async function goTo(i){await save();loadTask(i);}
function deleteSelection(){
 if(selectedLine>=0){snapshot();if(selectedVertex>=0){lines[selectedLine].splice(selectedVertex,1);if(lines[selectedLine].length<MIN_LINE_POINTS)lines.splice(selectedLine,1);}else{lines.splice(selectedLine,1);}selectedLine=-1;selectedVertex=-1;draw();renderLists();saveNow();return;}
 if(selected<0)return;snapshot();if(selectedVertex>=0){human[selected].splice(selectedVertex,1);if(human[selected].length<MIN_POINTS)human.splice(selected,1);}else{const removed=human[selected];human.splice(selected,1);suppressOverlapping(removed);}selected=-1;selectedVertex=-1;draw();renderLists();saveNow();
}
document.getElementById('tool-polygon').onclick=()=>setTool('polygon');
document.getElementById('tool-line').onclick=()=>setTool('line');
document.getElementById('tool-select').onclick=()=>setTool('select');
document.getElementById('trash').onclick=deleteSelection;
document.getElementById('undo').onclick=undo;
document.getElementById('redo').onclick=redo;
document.getElementById('accept-all').onclick=acceptAllAI;
document.getElementById('next').onclick=()=>go(1);
document.getElementById('prev').onclick=()=>go(-1);
document.getElementById('mark-none').onclick=()=>{
 if(human.length||lines.length){setSaveState('Delete labels first','err');return;}
 reviewed=!reviewed;saveNow();renderLists();
};
document.getElementById('clear').onclick=()=>{
 if(confirm('Clear all labels for this crop?')){snapshot();human=[];lines=[];reviewed=false;selected=-1;selectedLine=-1;draw();renderLists();saveNow();}
};
function centroid(poly){return poly.reduce((s,[x,y])=>[s[0]+x/poly.length,s[1]+y/poly.length],[0,0]);}
function centerOn(p){zoom=1;panX=512-p[0];panY=512-p[1];draw();}
document.getElementById('sat').onclick=()=>{showLidar=false;document.getElementById('sat').classList.add('active');document.getElementById('lid').classList.remove('active');draw();};
document.getElementById('lid').onclick=()=>{showLidar=true;document.getElementById('lid').classList.add('active');document.getElementById('sat').classList.remove('active');draw();};
document.getElementById('show-ai').onchange=ev=>{showAI=ev.target.checked;draw();};
document.getElementById('fit').onclick=()=>{zoom=1;panX=0;panY=0;draw();};
document.getElementById('notes').addEventListener('input',scheduleSave);
const jump=document.getElementById('jump');if(jump)jump.onchange=ev=>goTo(Number(ev.target.value));
window.addEventListener('keydown',ev=>{
 if(ev.target.tagName==='TEXTAREA'||ev.target.tagName==='SELECT'||ev.target.tagName==='INPUT')return;
 if((ev.ctrlKey||ev.metaKey)&&(ev.key==='z'||ev.key==='Z')){ev.preventDefault();ev.shiftKey?redo():undo();return;}
 if((ev.ctrlKey||ev.metaKey)&&(ev.key==='y'||ev.key==='Y')){ev.preventDefault();redo();return;}
 if((ev.ctrlKey||ev.metaKey)&&(ev.key==='s'||ev.key==='S')){ev.preventDefault();saveNow();return;}
 const k=ev.key.toLowerCase();const step=70;
 if(!ev.shiftKey&&['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)){
   ev.preventDefault();
   if(k==='w'||k==='arrowup')panY+=step;
   if(k==='s'||k==='arrowdown')panY-=step;
   if(k==='a'||k==='arrowleft')panX+=step;
   if(k==='d'||k==='arrowright')panX-=step;
   draw();return;
 }
 if(k==='p'||ev.key==='1')setTool('polygon');
 if(k==='l'||ev.key==='3')setTool('line');
 if(k==='v'||ev.key==='2')setTool('select');
 if(ev.key==='Enter'&&(tool==='polygon'||tool==='line'))closeDrawing();
 if(ev.key==='Escape'){drawing=[];selected=-1;selectedLine=-1;selectedVertex=-1;setTool('select');}
 if(ev.key==='Backspace'&&(tool==='polygon'||tool==='line')){drawing.pop();draw();}
 if(ev.key==='Delete'||ev.key==='Backspace'){deleteSelection();}
 if(k==='c'){if(ai.length){const pts=ai.flatMap(p=>p.points);centerOn(centroid(pts));}}
 if(ev.key==='A'&&ev.shiftKey)acceptAllAI();
 if(ev.key===']'){go(1);}
 if(ev.key==='['){go(-1);}
});
window.addEventListener('pagehide',flushSave);
window.addEventListener('beforeunload',flushSave);
document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='hidden')flushSave();});
window.addEventListener('resize',size);size();
fetch('/api/tasks').then(r=>r.json()).then(d=>{
 tasks=d;const last=localStorage.getItem('earthmark:last');let i=last?tasks.findIndex(t=>t.crop===last):-1;
 if(i<0)i=tasks.findIndex(t=>!t.labeled);loadTask(i<0?0:i);
});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
