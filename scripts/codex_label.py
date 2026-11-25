#!/usr/bin/env python3
"""Label an aerial crop with a ChatGPT vision model via the Codex CLI.

The model returns pixel-space circles, rectangles, and wall polylines. This
script converts them to lon/lat polygons, draws a red overlay, and writes
GeoJSON. It is an annotation aid: every polygon must be reviewed before it is
frozen.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import LineString, Point, box, mapping

PROMPT = """You are labeling a {half} m x {half} m aerial image of Arizona desert.
Image is {size}x{size} pixels, north up. Bounds: west={west}, south={south},
east={east}, north={north} (EPSG:4326). The image centre is {lat},{lon}.

Find every prehistoric stone structure visible: circular stone enclosures,
rectangular room blocks, compounds, and low stone walls. Exclude shrubs,
individual rocks, roads, vehicle tracks, fences, and shadows.

Return one JSON object only, no markdown, with pixel coordinates (origin top
left):
{{"circles":[{{"center":[x,y],"radius_px":r}}],
  "rectangles":[{{"corners":[[x,y],[x,y],[x,y],[x,y]]}}],
  "walls":[{{"polyline":[[x,y],[x,y]]}}]}}
Use an empty list when a class is absent. Do not explain."""

WALL_WIDTH_M = 0.6
MIN_AREA_M2 = 1.0
MAX_AREA_M2 = 5000.0
RED = (255, 0, 0)


def _extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced or re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    msg = f"no JSON object in model output: {text[:500]}"
    raise ValueError(msg)


def _run_model(image: Path, prompt: str) -> dict[str, Any]:
    command = [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        prompt,
        "-i",
        str(image),
    ]
    result = subprocess.run(  # noqa: S603 - fixed codex CLI
        command, capture_output=True, text=True, check=False, timeout=600
    )
    if result.returncode != 0:
        msg = f"codex failed ({result.returncode}): {result.stderr[:500]}"
        raise RuntimeError(msg)
    return _extract_json(result.stdout)


def _pixel_to_lonlat(
    x: float, y: float, meta: dict[str, Any], size: int
) -> tuple[float, float]:
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    return (
        west + (x / size) * (east - west),
        north - (y / size) * (north - south),
    )


def build_geometries(
    payload: dict[str, Any], meta: dict[str, Any], size: int
) -> list[tuple[str, object]]:
    """Return (kind, geometry) in EPSG:4326, filtered by area."""
    metric = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    inverse = Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    geometries: list[tuple[str, object]] = []

    def add(kind: str, native: object) -> None:
        area = native.area
        if area < MIN_AREA_M2 or area > MAX_AREA_M2:
            return
        polygons = [native] if native.geom_type == "Polygon" else list(native.geoms)
        from shapely.geometry import Polygon  # noqa: PLC0415

        for polygon in polygons:
            lonlat = [inverse.transform(x, y) for x, y in polygon.exterior.coords]
            geometries.append((kind, Polygon(lonlat)))

    for circle in payload.get("circles", []):
        cx, cy = circle["center"]
        radius = float(circle["radius_px"]) * (2.0 * float(meta["half_m"])) / size
        lon, lat = _pixel_to_lonlat(cx, cy, meta, size)
        x, y = metric.transform(lon, lat)
        add("circle", Point(x, y).buffer(radius, resolution=32))

    for rectangle in payload.get("rectangles", []):
        points = [_pixel_to_lonlat(x, y, meta, size) for x, y in rectangle["corners"]]
        native = [metric.transform(lon, lat) for lon, lat in points]
        xs = [p[0] for p in native]
        ys = [p[1] for p in native]
        add("rectangle", box(min(xs), min(ys), max(xs), max(ys)))

    for wall in payload.get("walls", []):
        points = [_pixel_to_lonlat(x, y, meta, size) for x, y in wall["polyline"]]
        native = [metric.transform(lon, lat) for lon, lat in points]
        line = LineString(native)
        add("wall", line.buffer(WALL_WIDTH_M / 2.0, cap_style=2))

    return geometries


def draw_overlay(
    image_path: Path,
    geometries: list[tuple[str, object]],
    meta: dict[str, Any],
    out: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    west, south = float(meta["west"]), float(meta["south"])
    east, north = float(meta["east"]), float(meta["north"])
    width, height = image.size
    for _, geometry in geometries:
        polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)  # type: ignore[attr-defined]
        for polygon in polygons:
            coords = [
                (
                    (lon - west) / (east - west) * width,
                    (north - lat) / (north - south) * height,
                )
                for lon, lat in polygon.exterior.coords  # type: ignore[attr-defined]
            ]
            draw.line([*coords, coords[0]], fill=RED, width=3)
    image.save(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    size = int(meta["size"][0])
    prompt = PROMPT.format(
        half=int(float(meta["half_m"]) * 2),
        size=size,
        west=meta["west"],
        south=meta["south"],
        east=meta["east"],
        north=meta["north"],
        lat=meta["center_lat"],
        lon=meta["center_lon"],
    )
    payload = _run_model(args.image, prompt)
    geometries = build_geometries(payload, meta, size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    features = [
        {
            "type": "Feature",
            "id": f"{args.image.stem}-{index:03d}",
            "properties": {"kind": kind, "source": "chatgpt-codex-vision"},
            "geometry": mapping(geometry),
        }
        for index, (kind, geometry) in enumerate(geometries)
    ]
    (args.out_dir / "features.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "model.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    draw_overlay(args.image, geometries, meta, args.out_dir / "overlay.png")
    print(f"{args.image.stem}: {len(geometries)} features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
