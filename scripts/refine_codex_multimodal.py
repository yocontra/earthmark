#!/usr/bin/env python3
"""Refine existing AI proposals with a satellite + LiDAR pair.

The legacy ``codex_fill`` pass saw only the aerial image.  This script gives
Codex both the aerial crop and the registered 0.10 m LiDAR wall-relief image,
and asks it to move each existing proposal onto the visible dry-stone wall
outline (or drop it as vegetation/rock/modern).  It never invents new features.

Inputs:
    data_hires/codex_fill/<crop>/structures.geojson   existing proposals
    data_hires/annotation_crops/<crop>.png            aerial, 1024 px
    data_hires/lidar_hi/<crop>/structure_legacy.png   LiDAR, same 1024 frame

Output:
    data_hires/codex_fill/<crop>/structures.refined.geojson

The output keeps the source frame and is preferred by the labeler when present.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CODE_FILL = ROOT / "data_hires" / "codex_fill"
SAT_DIR = ROOT / "data_hires" / "annotation_crops"
LIDAR_DIR = ROOT / "data_hires" / "lidar_hi"

PROMPT = """You are refining archaeological structure outlines. The two attached
images cover exactly the same 1024 x 1024 pixel frame of the same ground:
1. an aerial photograph
2. a registered 0.10 m LiDAR wall-relief image (light/dark are local wall edges)

The structures are dry-laid stone walls with no roofs. They appear as straight,
low ridges/edges in the LiDAR image and as rectangular or linear outlines in the
aerial image. Vegetation, individual boulders, roads, parking areas, modern
buildings, wooden timber piles, lumber stacks, woodpiles, and fence posts are
not targets.

Candidate outlines are supplied below in pixel coordinates (origin top-left).
For each candidate:
- use BOTH images; move its vertices onto the visible wall centerline or corner;
- preserve the candidate's approximate footprint and ID;
- if it is not a wall/structure in either image, omit it;
- do not add new features, do not guess feature count, do not label natural
rocks, shrubs, roads, or modern structures;
- output 3 to 10 vertices per kept polygon, in pixel coordinates.

Return one JSON object only:
{"features":[{"id":"A","name":"short name","reason":"visible wall evidence in
either image","confidence":0.0,"geometry":{"type":"Polygon","coordinates":[[[x,y],...]]}}]}

Candidates:
{candidates}
"""


def _json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced or re.findall(r"\{.*\}", text, flags=re.DOTALL)
    best: dict[str, Any] | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and (best is None or len(parsed) > len(best)):
            best = parsed
    if best is None:
        msg = f"no JSON in codex output: {text[:400]}"
        raise ValueError(msg)
    return best


def _codex(prompt: str, images: list[Path]) -> str:
    command = ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", prompt]
    for image in images:
        command.extend(["-i", str(image)])
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed codex CLI
        command,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=900,
    )
    if result.returncode != 0:
        msg = f"codex failed {result.returncode}: {result.stderr[:500]}"
        raise RuntimeError(msg)
    return result.stdout


def _candidates(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    out: list[dict[str, Any]] = []
    for index, feature in enumerate(features):
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict):
            continue
        if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
            continue
        props = feature.get("properties") if isinstance(feature.get("properties"), dict) else {}
        out.append(
            {
                "id": feature.get("id") or props.get("id") or chr(ord("A") + index),
                "name": feature.get("name") or props.get("name") or "",
                "geometry": geometry,
            }
        )
    return out


def _refine(crop: str) -> tuple[str, bool, str]:
    source = CODE_FILL / crop / "structures.geojson"
    sat = SAT_DIR / f"{crop}.png"
    lidar = LIDAR_DIR / crop / "structure_legacy.png"
    if not source.is_file():
        return crop, False, "no source suggestions"
    if not sat.is_file() or not lidar.is_file():
        return crop, False, "missing satellite or lidar image"
    candidates = _candidates(source)
    if not candidates:
        return crop, False, "no candidate geometry"
    out = CODE_FILL / crop / "structures.refined.geojson"
    if out.exists():
        return crop, True, "cached"
    candidate_json = json.dumps(candidates, separators=(",", ":"))
    prompt = PROMPT.replace(
        "{candidates}",  # ruff: ignore[missing-f-string-syntax] - literal placeholder
        candidate_json,
    )
    try:
        payload = _json(_codex(prompt, [sat, lidar]))
    except (OSError, RuntimeError, ValueError) as exc:
        return crop, False, str(exc)
    features = payload.get("features", [])
    if not isinstance(features, list):
        return crop, False, "invalid feature list"
    out.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": features,
                "source": "codex_refined_sat_lidar",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return crop, True, f"features={len(features)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", nargs="+", help="crop names, or 'all'")
    args = parser.parse_args()
    crops = args.crops
    if crops == ["all"]:
        crops = sorted(
            path.parent.name
            for path in CODE_FILL.glob("*/structures.geojson")
            if (SAT_DIR / f"{path.parent.name}.png").is_file()
        )
    failed: list[str] = []
    for crop in crops:
        name, ok, detail = _refine(crop)
        print(f"{name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
        if not ok:
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
