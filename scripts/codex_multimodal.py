#!/usr/bin/env python3
"""Two-pass multimodal archaeology annotation: NAIP + 1 m lidar relief.

Pass 1 proposes polygons from a satellite/lidar pair. Pass 2 classifies each
proposal generically. Neither prompt names a site, count, or structure type.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
from pathlib import Path
from typing import Any

PROPOSAL = """You are an archaeologist. The two attached images cover the same area:
the first is an aerial photograph, the second is a 1 m lidar local-relief image.
Identify every archaeological feature visible in either image. Treat each room,
wall segment, enclosure, and platform as a separate feature; a room block may
contain many individually labeled rooms. Exclude natural geology, vegetation,
shadows, modern roads, fences, buildings, vehicles, parking lots, wooden timber
piles, lumber stacks, woodpiles, and other modern infrastructure; we are looking
for ancient structures. Do not assume how many features
exist or what type they are. Return one JSON object only, with
pixel coordinates in the aerial image (origin top left):
{{"features":[{{"id":"A","name":"short name","reason":"visible evidence in either image",
"geometry":{{"type":"Polygon","coordinates":[[[x,y],...]]}}}}]}}
Use an empty list if none. Do not explain outside the JSON."""

REVIEW = """You are an archaeologist reviewing candidate feature outlines on an
aerial image and a matching lidar local-relief image of the same area. The
candidates may be wrong. For each candidate, use only visible evidence to
classify it as archaeological_structure, natural_feature, modern_feature, or
uncertain. Reject candidates with no visible constructed form. Return one JSON
object only:
{{"labels":[{{"id":"A","class":"archaeological_structure|natural_feature|modern_feature|uncertain",
"reason":"visible evidence","confidence":0.0}}]}}
Candidates:
{candidates}"""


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
        msg = f"no JSON in output: {text[:300]}"
        raise ValueError(msg)
    return best


def _codex(prompt: str, images: list[Path]) -> str:
    command = ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", prompt]
    for image in images:
        command.extend(["-i", str(image)])
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed codex CLI
        command, capture_output=True, text=True, check=False, timeout=900
    )
    if result.returncode != 0:
        msg = f"codex failed {result.returncode}: {result.stderr[:400]}"
        raise RuntimeError(msg)
    return result.stdout


def annotate(stem: str, sat_root: Path, lidar_root: Path, out_root: Path) -> tuple[str, bool, str]:
    out = out_root / stem
    out.mkdir(parents=True, exist_ok=True)
    satellite = sat_root / f"{stem}.png"
    lidar = lidar_root / f"{stem}.png"
    if not satellite.exists() or not lidar.exists():
        return stem, False, "missing image pair"
    proposal_path = out / "proposal.json"
    review_path = out / "review.json"
    if proposal_path.exists() and review_path.exists():
        return stem, True, "cached"
    if proposal_path.exists():
        payload = json.loads(proposal_path.read_text(encoding="utf-8"))
    else:
        try:
            payload = _json(_codex(PROPOSAL, [satellite, lidar]))
        except (ValueError, RuntimeError) as exc:
            return stem, False, f"proposal: {exc}"
        proposal_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    features = payload.get("features", [])
    if not isinstance(features, list) or not features:
        review_path.write_text(json.dumps({"labels": []}, indent=2) + "\n", encoding="utf-8")
        return stem, True, "no proposals"
    compact = [
        {"id": feature.get("id", str(index)), "name": feature.get("name", "")}
        for index, feature in enumerate(features)
        if isinstance(feature, dict)
    ]
    try:
        review = _json(_codex(REVIEW.format(candidates=json.dumps(compact)), [satellite, lidar]))
    except (ValueError, RuntimeError) as exc:
        return stem, False, f"review: {exc}"
    review_path.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    return stem, True, f"features={len(features)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sat", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--lidar", type=Path, default=Path("data_hires/lidar_crops"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/codex_mm"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--names", default="")
    args = parser.parse_args()
    stems = sorted(path.stem for path in args.sat.glob("*.png"))
    if args.names:
        wanted = {item.strip() for item in args.names.split(",") if item.strip()}
        stems = [stem for stem in stems if stem in wanted]
    if args.limit:
        stems = stems[: args.limit]
    print(f"annotating {len(stems)} pairs", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(annotate, stem, args.sat, args.lidar, args.out): stem for stem in stems
        }
        for future in concurrent.futures.as_completed(futures):
            stem, ok, detail = future.result()
            results.append((stem, ok, detail))
            print(f"{stem}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    failed = [stem for stem, ok, _ in results if not ok]
    (args.out / "batch_summary.json").write_text(
        json.dumps({"total": len(results), "failed": failed}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"done: {len(results) - len(failed)}/{len(results)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
