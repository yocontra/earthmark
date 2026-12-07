#!/usr/bin/env python3
"""Two-pass generic archaeology annotation with Codex.

Pass 1 proposes archaeological polygons. Pass 2 reviews every proposal and
classifies it as archaeological_structure / natural_feature / modern_feature /
uncertain. Neither prompt names a site, a structure count, or a structure type.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
from pathlib import Path
from typing import Any

PROPOSAL_PROMPT = """You are an archaeologist annotating an aerial image.
Identify every archaeological feature visible in the image. Exclude natural
geology, vegetation, shadows, modern roads, fences, buildings, vehicles, parking
lots, wooden timber piles, lumber stacks, woodpiles, and other modern
infrastructure; we are looking for ancient structures. Do not assume
how many features exist or what type they are. Return one JSON object only, with
pixel coordinates (origin top left):
{{"features":[{{"id":"A","name":"short name","reason":"visible evidence",
"geometry":{{"type":"Polygon","coordinates":[[[x,y],...]]}}}}]}}
Use an empty list if none. Do not explain outside the JSON."""

REVIEW_PROMPT = """You are an archaeologist reviewing candidate feature outlines
on an aerial image. The candidates may be wrong. For each candidate, use only
visible evidence in the image to classify it as archaeological_structure,
natural_feature, modern_feature, or uncertain. Reject candidates with no visible
constructed form. Return one JSON object only:
{{"labels":[{{"id":"A","class":"archaeological_structure|natural_feature|modern_feature|uncertain",
"reason":"visible evidence","confidence":0.0}}]}}
Do not explain outside the JSON.

Candidates:
{candidates}"""


def _extract_json(text: str) -> dict[str, Any]:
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
        msg = f"no JSON object in output: {text[:400]}"
        raise ValueError(msg)
    return best


def _codex(prompt: str, image: Path) -> str:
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
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed codex CLI
        command, capture_output=True, text=True, check=False, timeout=900
    )
    if result.returncode != 0:
        msg = f"codex failed {result.returncode}: {result.stderr[:400]}"
        raise RuntimeError(msg)
    return result.stdout


def annotate(image: Path, out_root: Path) -> tuple[str, bool, str]:
    out = out_root / image.stem
    out.mkdir(parents=True, exist_ok=True)
    proposal_path = out / "proposal.json"
    review_path = out / "review.json"
    if proposal_path.exists() and review_path.exists():
        return image.stem, True, "cached"
    if not proposal_path.exists():
        try:
            payload = _extract_json(_codex(PROPOSAL_PROMPT, image))
        except (ValueError, RuntimeError) as exc:
            return image.stem, False, f"proposal: {exc}"
        proposal_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        payload = json.loads(proposal_path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not isinstance(features, list) or not features:
        review_path.write_text(json.dumps({"labels": []}, indent=2) + "\n", encoding="utf-8")
        return image.stem, True, "no proposals"
    compact = [
        {"id": feature.get("id", str(index)), "name": feature.get("name", "")}
        for index, feature in enumerate(features)
        if isinstance(feature, dict)
    ]
    prompt = REVIEW_PROMPT.format(candidates=json.dumps(compact))
    try:
        review = _extract_json(_codex(prompt, image))
    except (ValueError, RuntimeError) as exc:
        return image.stem, False, f"review: {exc}"
    review_path.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    return image.stem, True, f"features={len(features)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/codex_labels2"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    images = sorted(args.crops.glob("*.png"))
    if args.limit:
        images = images[: args.limit]
    print(f"annotating {len(images)} crops", flush=True)
    results: list[tuple[str, bool, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(annotate, image, args.out): image for image in images}
        for future in concurrent.futures.as_completed(futures):
            name, ok, detail = future.result()
            results.append((name, ok, detail))
            print(f"{name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    failed = [name for name, ok, _ in results if not ok]
    (args.out / "batch_summary.json").write_text(
        json.dumps({"total": len(results), "failed": failed}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"done: {len(results) - len(failed)}/{len(results)} ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
