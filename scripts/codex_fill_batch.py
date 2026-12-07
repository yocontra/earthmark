#!/usr/bin/env python3
# ruff: file-ignore[line-too-long]
"""Ask ChatGPT/Codex to fill each archaeological footprint red, then export GeoJSON."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
from pathlib import Path

PROMPT = """Annotate the attached aerial image. Paint every archaeological structure
solid red, filling the entire structure footprint (not just its outline). Treat
each room, wall segment, enclosure, and platform as a separate filled region.
Avoid labelling modern buildings, roads, parking lots, fences, vehicles, wooden timber piles, lumber stacks, woodpiles, and other modern infrastructure; we are looking for ancient structures. Do not assume how many exist or what type they are. Save the painted image to
{out}/filled.png, a pixel-coordinate GeoJSON of the filled regions to
{out}/structures.geojson, and a short description of each region to
{out}/descriptions.txt. Work only from the image; do not use external databases
or location knowledge."""


def run(image: Path, out_root: Path) -> tuple[str, bool, str]:
    out = out_root / image.stem
    out.mkdir(parents=True, exist_ok=True)
    if (out / "structures.geojson").exists() and (out / "filled.png").exists():
        return image.stem, True, "cached"
    command = [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "-s",
        "workspace-write",
        PROMPT.format(out=out),
        "-i",
        str(image),
    ]
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed codex CLI
        command, capture_output=True, text=True, check=False, timeout=1200
    )
    (out / "codex.log").write_text(
        f"exit={result.returncode}\n{result.stdout}\n{result.stderr}\n", encoding="utf-8"
    )
    ok = (out / "structures.geojson").exists()
    return image.stem, ok, f"exit={result.returncode}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/codex_fill"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--names", default="")
    args = parser.parse_args()
    images = sorted(args.crops.glob("*.png"))
    if args.names:
        wanted = {item.strip() for item in args.names.split(",") if item.strip()}
        images = [image for image in images if image.stem in wanted]
    print(f"filling {len(images)} crops", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, image, args.out): image for image in images}
        for future in concurrent.futures.as_completed(futures):
            name, ok, detail = future.result()
            results.append((name, ok, detail))
            print(f"{name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    failed = [name for name, ok, _ in results if not ok]
    (args.out / "batch_summary.json").write_text(
        json.dumps({"total": len(results), "failed": failed}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"done: {len(results) - len(failed)}/{len(results)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
