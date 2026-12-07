#!/usr/bin/env python3
"""Run the generic Codex annotator over every aerial crop, in parallel.

The prompt never states how many structures exist, their type, or their
location. Codex writes an annotated image, a pixel-space GeoJSON, and a
description file per crop.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] - invokes the local codex CLI by design
from pathlib import Path

PROMPT = """Annotate the attached aerial image. Draw a thin red outline around every
prehistoric archaeological stone structure you can see, whatever its shape. Do not
assume how many exist, what type they are, or where they are. Save the annotated
image to {out}/annotated.png, a pixel-coordinate GeoJSON to {out}/structures.geojson,
and a short description of each labeled feature and why it was labeled to
{out}/descriptions.txt. Work only from the image; do not use external databases or
location knowledge."""


def annotate(image: Path, out_root: Path) -> tuple[str, bool, str]:
    out = out_root / image.stem
    out.mkdir(parents=True, exist_ok=True)
    log = out / "codex.log"
    if (out / "structures.geojson").exists() and (out / "annotated.png").exists():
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
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=1200,
    )
    log.write_text(
        (
            f"exit={result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}\n"
        ),
        encoding="utf-8",
    )
    ok = (out / "structures.geojson").exists()
    return image.stem, ok, f"exit={result.returncode}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data_hires/annotation_crops"))
    parser.add_argument("--out", type=Path, default=Path("data_hires/codex_labels"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    images = sorted(args.crops.glob("*.png"))
    if args.limit:
        images = images[: args.limit]
    print(f"annotating {len(images)} crops with {args.workers} workers")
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
