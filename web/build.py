#!/usr/bin/env python3
"""Build the earthmark static website.

Examples:
    python web/build.py
    python web/build.py --include-restricted --out review_site
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from earthmark.config import ROOT
from earthmark.web import build_site

DEFAULT_FINDINGS = ROOT / "data" / "findings" / "findings.gpkg"
FALLBACK_FINDINGS = ROOT / "data" / "findings" / "public_findings.json"
DEFAULT_METRICS = ROOT / "runs" / "az_patch_fold0"


def _findings_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    if DEFAULT_FINDINGS.exists():
        return DEFAULT_FINDINGS
    return FALLBACK_FINDINGS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the static earthmark site.")
    parser.add_argument(
        "--findings", type=Path, default=None, help="findings GeoPackage/parquet/JSON"
    )
    parser.add_argument("--metrics", type=Path, default=None, help="metrics.json or run directory")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    parser.add_argument(
        "--include-restricted",
        action="store_true",
        help="private review build with restricted coordinates (never deploy this output)",
    )
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out
    if out_dir is None:
        out_dir = ROOT / "review_site" if args.include_restricted else ROOT / "web" / "dist"
    findings_path = _findings_path(args.findings)
    metrics_path = args.metrics if args.metrics is not None else DEFAULT_METRICS
    dist_root = (ROOT / "web" / "dist").resolve()
    resolved_out = out_dir.resolve()
    if args.include_restricted and (resolved_out == dist_root or dist_root in resolved_out.parents):
        print("refusing to write a private build inside web/dist", file=sys.stderr)
        return 2
    if not findings_path.exists():
        print(f"no findings at {findings_path}; building an empty site", file=sys.stderr)
    written = await build_site(
        findings_path=findings_path,
        metrics_path=metrics_path,
        out_dir=out_dir,
        include_restricted=args.include_restricted,
    )
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
