#!/usr/bin/env python
"""Train the fold-0 high-resolution small-structure arm.

Example:
    uv run python scripts/train_small_structure_fold0.py \
        --run-id ss1 --steps 3000 --batch 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earthmark.frontier.small_structure_train import (  # ruff: ignore[module-import-not-at-top-of-file]
    DEFAULT_INNER_VAL,
    FOLD0_HOLDOUT,
    train_small_structure_fold0,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="ss1")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.35)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--patch", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument(
        "--bootstrap-all",
        action="store_true",
        help="admit AI bootstrap tiles on unlabeled sites (never perry/samples)",
    )
    parser.add_argument(
        "--diagnostic-perry-bootstrap",
        action="store_true",
        help=(
            "DIAGNOSTIC ONLY: add the Perry Mesa bootstrap tile to quantify site "
            "leakage; requires --acknowledge-diagnostic-leak and a run id containing 'diag'"
        ),
    )
    parser.add_argument(
        "--acknowledge-diagnostic-leak",
        action="store_true",
        help="explicitly acknowledge that --diagnostic-perry-bootstrap leaks fold 0",
    )
    parser.add_argument(
        "--pseudo",
        action="store_true",
        help="add instance_pseudo tiles from unlabeled sites (not perry, not samples)",
    )
    parser.add_argument(
        "--pseudo-dir",
        type=Path,
        default=None,
        help="explicit pseudo-label tile directory (overrides --pseudo)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="add real-background synthetic room tiles (never perry or samples)",
    )
    parser.add_argument("--real-repeat", type=int, default=1)
    parser.add_argument("--freeze-stages", type=int, default=0)
    parser.add_argument(
        "--inner-val-sites",
        default=",".join(DEFAULT_INNER_VAL),
        help="comma-separated training crops reserved for inner validation",
    )
    parser.add_argument("--out-name", default="localizer_arizona_instance_fold0")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--negative-dir",
        type=Path,
        default=None,
        help="all-zero control tiles for training",
    )
    parser.add_argument(
        "--negative-val-dir",
        type=Path,
        default=None,
        help="held-out all-zero control tiles for checkpoint selection",
    )
    parser.add_argument("--negative-repeat", type=int, default=1)
    parser.add_argument("--negative-weight", type=float, default=2.0)
    parser.add_argument(
        "--exclude",
        default="",
        help="comma-separated site stems to remove from training/pseudo/synthetic",
    )
    parser.add_argument(
        "--site-select",
        action="store_true",
        help="select checkpoints by inner-validation site bbox IoU plus negative fg",
    )
    parser.add_argument(
        "--separate-fg",
        action="store_true",
        help="erode each room's foreground target so touching rooms keep a gap",
    )
    args = parser.parse_args()

    if args.diagnostic_perry_bootstrap:
        if "diag" not in args.run_id.lower():
            parser.error("--diagnostic-perry-bootstrap requires a --run-id containing 'diag'")
        if not args.acknowledge_diagnostic_leak:
            parser.error("--diagnostic-perry-bootstrap requires --acknowledge-diagnostic-leak")

    root = args.root.resolve()
    extra_exclude = {item.strip() for item in args.exclude.split(",") if item.strip()}
    exclude = set(FOLD0_HOLDOUT) | extra_exclude
    tile_dir = root / "data" / "frontier" / "raw" / "arizona" / "instance_tiles"
    pseudo_dir = (
        args.pseudo_dir.resolve()
        if args.pseudo_dir is not None
        else (
            root / "data" / "frontier" / "raw" / "arizona" / "instance_pseudo"
            if args.pseudo
            else None
        )
    )
    out_dir = root / "runs" / "omni" / args.run_id / args.out_name
    inner_val = tuple(item.strip() for item in args.inner_val_sites.split(",") if item.strip())
    metrics = train_small_structure_fold0(
        tile_dir=tile_dir,
        out_dir=out_dir,
        run_id=args.run_id,
        max_steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        pretrained=not args.no_pretrained,
        exclude=exclude,
        include_bootstrap=args.bootstrap or args.bootstrap_all,
        bootstrap_all=args.bootstrap_all,
        extra_bootstrap=(
            [root / "data" / "frontier" / "raw" / "arizona" / "bootstrap_tiles" / "perry_mesa.npz"]
            if args.diagnostic_perry_bootstrap
            else None
        ),
        diagnostic_leak=args.diagnostic_perry_bootstrap,
        pseudo_dir=pseudo_dir,
        include_synthetic=args.synthetic,
        real_repeat=args.real_repeat,
        freeze_stages=args.freeze_stages,
        inner_val_sites=inner_val,
        patch=args.patch,
        eval_every=args.eval_every,
        resume=args.resume,
        separate_fg=args.separate_fg,
        negative_dir=args.negative_dir.resolve() if args.negative_dir else None,
        negative_val_dir=args.negative_val_dir.resolve() if args.negative_val_dir else None,
        negative_repeat=args.negative_repeat,
        negative_weight=args.negative_weight,
        site_select=args.site_select,
    )
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
