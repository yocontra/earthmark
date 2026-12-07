#!/usr/bin/env python
"""Fine-tune the localizer on OSM archaeological/ruin polygons.

Uses a deterministic spatial holdout of OSM site tiles and the existing
negative controls. Checkpoint selection is site-bbox overlap plus negative fg,
not pixel Dice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from earthmark.frontier.evaluate_instance import box_iou
from earthmark.frontier.instance_data import InstancePatchDataset
from earthmark.frontier.instance_eval import load_instance_tile, predict_site_bbox
from earthmark.frontier.small_structure import (
    ARCH_NAME,
    build_small_structure_localizer,
    small_structure_loss,
)
from earthmark.model import resolve_device

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data/frontier/raw/arizona/osm_site_tiles_600"
NEG_TRAIN = ROOT / "data/frontier/raw/arizona/instance_negatives/train"
NEG_VAL = ROOT / "data/frontier/raw/arizona/instance_negatives/val"
BASE = ROOT / "runs/omni/clean_all/localizer_arizona_instance_fold0/best.pt"


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _negative_fg(model: torch.nn.Module, paths: list[Path], device: torch.device) -> float:
    total = 0.0
    pixels = 0
    model.eval()
    with torch.no_grad():
        for path in paths:
            tile = load_instance_tile(path)
            views = np.asarray(tile["views"], dtype=np.float32)
            tensor = torch.from_numpy(views[None]).to(device)
            output = model(tensor)
            probability = torch.sigmoid(output["fg"])
            total += float(probability.sum())
            pixels += int(probability.numel())
    model.train()
    return total / max(pixels, 1)


def _site_validation(
    model: torch.nn.Module,
    paths: list[Path],
    *,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    ious = []
    hits = 0
    with torch.no_grad():
        for path in paths:
            tile = load_instance_tile(path)
            views = np.asarray(tile["views"], dtype=np.float32)
            reference = _bbox(tile["fg"])
            predicted = predict_site_bbox(model, views, device=str(device), threshold=0.20)
            if reference is None:
                continue
            if predicted is not None:
                ious.append(box_iou(predicted, reference))
                hits += int(
                    not (
                        predicted[2] <= reference[0]
                        or reference[2] <= predicted[0]
                        or predicted[3] <= reference[1]
                        or reference[3] <= predicted[1]
                    )
                )
            else:
                ious.append(0.0)
    model.train()
    return (float(np.mean(ious)) if ious else 0.0, hits / max(len(ious), 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="osm_site_ft")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--holdout-mod", type=int, default=5)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    paths = sorted(TILES.glob("*.npz"))
    holdout = [path for index, path in enumerate(paths) if index % args.holdout_mod == 0]
    train = [path for path in paths if path not in holdout]
    negatives = sorted(NEG_TRAIN.glob("*.npz"))
    negative_val = sorted(NEG_VAL.glob("*.npz"))
    if not train or not holdout:
        msg = "OSM train/holdout split is empty"
        raise FileNotFoundError(msg)
    dataset = InstancePatchDataset(train + negatives, patch=256, length=8192, seed=0)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0)
    model = build_small_structure_localizer(pretrained=True).to(device)
    checkpoint = torch.load(BASE, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    out = ROOT / "runs/omni" / args.run_id / "localizer_arizona_instance_fold0"
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    best_step = 0
    iterator = iter(loader)
    model.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        output = model(batch["image"].to(device))
        loss, _ = small_structure_loss(
            output,
            batch["fg"].to(device),
            batch["dist"].to(device),
            batch["center"].to(device),
            batch["boundary"].to(device),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 25 == 0:
            print(f"step={step} loss={float(loss.detach().cpu()):.4f}", flush=True)
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            iou, hit = _site_validation(model, holdout, device=device)
            neg = _negative_fg(model, negative_val, device)
            selection = (1.0 - iou) + args.negative_weight * neg
            print(
                f"validation step={step} osm_iou={iou:.4f} osm_hit={hit:.3f} "
                f"neg_fg={neg:.4f} selection={selection:.4f} best={best:.4f}",
                flush=True,
            )
            if selection < best:
                best = selection
                best_step = step
                torch.save(
                    {
                        "arch": ARCH_NAME,
                        "model": model.state_dict(),
                        "config": {
                            "arch": ARCH_NAME,
                            "in_channels": 10,
                            "pretrained": True,
                            "run_id": args.run_id,
                            "base": str(BASE),
                            "holdout": [path.stem for path in holdout],
                            "train": [path.stem for path in train],
                        },
                        "step": step,
                        "selection": "osm_site_iou_plus_negative_fg",
                        "validation": {"iou": iou, "hit": hit, "negative_fg": neg},
                    },
                    out / "best.pt",
                )
    final_payload = {
        "arch": ARCH_NAME,
        "model": model.state_dict(),
        "config": {
            "arch": ARCH_NAME,
            "in_channels": 10,
            "pretrained": True,
            "run_id": args.run_id,
            "base": str(BASE),
            "holdout": [path.stem for path in holdout],
            "train": [path.stem for path in train],
        },
        "step": args.steps,
        "selection": "final" if best_step == 0 else "osm_site_iou_plus_negative_fg",
    }
    torch.save(final_payload, out / "final.pt")
    if best_step == 0:
        torch.save(final_payload, out / "best.pt")
    metrics = {
        "run_id": args.run_id,
        "train": len(train),
        "holdout": len(holdout),
        "steps": args.steps,
        "best_step": best_step,
        "best_selection": best,
        "checkpoint": str(out / "best.pt"),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
