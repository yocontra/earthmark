"""Training loop for the fixed-GSD Arizona instance localizer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..model import resolve_device
from .instance_data import InstancePatchDataset
from .instance_model import (
    DEFAULT_THRESHOLDS,
    build_instance_localizer,
    instance_loss,
)

GRAD_ACCUM: Final[int] = 4


def train_instance_localizer(
    *,
    manifest: Path,
    out_dir: Path,
    run_id: str,
    domain: str = "arizona_instance",
    max_steps: int = 1200,
    batch: int = 2,
    lr: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
    pretrained: bool = False,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    if domain != "arizona_instance":
        msg = f"unsupported instance domain {domain!r}"
        raise ValueError(msg)
    tile_dir = manifest.parent / "raw" / "arizona" / "instance_tiles"
    blocked = set(exclude or ())
    paths = [
        path for path in sorted(tile_dir.glob("*.npz")) if path.stem not in blocked
    ]
    synthetic_dir = tile_dir.parent / "instance_synthetic"
    synthetic_paths = sorted(synthetic_dir.glob("*.npz")) if synthetic_dir.is_dir() else []
    if not paths:
        msg = f"no instance training tiles in {tile_dir}"
        raise FileNotFoundError(msg)
    training_paths = paths + synthetic_paths
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = resolve_device(device)
    dataset = InstancePatchDataset(training_paths, length=4096, seed=seed)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    model = build_instance_localizer(pretrained=pretrained).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1))
    iterator = iter(loader)
    history: list[dict[str, float]] = []
    started = time.time()
    last_loss = 1.0
    last_parts = {"fg": 1.0, "dist": 1.0, "center": 1.0, "boundary": 1.0}
    best_loss = float("inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for micro_step in range(1, max_steps * GRAD_ACCUM + 1):
        try:
            batch_data = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_data = next(iterator)
        image = batch_data["image"].to(dev, dtype=torch.float32)
        fg = batch_data["fg"].to(dev, dtype=torch.float32)
        dist = batch_data["dist"].to(dev, dtype=torch.float32)
        center = batch_data["center"].to(dev, dtype=torch.float32)
        boundary = batch_data["boundary"].to(dev, dtype=torch.float32)
        output = model(image)
        loss, parts = instance_loss(output, fg, dist, center, boundary)
        (loss / GRAD_ACCUM).backward()
        last_loss = float(loss.detach().cpu())
        last_parts = parts
        if micro_step % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step = micro_step // GRAD_ACCUM
            if last_loss < best_loss:
                best_loss = last_loss
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
            if step % 5 == 0 or step == 1:
                history.append({"step": float(step), "loss": last_loss})
                print(  # noqa: T201
                    f"step={step} loss={last_loss:.4f} fg={parts['fg']:.4f} "
                    f"dist={parts['dist']:.4f} center={parts['center']:.4f} "
                    f"boundary={parts['boundary']:.4f}",
                    flush=True,
                )
            if step % 100 == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": {
                            "in_channels": 6,
                            "pretrained": pretrained,
                            "run_id": run_id,
                            "domain": domain,
                        },
                        "step": step,
                        "history": history,
                        "partial": True,
                    },
                    out_dir / "best.pt",
                )
    total_steps = max_steps
    model.load_state_dict(best_state)
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "in_channels": 6,
                "pretrained": pretrained,
                "run_id": run_id,
                "domain": domain,
            },
            "step": total_steps,
            "history": history,
            "selection": "best_train_loss",
            "best_loss": best_loss,
        },
        out_dir / "best.pt",
    )
    thresholds = select_instance_thresholds(model, paths, device=str(dev))
    (out_dir / "instance_thresholds.json").write_text(
        json.dumps(thresholds, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metrics = {
        "run_id": run_id,
        "domain": domain,
        "device": str(dev),
        "steps": total_steps,
        "tiles": len(paths),
        "synthetic_tiles": len(synthetic_paths),
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": last_loss,
        "best_loss": best_loss,
        "last_parts": last_parts,
        "thresholds": thresholds,
        "checkpoint": str(out_dir / "best.pt"),
        "elapsed_s": time.time() - started,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def select_instance_thresholds(
    model: Any,
    tile_paths: list[Path],
    *,
    device: str | None = None,
) -> dict[str, float]:
    """Choose decoder thresholds on training tiles only (never holdout)."""
    from .instance_eval import _predict_maps, best_instance, decode_instances, load_instance_tile

    maps: list[tuple[dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in tile_paths:
        tile = load_instance_tile(path)
        fg, dist, center, boundary = _predict_maps(model, tile["views"], device=device)
        ids = np.asarray(tile["instance_ids"])
        references = [
            ids == label for label in np.unique(ids) if int(label) > 0 and int((ids == label).sum()) > 0
        ]
        maps.append(({"fg": fg, "dist": dist, "center": center}, references))
    best = (-1.0, 0.0, dict(DEFAULT_THRESHOLDS))
    for fg_threshold in (0.3, 0.4, 0.5):
        for peak_threshold in (0.15, 0.2, 0.25, 0.3):
            for min_distance in (1, 2, 3):
                tp = fp = fn = 0
                for decoded, references in maps:
                    instances = decode_instances(
                        decoded["fg"],
                        decoded["dist"],
                        decoded["center"],
                        fg_threshold=fg_threshold,
                        peak_threshold=peak_threshold,
                        min_distance=min_distance,
                    )
                    hits = sum(
                        1
                        for reference in references
                        if best_instance(reference, instances)[0] >= 0.30
                    )
                    matched = sum(
                        1
                        for instance in instances
                        if any(best_instance(reference, [instance])[0] >= 0.30 for reference in references)
                    )
                    tp += hits
                    fn += len(references) - hits
                    fp += len(instances) - matched
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)
                candidate = (f1, precision, {"fg": fg_threshold, "peak": peak_threshold, "min_distance": float(min_distance)})
                if candidate[:2] > best[:2]:
                    best = candidate
    return best[2]
