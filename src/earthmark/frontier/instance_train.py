"""Training loop for the fixed-GSD Arizona instance localizer."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..model import resolve_device
from .crop_audit import (
    STATUS_EXISTING_LABELS,
    STATUS_VERIFIED,
    CropAuditError,
    filter_audited_crops,
    load_crop_audit,
)
from .instance_data import InstancePatchDataset
from .instance_model import (
    DEFAULT_THRESHOLDS,
    build_instance_localizer,
    instance_loss,
)

GRAD_ACCUM: Final[int] = 1
INTERNAL_VAL_BOOTSTRAP: Final[frozenset[str]] = frozenset(
    {"casa_grande", "lomaki", "wupatki_s2"}
)
FROZEN_SAMPLE_CROPS: Final[frozenset[str]] = frozenset(
    {"circlestone", "cane_spring", "queen_valley"}
)


def filter_training_tiles(
    paths: Iterable[Path],
    *,
    statuses: Mapping[str, str],
    allow: Iterable[str] = (),
) -> list[Path]:
    """Keep trainable, audited tiles and reject unverified/excluded ones.

    Frozen sample crops are always dropped. Every other tile must be audit
    ``verified`` or ``existing_labels`` unless listed in ``allow``; a rejected
    tile raises instead of silently shrinking the training set.
    """
    candidates = [
        path for path in sorted(paths) if path.stem not in FROZEN_SAMPLE_CROPS
    ]
    eligible, rejected = filter_audited_crops(
        (path.stem for path in candidates),
        statuses,
        allow=allow,
        include_existing_labels=True,
    )
    if rejected:
        detail = ", ".join(
            f"{crop}={status}" for crop, status in sorted(rejected.items())
        )
        msg = f"crop audit rejects training tiles: {detail}"
        raise CropAuditError(msg)
    keep = set(eligible)
    return [path for path in candidates if path.stem in keep]


def train_instance_localizer(
    *,
    manifest: Path,
    out_dir: Path,
    run_id: str,
    domain: str = "arizona_instance",
    max_steps: int = 400,
    batch: int = 4,
    lr: float = 2e-4,
    seed: int = 42,
    device: str | None = None,
    pretrained: bool = False,
    exclude: set[str] | None = None,
    include_bootstrap: bool = False,
    include_synthetic: bool = False,
    allow_crops: set[str] | None = None,
    resume_path: Path | None = None,
    instance_dir: Path | None = None,
) -> dict[str, Any]:
    if domain != "arizona_instance":
        msg = f"unsupported instance domain {domain!r}"
        raise ValueError(msg)
    tile_dir = instance_dir or (manifest.parent / "raw" / "arizona" / "instance_tiles")
    blocked = set(exclude or ())
    statuses = load_crop_audit(manifest.resolve().parents[2])
    allow = set(allow_crops or ())
    synthetic_paths: list[Path] = []
    if include_synthetic:
        synthetic_paths = [
            path
            for path in sorted(tile_dir.glob("synthetic_*.npz"))
            if path.stem not in blocked
        ]
    paths = filter_training_tiles(
        (
            path
            for path in tile_dir.glob("*.npz")
            if path.stem not in blocked and not path.stem.startswith("synthetic_")
        ),
        statuses=statuses,
        allow=allow,
    )
    if not paths:
        msg = f"no instance training tiles in {tile_dir}"
        raise FileNotFoundError(msg)
    training_paths = list(paths) + synthetic_paths
    if include_bootstrap:
        boot_dir = manifest.parent / "raw" / "arizona" / "bootstrap_tiles"
        if not boot_dir.is_dir():
            msg = f"bootstrap tiles missing: {boot_dir}"
            raise FileNotFoundError(msg)
        eligible_bootstrap = {
            STATUS_VERIFIED,
            STATUS_EXISTING_LABELS,
        }
        boot_train_paths = [
            path
            for path in sorted(boot_dir.glob("*.npz"))
            if path.stem not in blocked
            and path.stem not in FROZEN_SAMPLE_CROPS
            and statuses.get(path.stem) in eligible_bootstrap
        ]
        training_paths.extend(boot_train_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = resolve_device(device)
    dataset = InstancePatchDataset(training_paths, length=4096, seed=seed)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    model = build_instance_localizer(pretrained=pretrained).to(dev)
    resumed_step = 0
    if resume_path is not None and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location=dev)
        state = checkpoint.get("model", checkpoint)
        model.load_state_dict(state)
        resumed_step = int(checkpoint.get("step", 0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup = 30
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * 0.5
        * (1.0 + __import__("math").cos(__import__("math").pi * min(step, max_steps) / max(max_steps, 1))),
    )
    iterator = iter(loader)
    history: list[dict[str, float]] = []
    started = time.time()
    last_loss = 1.0
    last_loss_tensor = torch.tensor(1.0)
    last_parts = {"fg": 1.0, "dist": 1.0, "center": 1.0, "boundary": 1.0}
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
        last_loss_tensor = loss.detach()
        last_parts = parts
        if micro_step % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step = micro_step // GRAD_ACCUM
            if dev.type == "mps":
                torch.mps.synchronize()
                if step % 50 == 0:
                    torch.mps.empty_cache()
            if step % 5 == 0 or step == 1:
                last_loss = float(last_loss_tensor.cpu())
                history.append({"step": float(step), "loss": last_loss})
                display = {key: float(value.cpu()) for key, value in parts.items()}
                print(  # noqa: T201
                    f"step={step} loss={last_loss:.4f} fg={display['fg']:.4f} "
                    f"dist={display['dist']:.4f} center={display['center']:.4f} "
                    f"boundary={display['boundary']:.4f}",
                    flush=True,
                )
            if step % 100 == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": {
                            "in_channels": 10,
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
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "in_channels": 10,
                "pretrained": pretrained,
                "run_id": run_id,
                "domain": domain,
            },
            "step": total_steps,
            "history": history,
            "selection": "final",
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
        "tiles": len(training_paths),
        "human_tiles": len(paths),
        "bootstrap_tiles": len(training_paths) - len(paths),
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": last_loss,

        "last_parts": {key: float(value.cpu()) for key, value in last_parts.items()},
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
    """Choose decoder thresholds on human training tiles only (never holdout/samples)."""
    from .evaluate_instance import greedy_match_instances
    from .instance_eval import _predict_maps, decode_instances, load_instance_tile

    maps: list[tuple[dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in tile_paths:
        tile = load_instance_tile(path)
        fg, dist, center, boundary = _predict_maps(model, tile["views"], device=device)
        ids = np.asarray(tile["instance_ids"])
        references = [
            ids == label for label in np.unique(ids) if int(label) > 0 and int((ids == label).sum()) > 0
        ]
        maps.append(({"fg": fg, "dist": dist, "center": center, "boundary": boundary}, references))
    best = (-1.0, -1.0, dict(DEFAULT_THRESHOLDS))
    for fg_threshold in (0.30, 0.35, 0.40, 0.45):
        for peak_threshold in (0.20, 0.30, 0.40):
            for min_distance in (3, 5):
                tp = fp = fn = 0
                for decoded, references in maps:
                    instances = decode_instances(
                        decoded["fg"],
                        decoded["dist"],
                        decoded["center"],
                        decoded["boundary"],
                        fg_threshold=fg_threshold,
                        peak_threshold=peak_threshold,
                        min_distance=min_distance,
                    )
                    ref_ious, matched = greedy_match_instances(
                        references, instances, iou_threshold=0.30
                    )
                    hits = sum(iou >= 0.30 for iou in ref_ious)
                    tp += hits
                    fn += len(references) - hits
                    fp += max(0, len(instances) - matched)
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)
                candidate = (f1, recall, {"fg": fg_threshold, "peak": peak_threshold, "min_distance": float(min_distance)})
                if candidate[:2] > best[:2]:
                    best = candidate
    return best[2]
