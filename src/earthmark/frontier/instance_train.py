"""Training loop for the fixed-GSD Arizona instance localizer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch
from torch.utils.data import DataLoader

from earthmark.frontier.crop_audit import (
    STATUS_EXISTING_LABELS,
    STATUS_VERIFIED,
    CropAuditError,
    filter_audited_crops,
    load_crop_audit,
)
from earthmark.frontier.evaluate_instance import (
    load_split,
    split_holdout_crops,
    split_inner_val_sites,
)
from earthmark.frontier.instance_data import InstancePatchDataset, instance_stats_digest
from earthmark.frontier.instance_model import (
    DEFAULT_THRESHOLDS,
    build_instance_localizer,
    instance_loss,
)
from earthmark.model import resolve_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

GRAD_ACCUM: Final[int] = 1
FROZEN_SAMPLE_CROPS: Final[frozenset[str]] = frozenset(
    {"circlestone", "cane_spring", "queen_valley"}
)


def _stem_blocked(stem: str, blocked: set[str]) -> bool:
    if stem in blocked:
        return True
    return any(
        stem.startswith(f"{entry}_") or entry.startswith(f"{stem}_") for entry in blocked if entry
    )


def clean_synthetic_tiles(
    synthetic_dir: Path,
    *,
    is_forbidden: Callable[[str], bool],
    manifest_path: Path | None = None,
) -> list[Path]:
    """Return synthetic tiles whose source terrain is allowed by the manifest.

    The synthetic builder draws real backgrounds from ``data_hires/derived``.
    A tile can therefore leak held-out or sample terrain even when its own
    filename (``synthetic_017``) says nothing about the source. The manifest is
    required; filter by every path component of the source DEM.
    """
    manifest = manifest_path or synthetic_dir.parent / "instance_synthetic_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = f"synthetic manifest must be a JSON object: {manifest}"
        raise TypeError(msg)
    records = payload.get("records")
    if not isinstance(records, list):
        msg = f"synthetic manifest records must be a list: {manifest}"
        raise TypeError(msg)
    allowed: list[Path] = []
    for record in records:
        if not isinstance(record, dict):
            msg = f"synthetic manifest record must be an object: {manifest}"
            raise TypeError(msg)
        source = str(record.get("source", ""))
        if any(is_forbidden(part) for part in Path(source).parts if part):
            continue
        tile = str(record.get("tile", ""))
        if not tile or Path(tile).name != tile:
            continue
        path = synthetic_dir / tile
        if path.is_file():
            allowed.append(path)
    return sorted(set(allowed))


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
    candidates = [path for path in sorted(paths) if path.stem not in FROZEN_SAMPLE_CROPS]
    eligible, rejected = filter_audited_crops(
        (path.stem for path in candidates),
        statuses,
        allow=allow,
        include_existing_labels=True,
    )
    if rejected:
        detail = ", ".join(f"{crop}={status}" for crop, status in sorted(rejected.items()))
        msg = f"crop audit rejects training tiles: {detail}"
        raise CropAuditError(msg)
    keep = set(eligible)
    return [path for path in candidates if path.stem in keep]


def _validation_score(
    model: Any,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float, float]:
    """Return (fg loss + 1 - Dice, fg loss, foreground Dice)."""
    model.eval()
    total_loss = 0.0
    intersection = 0.0
    denominator = 0.0
    batches = 0
    with torch.no_grad():
        for batch_data in loader:
            image = batch_data["image"].to(device, dtype=torch.float32)
            fg = batch_data["fg"].to(device, dtype=torch.float32)
            output = model(image)
            loss, _ = instance_loss(
                output,
                fg,
                batch_data["dist"].to(device, dtype=torch.float32),
                batch_data["center"].to(device, dtype=torch.float32),
                batch_data["boundary"].to(device, dtype=torch.float32),
            )
            prediction = torch.sigmoid(output["fg"]) >= 0.5
            intersection += float((prediction & (fg >= 0.5)).sum())
            denominator += float(prediction.sum() + (fg >= 0.5).sum())
            total_loss += float(loss)
            batches += 1
    model.train()
    if batches == 0:
        return (float("inf"), float("inf"), 0.0)
    dice = (2.0 * intersection / denominator) if denominator else 0.0
    mean_loss = total_loss / batches
    return (mean_loss + 1.0 - dice, mean_loss, dice)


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
    pretrained: bool = True,
    exclude: set[str] | None = None,
    include_bootstrap: bool = False,
    include_synthetic: bool = False,
    allow_crops: set[str] | None = None,
    resume_path: Path | None = None,
    instance_dir: Path | None = None,
    instance_stats: Path | None = None,
    split_path: Path | None = None,
    inner_val_site: str | None = None,
    pretrain_encoder: Path | None = None,
    pretrain_steps: int = 100,
    final_checkpoint: bool = False,
) -> dict[str, Any]:
    if domain != "arizona_instance":
        msg = f"unsupported instance domain {domain!r}"
        raise ValueError(msg)
    tile_dir = instance_dir or (manifest.parent / "raw" / "arizona" / "instance_tiles")
    blocked = set(exclude or ()) | set(FROZEN_SAMPLE_CROPS)
    split_payload = load_split(split_path) if split_path is not None else None
    if split_payload is not None:
        blocked |= split_holdout_crops(split_payload)
    statuses = load_crop_audit(manifest.resolve().parents[2])
    allow = set(allow_crops or ())
    synthetic_paths: list[Path] = []
    if include_synthetic:
        synthetic_dir = tile_dir.parent / "instance_synthetic"
        synthetic_paths = clean_synthetic_tiles(
            synthetic_dir,
            is_forbidden=lambda part: part in FROZEN_SAMPLE_CROPS or _stem_blocked(part, blocked),
        )
        if not synthetic_paths:
            msg = f"no clean synthetic instance tiles in {synthetic_dir}"
            raise FileNotFoundError(msg)
    paths = filter_training_tiles(
        (
            path
            for path in tile_dir.glob("*.npz")
            if not _stem_blocked(path.stem, blocked) and not path.stem.startswith("synthetic_")
        ),
        statuses=statuses,
        allow=allow,
    )
    if not paths:
        msg = f"no instance training tiles in {tile_dir}"
        raise FileNotFoundError(msg)
    training_paths = list(paths) + synthetic_paths
    boot_train_paths: list[Path] = []
    if include_bootstrap:
        boot_dir = manifest.parent / "raw" / "arizona" / "bootstrap_tiles"
        if not boot_dir.is_dir():
            msg = f"bootstrap tiles missing: {boot_dir}"
            raise FileNotFoundError(msg)
        eligible_bootstrap = {
            STATUS_VERIFIED,
            STATUS_EXISTING_LABELS,
        }

        def _bootstrap_blocked(path: Path) -> bool:
            return _stem_blocked(path.stem, blocked)

        boot_train_paths = [
            path
            for path in sorted(boot_dir.glob("*.npz"))
            if not _bootstrap_blocked(path) and statuses.get(path.stem) in eligible_bootstrap
        ]
        training_paths.extend(boot_train_paths)
    if inner_val_site is not None:
        val_site = inner_val_site
    else:
        derived = split_inner_val_sites(split_payload) if split_payload is not None else set()
        if len(derived) != 1:
            detail = (
                "no inner-validation sites" if not derived else f"ambiguous sites {sorted(derived)}"
            )
            msg = f"inner_val_site is required; split provides {detail}"
            raise ValueError(msg)
        val_site = next(iter(derived))
    val_paths = [path for path in training_paths if path.stem == val_site]
    fit_paths = [path for path in training_paths if path.stem != val_site]
    if not val_paths:
        msg = f"inner validation site {val_site!r} is not in the training tiles"
        raise FileNotFoundError(msg)
    if not fit_paths:
        fit_paths = list(val_paths)
    stats_path = instance_stats or (manifest.parent / "raw" / "arizona" / "instance_stats.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    dev = resolve_device(device)
    dataset = InstancePatchDataset(fit_paths, length=4096, seed=seed)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
    val_dataset = InstancePatchDataset(val_paths, length=64, seed=seed + 1)
    val_loader = DataLoader(val_dataset, batch_size=batch, shuffle=False, num_workers=0)
    model = build_instance_localizer(pretrained=pretrained).to(dev)
    resumed_step = 0
    resumed_history: list[dict[str, float]] = []
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        checkpoint = torch.load(resume_path, map_location=dev, weights_only=False)
        state = checkpoint.get("model", checkpoint)
        model.load_state_dict(state)
        resumed_step = int(checkpoint.get("step", 0))
        resumed_history = list(checkpoint.get("history", []))
    encoder_init = "imagenet" if pretrained else "scratch"
    if pretrain_encoder is not None:
        pretrain_paths = sorted(pretrain_encoder.glob("*.npz"))
        if not pretrain_paths:
            msg = f"no HE AIM pretraining tiles in {pretrain_encoder}"
            raise FileNotFoundError(msg)
        aux_dataset = InstancePatchDataset(
            pretrain_paths, length=max(pretrain_steps * batch, 64), seed=seed + 2
        )
        aux_loader = DataLoader(aux_dataset, batch_size=batch, shuffle=True, num_workers=0)
        aux_iterator = iter(aux_loader)
        aux_optimizer = torch.optim.AdamW(model.parameters(), lr=lr * 0.5, weight_decay=1e-3)
        model.train()
        for pretrain_step in range(1, pretrain_steps + 1):
            try:
                aux_batch = next(aux_iterator)
            except StopIteration:
                aux_iterator = iter(aux_loader)
                aux_batch = next(aux_iterator)
            aux_output = model(aux_batch["image"].to(dev, dtype=torch.float32))
            aux_loss, _ = instance_loss(
                aux_output,
                aux_batch["fg"].to(dev, dtype=torch.float32),
                aux_batch["dist"].to(dev, dtype=torch.float32),
                aux_batch["center"].to(dev, dtype=torch.float32),
                aux_batch["boundary"].to(dev, dtype=torch.float32),
            )
            aux_optimizer.zero_grad(set_to_none=True)
            aux_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            aux_optimizer.step()
            if pretrain_step % 20 == 0:
                print(  # ruff: ignore[print]
                    f"pretrain_step={pretrain_step} loss={float(aux_loss.detach().cpu()):.4f}",
                    flush=True,
                )
        encoder_init = "he_aim"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup = 30
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup)
            * 0.5
            * (1.0 + math.cos(math.pi * min(step, max_steps) / max(max_steps, 1)))
        ),
    )
    if resumed_step > 0:
        scheduler.last_epoch = resumed_step
    iterator = iter(loader)
    history: list[dict[str, float]] = list(resumed_history)
    started = time.time()
    last_loss = 1.0
    last_loss_tensor = torch.tensor(1.0)
    last_parts = {"fg": 1.0, "dist": 1.0, "center": 1.0, "boundary": 1.0}
    best_score = float("inf")
    best_step = 0
    best_loss = float("inf")
    best_dice = 0.0
    stats_payload = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    )
    checkpoint_config = {
        "in_channels": 10,
        "pretrained": pretrained,
        "run_id": run_id,
        "domain": domain,
        "inner_val_site": val_site,
        "instance_stats": str(stats_path),
        "instance_stats_digest": (instance_stats_digest(stats_payload) if stats_payload else ""),
        "split": str(split_path) if split_path is not None else "",
        "encoder_init": encoder_init,
    }
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for micro_step in range(resumed_step * GRAD_ACCUM + 1, max_steps * GRAD_ACCUM + 1):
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
                print(  # ruff: ignore[print]
                    f"step={step} loss={last_loss:.4f} fg={display['fg']:.4f} "
                    f"dist={display['dist']:.4f} center={display['center']:.4f} "
                    f"boundary={display['boundary']:.4f}",
                    flush=True,
                )
            if step % 50 == 0 and not final_checkpoint:
                score, validation_loss, dice = _validation_score(model, val_loader, dev)
                if score < best_score:
                    best_score = score
                    best_step = step
                    best_loss = validation_loss
                    best_dice = dice
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": checkpoint_config,
                            "step": step,
                            "history": history,
                            "selection": "inner_site_validation",
                            "validation": {
                                "site": val_site,
                                "score": score,
                                "loss": validation_loss,
                                "dice": dice,
                            },
                        },
                        out_dir / "best.pt",
                    )
            if step % 100 == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": checkpoint_config,
                        "step": step,
                        "history": history,
                        "partial": True,
                    },
                    out_dir / "last.pt",
                )
    total_steps = max_steps
    if best_step == 0 or final_checkpoint:
        torch.save(
            {
                "model": model.state_dict(),
                "config": checkpoint_config,
                "step": total_steps,
                "history": history,
                "selection": "final_no_validation" if not final_checkpoint else "final",
            },
            out_dir / "best.pt",
        )
    if best_step > 0:
        best_checkpoint = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(best_checkpoint["model"])
        model.to(dev)
    thresholds = select_instance_thresholds(model, val_paths, device=str(dev))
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
        "bootstrap_tiles": len(boot_train_paths),
        "synthetic_tiles": len(synthetic_paths),
        "pretrained": pretrained,
        "encoder_init": encoder_init,
        "instance_stats": str(stats_path),
        "inner_val_site": val_site,
        "inner_val_paths": [str(path) for path in val_paths],
        "selection": "final"
        if final_checkpoint
        else ("inner_site_validation" if best_step > 0 else "final_no_validation"),
        "best_step": best_step,
        "best_validation": {
            "score": best_score,
            "loss": best_loss,
            "dice": best_dice,
        },
        "first_loss": history[0]["loss"] if history else float("nan"),
        "last_loss": last_loss,
        "last_parts": {
            key: float(value.cpu()) if isinstance(value, torch.Tensor) else float(value)
            for key, value in last_parts.items()
        },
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
    from earthmark.frontier.evaluate_instance import greedy_match_instances
    from earthmark.frontier.instance_eval import _predict_maps, decode_instances, load_instance_tile

    maps: list[tuple[dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in tile_paths:
        tile = load_instance_tile(path)
        fg, dist, center, boundary = _predict_maps(model, tile["views"], device=device)
        ids = np.asarray(tile["instance_ids"])
        references = [
            ids == label
            for label in np.unique(ids)
            if int(label) > 0 and int((ids == label).sum()) > 0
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
                candidate = (
                    f1,
                    recall,
                    {
                        "fg": fg_threshold,
                        "peak": peak_threshold,
                        "min_distance": float(min_distance),
                    },
                )
                if candidate[:2] > best[:2]:
                    best = candidate
    return best[2]
