"""Fold-0 training loop for the high-resolution small-structure arm.

The shared trainer (``earthmark.frontier.instance_train``) is intentionally not
touched.  This module reuses its audited tile filtering and its polygon-balanced
patch dataset, but trains :class:`SmallStructureUNet` with a Dice/focal
foreground loss and peak-weighted center supervision.

Fold 0 is the Perry Mesa holdout (``perry_mesa_s1..s4``).  Every crop whose stem
starts with ``perry_mesa`` is removed from training, including bootstrap tiles,
so the site cluster is truly unseen.  Frozen sample crops are never trained on.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Final, override

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from earthmark.frontier.crop_audit import STATUS_EXISTING_LABELS, STATUS_VERIFIED, load_crop_audit
from earthmark.frontier.instance_data import InstancePatchDataset, instance_stats_digest
from earthmark.frontier.instance_train import filter_training_tiles
from earthmark.frontier.small_structure import (
    ARCH_NAME,
    DEFAULT_THRESHOLDS,
    build_small_structure_localizer,
    small_structure_loss,
)
from earthmark.model import resolve_device

FOLD0_HOLDOUT: Final[tuple[str, ...]] = (
    "perry_mesa_s1",
    "perry_mesa_s2",
    "perry_mesa_s3",
    "perry_mesa_s4",
)
SAMPLE_CROPS: Final[frozenset[str]] = frozenset({"circlestone", "cane_spring", "queen_valley"})
DEFAULT_INNER_VAL: Final[tuple[str, ...]] = ("tuzigoot",)


def _is_perry(stem: str) -> bool:
    return stem.startswith("perry_mesa")


def _forbidden(stem: str, exclude: set[str]) -> bool:
    return stem in SAMPLE_CROPS or stem in FOLD0_HOLDOUT or stem in exclude or _is_perry(stem)


def _synthetic_paths(synthetic_dir: Path, blocked: set[str]) -> list[Path]:
    """Return synthetic tiles whose source terrain is not a forbidden site.

    The synthetic builder draws real backgrounds from ``data_hires/derived``.
    A tile can therefore leak held-out Perry Mesa terrain even when its own
    filename (``synthetic_017``) says nothing about the source.  Read the
    manifest and filter by every path component of the source DEM.
    """
    manifest_path = synthetic_dir.parent / "instance_synthetic_manifest.json"
    if not manifest_path.is_file():
        return [
            path
            for path in sorted(synthetic_dir.glob("*.npz"))
            if not _forbidden(path.stem, blocked)
        ]
    records = json.loads(manifest_path.read_text(encoding="utf-8")).get("records", [])
    allowed: list[Path] = []
    for record in records:
        source = str(record.get("source", ""))
        if any(_forbidden(part, blocked) for part in Path(source).parts):
            continue
        path = synthetic_dir / str(record.get("tile", ""))
        if path.is_file():
            allowed.append(path)
    return sorted(set(allowed))


def collect_fold0_tiles(
    tile_dir: Path,
    *,
    root: Path | None = None,
    exclude: set[str] | None = None,
    include_bootstrap: bool = False,
    bootstrap_all: bool = False,
    bootstrap_dir: Path | None = None,
    statuses: dict[str, str] | None = None,
) -> tuple[list[Path], list[Path], dict[str, str]]:
    """Return (fit candidates, bootstrap, statuses) for a site-disjoint fold 0.

    Human/reviewed tiles must pass the crop audit.  Bootstrap tiles are only
    admitted when audited ``verified`` or ``existing_labels``; all Perry Mesa
    stems are dropped regardless of source.  ``bootstrap_all`` implies
    ``include_bootstrap`` and admits bootstrap tiles on unlabeled sites.
    """
    include_bootstrap = include_bootstrap or bootstrap_all
    blocked = set(exclude or ())
    if statuses is None:
        audit_root = root if root is not None else tile_dir.resolve().parents[4]
        statuses = load_crop_audit(audit_root)
    paths = [path for path in sorted(tile_dir.glob("*.npz")) if not _forbidden(path.stem, blocked)]
    if not paths:
        msg = f"no fold-0 training tiles in {tile_dir}"
        raise FileNotFoundError(msg)
    paths = filter_training_tiles(paths, statuses=statuses)

    bootstrap: list[Path] = []
    if include_bootstrap:
        boot_dir = bootstrap_dir or (tile_dir.parent / "bootstrap_tiles")
        if boot_dir.is_dir():
            if bootstrap_all:
                # AI/bootstrap labels on unlabeled sites: admit every audited or
                # not tile except Perry Mesa, samples, explicit excludes, and
                # stems already carrying human/reviewed targets.
                human_stems = {path.stem for path in paths}
                bootstrap = [
                    path
                    for path in sorted(boot_dir.glob("*.npz"))
                    if not _forbidden(path.stem, blocked) and path.stem not in human_stems
                ]
            else:
                eligible = {STATUS_VERIFIED, STATUS_EXISTING_LABELS}
                bootstrap = [
                    path
                    for path in sorted(boot_dir.glob("*.npz"))
                    if not _forbidden(path.stem, blocked) and statuses.get(path.stem) in eligible
                ]
    # A verified bootstrap tile can share a stem with a human/reviewed tile.
    # The human polygon tile is authoritative; never train on both copies.
    human_stems = {path.stem for path in paths}
    bootstrap = [path for path in bootstrap if path.stem not in human_stems]
    return paths, bootstrap, statuses


def _split_fit_val(
    paths: list[Path],
    *,
    inner_val_sites: tuple[str, ...],
) -> tuple[list[Path], list[Path]]:
    unique: dict[str, Path] = {}
    for path in paths:
        unique.setdefault(path.stem, path)
    paths = list(unique.values())
    val_stems = set(inner_val_sites)
    held_out_sites = sorted(stem for stem in val_stems if _forbidden(stem, set()))
    if held_out_sites:
        msg = f"inner validation sites include fold-0 holdout or frozen samples: {held_out_sites}"
        raise ValueError(msg)
    val_paths = [path for path in paths if path.stem in val_stems]
    fit_paths = [path for path in paths if path.stem not in val_stems]
    for role, role_paths in (("fit", fit_paths), ("validation", val_paths)):
        leaked = sorted(path.stem for path in role_paths if _forbidden(path.stem, set()))
        if leaked:
            msg = (
                f"fold-0 holdout or frozen-sample crops reached {role} paths: "
                f"{leaked}; refusing contaminated split"
            )
            raise ValueError(msg)
    missing = sorted(val_stems - {path.stem for path in val_paths})
    if missing:
        msg = f"inner validation sites missing from fold-0 tiles: {missing}"
        raise FileNotFoundError(msg)
    if not fit_paths:
        msg = "inner validation consumed every fold-0 training tile"
        raise ValueError(msg)
    return fit_paths, val_paths


class _DeterministicEvalDataset(InstancePatchDataset):
    """Deterministic, augmentation-free patches used for checkpoint selection.

    ``InstancePatchDataset.__getitem__`` applies random rotation, scale,
    photometric gain/bias, noise and band dropout.  Those transforms are fine
    for training but make the validation signal a fixed draw of random
    augmentations.  This subclass reuses the parent's tile loading and patch
    extraction with the same per-index seed, but never applies augmentation, so
    every validation pass scores identical inputs.
    """

    @override
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index)
        use_instance = bool(self.instances) and bool(index % 2)
        if use_instance:
            tile_index, label = self.instances[(index // 2) % len(self.instances)]
            tile = self.tiles[tile_index]
            views, fg, dist, center, boundary, _ = self._patch(tile, rng, label=label)
        else:
            tile = self.tiles[(index // 2) % len(self.tiles)]
            views, fg, dist, center, boundary, _ = self._patch(tile, rng)
        return {
            "image": torch.from_numpy(views[:10].astype(np.float32)),
            "fg": torch.from_numpy(fg[None].astype(np.float32)),
            "dist": torch.from_numpy(dist[None].astype(np.float32)),
            "center": torch.from_numpy(center[None].astype(np.float32)),
            "boundary": torch.from_numpy(boundary[None].astype(np.float32)),
        }


def _validation(
    model: torch.nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float, float]:
    """Return (1 - fg_dice@0.20, val_loss, fg_dice@0.20).

    The decoder threshold used by the frozen evaluation protocol is 0.20, so
    checkpoint selection uses that operating point rather than 0.5 (an
    under-confident model can have a perfect loss and zero Dice@0.5).
    """
    model.eval()
    total = 0.0
    intersection = 0.0
    denominator = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, dtype=torch.float32)
            fg = batch["fg"].to(device, dtype=torch.float32)
            output = model(image)
            loss, _ = small_structure_loss(
                output,
                fg,
                batch["dist"].to(device, dtype=torch.float32),
                batch["center"].to(device, dtype=torch.float32),
                batch["boundary"].to(device, dtype=torch.float32),
            )
            prediction = torch.sigmoid(output["fg"]) >= 0.20
            intersection += float((prediction & (fg >= 0.5)).sum())
            denominator += float(prediction.sum() + (fg >= 0.5).sum())
            total += float(loss)
            batches += 1
    model.train()
    if batches == 0:
        return (float("inf"), float("inf"), 0.0)
    dice = 2.0 * intersection / denominator if denominator else 0.0
    loss = total / batches
    return (1.0 - dice, loss, dice)


def select_thresholds(
    model: torch.nn.Module,
    tile_paths: list[Path],
    *,
    device: str | None,
    grid: dict[str, list[float]] | None = None,
) -> dict[str, float]:
    """Pick decoder thresholds on inner-validation tiles only (never Perry Mesa)."""
    from earthmark.frontier.evaluate_instance import greedy_match_instances
    from earthmark.frontier.instance_eval import _predict_maps, decode_instances, load_instance_tile

    grid = grid or {
        "fg": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45],
        "peak": [0.1, 0.15, 0.2, 0.3],
        "min_distance": [2.0, 3.0, 5.0],
    }
    maps: list[tuple[dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in tile_paths:
        tile = load_instance_tile(path)
        fg, dist, center, boundary = _predict_maps(model, tile["views"], device=device)
        ids = np.asarray(tile["instance_ids"])
        references = [
            ids == int(label)
            for label in np.unique(ids)
            if int(label) > 0 and int((ids == label).sum()) > 0
        ]
        maps.append(({"fg": fg, "dist": dist, "center": center, "boundary": boundary}, references))
    best: tuple[float, float, dict[str, float]] | None = None
    for fg_threshold in grid["fg"]:
        for peak_threshold in grid["peak"]:
            for min_distance in grid["min_distance"]:
                tp = fp = fn = 0
                for decoded, references in maps:
                    instances = decode_instances(
                        decoded["fg"],
                        decoded["dist"],
                        decoded["center"],
                        decoded["boundary"],
                        fg_threshold=fg_threshold,
                        peak_threshold=peak_threshold,
                        min_distance=round(min_distance),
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
                        "fg": float(fg_threshold),
                        "peak": float(peak_threshold),
                        "min_distance": float(min_distance),
                    },
                )
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
    return best[2] if best is not None else dict(DEFAULT_THRESHOLDS)


def select_ensemble_thresholds(
    model: torch.nn.Module,
    tile_paths: list[Path],
    *,
    device: str | None,
    grid: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Select the two-scale ensemble decoder on inner-validation tiles only.

    The grid is intentionally small: it must finish after every training run
    without touching the fold-0 holdout.  Selection maximises instance F1 at
    IoU 0.30, then recall, so a config that only adds duplicate candidates does
    not win.
    """
    from earthmark.frontier.evaluate_instance import greedy_match_instances
    from earthmark.frontier.instance_eval import (
        _predict_scale_maps,
        decode_ensemble,
        load_instance_tile,
    )

    maps: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], list[np.ndarray]]] = []
    for path in tile_paths:
        tile = load_instance_tile(path)
        fine, coarse = _predict_scale_maps(model, tile["views"], device=device)
        ids = np.asarray(tile["instance_ids"])
        references = [
            ids == int(label)
            for label in np.unique(ids)
            if int(label) > 0 and int((ids == label).sum()) > 0
        ]
        maps.append((fine, coarse, references))
    if not maps:
        return dict(DEFAULT_THRESHOLDS)

    grid = grid or {
        "fg": [0.15, 0.2, 0.25, 0.3, 0.35],
        "peak": [0.1, 0.15],
        "min_distance": [2.0, 3.0],
        "min_area_px": [36, 64],
        "max_area_px": [None, 8000],
        "nms_iou": [0.7, 0.5],
    }
    best: tuple[float, float, dict[str, Any]] | None = None
    for fg_threshold in grid["fg"]:
        for peak_threshold in grid["peak"]:
            for min_distance in grid["min_distance"]:
                for min_area_px in grid["min_area_px"]:
                    for max_area_px in grid["max_area_px"]:
                        for nms_iou in grid["nms_iou"]:
                            tp = fp = fn = 0
                            for fine, coarse, references in maps:
                                instances = decode_ensemble(
                                    fine,
                                    coarse,
                                    fg_threshold=float(fg_threshold),
                                    peak_threshold=float(peak_threshold),
                                    min_distance=round(float(min_distance)),
                                    min_area_px=int(min_area_px),
                                    max_area_px=max_area_px,
                                    nms_iou=nms_iou,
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
                                    "decoder": "ensemble",
                                    "fg": float(fg_threshold),
                                    "peak": float(peak_threshold),
                                    "min_distance": float(min_distance),
                                    "min_area_px": int(min_area_px),
                                    "max_area_px": max_area_px,
                                    "nms_iou": nms_iou,
                                    "selection": {
                                        "f1": f1,
                                        "precision": precision,
                                        "recall": recall,
                                        "tiles": [path.stem for path in tile_paths],
                                    },
                                },
                            )
                            if best is None or candidate[:2] > best[:2]:
                                best = candidate
    return best[2] if best is not None else dict(DEFAULT_THRESHOLDS)


def _negative_foreground(
    model: torch.nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    """Mean foreground probability on all-zero control patches."""
    model.eval()
    total = 0.0
    pixels = 0
    with torch.no_grad():
        for batch_data in loader:
            image = batch_data["image"].to(device, dtype=torch.float32)
            output = model(image)
            probability = torch.sigmoid(output["fg"])
            total += float(probability.sum())
            pixels += int(probability.numel())
    model.train()
    return total / max(pixels, 1)


def _site_iou(
    model: torch.nn.Module,
    tile_paths: list[Path],
    *,
    root: Path,
    device: torch.device,
    threshold: float = 0.20,
) -> float:
    """Mean site-bbox IoU on labeled inner-validation tiles."""
    from earthmark.frontier.crops import crop_meta, geometry_mask
    from earthmark.frontier.evaluate_instance import box_iou
    from earthmark.frontier.instance_eval import load_instance_tile, predict_site_bbox

    labels_paths = (
        root / "data_hires/labels/human.gpkg",
        root / "data_hires/labels/reviewed_labels.gpkg",
    )
    frames = [
        gpd.read_file(path, layer="features", engine="pyogrio")
        for path in labels_paths
        if path.is_file()
    ]
    if not frames:
        return 0.0
    labels = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    labels = labels.loc[labels.to_crs(26912).area >= 5.0].copy()
    labels = labels.drop_duplicates(subset=["feature_id"])
    model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for path in tile_paths:
            crop = path.stem
            group = gpd.GeoDataFrame(labels[labels["crop"].astype(str) == crop])
            if group.empty:
                continue
            tile = load_instance_tile(path)
            views = np.asarray(tile["views"], dtype=np.float32)
            meta = crop_meta(root, crop)
            size = views.shape[-1]
            union = np.zeros((size, size), dtype=bool)
            for _, row in group.iterrows():
                union |= geometry_mask(row.geometry, meta, size=size) > 0
            ys, xs = np.where(union)
            if len(xs) == 0:
                continue
            reference = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            predicted = predict_site_bbox(model, views, device=str(device), threshold=threshold)
            scores.append(box_iou(predicted, reference) if predicted is not None else 0.0)
    model.train()
    return float(np.mean(scores)) if scores else 0.0


def train_small_structure_fold0(
    *,
    tile_dir: Path,
    out_dir: Path,
    run_id: str = "ss1",
    max_steps: int = 3000,
    batch: int = 4,
    lr: float = 3e-4,
    encoder_lr_scale: float = 0.35,
    weight_decay: float = 0.01,
    seed: int = 42,
    device: str | None = None,
    pretrained: bool = True,
    exclude: set[str] | None = None,
    include_bootstrap: bool = False,
    bootstrap_all: bool = False,
    extra_bootstrap: list[Path] | None = None,
    diagnostic_leak: bool = False,
    pseudo_dir: Path | None = None,
    include_synthetic: bool = False,
    real_repeat: int = 1,
    freeze_stages: int = 0,
    inner_val_sites: tuple[str, ...] = DEFAULT_INNER_VAL,
    patch: int = 256,
    eval_every: int = 100,
    resume: Path | None = None,
    separate_fg: bool = False,
    negative_dir: Path | None = None,
    negative_val_dir: Path | None = None,
    negative_repeat: int = 1,
    negative_weight: float = 2.0,
    site_select: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    dev = resolve_device(device)

    paths, bootstrap, _statuses = collect_fold0_tiles(
        tile_dir,
        exclude=exclude,
        include_bootstrap=include_bootstrap,
        bootstrap_all=bootstrap_all,
    )
    blocked = set(exclude or ())
    extra_paths = list(extra_bootstrap or ())
    missing_extra = [path for path in extra_paths if not path.is_file()]
    if missing_extra:
        msg = f"extra_bootstrap paths do not exist: {missing_extra}"
        raise FileNotFoundError(msg)
    leaked_extra = [path for path in extra_paths if _forbidden(path.stem, blocked)]
    if leaked_extra and not diagnostic_leak:
        msg = (
            "extra_bootstrap adds fold-0 holdout or frozen-sample tiles "
            f"({[path.stem for path in leaked_extra]}); pass diagnostic_leak=True "
            "only for a labelled leakage diagnostic"
        )
        raise ValueError(msg)
    bootstrap += extra_paths
    leak_tiles = sorted({path.stem for path in bootstrap if _forbidden(path.stem, blocked)})
    if diagnostic_leak:
        (out_dir / "DIAGNOSTIC_LEAK.json").write_text(
            json.dumps(
                {
                    "diagnostic_leak": True,
                    "leaked_tiles": leak_tiles,
                    "note": "fold-0 Perry Mesa diagnostic; never a result",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    extra: list[Path] = []
    if pseudo_dir is not None and pseudo_dir.is_dir():
        known = {path.stem for path in paths}
        extra = [
            path
            for path in sorted(pseudo_dir.glob("*.npz"))
            if not _forbidden(path.stem, blocked) and path.stem not in known
        ]
    # Only the explicit, labelled diagnostic may reach fold-0 holdout tiles.
    # Keep them out of the strict split and append them afterwards so the
    # fail-closed _split_fit_val invariant still applies to everything else.
    diagnostic_paths = list(leaked_extra) if diagnostic_leak else []
    split_bootstrap = [path for path in bootstrap if path not in diagnostic_paths]
    training_paths = paths + extra + split_bootstrap
    run_root = out_dir.resolve().parent
    training_from_run_dir = [
        path for path in training_paths + diagnostic_paths if run_root in path.resolve().parents
    ]
    if training_from_run_dir:
        msg = (
            "training tiles resolve inside the run directory (evaluation "
            f"artifacts must never be training data): {training_from_run_dir}"
        )
        raise ValueError(msg)
    fit_paths, val_paths = _split_fit_val(training_paths, inner_val_sites=inner_val_sites)
    if diagnostic_paths:
        val_stems = set(inner_val_sites)
        conflict = [path for path in diagnostic_paths if path.stem in val_stems]
        if conflict:
            msg = (
                "diagnostic leak tiles collide with inner validation sites: "
                f"{[path.stem for path in conflict]}"
            )
            raise ValueError(msg)
        fit_paths += diagnostic_paths
    negative_paths: list[Path] = []
    if negative_dir is not None:
        if not negative_dir.is_dir():
            msg = f"negative tile directory missing: {negative_dir}"
            raise FileNotFoundError(msg)
        negative_paths = sorted(negative_dir.glob("*.npz"))
        if not negative_paths:
            msg = f"no negative tiles in {negative_dir}"
            raise FileNotFoundError(msg)
        negative_forbidden = [path for path in negative_paths if _forbidden(path.stem, blocked)]
        if negative_forbidden:
            msg = f"negative tiles collide with forbidden crops: {negative_forbidden}"
            raise ValueError(msg)
        fit_paths += negative_paths * max(1, int(negative_repeat))

    negative_val_paths: list[Path] = []
    if negative_val_dir is not None:
        if not negative_val_dir.is_dir():
            msg = f"negative validation directory missing: {negative_val_dir}"
            raise FileNotFoundError(msg)
        negative_val_paths = sorted(negative_val_dir.glob("*.npz"))
        if not negative_val_paths:
            msg = f"no negative validation tiles in {negative_val_dir}"
            raise FileNotFoundError(msg)

    synthetic: list[Path] = []
    if include_synthetic:
        synthetic_dir = tile_dir.parent / "instance_synthetic"
        synthetic = _synthetic_paths(synthetic_dir, blocked)
        if not synthetic:
            msg = f"no clean synthetic instance tiles in {synthetic_dir}"
            raise FileNotFoundError(msg)
        fit_paths = fit_paths * max(int(real_repeat), 1) + synthetic

    fit_stems = sorted({path.stem for path in fit_paths})
    if set(fit_stems) & set(inner_val_sites):
        leaked = sorted(set(fit_stems) & set(inner_val_sites))
        msg = f"inner validation sites leaked into fit paths: {leaked}"
        raise ValueError(msg)
    fit_dataset = InstancePatchDataset(
        fit_paths, patch=patch, length=8192, seed=seed, separate_fg=separate_fg
    )
    train_loader = DataLoader(fit_dataset, batch_size=batch, shuffle=True, num_workers=0)
    val_dataset = _DeterministicEvalDataset(val_paths, patch=patch, length=160, seed=seed + 1)
    val_loader = DataLoader(val_dataset, batch_size=batch, shuffle=False, num_workers=0)
    negative_val_loader = (
        DataLoader(
            _DeterministicEvalDataset(negative_val_paths, patch=patch, length=64, seed=seed + 2),
            batch_size=batch,
            shuffle=False,
            num_workers=0,
        )
        if negative_val_paths
        else None
    )

    model = build_small_structure_localizer(pretrained=pretrained).to(dev)
    if freeze_stages > 0:
        for index in range(min(freeze_stages, 4)):
            for parameter in getattr(model.encoder, f"stages_{index}").parameters():
                parameter.requires_grad_(requires_grad=False)
    start_step = 0
    if resume is not None and resume.is_file():
        checkpoint = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint.get("step", 0))

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    encoder_ids = {id(parameter) for parameter in model.encoder.parameters()}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr * encoder_lr_scale},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    warmup = 100
    total = max_steps

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(total - warmup, 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    stats_path = tile_dir.parent / "instance_stats.json"
    stats_payload = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    )
    config = {
        "arch": ARCH_NAME,
        "in_channels": 10,
        "hr_channels": 40,
        "pretrained": pretrained,
        "run_id": run_id,
        "fold": 0,
        "holdout": list(FOLD0_HOLDOUT),
        "inner_val_sites": list(inner_val_sites),
        "tiles": fit_stems,
        "all_candidate_tiles": sorted({path.stem for path in paths}),
        "pseudo_tiles": [path.stem for path in extra],
        "bootstrap_tiles": [path.stem for path in bootstrap],
        "diagnostic_leak": bool(diagnostic_leak),
        "diagnostic_leak_tiles": leak_tiles,
        "synthetic_tiles": len(synthetic),
        "synthetic_tile_names": [path.stem for path in synthetic],
        "negative_tiles": sorted({path.stem for path in negative_paths}),
        "negative_val_tiles": sorted({path.stem for path in negative_val_paths}),
        "negative_repeat": max(1, int(negative_repeat)),
        "negative_weight": float(negative_weight),
        "site_select": bool(site_select),
        "real_repeat": max(int(real_repeat), 1),
        "freeze_stages": int(freeze_stages),
        "instance_stats": str(stats_path),
        "instance_stats_digest": (instance_stats_digest(stats_payload) if stats_payload else ""),
        "gsd_m": 0.25,
        "patch": patch,
        "exclude": sorted(exclude or ()),
    }

    history: list[dict[str, float]] = []
    best_score = float("inf")
    best_step = 0
    best_loss = float("inf")
    best_dice = 0.0
    iterator = iter(train_loader)
    last_parts: dict[str, float] = {}
    started = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step + 1, total + 1):
        try:
            batch_data = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch_data = next(iterator)
        image = batch_data["image"].to(dev, dtype=torch.float32)
        fg = batch_data["fg"].to(dev, dtype=torch.float32)
        dist = batch_data["dist"].to(dev, dtype=torch.float32)
        center = batch_data["center"].to(dev, dtype=torch.float32)
        boundary = batch_data["boundary"].to(dev, dtype=torch.float32)
        output = model(image)
        loss, parts = small_structure_loss(output, fg, dist, center, boundary)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_parts = {key: float(value.cpu()) for key, value in parts.items()}

        if dev.type == "mps" and step % 200 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()

        if step % 25 == 0 or step == 1:
            value = float(loss.detach().cpu())
            history.append({"step": float(step), "loss": value})
            print(  # ruff: ignore[print]
                f"step={step} loss={value:.4f} fg={last_parts['fg']:.4f} "
                f"center={last_parts['center']:.4f} dist={last_parts['dist']:.4f} "
                f"boundary={last_parts['boundary']:.4f}",
                flush=True,
            )

        if step % eval_every == 0:
            score, val_loss, dice = _validation(model, val_loader, dev)
            negative_fg = (
                _negative_foreground(model, negative_val_loader, dev)
                if negative_val_loader is not None
                else 0.0
            )
            site_iou = (
                _site_iou(
                    model,
                    val_paths,
                    root=tile_dir.resolve().parents[4],
                    device=dev,
                )
                if site_select
                else None
            )
            selection_score = ((1.0 - float(site_iou)) if site_iou is not None else score) + float(
                negative_weight
            ) * negative_fg
            print(  # ruff: ignore[print]
                f"validation step={step} loss={val_loss:.4f} dice={dice:.4f} "
                f"score={score:.4f} site_iou={site_iou if site_iou is not None else -1:.4f} "
                f"neg_fg={negative_fg:.4f} selection={selection_score:.4f} "
                f"best={best_score:.4f}",
                flush=True,
            )
            if selection_score < best_score:
                best_score = selection_score
                best_step = step
                best_loss = val_loss
                best_dice = dice
                torch.save(
                    {
                        "arch": ARCH_NAME,
                        "model": model.state_dict(),
                        "config": config,
                        "step": step,
                        "history": history,
                        "selection": "inner_site_validation_plus_negative_fg",
                        "validation": {
                            "score": score,
                            "loss": val_loss,
                            "dice": dice,
                            "negative_fg": negative_fg,
                            "site_iou": site_iou,
                            "selection_score": selection_score,
                            "sites": list(inner_val_sites),
                            "negative_sites": [path.stem for path in negative_val_paths],
                        },
                    },
                    out_dir / "best.pt",
                )
            if step % 500 == 0 and step < total:
                payload = {
                    "arch": ARCH_NAME,
                    "model": model.state_dict(),
                    "config": config,
                    "step": step,
                    "history": history,
                    "partial": True,
                }
                torch.save(payload, out_dir / "last.pt")
                torch.save(payload, out_dir / f"step_{step:04d}.pt")

    final_payload = {
        "arch": ARCH_NAME,
        "model": model.state_dict(),
        "config": config,
        "step": total,
        "history": history,
        "selection": "final",
    }
    torch.save(final_payload, out_dir / "final.pt")
    if best_step == 0:
        torch.save(final_payload, out_dir / "best.pt")
    else:
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev)["model"])
        model.to(dev)

    thresholds = select_thresholds(model, val_paths, device=str(dev))
    (out_dir / "instance_thresholds.json").write_text(
        json.dumps(thresholds, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metrics = {
        "run_id": run_id,
        "arch": ARCH_NAME,
        "device": str(dev),
        "steps": total,
        "pretrained": pretrained,
        "fold": 0,
        "holdout": list(FOLD0_HOLDOUT),
        "fit_tiles": fit_stems,
        "all_candidate_tiles": sorted({path.stem for path in paths}),
        "pseudo_tiles": [path.stem for path in extra],
        "bootstrap_tiles": [path.stem for path in bootstrap],
        "diagnostic_leak": bool(diagnostic_leak),
        "diagnostic_leak_tiles": leak_tiles,
        "synthetic_tiles": len(synthetic),
        "synthetic_tile_names": [path.stem for path in synthetic],
        "negative_tiles": sorted({path.stem for path in negative_paths}),
        "negative_val_tiles": sorted({path.stem for path in negative_val_paths}),
        "negative_repeat": max(1, int(negative_repeat)),
        "negative_weight": float(negative_weight),
        "site_select": bool(site_select),
        "real_repeat": max(int(real_repeat), 1),
        "freeze_stages": int(freeze_stages),
        "inner_val_sites": list(inner_val_sites),
        "inner_val_paths": [str(path) for path in val_paths],
        "fit_instances": len(fit_dataset.instances),
        "params": int(sum(p.numel() for p in model.parameters())),
        "selection": "inner_site_validation" if best_step else "final_no_validation",
        "best_step": best_step,
        "best_validation": {
            "score": best_score,
            "loss": best_loss,
            "dice": best_dice,
        },
        "thresholds": thresholds,
        "checkpoint": str(out_dir / "best.pt"),
        "final_checkpoint": str(out_dir / "final.pt"),
        "elapsed_s": time.time() - started,
        "separate_fg": bool(separate_fg),
        "last_parts": last_parts,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics
