"""Fixed-GSD instance targets for the Arizona specialist detector.

The legacy binary masks collapse touching rooms into one connected component.
These tiles retain per-polygon distance and boundary targets so a multi-head
localizer can separate adjacent structures without new labels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final, cast, override

import cv2
import geopandas as gpd
import numpy as np
import torch
from scipy import ndimage as ndi
from shapely.ops import unary_union
from shapely.validation import make_valid
from torch.utils.data import Dataset

from earthmark.frontier.crop_audit import (
    STATUS_EXISTING_LABELS,
    STATUS_VERIFIED,
    CropAuditError,
    load_crop_audit,
)
from earthmark.frontier.crops import (
    build_bounds_views,
    build_crop_views,
    build_naip_bands,
    crop_meta,
    geometry_mask,
    geometry_mask_bounds,
    projected_bounds,
)
from earthmark.frontier.views import VIEW_NAMES

INSTANCE_GSD_M: Final[float] = 0.25
INSTANCE_PATCH: Final[int] = 256
INSTANCE_MARGIN_M: Final[float] = 28.0
INSTANCE_STATS_NAME: Final[str] = "instance_stats.json"
SAMPLE_PATH: Final[Path] = Path("data_hires/labels/sample_frozen.gpkg")
HUMAN_PATH: Final[Path] = Path("data_hires/labels/human.gpkg")
BOOTSTRAP_PATH: Final[Path] = Path("data_hires/labels/ai_bootstrap.gpkg")
SAMPLE_CROPS: Final[frozenset[str]] = frozenset({"circlestone", "cane_spring", "queen_valley"})


def apply_instance_stats(views: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Map ten view bands through fixed training percentiles."""
    low = np.asarray(stats["low"], dtype=np.float32)[:, None, None]
    high = np.asarray(stats["high"], dtype=np.float32)[:, None, None]
    span = np.maximum(high - low, 1e-6)
    return np.clip((np.asarray(views, dtype=np.float32) - low) / span, 0.0, 1.0)


def instance_stats_digest(stats: dict[str, Any]) -> str:
    """Stable digest of the per-band low/high normalization values."""
    payload = json.dumps(
        {"low": list(stats.get("low", [])), "high": list(stats.get("high", []))},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_instance_stats(
    paths: list[Path], *, low: float = 2.0, high: float = 98.0
) -> dict[str, Any]:
    """Compute per-band low/high percentiles from normalized native tiles."""
    if not paths:
        msg = "no instance tiles for normalization statistics"
        raise ValueError(msg)
    bands: list[list[np.ndarray]] = [[] for _ in range(10)]
    for path in paths:
        with np.load(path) as data:
            views = np.asarray(data["views"], dtype=np.float32)
        if views.shape[0] != 10:
            msg = f"expected 10 view bands in {path}, got {views.shape[0]}"
            raise ValueError(msg)
        for index in range(10):
            bands[index].append(views[index].ravel())
    lows = [float(np.percentile(np.concatenate(values), low)) for values in bands]
    highs = [float(np.percentile(np.concatenate(values), high)) for values in bands]
    payload = {"low": lows, "high": highs}
    return {
        **payload,
        "percentiles": [low, high],
        "tiles": [str(p) for p in paths],
        "digest": instance_stats_digest(payload),
    }


def _targets(
    frame: gpd.GeoDataFrame,
    *,
    size: int,
    mask_for: Any,
) -> dict[str, np.ndarray]:
    foreground = np.zeros((size, size), dtype=np.uint8)
    distance = np.zeros((size, size), dtype=np.float32)
    boundary = np.zeros((size, size), dtype=np.uint8)
    center = np.zeros((size, size), dtype=np.float32)
    instance_ids = np.zeros((size, size), dtype=np.int32)
    grid_y, grid_x = np.ogrid[:size, :size]
    projected = frame
    crs = frame.crs
    if crs is not None and crs.to_epsg() != 26912:  # ty: ignore[redundant-condition-strict] -- CRS may be unset on raw frames
        projected = frame.to_crs(26912)
    ordered = frame.assign(_area=np.asarray(projected.area)).sort_values("_area", ascending=False)
    for index, row in ordered.iterrows():
        mask = mask_for(row.geometry)
        if not mask.any():
            continue
        foreground |= mask
        instance_id = cast("int", index) + 1
        instance_ids[mask > 0] = instance_id
        edt = np.asarray(ndi.distance_transform_edt(mask > 0), dtype=np.float32)
        peak = float(edt.max())
        if peak > 0:
            distance = np.maximum(distance, edt / peak)
        ys, xs = np.where(mask > 0)
        center_y, center_x = float(ys.mean()), float(xs.mean())
        score = edt[ys, xs] - 0.01 * np.hypot(ys - center_y, xs - center_x)
        peak_y, peak_x = int(ys[int(score.argmax())]), int(xs[int(score.argmax())])
        sigma = float(np.clip(0.18 * np.sqrt(float(mask.sum())), 1.5, 8.0))
        gaussian = np.exp(
            -((grid_y - peak_y) ** 2 + (grid_x - peak_x) ** 2) / (2.0 * sigma * sigma)
        ).astype(np.float32)
        center = np.maximum(center, gaussian * (mask > 0))
        center[peak_y, peak_x] = 1.0
        edge = (mask > 0) & ~ndi.binary_erosion(mask > 0, iterations=2)
        boundary[edge] = 1
    return {
        "fg": foreground.astype(np.float32),
        "dist": distance,
        "center": center,
        "boundary": boundary.astype(np.float32),
        "instance_ids": instance_ids,
    }


def _sample_bounds(
    frame: gpd.GeoDataFrame,
    *,
    margin_m: float = INSTANCE_MARGIN_M,
) -> tuple[float, float, float, float]:
    geoms = [make_valid(geometry) for geometry in frame.geometry]
    merged = unary_union(geoms)
    west, south, east, north = (float(value) for value in merged.bounds)
    center_x, center_y = (west + east) / 2.0, (south + north) / 2.0
    half = max(east - west, north - south) / 2.0 + margin_m
    return (center_x - half, center_y - half, center_x + half, center_y + half)


def build_arizona_instance_tiles(
    *,
    root: Path,
    out_dir: Path,
    samples_dir: Path,
    labels_path: Path | None = None,
    include_samples: bool = True,
    allow_unverified: bool = False,
    min_area_m2: float = 5.0,
) -> dict[str, Any]:
    labels_rel = labels_path or HUMAN_PATH
    if not (root / labels_rel).is_file():
        msg = f"Arizona labels missing: {labels_rel}"
        raise FileNotFoundError(msg)
    human = gpd.read_file(root / labels_rel, layer="features", engine="pyogrio")
    human = human[human.geometry.geom_type.isin({"Polygon", "MultiPolygon"})].copy()
    all_crops = sorted(str(crop) for crop in np.unique(np.asarray(human["crop"])))
    statuses = load_crop_audit(root)
    rejected = {
        crop: statuses.get(crop, "missing")
        for crop in all_crops
        if statuses.get(crop) not in {STATUS_VERIFIED, STATUS_EXISTING_LABELS}
    }
    if rejected and not allow_unverified:
        detail = ", ".join(f"{crop}={status}" for crop, status in sorted(rejected.items()))
        msg = f"crop audit rejects human positive crops: {detail}"
        raise CropAuditError(msg)
    human_area = human.to_crs(26912).area
    human_filtered = human.loc[human_area >= float(min_area_m2)].copy()
    records: list[dict[str, Any]] = []
    for crop_name in all_crops:
        group = human_filtered[human_filtered["crop"].astype(str) == crop_name]
        meta = crop_meta(root, crop_name)
        if not meta:
            msg = f"annotation metadata missing for {crop_name}"
            raise FileNotFoundError(msg)
        bounds = projected_bounds(meta)
        width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
        size = max(64, round(width / INSTANCE_GSD_M))
        terrain, view_meta = build_crop_views(root, crop_name, out_px=size, fast=False)
        views = np.concatenate(
            [terrain[:6], build_naip_bands(root, crop_name, bounds, size=size)], axis=0
        )
        targets = _targets(
            cast("gpd.GeoDataFrame", group.reset_index(drop=True)),
            size=size,
            mask_for=lambda geometry, m=meta, n=size: geometry_mask(geometry, m, size=n),
        )
        out = out_dir / f"{crop_name}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        records.append(
            {
                "crop": crop_name,
                "path": str(out),
                "shape": [size, size],
                "mpp": round(width / size, 5),
                "features": len(group),
                "positive_px": int(targets["fg"].sum()),
                "source": view_meta["source"],
            }
        )

    stats_path = out_dir.parent / INSTANCE_STATS_NAME
    stats = compute_instance_stats([Path(row["path"]) for row in records])
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for row in records:
        tile_path = Path(row["path"])
        with np.load(tile_path) as data:
            payload = {key: data[key] for key in data.files}
        payload["views"] = apply_instance_stats(payload["views"], stats)
        np.savez_compressed(tile_path, **payload)

    samples: list[dict[str, Any]] = []
    sample_path = root / SAMPLE_PATH
    if include_samples and sample_path.is_file():
        sample = gpd.read_file(sample_path, layer="features", engine="pyogrio")
        projected_sample = sample.to_crs(26912)
        for crop, group in sample.groupby("site_id"):
            crop_name = str(crop)
            projected_group = projected_sample[projected_sample["site_id"] == crop]
            bounds = _sample_bounds(projected_group)
            width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
            size = max(64, round(width / INSTANCE_GSD_M))
            terrain, view_meta = build_bounds_views(
                root, crop_name, bounds, out_px=size, fast=False
            )
            views = np.concatenate(
                [terrain[:6], build_naip_bands(root, crop_name, bounds, size=size)], axis=0
            )
            views = apply_instance_stats(views, stats)
            targets = _targets(
                cast("gpd.GeoDataFrame", group.reset_index(drop=True)),
                size=size,
                mask_for=lambda geometry, b=bounds, n=size: geometry_mask_bounds(
                    geometry, b, size=n
                ),
            )
            out = samples_dir / f"{crop_name}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out,
                views=views.astype(np.float32),
                fg=targets["fg"],
                dist=targets["dist"],
                center=targets["center"],
                boundary=targets["boundary"],
                instance_ids=targets["instance_ids"],
            )
            samples.append(
                {
                    "crop": crop_name,
                    "path": str(out),
                    "shape": [size, size],
                    "mpp": round(width / size, 5),
                    "features": len(group),
                    "positive_px": int(targets["fg"].sum()),
                    "bounds": list(bounds),
                    "source": view_meta["source"],
                }
            )
    summary = {
        "protocol": "fixed-gsd-instance",
        "gsd_m": INSTANCE_GSD_M,
        "min_area_m2": float(min_area_m2),
        "views": list(VIEW_NAMES),
        "stats": str(stats_path),
        "stats_digest": stats.get("digest", instance_stats_digest(stats)),
        "tiles": records,
        "samples": samples,
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / "instance_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_bootstrap_instance_tiles(
    *,
    root: Path,
    out_dir: Path,
    min_area_m2: float = 5.0,
) -> dict[str, Any]:
    """Build fixed-GSD tiles from audit-verified AI-bootstrap positives only.

    Zero human/sample leak and no auto-generated empty "negative" pueblos.
    """
    human_path = root / HUMAN_PATH
    bootstrap_path = root / BOOTSTRAP_PATH
    if not human_path.is_file():
        raise FileNotFoundError(human_path)
    if not bootstrap_path.is_file():
        raise FileNotFoundError(bootstrap_path)

    human = gpd.read_file(human_path, layer="features", engine="pyogrio")
    forbidden = set(SAMPLE_CROPS) | {str(crop) for crop in human["crop"].unique()}

    bootstrap = gpd.read_file(bootstrap_path, layer="features", engine="pyogrio")
    boot_crops = {str(crop) for crop in bootstrap["crop"].unique()} if len(bootstrap) else set()
    overlap = sorted(boot_crops & forbidden)
    if overlap:
        msg = f"Bootstrap labels overlap forbidden human/sample crops: {overlap}"
        raise ValueError(msg)

    boot_area = bootstrap.to_crs(26912).area if len(bootstrap) else gpd.GeoSeries(dtype=float)
    bootstrap_filtered = (
        bootstrap.loc[boot_area >= float(min_area_m2)].copy() if len(bootstrap) else bootstrap
    )
    statuses = load_crop_audit(root)
    rejected_boot = {
        crop: statuses.get(crop, "missing")
        for crop in boot_crops
        if statuses.get(crop) != STATUS_VERIFIED
    }
    if rejected_boot:
        detail = ", ".join(f"{crop}={status}" for crop, status in sorted(rejected_boot.items()))
        msg = f"crop audit rejects bootstrap positive crops: {detail}"
        raise CropAuditError(msg)
    # Never synthesize empty-mask "negative" tiles for named pueblos: only emit
    # a tile when that verified crop actually has bootstrap polygons.
    stats_path = out_dir.parent / INSTANCE_STATS_NAME
    stats: dict[str, Any] | None = None
    target_crops = sorted(boot_crops)
    records: list[dict[str, Any]] = []
    empty_positives: list[str] = []
    for crop_name in target_crops:
        if crop_name in forbidden:
            continue
        group = bootstrap_filtered[bootstrap_filtered["crop"].astype(str) == crop_name]
        if group.empty:
            empty_positives.append(crop_name)
            continue
        if stats is None:
            # Load normalization lazily: an all-empty bootstrap must not
            # require the human-tile stats file.
            if not stats_path.is_file():
                msg = f"fixed instance stats missing: {stats_path}"
                raise FileNotFoundError(msg)
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        meta = crop_meta(root, crop_name)
        if not meta:
            continue
        bounds = projected_bounds(meta)
        width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
        size = max(64, round(width / INSTANCE_GSD_M))
        terrain, view_meta = build_crop_views(root, crop_name, out_px=size, fast=False)
        views = np.concatenate(
            [terrain[:6], build_naip_bands(root, crop_name, bounds, size=size)], axis=0
        )
        views = apply_instance_stats(views, stats)
        targets = _targets(
            cast("gpd.GeoDataFrame", group.reset_index(drop=True)),
            size=size,
            mask_for=lambda geometry, m=meta, n=size: geometry_mask(geometry, m, size=n),
        )
        out = out_dir / f"{crop_name}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        records.append(
            {
                "crop": crop_name,
                "path": str(out),
                "shape": [size, size],
                "mpp": round(width / size, 5),
                "features": len(group),
                "positive_px": int(targets["fg"].sum()),
                "source": view_meta["source"],
            }
        )
    summary = {
        "protocol": "fixed-gsd-bootstrap",
        "gsd_m": INSTANCE_GSD_M,
        "min_area_m2": float(min_area_m2),
        "forbidden_overlap": [],
        "empty_positives_skipped": sorted(empty_positives),
        "stats": str(stats_path) if stats is not None else "",
        "stats_digest": instance_stats_digest(stats) if stats is not None else "",
        "tiles": records,
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / "bootstrap_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_reviewed_instance_tiles(
    *,
    root: Path,
    out_dir: Path,
    labels_path: Path | None = None,
    stats_path: Path | None = None,
    min_area_m2: float = 5.0,
) -> dict[str, Any]:
    """Build native-resolution tiles from reviewed polygons without touching the human manifest."""
    reviewed_rel = labels_path or Path("data_hires/labels/reviewed_labels.gpkg")
    reviewed_path = root / reviewed_rel
    if not reviewed_path.is_file():
        raise FileNotFoundError(reviewed_path)
    stats_file = stats_path or (root / "data/frontier/raw/arizona" / INSTANCE_STATS_NAME)
    if not stats_file.is_file():
        raise FileNotFoundError(stats_file)
    stats = json.loads(stats_file.read_text(encoding="utf-8"))
    frame = gpd.read_file(reviewed_path, layer="features", engine="pyogrio")
    frame = frame[frame.geometry.geom_type.isin({"Polygon", "MultiPolygon"})].copy()
    frame = frame.loc[frame.to_crs(26912).area >= float(min_area_m2)]
    records: list[dict[str, Any]] = []
    for crop_name, group in frame.groupby("crop"):
        crop = str(crop_name)
        meta = crop_meta(root, crop)
        if not meta:
            continue
        bounds = projected_bounds(meta)
        width = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
        size = max(64, round(width / INSTANCE_GSD_M))
        terrain, view_meta = build_crop_views(root, crop, out_px=size, fast=False)
        views = np.concatenate(
            [terrain[:6], build_naip_bands(root, crop, bounds, size=size)], axis=0
        )
        views = apply_instance_stats(views, stats)
        targets = _targets(
            cast("gpd.GeoDataFrame", group.reset_index(drop=True)),
            size=size,
            mask_for=lambda geometry, m=meta, n=size: geometry_mask(geometry, m, size=n),
        )
        out = out_dir / f"{crop}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            views=views.astype(np.float32),
            fg=targets["fg"],
            dist=targets["dist"],
            center=targets["center"],
            boundary=targets["boundary"],
            instance_ids=targets["instance_ids"],
        )
        records.append(
            {
                "crop": crop,
                "path": str(out),
                "shape": [size, size],
                "mpp": round(width / size, 5),
                "features": len(group),
                "positive_px": int(targets["fg"].sum()),
                "source": view_meta["source"],
                "label_source": str(reviewed_path),
            }
        )
    summary = {
        "protocol": "fixed-gsd-reviewed",
        "gsd_m": INSTANCE_GSD_M,
        "stats": str(stats_file),
        "tiles": records,
    }
    (out_dir.parent / "reviewed_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


class InstancePatchDataset(Dataset[dict[str, torch.Tensor]]):
    """Polygon-balanced fixed-GSD patches for a multi-head instance localizer."""

    def __init__(
        self,
        tile_paths: list[Path],
        *,
        patch: int = INSTANCE_PATCH,
        length: int = 4096,
        seed: int = 42,
        separate_fg: bool = False,
    ) -> None:
        self.tiles: list[dict[str, np.ndarray]] = []
        for path in sorted(tile_paths):
            if not path.is_file():
                continue
            with np.load(path) as data:
                self.tiles.append({key: data[key] for key in data.files})
        if not self.tiles:
            msg = "no instance tiles for training"
            raise ValueError(msg)
        self.patch = patch
        self.length = length
        self.seed = seed
        self.separate_fg = separate_fg
        self.instances: list[tuple[int, int]] = []
        for tile_index, tile in enumerate(self.tiles):
            labels = np.unique(tile["instance_ids"])
            self.instances.extend((tile_index, int(label)) for label in labels if int(label) > 0)

    def __len__(self) -> int:
        return self.length

    def _patch(
        self,
        tile: dict[str, np.ndarray],
        rng: np.random.Generator,
        *,
        label: int | None = None,
    ) -> tuple[Any, ...]:
        views = tile["views"]
        height, width = views.shape[1:]
        if label is not None:
            ys, xs = np.where(tile["instance_ids"] == label)
            center_y = round(float(ys.mean()))
            center_x = round(float(xs.mean()))
            jitter = 32
            center_y += int(rng.integers(-jitter, jitter + 1))
            center_x += int(rng.integers(-jitter, jitter + 1))
        else:
            center_y = int(rng.integers(height))
            center_x = int(rng.integers(width))
        half = self.patch // 2
        y0, y1 = center_y - half, center_y + half
        x0, x1 = center_x - half, center_x + half
        top, bottom = max(0, -y0), max(0, y1 - height)
        left, right = max(0, -x0), max(0, x1 - width)
        pad_3d = ((0, 0), (top, bottom), (left, right))
        pad_2d = ((top, bottom), (left, right))
        arrays = []
        for key in ("views", "fg", "dist", "center", "boundary", "instance_ids"):
            array = tile[key]
            if top or bottom or left or right:
                array = np.pad(
                    array,
                    pad_3d if key == "views" else pad_2d,
                    mode="constant",
                )
            start_y, start_x = y0 + top, x0 + left
            if key == "views":
                arrays.append(
                    array[
                        :,
                        start_y : start_y + self.patch,
                        start_x : start_x + self.patch,
                    ]
                )
            else:
                arrays.append(
                    array[
                        start_y : start_y + self.patch,
                        start_x : start_x + self.patch,
                    ]
                )
        return tuple(arrays)

    @override
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index)
        if self.instances and rng.random() < 0.65:
            tile_index, label = self.instances[int(rng.integers(len(self.instances)))]
            tile = self.tiles[tile_index]
            views, fg, dist, center, boundary, ids = self._patch(tile, rng, label=label)
        else:
            tile = self.tiles[int(rng.integers(len(self.tiles)))]
            views, fg, dist, center, boundary, ids = self._patch(tile, rng)
        views = views.astype(np.float32)
        # Photometric augmentation: terrain views are normalized differently
        # per crop, so random gain/bias/noise prevents crop-identity shortcuts.
        if rng.random() < 0.65:
            gain = rng.uniform(0.75, 1.25, size=(views.shape[0], 1, 1)).astype(np.float32)
            bias = rng.uniform(-0.08, 0.08, size=(views.shape[0], 1, 1)).astype(np.float32)
            views = views * gain + bias
        if rng.random() < 0.35:
            views += rng.normal(0.0, 0.025, size=views.shape).astype(np.float32)
        fg = fg.astype(np.float32)
        dist = dist.astype(np.float32)
        center = center.astype(np.float32)
        boundary = boundary.astype(np.float32)
        if rng.random() < 0.5:
            views = views[:, :, ::-1]
            fg, dist, center, boundary, ids = (
                fg[:, ::-1],
                dist[:, ::-1],
                center[:, ::-1],
                boundary[:, ::-1],
                ids[:, ::-1],
            )
        angle = float(rng.uniform(-180.0, 180.0))
        scale = float(rng.uniform(0.40, 1.30))
        rotation_center = (self.patch / 2.0 - 0.5, self.patch / 2.0 - 0.5)
        matrix = cv2.getRotationMatrix2D(rotation_center, angle, scale)
        warped_views = np.stack(
            [
                cv2.warpAffine(
                    band,
                    matrix,
                    (self.patch, self.patch),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                for band in views
            ]
        )
        warped_masks = []
        for key, array in zip(
            ("fg", "dist", "center", "boundary", "ids"),
            (fg, dist, center, boundary, ids),
            strict=True,
        ):
            interpolation = cv2.INTER_LINEAR if key in {"dist", "center"} else cv2.INTER_NEAREST
            warped_masks.append(
                cv2.warpAffine(
                    array,
                    matrix,
                    (self.patch, self.patch),
                    flags=interpolation,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            )
        fg, dist, center, boundary, ids = warped_masks
        if self.separate_fg:
            # Erode each polygon independently so touching rooms keep a gap in
            # the foreground target.  instance_ids stay full-size for scoring.
            separated = np.zeros_like(fg, dtype=np.uint8)
            for label in np.unique(ids):
                if int(label) > 0:
                    separated |= ndi.binary_erosion(
                        ids == int(label), iterations=1, border_value=0
                    ).astype(np.uint8)
            fg = separated.astype(np.float32)
        if rng.random() < 0.10:
            warped_views[0:6] = 0.0
        elif rng.random() < 0.25:
            for band in range(6):
                warped_views[band] = cv2.GaussianBlur(warped_views[band], (0, 0), 2.0)
        if rng.random() < 0.20:
            warped_views[6:10] = 0.0
        else:
            gain = float(rng.uniform(0.85, 1.15))
            offset = float(rng.uniform(-0.08, 0.08))
            warped_views[6:10] = np.clip(warped_views[6:10] * gain + offset, 0.0, 1.0)
        return {
            "image": torch.from_numpy(warped_views[:10].astype(np.float32)),
            "fg": torch.from_numpy(fg[None]),
            "dist": torch.from_numpy(dist[None]),
            "center": torch.from_numpy(center[None]),
            "boundary": torch.from_numpy(boundary[None]),
            "instance_ids": torch.from_numpy(ids.astype(np.int32)),
        }
