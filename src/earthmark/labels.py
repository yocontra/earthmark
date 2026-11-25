"""Labels, weak annotation bootstrap, grouped splits, and rasterized targets.

Label geometry is stored in EPSG:4326 in the GeoPackage so a single file can
cover AOIs in different UTM zones. Rasterization and chip extraction reproject
into each AOI stack's CRS at read time.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from .config import AoiConfig, RegionConfig, project_path
from .geo import bbox_around, haversine_m
from .types import Confidence, Feature

CANONICAL_TYPES: tuple[str, ...] = (
    "circular_enclosure",
    "rectangular_compound",
    "platform_mound",
    "pueblo_room_block",
    "terrace_or_check_dam",
    "canal",
    "hilltop_fort_or_wall",
    "unknown_structure",
)

NON_TARGET_TYPES: tuple[str, ...] = (
    "natural",
    "modern",
    "cliff_dwelling_not_lidar_visible",
    "petroglyph_not_lidar_visible",
)

_TYPE_ALIASES: dict[str, str] = {
    "pueblo": "pueblo_room_block",
    "hohokam_mound": "platform_mound",
    "hohokam mound": "platform_mound",
    "sinagua": "pueblo_room_block",
    "pithouse": "unknown_structure",
    "compound": "rectangular_compound",
    "rectangular compound": "rectangular_compound",
    "fort": "hilltop_fort_or_wall",
    "hilltop_fort": "hilltop_fort_or_wall",
    "canal": "canal",
    "check_dam": "terrace_or_check_dam",
    "platform": "platform_mound",
    "room_block": "pueblo_room_block",
}

FEATURE_COLUMNS: tuple[str, ...] = (
    "feature_id",
    "site_id",
    "type",
    "confidence",
    "annotator",
    "date",
    "notes",
    "split",
    "sensitive",
)

NEGATIVE_COLUMNS: tuple[str, ...] = (
    "negative_id",
    "site_id",
    "type",
    "notes",
    "aoi",
    "split",
    "sensitive",
)

REVIEW_COLUMNS: tuple[str, ...] = ("review_id", "feature_id", "status", "notes")

MIN_FEATURES = 20
MIN_TEST_FEATURES = 10
MIN_GROUPS_FOR_VALIDATION = 3
SITE_GROUP_RADIUS_M = 100.0
FOLD_COUNT = 5
MAX_FOLD = FOLD_COUNT - 1
DOMINANT_CLASS_SHARE = 0.9
FOLD_ROLES: dict[int, str] = {
    0: "sample",
    1: "validation",
    2: "train",
    3: "train",
    4: "train",
}
TEST_ROLES = frozenset({"test", "test_extra", "sample", "heldout"})
HIRES_REGION_SUFFIX = "_hires"


@dataclass(frozen=True, slots=True)
class LabelReport:
    features: int
    positives: int
    negatives: int
    folds: dict[int, int]
    gpkg: Path


def canonical_type(raw: str) -> str:
    """Map a state-specific or free-text type to the canonical taxonomy."""
    key = raw.strip().lower().replace("-", "_")
    key = "_".join(key.split())
    if key in CANONICAL_TYPES or key in NON_TARGET_TYPES:
        return key
    return _TYPE_ALIASES.get(key, _TYPE_ALIASES.get(raw.strip().lower(), "unknown_structure"))


def aoi_bbox(aoi: AoiConfig) -> tuple[float, float, float, float]:
    if aoi.bbox is not None:
        return aoi.bbox
    if aoi.center is None:  # validated by AoiConfig, but keep the invariant explicit
        msg = "AOI must define a center or bbox"
        raise ValueError(msg)
    lat, lon = aoi.center
    return bbox_around(lat, lon, float(aoi.buffer_m))


def _in_bbox(lon: float, lat: float, bbox: Sequence[float]) -> bool:
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def _test_bboxes(cfg: RegionConfig) -> list[tuple[float, float, float, float]]:
    return [aoi_bbox(a) for a in cfg.aois.values() if a.role in TEST_ROLES]


def _canonical_role(role: str) -> str:
    from .hires import normalize_role  # noqa: PLC0415 - avoids an import cycle at module load

    return normalize_role(role)


def forced_fold_for_point(cfg: RegionConfig, lat: float, lon: float) -> int | None:
    """Fold forced by the smallest AOI containing a point.

    ``None`` means the point is in a train AOI and its fold comes from grouped
    assignment. ``-1`` means eval-only (city/negative-control) and the feature
    must never enter a train shard.
    """
    match: tuple[float, str] | None = None
    for aoi in cfg.aois.values():
        bbox = aoi_bbox(aoi)
        if not _in_bbox(lon, lat, bbox):
            continue
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if match is None or area < match[0]:
            match = (area, aoi.role)
    if match is None:
        return None
    role = _canonical_role(match[1])
    if role in {"sample", "heldout"}:
        return 0
    if role == "validation":
        return 1
    if role in {"train_negative", "city_negative"}:
        return 2
    if role in {"city_test", "negative_control"}:
        return -1
    if role == "train":
        return None
    msg = f"unknown AOI role: {match[1]}"
    raise ValueError(msg)


def _point_lonlat(feature: Feature) -> tuple[float, float]:
    geometry = wkt.loads(feature.geometry_wkt)
    point = geometry if isinstance(geometry, Point) else geometry.representative_point()
    return float(point.x), float(point.y)


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError, ValueError:  # pragma: no cover - scalar NA variants
        pass
    return str(value)


def _truthy(value: object) -> bool:
    return _text(value).strip().lower() in {"true", "1", "yes"}


def _feature_frame(features: Sequence[Feature]) -> gpd.GeoDataFrame:
    rows: list[dict[str, object]] = []
    geometries: list[BaseGeometry] = []
    for feature in features:
        geometry = wkt.loads(feature.geometry_wkt)
        if geometry.is_empty:
            msg = f"empty geometry for feature {feature.feature_id}"
            raise ValueError(msg)
        geometries.append(geometry)
        rows.append(
            {
                "feature_id": feature.feature_id,
                "site_id": feature.site_id,
                "type": feature.type,
                "confidence": feature.confidence,
                "annotator": feature.annotator,
                "date": feature.date,
                "notes": feature.notes,
                "split": int(feature.split),
                "sensitive": bool(feature.sensitive),
            }
        )
    return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:4326")


def _empty_frame(columns: Sequence[str]) -> gpd.GeoDataFrame:
    data: dict[str, pd.Series] = {}
    for column in columns:
        if column == "split":
            data[column] = pd.Series([], dtype="int64")
        elif column == "sensitive":
            data[column] = pd.Series([], dtype="bool")
        else:
            data[column] = pd.Series([], dtype="string")
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([], crs="EPSG:4326"), crs="EPSG:4326")


def _write_layer(gdf: gpd.GeoDataFrame, path: Path, layer: str, *, mode: str = "w") -> None:
    gdf.to_file(path, layer=layer, driver="GPKG", mode=mode, engine="pyogrio")


def _layer_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(gpd.list_layers(path)["name"].astype(str).tolist())


def _init_labels_sync(stack: Path, out_gpkg: Path) -> None:
    if not stack.exists():
        msg = f"terrain stack not found: {stack}"
        raise FileNotFoundError(msg)
    with rasterio.open(stack) as src:
        _ = src.crs, src.transform
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    existing = _layer_names(out_gpkg)
    schemas = {
        "features": FEATURE_COLUMNS,
        "negatives": NEGATIVE_COLUMNS,
        "review": REVIEW_COLUMNS,
    }
    for layer, columns in schemas.items():
        if layer in existing:
            continue
        _write_layer(_empty_frame(columns), out_gpkg, layer)


async def init_labels(stack: Path, out_gpkg: Path) -> Path:
    """Create an empty annotation GeoPackage with features/negatives/review layers."""
    await asyncio.to_thread(_init_labels_sync, stack, out_gpkg)
    return out_gpkg


def _site_aoi(row: pd.Series, cfg: RegionConfig) -> str:
    explicit = _text(row.get("aoi"))
    if explicit and explicit in cfg.aois:
        return explicit
    lat = float(row["lat"])
    lon = float(row["lon"])
    for name, aoi in cfg.aois.items():
        if aoi.role == "negative":
            continue
        if _in_bbox(lon, lat, aoi_bbox(aoi)):
            return name
    return ""


def _bootstrap_sync(  # noqa: PLR0912 - registry filtering is a flat checklist
    cfg: RegionConfig,
    sites_path: Path,
    out_gpkg: Path,
    *,
    max_weak: int,
    seed: int,
    derived_dir: Path,
) -> LabelReport:
    if not sites_path.exists():
        msg = f"site registry not found: {sites_path}"
        raise FileNotFoundError(msg)
    sites = pd.read_parquet(sites_path)
    required = {"site_id", "lat", "lon"}
    missing = required.difference(sites.columns)
    if missing:
        msg = f"sites parquet missing columns: {sorted(missing)}"
        raise ValueError(msg)

    existing = _layer_names(out_gpkg)
    if "features" in existing:
        current = gpd.read_file(out_gpkg, layer="features", engine="pyogrio")
        if len(current) > 0:
            msg = f"{out_gpkg} already has {len(current)} features"
            raise FileExistsError(msg)

    candidates: list[tuple[int, Feature]] = []
    test_tokens = {token.lower() for token in cfg.test_sites}
    stacked = {name for name in cfg.aois if (derived_dir / name / "stack.tif").exists()}
    curated_sources = {"openstreetmap", "osm", "seed", "instagram"}
    for _, row in sites.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        aoi = _site_aoi(row, cfg)
        if not aoi:
            continue
        site_id = _text(row.get("site_id"))
        if not site_id:
            continue
        type_name = canonical_type(_text(row.get("type")))
        if type_name in NON_TARGET_TYPES:
            continue
        lowered = site_id.lower()
        is_test = (
            cfg.aois[aoi].role in TEST_ROLES
            or lowered in test_tokens
            or any(token and token in lowered for token in test_tokens)
        )
        feature = Feature(
            feature_id=f"weak-{site_id}",
            site_id=site_id,
            type=type_name,
            geometry_wkt=Point(lon, lat).wkt,
            confidence="low",
            annotator="weak",
            date="",
            notes=f"weak label from {_text(row.get('source'))}",
            sensitive=_text(row.get("sensitivity")) == "restricted",
        )
        source = _text(row.get("source")).lower()
        if is_test:
            priority = 0
        elif _truthy(row.get("verified")):
            priority = 1
        elif source in curated_sources and aoi in stacked:
            priority = 2
        elif source in curated_sources:
            priority = 3
        else:
            priority = 4
        candidates.append((priority, feature))
    candidates.sort(key=lambda item: (item[0], item[1].feature_id, item[1].site_id))
    features = [feature for _, feature in candidates]
    if max_weak > 0:
        features = features[:max_weak]
    features = assign_splits(features, cfg, seed=seed)

    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if features:
        _write_layer(_feature_frame(features), out_gpkg, "features")
    elif "features" not in _layer_names(out_gpkg):
        _write_layer(_empty_frame(FEATURE_COLUMNS), out_gpkg, "features")
    for layer, columns in (("negatives", NEGATIVE_COLUMNS), ("review", REVIEW_COLUMNS)):
        if layer not in _layer_names(out_gpkg):
            _write_layer(_empty_frame(columns), out_gpkg, layer)

    _write_splits_json(features, cfg, out_gpkg.parent / "splits.json", seed=seed)
    folds: dict[int, int] = {}
    for feature in features:
        folds[feature.split] = folds.get(feature.split, 0) + 1
    return LabelReport(
        features=len(features),
        positives=len(features),
        negatives=0,
        folds=folds,
        gpkg=out_gpkg,
    )


async def bootstrap_labels(
    cfg: RegionConfig,
    sites_path: Path,
    out_gpkg: Path,
    *,
    max_weak: int = 120,
    seed: int = 42,
    derived_dir: Path | None = None,
) -> LabelReport:
    """Seed weak point labels from the site registry.

    Every target-type site that falls inside a non-negative AOI becomes a
    low-confidence point feature. Test AOIs are forced into fold 0 by
    :func:`assign_splits`. Curated OSM/seed sites in AOIs with a terrain stack
    are kept ahead of noisy NRHP records when ``max_weak`` truncates.
    """
    terrain_root = derived_dir if derived_dir is not None else project_path("data", "derived")
    return await asyncio.to_thread(
        _bootstrap_sync,
        cfg,
        sites_path,
        out_gpkg,
        max_weak=max_weak,
        seed=seed,
        derived_dir=terrain_root,
    )


def _major_type(features: Sequence[Feature], indices: Sequence[int]) -> str:
    counts: dict[str, int] = {}
    for index in indices:
        key = canonical_type(features[index].type)
        counts[key] = counts.get(key, 0) + 1
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def _stable_group_order(key: str, seed: int) -> tuple[int, str]:
    rng = random.Random(f"{seed}:{key}")  # noqa: S311 - deterministic sampling, no security use
    return (rng.randrange(1 << 30), key)


def assign_splits(  # noqa: PLR0912 - fold policy is intentionally explicit
    features: Sequence[Feature],
    cfg: RegionConfig,
    seed: int = 42,
) -> list[Feature]:
    """Assign 5 site-grouped folds, stratified by type.

    Features are grouped into physical sites with union-find: identical
    ``site_id`` records and any records within 100 m of each other are one
    group. Fold 0 is test, fold 1 validation, folds 2-4 training. Features
    inside a test AOI (or whose site id matches ``cfg.test_sites``) force their
    whole physical-site group into fold 0, and fold 0 is topped up to at least
    10 features by moving whole groups so no feature leaks across folds.
    """
    if not features:
        return []

    points = [_point_lonlat(feature) for feature in features]
    test_tokens = {token.lower() for token in cfg.test_sites}
    hires_roles = {
        "sample",
        "heldout",
        "train_negative",
        "city_test",
        "city_negative",
        "negative_control",
    }
    hires = cfg.region.endswith(HIRES_REGION_SUFFIX) or any(
        aoi.role in hires_roles for aoi in cfg.aois.values()
    )
    group_radius = HIRES_FOLD_BUFFER_M if hires else SITE_GROUP_RADIUS_M

    # Union features that belong to the same physical site: identical site_id
    # records plus any records within SITE_GROUP_RADIUS_M. OSM ways and NRHP
    # points describing one site are often tens of metres apart with distinct
    # site_ids; grouping by id alone would leak those across folds.
    parent = list(range(len(features)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    first_by_site: dict[str, int] = {}
    for index, feature in enumerate(features):
        key = feature.site_id or feature.feature_id
        if key in first_by_site:
            union(first_by_site[key], index)
        else:
            first_by_site[key] = index

    for left in range(len(features)):
        lon_left, lat_left = points[left]
        for right in range(left + 1, len(features)):
            lon_right, lat_right = points[right]
            if haversine_m(lat_left, lon_left, lat_right, lon_right) <= group_radius:
                union(left, right)

    clusters: dict[int, list[int]] = {}
    for index in range(len(features)):
        clusters.setdefault(find(index), []).append(index)

    groups: dict[str, list[int]] = {}
    for indices in clusters.values():
        key = min(features[index].site_id or features[index].feature_id for index in indices)
        groups[key] = indices

    group_fold: dict[str, int] = {}
    for key in sorted(groups):
        indices = groups[key]
        forced_folds = {
            forced
            for index in indices
            if (
                forced := forced_fold_for_point(
                    cfg, points[index][1], points[index][0]
                )
            )
            is not None
        }
        if 0 in forced_folds:
            group_fold[key] = 0
        elif -1 in forced_folds:
            group_fold[key] = -1
        elif len(forced_folds) == 1:
            group_fold[key] = forced_folds.pop()
        elif forced_folds:
            msg = f"site group {key} spans conflicting forced folds {sorted(forced_folds)}"
            raise ValueError(msg)
        elif key in cfg.test_sites or any(
            token and token in key.lower() for token in test_tokens
        ):
            group_fold[key] = 0

    by_type: dict[str, list[str]] = {}
    for key in sorted(groups):
        if key in group_fold:
            continue
        by_type.setdefault(_major_type(features, groups[key]), []).append(key)

    fold_cycle = (2, 3, 4) if hires else (1, 2, 3, 4)
    for type_name in sorted(by_type):
        bucket = sorted(by_type[type_name], key=lambda k: _stable_group_order(k, seed))
        for position, key in enumerate(bucket):
            group_fold[key] = fold_cycle[position % len(fold_cycle)]

    def group_size(key: str) -> int:
        return len(groups[key])

    def fold_count(fold: int) -> int:
        return sum(group_size(key) for key, value in group_fold.items() if value == fold)

    while not hires and fold_count(0) < MIN_TEST_FEATURES:
        candidates = sorted(
            (key for key, value in group_fold.items() if value in (2, 3, 4)),
            key=lambda key: (group_size(key), key),
        )
        if not candidates:
            candidates = sorted(
                (key for key, value in group_fold.items() if value == 1),
                key=lambda key: (group_size(key), key),
            )
        if not candidates:
            break
        group_fold[candidates[0]] = 0

    if not hires and not any(value == 1 for value in group_fold.values()):
        candidates = sorted(
            (key for key, value in group_fold.items() if value in (2, 3, 4)),
            key=lambda key: (group_size(key), key),
        )
        if candidates:
            group_fold[candidates[0]] = 1

    if not hires and len(groups) >= MIN_GROUPS_FOR_VALIDATION and not any(
        value in (2, 3, 4) for value in group_fold.values()
    ):
        candidates = sorted(
            (key for key, value in group_fold.items() if value == 1),
            key=lambda key: (-group_size(key), key),
        )
        if candidates:
            group_fold[candidates[0]] = 2

    fold_by_index: dict[int, int] = {}
    for key, indices in groups.items():
        fold = group_fold[key]
        for index in indices:
            fold_by_index[index] = fold
    return [
        feature.model_copy(update={"split": fold_by_index[index]})
        for index, feature in enumerate(features)
    ]


def _splits_payload(features: Sequence[Feature], cfg: RegionConfig, seed: int) -> dict[str, object]:
    folds: dict[int, list[str]] = {fold: [] for fold in range(FOLD_COUNT)}
    feature_folds: dict[str, int] = {}
    site_folds: dict[str, int] = {}
    test_sites: set[str] = set()
    by_type: dict[int, dict[str, int]] = {fold: {} for fold in range(FOLD_COUNT)}
    for feature in features:
        fold = int(feature.split)
        folds.setdefault(fold, []).append(feature.feature_id)
        feature_folds[feature.feature_id] = fold
        site_folds[feature.site_id] = fold
        if fold == 0:
            test_sites.add(feature.site_id)
        type_name = canonical_type(feature.type)
        bucket = by_type.setdefault(fold, {})
        bucket[type_name] = bucket.get(type_name, 0) + 1

    test_centers: set[tuple[float, float]] = set()
    for feature in features:
        if feature.split == 0:
            lon, lat = _point_lonlat(feature)
            test_centers.add((round(lat, 7), round(lon, 7)))
    for name in cfg.test_sites:
        coord = cfg.seed_coordinates.get(name)
        if coord is not None:
            test_centers.add((round(coord[0], 7), round(coord[1], 7)))

    return {
        "seed": seed,
        "fold_roles": {str(fold): role for fold, role in FOLD_ROLES.items()},
        "folds": {str(fold): sorted(ids) for fold, ids in sorted(folds.items())},
        "feature_folds": dict(sorted(feature_folds.items())),
        "site_folds": dict(sorted(site_folds.items())),
        "test_sites": sorted(test_sites),
        "test_centers": [list(center) for center in sorted(test_centers)],
        "counts": {str(fold): len(ids) for fold, ids in sorted(folds.items())},
        "by_type": {
            str(fold): dict(sorted(bucket.items())) for fold, bucket in sorted(by_type.items())
        },
    }


def _write_splits_json(
    features: Sequence[Feature], cfg: RegionConfig, path: Path, *, seed: int
) -> Path:
    payload = _splits_payload(features, cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)
    return path


def _rasterize_sync(gpkg: Path, stack: Path, out: Path, sigma_m: float) -> None:
    if sigma_m <= 0:
        msg = "sigma_m must be positive"
        raise ValueError(msg)
    if not gpkg.exists():
        msg = f"labels GeoPackage not found: {gpkg}"
        raise FileNotFoundError(msg)
    if not stack.exists():
        msg = f"terrain stack not found: {stack}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")

    with rasterio.open(stack) as src:
        if src.crs is None:
            msg = f"stack has no CRS: {stack}"
            raise ValueError(msg)
        profile = src.profile.copy()
        transform = src.transform
        width, height = src.width, src.height
        pixel = abs(transform.a)
        sigma_px = max(sigma_m / pixel, 0.5)
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)

        heat = np.zeros((height, width), dtype=np.float32)
        radius = max(1, round(3.0 * sigma_px))
        for geometry in frame.geometry:
            if geometry is None or geometry.is_empty:
                continue
            representative = (
                geometry if isinstance(geometry, Point) else geometry.representative_point()
            )
            x, y = transformer.transform(float(representative.x), float(representative.y))
            col, row = ~transform @ (x, y)
            row_i, col_i = round(row), round(col)
            if not (0 <= row_i < height and 0 <= col_i < width):
                continue
            r0, r1 = max(0, row_i - radius), min(height, row_i + radius + 1)
            c0, c1 = max(0, col_i - radius), min(width, col_i + radius + 1)
            yy, xx = np.mgrid[r0:r1, c0:c1]
            stamp = np.exp(-((yy - row_i) ** 2 + (xx - col_i) ** 2) / (2.0 * sigma_px**2)).astype(
                np.float32
            )
            np.maximum(heat[r0:r1, c0:c1], stamp, out=heat[r0:r1, c0:c1])

        profile.update(
            driver="GTiff",
            count=1,
            dtype="float32",
            nodata=-9999.0,
            compress="deflate",
            tiled=False,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(heat, 1)


async def rasterize_labels(
    gpkg: Path,
    stack: Path,
    out: Path,
    *,
    sigma_m: float = 6.0,
) -> Path:
    """Rasterize point/polygon features into a Gaussian target aligned to ``stack``."""
    await asyncio.to_thread(_rasterize_sync, gpkg, stack, out, sigma_m)
    return out


def _validate_frame(  # noqa: PLR0912 - validation is a flat list of required checks
    frame: gpd.GeoDataFrame, cfg: RegionConfig
) -> list[str]:
    errors: list[str] = []
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")

    errors.extend(
        f"features layer missing required column: {column}"
        for column in FEATURE_COLUMNS
        if column not in frame.columns
    )
    if errors:
        return errors

    if len(frame) < MIN_FEATURES:
        errors.append(
            f"too few features: {len(frame)} (minimum {MIN_FEATURES}; weak mode still needs labels)"
        )

    ids = frame["feature_id"].astype(str)
    duplicates = sorted(ids[ids.duplicated()].unique().tolist())
    if duplicates:
        errors.append(f"duplicate feature ids: {duplicates[:5]}")

    bounds = cfg.bounds
    test_boxes = _test_bboxes(cfg)
    test_tokens = {token.lower() for token in cfg.test_sites}
    manual_types: dict[str, int] = {}
    fold_counts: dict[int, int] = {}
    for _, row in frame.iterrows():
        feature_id = _text(row.get("feature_id"))
        errors.extend(
            f"{feature_id or '<unknown>'} missing {column}"
            for column in ("feature_id", "site_id", "type")
            if not _text(row.get(column))
        )
        if _text(row.get("annotator")) != "weak":
            type_name = canonical_type(_text(row.get("type")))
            manual_types[type_name] = manual_types.get(type_name, 0) + 1
        geometry = row.geometry
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            errors.append(f"{feature_id} has invalid geometry")
            continue
        point = geometry if isinstance(geometry, Point) else geometry.representative_point()
        lon, lat = float(point.x), float(point.y)
        if not (bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]):
            errors.append(f"{feature_id} lies outside region bounds")
            continue

        split = row.get("split")
        try:
            split_int = int(split)
        except TypeError, ValueError:
            errors.append(f"{feature_id} has non-integer split {split!r}")
            continue
        if not 0 <= split_int <= MAX_FOLD:
            errors.append(f"{feature_id} has out-of-range split {split_int}")
            continue
        fold_counts[split_int] = fold_counts.get(split_int, 0) + 1

        in_test_aoi = any(_in_bbox(lon, lat, bbox) for bbox in test_boxes)
        site_key = _text(row.get("site_id")).lower()
        test_site = site_key in cfg.test_sites or any(
            token and token in site_key for token in test_tokens
        )
        if (in_test_aoi or test_site) and split_int != 0:
            errors.append(f"test-site feature {feature_id} is in fold {split_int}, expected 0")

    if fold_counts.get(0, 0) < MIN_TEST_FEATURES:
        errors.append(f"fold 0 has {fold_counts.get(0, 0)} features (minimum {MIN_TEST_FEATURES})")
    if len(frame) >= MIN_FEATURES and fold_counts.get(1, 0) == 0:
        errors.append("validation fold 1 is empty")
    if not any(fold in (2, 3, 4) for fold in fold_counts):
        errors.append("no training fold (2-4) features")

    manual_count = sum(manual_types.values())
    if manual_count >= MIN_FEATURES:
        dominant, count = max(manual_types.items(), key=lambda item: item[1])
        if count / manual_count > DOMINANT_CLASS_SHARE:
            errors.append(f"class balance: {dominant} is {count}/{manual_count} of features")
    return errors


def validate_labels(gpkg: Path, cfg: RegionConfig) -> list[str]:
    """Return validation errors; an empty list means the label set passes."""
    if not gpkg.exists():
        return [f"labels GeoPackage not found: {gpkg}"]
    if "features" not in _layer_names(gpkg):
        return [f"{gpkg} has no features layer"]
    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")
    return _validate_frame(frame, cfg)


def read_splits(path: Path) -> dict[str, object]:
    """Read a splits manifest, returning an empty mapping when absent."""
    if not path.exists():
        return {}
    parsed = json.loads(path.read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, dict) else {}


# --------------------------------------------------------------------------
# Hi-res: role assignment, 520 m isolation, and label freezing
# --------------------------------------------------------------------------

HIRES_FOLD_BUFFER_M = 520.0
MIN_PAIRWISE_FEATURES = 2
MAX_LEAK_ERRORS = 20
FREEZE_META_COLUMNS: tuple[str, ...] = (
    "frozen_at",
    "annotator",
    "qgis_scale",
    "source_dem",
    "source_laz",
    "ortho_source",
    "ortho_date",
    "control_residual_m",
    "confidence",
    "sha256",
)


def _confidence(raw: str) -> Confidence:
    return raw if raw in {"high", "medium", "low"} else "medium"


def _features_from_frame(frame: gpd.GeoDataFrame) -> list[Feature]:
    features: list[Feature] = []
    for _, row in frame.iterrows():
        geometry = row.geometry
        features.append(
            Feature(
                feature_id=_text(row.get("feature_id")),
                site_id=_text(row.get("site_id")),
                type=canonical_type(_text(row.get("type"))),
                geometry_wkt=geometry.wkt,
                confidence=_confidence(_text(row.get("confidence"))),
                annotator=_text(row.get("annotator")),
                date=_text(row.get("date")),
                notes=_text(row.get("notes")),
                split=int(row.get("split", -1)),
                sensitive=bool(row.get("sensitive", False)),
            )
        )
    return features


def _assign_gpkg_sync(gpkg: Path, cfg: RegionConfig, seed: int) -> dict[int, int]:
    if not gpkg.exists():
        msg = f"labels GeoPackage not found: {gpkg}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    features = _features_from_frame(frame)
    assigned = assign_splits(features, cfg, seed=seed)
    splits = [feature.split for feature in assigned]
    frame["split"] = pd.Series(splits, dtype="int64")
    _write_layer(frame, gpkg, "features")
    _write_splits_json(assigned, cfg, gpkg.parent / "splits.json", seed=seed)
    folds: dict[int, int] = {}
    for fold in splits:
        folds[fold] = folds.get(fold, 0) + 1
    return folds


async def assign_gpkg_splits(gpkg: Path, cfg: RegionConfig, *, seed: int = 42) -> dict[int, int]:
    """Rewrite the features layer with role-aware grouped folds."""
    return await asyncio.to_thread(_assign_gpkg_sync, gpkg, cfg, seed)


def _projected_frame(frame: gpd.GeoDataFrame, cfg: RegionConfig) -> gpd.GeoDataFrame:
    from .hires import metric_crs_for  # noqa: PLC0415 - avoids an import cycle

    centroid = frame.geometry.union_all().centroid
    crs = metric_crs_for(cfg, float(centroid.x), float(centroid.y))
    return frame.to_crs(crs)


def cross_fold_isolation_errors(
    frame: gpd.GeoDataFrame,
    cfg: RegionConfig,
    *,
    buffer_m: float = HIRES_FOLD_BUFFER_M,
) -> list[str]:
    """Reject features from different folds within ``buffer_m`` metres."""
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    splits = pd.to_numeric(frame["split"], errors="coerce").fillna(-1).astype(int)
    keep = splits >= 0
    if keep.sum() < MIN_PAIRWISE_FEATURES:
        return []
    projected = _projected_frame(frame.loc[keep].copy(), cfg)
    projected["_split"] = splits[keep]
    geometries = list(projected.geometry)
    fold_values = projected["_split"].tolist()
    names = projected["feature_id"].astype(str).tolist()
    errors: list[str] = []
    for left in range(len(geometries)):
        for right in range(left + 1, len(geometries)):
            if fold_values[left] == fold_values[right]:
                continue
            distance = geometries[left].distance(geometries[right])
            if distance < buffer_m:
                errors.append(
                    f"cross-fold leak: {names[left]} (fold {fold_values[left]}) is "
                    f"{distance:.1f} m from {names[right]} (fold {fold_values[right]})"
                )
                if len(errors) >= MAX_LEAK_ERRORS:
                    return errors
    return errors


def _role_errors(frame: gpd.GeoDataFrame, cfg: RegionConfig) -> list[str]:
    errors: list[str] = []
    for _, row in frame.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        point = geometry if isinstance(geometry, Point) else geometry.representative_point()
        forced = forced_fold_for_point(cfg, float(point.y), float(point.x))
        if forced is None:
            continue
        split = int(row.get("split", -1))
        if forced == -1 and split >= 0:
            errors.append(
                f"{row.get('feature_id')} is in an eval-only AOI but has split {split}"
            )
        elif forced >= 0 and split != forced:
            errors.append(
                f"{row.get('feature_id')} is in a role-forced AOI; "
                f"expected split {forced}, got {split}"
            )
    return errors


TRAIN_TARGET_MIN = 100
VAL_MIN = 15


def validate_hires_labels(  # noqa: PLR0912 - flat label checklist
    gpkg: Path,
    cfg: RegionConfig,
    *,
    sample_gpkg: Path | None = None,
    heldout_gpkg: Path | None = None,
) -> list[str]:
    """Strict hi-res checks: role folds, sample census, counts, 520 m isolation."""
    from .hires import (  # noqa: PLC0415
        HELDOUT_MIN_FEATURES,
        HELDOUT_MIN_SITES,
        SAMPLE_FEATURES,
    )

    if not gpkg.exists():
        return [f"labels GeoPackage not found: {gpkg}"]
    if "features" not in _layer_names(gpkg):
        return [f"{gpkg} has no features layer"]
    frame = gpd.read_file(gpkg, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    errors: list[str] = []
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        return [f"features layer missing required column: {column}" for column in missing]
    ids = frame["feature_id"].astype(str)
    duplicates = sorted(ids[ids.duplicated()].unique().tolist())
    if duplicates:
        errors.append(f"duplicate feature ids: {duplicates[:5]}")
    for _, row in frame.iterrows():
        feature_id = _text(row.get("feature_id"))
        if not feature_id:
            errors.append("feature with empty feature_id")
        geometry = row.geometry
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            errors.append(f"{feature_id or '<unknown>'} has invalid geometry")
            continue
        try:
            split = int(row.get("split"))
        except (TypeError, ValueError):
            errors.append(f"{feature_id} has non-integer split {row.get('split')!r}")
            continue
        if split < -1 or split > MAX_FOLD:
            errors.append(f"{feature_id} has out-of-range split {split}")
    errors.extend(_role_errors(frame, cfg))
    errors.extend(cross_fold_isolation_errors(frame, cfg))
    splits = pd.to_numeric(frame["split"], errors="coerce").fillna(-1).astype(int)
    counts = {fold: int((splits == fold).sum()) for fold in range(FOLD_COUNT)}
    train_count = counts[2] + counts[3] + counts[4]
    sample_frame = frame[splits == 0]
    sample_names = set(sample_frame["feature_id"].astype(str))
    if not SAMPLE_FEATURES:
        errors.append("no sample features configured")
    missing_samples = [name for name in SAMPLE_FEATURES if name not in sample_names]
    if missing_samples:
        errors.append(f"fold 0 is missing sample features: {missing_samples}")
    if len(sample_frame) < len(SAMPLE_FEATURES):
        errors.append(
            f"fold 0 has {len(sample_frame)} features; expected at least "
            f"{len(SAMPLE_FEATURES)} sample features"
        )
    if train_count == 0:
        errors.append("no training-fold (2-4) features")
    elif train_count < TRAIN_TARGET_MIN:
        errors.append(f"label-limited: {train_count} training features, target 100-140")
    if counts[1] < VAL_MIN:
        errors.append(f"label-limited: {counts[1]} validation features, minimum 15")
    if sample_gpkg is not None and sample_gpkg.exists():
        sample = gpd.read_file(sample_gpkg, layer="features", engine="pyogrio")
        if len(sample) != len(SAMPLE_FEATURES):
            errors.append(
                f"frozen sample has {len(sample)} features, expected {len(SAMPLE_FEATURES)}"
            )
        if set(pd.to_numeric(sample["split"]).astype(int)) != {0}:
            errors.append("frozen sample features are not all in fold 0")
    if heldout_gpkg is not None and heldout_gpkg.exists():
        heldout = gpd.read_file(heldout_gpkg, layer="features", engine="pyogrio")
        if len(heldout) < HELDOUT_MIN_FEATURES:
            errors.append(
                f"heldout has {len(heldout)} features, minimum {HELDOUT_MIN_FEATURES}"
            )
        sites = heldout["site_id"].astype(str).nunique()
        if sites < HELDOUT_MIN_SITES:
            errors.append(f"heldout has {sites} sites, minimum {HELDOUT_MIN_SITES}")
    return errors


def _sha256_frame(frame: gpd.GeoDataFrame) -> str:
    import hashlib  # noqa: PLC0415

    records = []
    for _, row in frame.sort_values("feature_id").iterrows():
        records.append(
            {
                "feature_id": _text(row.get("feature_id")),
                "site_id": _text(row.get("site_id")),
                "type": _text(row.get("type")),
                "geometry": row.geometry.wkb.hex(),
            }
        )
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def freeze_label_subset(
    source_gpkg: Path,
    out_gpkg: Path,
    *,
    names: Sequence[str],
    metadata: dict[str, object],
    expected_role: str,
) -> tuple[Path, dict[str, object]]:
    """Freeze a named subset with provenance and a content hash."""
    if not source_gpkg.exists():
        msg = f"labels GeoPackage not found: {source_gpkg}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(source_gpkg, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    selected: list[pd.Series] = []
    for name in names:
        matches = frame[frame["feature_id"].astype(str) == name]
        if len(matches) == 0:
            matches = frame[frame["site_id"].astype(str) == name]
        if len(matches) == 0:
            msg = f"frozen subset is missing required feature {name!r}"
            raise ValueError(msg)
        if len(matches) > 1:
            msg = f"frozen subset name {name!r} matches {len(matches)} features"
            raise ValueError(msg)
        selected.append(matches.iloc[0])
    records = [
        {column: row[column] for column in frame.columns if column != "geometry"}
        for row in selected
    ]
    geometries = [row.geometry for row in selected]
    frozen = cast(
        "gpd.GeoDataFrame",
        gpd.GeoDataFrame(
            pd.DataFrame(records),
            geometry=geometries,
            crs="EPSG:4326",
        ).reset_index(drop=True),
    )
    frozen["split"] = pd.Series([0] * len(frozen), dtype="int64")
    for column in FREEZE_META_COLUMNS:
        if column == "sha256":
            continue
        frozen[column] = str(metadata.get(column, ""))
    digest = _sha256_frame(frozen)
    frozen["sha256"] = digest
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if out_gpkg.exists():
        out_gpkg.unlink()
    _write_layer(frozen, out_gpkg, "features")
    payload = {
        "path": str(out_gpkg),
        "role": expected_role,
        "features": len(frozen),
        "sha256": digest,
        "frozen_at": _text(metadata.get("frozen_at")) or pd.Timestamp.utcnow().isoformat(),
        **{key: value for key, value in metadata.items() if key != "sha256"},
    }
    return out_gpkg, payload


def verify_frozen(path: Path) -> dict[str, object]:
    """Verify a frozen label file's content hash and refuse silent edits."""
    if not path.exists():
        msg = f"frozen labels not found: {path}"
        raise FileNotFoundError(msg)
    frame = gpd.read_file(path, layer="features", engine="pyogrio")
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    digest = _sha256_frame(frame)
    recorded = _text(frame["sha256"].iloc[0]) if "sha256" in frame.columns and len(frame) else ""
    if recorded and recorded != digest:
        msg = f"frozen labels were modified: {path}"
        raise ValueError(msg)
    return {"path": str(path), "features": len(frame), "sha256": digest}
