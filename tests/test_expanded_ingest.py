"""Unit tests for expanded training ingestion from known_sites.json."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import Point, box

from earthmark.config import AoiSpec, RegionConfig
from earthmark.jsonio import write_json
from earthmark.pipeline import ingest as ingest_module
from earthmark.pipeline.ingest import (
    KNOWN_SITE_DEDUP_RADIUS_M,
    KNOWN_SITE_DISK_RADIUS_M,
    KNOWN_SITE_HARD_NEG_TYPES,
    KNOWN_SITE_POSITIVE_TYPES,
    SitePlan,
    load_known_sites_for_training,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

TO_METRIC = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
TO_WGS84 = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)

ANCHOR_LON = -111.0
ANCHOR_LAT = 33.0
ANCHOR_X, ANCHOR_Y = (float(value) for value in TO_METRIC.transform(ANCHOR_LON, ANCHOR_LAT))

REGION_BOUNDS = (-114.0, 31.0, -108.0, 35.5)


def _lat_lon_at(dx: float, dy: float) -> tuple[float, float]:
    lon, lat = TO_WGS84.transform(ANCHOR_X + dx, ANCHOR_Y + dy)
    return float(lat), float(lon)


def _known_site(
    dx: float,
    dy: float,
    *,
    site_type: str,
    sensitivity: str = "public",
    name: str = "anon",
) -> dict[str, object]:
    lat, lon = _lat_lon_at(dx, dy)
    return {
        "lat": lat,
        "lon": lon,
        "name": name,
        "sensitivity": sensitivity,
        "type": site_type,
    }


def _region() -> RegionConfig:
    return RegionConfig(
        region="synthetic_expanded_ingest",
        name="Synthetic expanded ingest region",
        metric_crs="EPSG:32612",
        bounds=REGION_BOUNDS,
        aois={
            "train_site_alpha": AoiSpec(
                center=(ANCHOR_LAT, ANCHOR_LON),
                role="train",
            ),
        },
    )


def _ept_index(coverage: BaseGeometry | None = None) -> ingest_module._EptIndex:
    polygon = coverage if coverage is not None else box(-114.0, 30.0, -108.0, 36.0)
    return ingest_module._EptIndex(
        urls=("https://example.test/ept.json",),
        tree=STRtree([polygon]),
    )


def _load(
    tmp_path: Path,
    entries: Sequence[object],
    *,
    ept_index: ingest_module._EptIndex | None = None,
    excluded_geometries: Sequence[BaseGeometry] = (),
    max_positives: int = 300,
    max_hard_neg_buildings: int = 40,
) -> tuple[list[SitePlan], list[SitePlan]]:
    path = tmp_path / "known_sites.json"
    write_json(path, list(entries))
    return load_known_sites_for_training(
        path,
        region=_region(),
        ept_index=ept_index if ept_index is not None else _ept_index(),
        excluded_geometries=excluded_geometries,
        max_positives=max_positives,
        max_hard_neg_buildings=max_hard_neg_buildings,
        to_metric=TO_METRIC,
    )


def test_positive_type_allowlist_keeps_sites_and_rejects_non_lidar_types(tmp_path: Path) -> None:
    entries = [
        _known_site(0.0, 0.0, site_type="archaeological_site"),
        _known_site(2_000.0, 0.0, site_type="pueblo_room_block"),
        _known_site(4_000.0, 0.0, site_type="petroglyph"),
        _known_site(6_000.0, 0.0, site_type="cliff_dwelling_not_lidar_visible"),
        _known_site(8_000.0, 0.0, site_type="building"),
    ]
    positives, hard_negatives = _load(tmp_path, entries)
    assert {"archaeological_site", "pueblo_room_block"} <= set(KNOWN_SITE_POSITIVE_TYPES)
    assert "petroglyph" not in KNOWN_SITE_POSITIVE_TYPES
    assert "cliff_dwelling_not_lidar_visible" not in KNOWN_SITE_POSITIVE_TYPES
    assert "building" not in KNOWN_SITE_POSITIVE_TYPES
    assert {"building"} == set(KNOWN_SITE_HARD_NEG_TYPES)
    assert [plan.site_id for plan in positives] == ["ks_pos_0001", "ks_pos_0002"]
    assert [plan.site_id for plan in hard_negatives] == ["ks_hneg_bldg_0001"]
    for plan in positives:
        assert plan.role == "train"
        assert plan.is_positive
        assert plan.named_aoi
        assert plan.source_polygons is None
        assert plan.fallback_radius_m == KNOWN_SITE_DISK_RADIUS_M
        assert plan.sensitivity == "public"


def test_excludes_sites_within_five_km_of_held_out_geometries(tmp_path: Path) -> None:
    test_point = Point(ANCHOR_X, ANCHOR_Y)
    neg_x = ANCHOR_X + 20_000.0
    neg_point = Point(neg_x, ANCHOR_Y)
    entries = [
        _known_site(4_990.0, 0.0, site_type="archaeological_site"),
        _known_site(-5_010.0, 0.0, site_type="archaeological_site"),
        _known_site(20_000.0 + 4_990.0, 0.0, site_type="archaeological_site"),
        _known_site(20_000.0 - 5_010.0, 0.0, site_type="archaeological_site"),
    ]
    positives, _hard_negatives = _load(
        tmp_path,
        entries,
        excluded_geometries=(test_point, neg_point),
    )
    assert len(positives) == 2
    for plan in positives:
        for excluded in (test_point, neg_point):
            assert Point(plan.center_32612).distance(excluded) >= 5_000.0
    xs = sorted(plan.center_32612[0] for plan in positives)
    assert xs[0] == pytest.approx(ANCHOR_X - 5_010.0, abs=1.0)
    assert xs[1] == pytest.approx(ANCHOR_X + 20_000.0 - 5_010.0, abs=1.0)


def test_deduplicates_positives_within_250m(tmp_path: Path) -> None:
    entries = [
        _known_site(0.0, 0.0, site_type="archaeological_site"),
        _known_site(100.0, 0.0, site_type="archaeological_site"),
        _known_site(400.0, 0.0, site_type="archaeological_site"),
    ]
    positives, _hard_negatives = _load(tmp_path, entries)
    assert [plan.site_id for plan in positives] == ["ks_pos_0001", "ks_pos_0002"]
    assert positives[0].center_32612[0] == pytest.approx(ANCHOR_X, abs=1.0)
    assert positives[1].center_32612[0] == pytest.approx(ANCHOR_X + 400.0, abs=1.0)
    distance = Point(positives[0].center_32612).distance(Point(positives[1].center_32612))
    assert distance > KNOWN_SITE_DEDUP_RADIUS_M


def test_hard_negative_buildings_respect_separation_and_cap(tmp_path: Path) -> None:
    entries = [
        _known_site(500.0, 0.0, site_type="building"),
        _known_site(0.0, 0.0, site_type="archaeological_site"),
        _known_site(2_000.0, 0.0, site_type="building", sensitivity="restricted"),
        _known_site(2_300.0, 0.0, site_type="building"),
        _known_site(2_600.0, 0.0, site_type="building"),
        _known_site(2_900.0, 0.0, site_type="building"),
    ]
    positives, hard_negatives = _load(tmp_path, entries, max_hard_neg_buildings=2)
    assert len(positives) == 1
    assert [plan.site_id for plan in hard_negatives] == [
        "ks_hneg_bldg_0001",
        "ks_hneg_bldg_0002",
    ]
    positive_point = Point(positives[0].center_32612)
    for plan in hard_negatives:
        assert plan.role == "train"
        assert not plan.is_positive
        assert plan.sensitivity == "public"
        assert not plan.named_aoi
        assert plan.source_polygons == ()
        assert Point(plan.center_32612).distance(positive_point) >= 1_000.0
    assert hard_negatives[0].center_32612[0] == pytest.approx(ANCHOR_X + 2_000.0, abs=1.0)
    assert hard_negatives[1].center_32612[0] == pytest.approx(ANCHOR_X + 2_300.0, abs=1.0)


def test_restricted_entries_never_leak_names_into_site_ids(tmp_path: Path) -> None:
    secret_name = "PRIVATE_PUEBLO_LOCATION_NAME"
    entries = [
        _known_site(
            0.0,
            0.0,
            site_type="archaeological_site",
            sensitivity="restricted",
            name=secret_name,
        ),
        _known_site(1_000.0, 0.0, site_type="archaeological_site", sensitivity="public"),
    ]
    positives, _hard_negatives = _load(tmp_path, entries)
    assert len(positives) == 2
    assert positives[0].sensitivity == "restricted"
    assert positives[1].sensitivity == "public"
    for plan in positives:
        assert plan.site_id.startswith("ks_pos_")
        assert secret_name not in plan.site_id
        assert "private" not in plan.site_id.lower()
        assert plan.site_id == f"ks_pos_{positives.index(plan) + 1:04d}"


def test_ept_coverage_filter_skips_uncovered_sites(tmp_path: Path) -> None:
    covered_lat, covered_lon = _lat_lon_at(0.0, 0.0)
    ept_polygon = box(
        covered_lon - 0.001, covered_lat - 0.001, covered_lon + 0.001, covered_lat + 0.001
    )
    entries = [
        _known_site(0.0, 0.0, site_type="archaeological_site"),
        _known_site(5_000.0, 0.0, site_type="archaeological_site"),
    ]
    positives, _hard_negatives = _load(tmp_path, entries, ept_index=_ept_index(ept_polygon))
    assert len(positives) == 1
    assert positives[0].center_32612[0] == pytest.approx(ANCHOR_X, abs=1.0)


def test_fallback_radius_m_overrides_default_disk_in_masks() -> None:
    center = (ANCHOR_X, ANCHOR_Y)
    bounds = ingest_module._tile_bounds(
        center,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
    )
    label_tree = STRtree([])
    fg_small, _class_small, refs_small = ingest_module._site_masks_and_references(
        SitePlan(
            site_id="disk_site",
            role="train",
            lat=ANCHOR_LAT,
            lon=ANCHOR_LON,
            center_32612=center,
            is_positive=True,
            sensitivity="public",
            named_aoi=True,
            source_polygons=(),
        ),
        bounds=bounds,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
        label_polygons=[],
        label_tree=label_tree,
        to_wgs84=TO_WGS84,
    )
    fg_large, _class_large, refs_large = ingest_module._site_masks_and_references(
        SitePlan(
            site_id="disk_site",
            role="train",
            lat=ANCHOR_LAT,
            lon=ANCHOR_LON,
            center_32612=center,
            is_positive=True,
            sensitivity="public",
            named_aoi=True,
            source_polygons=(),
            fallback_radius_m=KNOWN_SITE_DISK_RADIUS_M,
        ),
        bounds=bounds,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
        label_polygons=[],
        label_tree=label_tree,
        to_wgs84=TO_WGS84,
    )
    assert refs_small[0].radius_m == ingest_module.FALLBACK_DISK_RADIUS_M
    assert refs_large[0].radius_m == KNOWN_SITE_DISK_RADIUS_M
    assert float(fg_large.sum()) > float(fg_small.sum()) > 0.0


def test_prepare_ingest_appends_known_sites_with_capacity_and_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_lat, train_lon = ANCHOR_LAT, ANCHOR_LON
    val_lat, val_lon = _lat_lon_at(10_000.0, 0.0)
    test_lat, test_lon = _lat_lon_at(-20_000.0, 0.0)
    neg_lat, neg_lon = _lat_lon_at(40_000.0, 0.0)
    region = RegionConfig(
        region="synthetic_known_wiring",
        name="Synthetic known-site wiring region",
        metric_crs="EPSG:32612",
        bounds=REGION_BOUNDS,
        aois={
            "train_site_alpha": AoiSpec(center=(train_lat, train_lon), role="train"),
            "val_site_alpha": AoiSpec(center=(val_lat, val_lon), role="val"),
            "test_site_alpha": AoiSpec(center=(test_lat, test_lon), role="test"),
            "neg_site_alpha": AoiSpec(center=(neg_lat, neg_lon), role="negative_control"),
        },
    )

    def fake_load_region_config(region_name: str) -> RegionConfig:
        del region_name
        return region

    monkeypatch.setattr(ingest_module, "load_region_config", fake_load_region_config)
    labels = tmp_path / "labels.geojson"
    write_json(
        labels,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "near_test_polygon"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [test_lon - 0.0005, test_lat - 0.0005],
                                [test_lon + 0.0005, test_lat - 0.0005],
                                [test_lon + 0.0005, test_lat + 0.0005],
                                [test_lon - 0.0005, test_lat + 0.0005],
                                [test_lon - 0.0005, test_lat - 0.0005],
                            ]
                        ],
                    },
                }
            ],
        },
    )
    known_sites = tmp_path / "known_sites.json"
    entries = [
        _known_site(10_000.0 + 100.0, 0.0, site_type="archaeological_site"),
        _known_site(30_000.0, 5_000.0, site_type="archaeological_site"),
        _known_site(30_000.0, 5_050.0, site_type="archaeological_site"),
        _known_site(30_000.0, 6_500.0, site_type="building"),
        _known_site(30_000.0, 5_500.0, site_type="building"),
        _known_site(10_000.0, -15_000.0, site_type="archaeological_site"),
    ]
    write_json(known_sites, entries)

    prep = ingest_module._prepare_ingest(
        region_name=region.region,
        labels_path=labels,
        max_train_sites=2,
        max_val_sites=1,
        max_neg_sites=1,
        max_ql1_sites=80,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
        include_known_sites=True,
        known_sites_path=known_sites,
        ept_index=_ept_index(box(*REGION_BOUNDS)),
    )
    assert prep.excluded_polygon_count == 1
    assert [plan.site_id for plan in prep.val_plans] == ["val_site_alpha"]
    train_positives = [plan for plan in prep.train_sites if plan.is_positive]
    assert [plan.site_id for plan in train_positives[:1]] == ["train_site_alpha"]
    assert len(train_positives) == 2
    known_positive = train_positives[1]
    assert known_positive.site_id.startswith("ks_pos_")
    assert known_positive.center_32612[0] == pytest.approx(ANCHOR_X + 30_000.0, abs=1.0)
    assert known_positive.center_32612[1] == pytest.approx(ANCHOR_Y + 5_000.0, abs=1.0)
    train_ids = {plan.site_id for plan in prep.train_sites}
    assert "ks_hneg_bldg_0001" in train_ids
    assert "ks_hneg_bldg_0001_bg" not in train_ids
    hard_negative = next(plan for plan in prep.train_sites if plan.site_id == "ks_hneg_bldg_0001")
    assert not hard_negative.is_positive
    assert hard_negative.role == "train"
    assert hard_negative.sensitivity == "public"


def test_prepare_ingest_defaults_skip_known_sites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_lat, train_lon = ANCHOR_LAT, ANCHOR_LON
    test_lat, test_lon = _lat_lon_at(-20_000.0, 0.0)
    region = RegionConfig(
        region="synthetic_default_known",
        name="Synthetic default known-site region",
        metric_crs="EPSG:32612",
        bounds=REGION_BOUNDS,
        aois={
            "train_site_alpha": AoiSpec(center=(train_lat, train_lon), role="train"),
            "test_site_alpha": AoiSpec(center=(test_lat, test_lon), role="test"),
        },
    )

    def fake_load_region_config(region_name: str) -> RegionConfig:
        del region_name
        return region

    monkeypatch.setattr(ingest_module, "load_region_config", fake_load_region_config)
    labels = tmp_path / "labels.geojson"
    write_json(
        labels,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "near_test_polygon"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [test_lon - 0.0005, test_lat - 0.0005],
                                [test_lon + 0.0005, test_lat - 0.0005],
                                [test_lon + 0.0005, test_lat + 0.0005],
                                [test_lon - 0.0005, test_lat + 0.0005],
                                [test_lon - 0.0005, test_lat - 0.0005],
                            ]
                        ],
                    },
                }
            ],
        },
    )
    prep = ingest_module._prepare_ingest(
        region_name=region.region,
        labels_path=labels,
        max_train_sites=2,
        max_val_sites=1,
        max_neg_sites=1,
        max_ql1_sites=80,
        tile_size=ingest_module.DEFAULT_TILE_SIZE,
        resolution_m=ingest_module.DEFAULT_RESOLUTION_M,
    )
    assert prep.excluded_polygon_count == 1
    assert [plan.site_id for plan in prep.train_sites if plan.is_positive] == ["train_site_alpha"]
    assert not any(plan.site_id.startswith("ks_") for plan in prep.train_sites)


def test_build_ept_dfm_pipeline_ignores_unreadable_nodes(tmp_path: Path) -> None:
    pipeline = ingest_module.build_ept_dfm_pipeline(
        "https://example.com/ept.json",
        (0.0, 0.0, 10.0, 10.0),
        out_tif=tmp_path / "dem.tif",
    )
    ept_stage = pipeline["pipeline"][0]
    assert ept_stage["type"] == "readers.ept"
    assert ept_stage["ignore_unreadable"] is True
