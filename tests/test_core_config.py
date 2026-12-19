"""Tests for core geospatial, hashing, JSON, and configuration utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

import earthmark
from earthmark.config import (
    AoiSpec,
    PipelineConfig,
    ProposerConfig,
    RegionConfig,
    ReliefConfig,
    VetoConfig,
    load_region_config,
)
from earthmark.geo import (
    bbox_around,
    bbox_intersects,
    haversine_m,
    round_coords_for_public,
)
from earthmark.hashing import sha256_bytes, sha256_file
from earthmark.jsonio import read_json, write_json

EXPECTED_TEST_NAMES = frozenset(
    {
        "circlestone",
        "cane_spring",
        "chaco_bonito",
        "aztec_ruins",
        "puerco_pueblo",
        "agate_house_pueblo",
        "crack_in_rock_pueblo",
        "tusayan_ruin",
        "goat_hill_site",
        "honey_bee_village",
        "presidio_terrenate",
        "bright_angel_site",
    }
)
EXPECTED_VAL_NAMES = frozenset({"casa_grande", "tuzigoot", "sears_kay"})
EXPECTED_TRAIN_NAMES = frozenset(
    {
        "perry_mesa",
        "wupatki_pueblo",
        "citadel",
        "wukoki",
        "lomaki",
        "pueblo_grande",
        "besh_ba_gowah",
        "kinishba",
        "montezuma_well",
        "elden_pueblo",
        "homolovi",
    }
)
EXPECTED_NEGATIVE_NAMES = frozenset(
    {
        "neg_lava_east",
        "neg_mesa_rim",
        "neg_canyon_bench",
        "neg_ag_east",
        "neg_mining",
        "neg_modern_earthworks",
        "neg_urban_phx",
        "neg_forest_east",
    }
)


def _southwest() -> RegionConfig:
    return load_region_config("us_southwest")


def _region_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "region": "test_region",
        "name": "Test Region",
        "metric_crs": "EPSG:32612",
        "resolution_m": 0.5,
        "bounds": [-112.0, 32.0, -110.0, 34.0],
        "max_cache_gb": 4.0,
        "aois": {
            "site": {"role": "test", "center": [33.0, -111.0]},
            "control": {"role": "negative_control", "bbox": [-111.5, 32.5, -111.4, 32.6]},
        },
    }
    payload.update(overrides)
    return payload


def test_package_version() -> None:
    assert earthmark.__version__ == "0.2.0"


# --------------------------------------------------------------------- geo


def test_bbox_around_orders_lon_lat_and_scales_with_latitude() -> None:
    box = bbox_around(35.0, -111.0, 1000.0)
    lon_min, lat_min, lon_max, lat_max = box
    assert lon_min < -111.0 < lon_max
    assert lat_min < 35.0 < lat_max
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    assert lat_span == pytest.approx(2000.0 / 111_320.0)
    assert lon_span > lat_span
    assert lon_span == pytest.approx(lat_span / math.cos(math.radians(35.0)), rel=1e-3)


@pytest.mark.parametrize(
    ("lat", "lon", "buffer_m"),
    [(95.0, 0.0, 100.0), (0.0, 181.0, 100.0), (0.0, 0.0, -1.0)],
)
def test_bbox_around_rejects_invalid_inputs(lat: float, lon: float, buffer_m: float) -> None:
    with pytest.raises(ValueError, match=r"out of range|non-negative"):
        bbox_around(lat, lon, buffer_m)


def test_bbox_intersects_detects_overlap_touch_and_separation() -> None:
    base = (-112.0, 33.0, -111.0, 34.0)
    assert bbox_intersects(base, (-111.5, 33.5, -110.0, 34.5))
    assert bbox_intersects(base, (-111.0, 33.0, -110.0, 34.0))
    assert not bbox_intersects(base, (-110.0, 33.0, -109.0, 34.0))
    assert not bbox_intersects(base, (-111.5, 34.5, -110.5, 35.5))


def test_bbox_intersects_rejects_malformed_boxes() -> None:
    with pytest.raises(ValueError, match="four"):
        bbox_intersects((0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0))


def test_haversine_m_matches_known_distances() -> None:
    assert haversine_m(33.4775, -111.1343, 33.4775, -111.1343) == 0.0
    one_degree = haversine_m(0.0, 0.0, 1.0, 0.0)
    assert one_degree == pytest.approx(111_195.08, rel=1e-6)
    assert haversine_m(0.0, 0.0, 0.0, 1.0) == pytest.approx(one_degree, rel=1e-9)
    forward = haversine_m(33.4775, -111.1343, 33.546686, -111.049225)
    reverse = haversine_m(33.546686, -111.049225, 33.4775, -111.1343)
    assert forward == pytest.approx(reverse)
    assert forward == pytest.approx(11_000.0, abs=200.0)


def test_haversine_m_rejects_invalid_coordinates() -> None:
    with pytest.raises(ValueError, match="latitude"):
        haversine_m(91.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="longitude"):
        haversine_m(0.0, -181.0, 0.0, 0.0)


def test_round_coords_for_public_rounds_to_public_precision() -> None:
    assert round_coords_for_public(33.47751234, -111.13434567) == (33.478, -111.134)
    assert round_coords_for_public(36.0604, -107.9616, decimals=2) == (36.06, -107.96)
    assert round_coords_for_public(0.1234, 0.5678, decimals=0) == (0.0, 1.0)


def test_round_coords_for_public_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        round_coords_for_public(33.0, -111.0, decimals=-1)
    with pytest.raises(ValueError, match="latitude"):
        round_coords_for_public(100.0, -111.0)
    with pytest.raises(ValueError, match="longitude"):
        round_coords_for_public(33.0, 200.0)


# ----------------------------------------------------------------- hashing


def test_sha256_bytes_known_vectors() -> None:
    assert sha256_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert (
        sha256_bytes(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_sha256_file_streams_and_matches_bytes(tmp_path: Path) -> None:
    data = b"earthmark" * 1000
    path = tmp_path / "sample.bin"
    path.write_bytes(data)
    assert sha256_file(path) == sha256_bytes(data)
    assert sha256_file(path, chunk_size=7) == sha256_bytes(data)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert sha256_file(empty) == sha256_bytes(b"")


def test_sha256_file_rejects_bad_chunk_size_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="positive"):
        sha256_file(path, chunk_size=0)
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.bin")


# ------------------------------------------------------------------- jsonio


def test_write_json_is_atomic_sorted_and_roundtrips(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "payload.json"
    payload = {"b": [1, 2.5, None], "a": {"flag": True, "name": "earthmark"}}
    write_json(target, payload)
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.index('"a"') < text.index('"b"')
    assert read_json(target) == payload
    assert [entry.name for entry in target.parent.iterdir()] == ["payload.json"]


def test_write_json_overwrites_existing_and_preserves_types(tmp_path: Path) -> None:
    target = tmp_path / "data.json"
    write_json(target, {"values": [1, 2, 3]})
    write_json(target, ["replaced", 4.5, False])
    assert read_json(target) == ["replaced", 4.5, False]


def test_read_json_rejects_invalid_json(tmp_path: Path) -> None:
    target = tmp_path / "broken.json"
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_json(target)


# ------------------------------------------------------------------- config


def test_load_region_config_reads_southwest_metadata() -> None:
    config = _southwest()
    assert config.region == "us_southwest"
    assert config.name == "US Southwest D1 (Arizona & Four Corners)"
    assert config.metric_crs == "EPSG:32612"
    assert config.resolution_m == 0.5
    assert config.max_cache_gb == 4.0
    assert config.bounds == (-114.82, 31.33, -107.0, 37.2)
    assert load_region_config() == config


def test_load_region_config_accepts_repo_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "configs" / "regions" / "us_southwest.yaml"
    assert load_region_config(config_path) == load_region_config("us_southwest")


def test_region_role_groups_are_curated_and_disjoint() -> None:
    config = _southwest()
    test_aois = config.aois_for_role("test")
    val_aois = config.aois_for_role("val")
    train_aois = config.aois_for_role("train")
    negative_aois = config.aois_for_role("negative_control")

    assert set(test_aois) == EXPECTED_TEST_NAMES
    assert set(val_aois) == EXPECTED_VAL_NAMES
    assert set(train_aois) == EXPECTED_TRAIN_NAMES
    assert set(negative_aois) == EXPECTED_NEGATIVE_NAMES
    assert len(test_aois) >= 4
    assert len(val_aois) == 3
    assert len(train_aois) >= 10
    assert len(negative_aois) >= 8
    assert config.role_names("val") == ("casa_grande", "tuzigoot", "sears_kay")

    groups = [set(test_aois), set(val_aois), set(train_aois), set(negative_aois)]
    for index, group in enumerate(groups):
        for other in groups[index + 1 :]:
            assert group.isdisjoint(other)
    assert set().union(*groups) == set(config.aois)

    for name in test_aois:
        assert config.aoi(name).role == "test"
        assert config.aoi(name).sensitivity == "public"
    for name in val_aois:
        assert config.aoi(name).role == "val"
        assert config.aoi(name).sensitivity == "public"
    for name in train_aois:
        assert config.aoi(name).role == "train"
        assert config.aoi(name).sensitivity == "public"
    for name in negative_aois:
        assert config.aoi(name).role == "negative_control"
        assert config.aoi(name).sensitivity == "public"


def test_public_coordinates_match_curated_sites() -> None:
    config = _southwest()
    assert config.aoi("circlestone").center == (33.4775, -111.1343)
    assert config.aoi("cane_spring").center == (33.546686, -111.049225)
    assert config.aoi("chaco_bonito").center == (36.0604, -107.9616)
    assert config.aoi("aztec_ruins").center == (36.8369, -107.9999)
    assert config.aoi("casa_grande").center == (32.9962, -111.5326)
    assert config.aoi("tuzigoot").center == (34.7706, -112.0264)
    assert config.aoi("sears_kay").center == (33.9, -111.85)
    assert config.aoi("perry_mesa").bbox == (-112.035861, 34.191017, -112.014139, 34.208983)
    assert config.aoi("homolovi").bbox == (-110.655485, 35.027208, -110.644515, 35.036192)


def test_all_aois_lie_inside_region_bounds() -> None:
    config = _southwest()
    lon_min, lat_min, lon_max, lat_max = config.bounds
    for name, aoi in config.aois.items():
        if aoi.center is not None:
            lat, lon = aoi.center
            assert lat_min <= lat <= lat_max, name
            assert lon_min <= lon <= lon_max, name
        else:
            box = aoi.bbox
            assert box is not None, name
            assert lon_min <= box[0] < box[2] <= lon_max, name
            assert lat_min <= box[1] < box[3] <= lat_max, name


def test_unknown_aoi_raises_key_error() -> None:
    with pytest.raises(KeyError, match="missing"):
        _southwest().aoi("missing")


@pytest.mark.parametrize(
    "aoi",
    [
        {"role": "test"},
        {"role": "test", "center": [33.0, -111.0], "bbox": [-112.0, 32.0, -110.0, 34.0]},
        {"role": "holdout", "center": [33.0, -111.0]},
        {"role": "test", "center": [33.0, -111.0], "sensitivity": "secret"},
        {"role": "test", "center": [95.0, -111.0]},
        {"role": "test", "center": [33.0, -200.0]},
        {"role": "test", "bbox": [-110.0, 32.0, -112.0, 34.0]},
        {"role": "test", "center": [33.0, -111.0], "buffer_m": 0},
        {"role": "test", "center": [33.0, -111.0], "extra": 1},
        {"role": "test", "bbox": [-112.0, 32.0, -110.0, 34.0, 35.0]},
    ],
)
def test_invalid_aoi_specs_are_rejected(aoi: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AoiSpec.model_validate(aoi)


def test_valid_region_payload_parses() -> None:
    config = RegionConfig.model_validate(_region_payload())
    assert set(config.aois) == {"site", "control"}
    assert config.aoi("site").role == "test"
    with pytest.raises(KeyError):
        config.aoi("missing")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"bounds": [-110.0, 32.0, -112.0, 34.0]}, "longitude"),
        ({"bounds": [-112.0, 34.0, -110.0, 32.0]}, "latitude"),
        ({"bounds": [-112.0, -95.0, -110.0, 34.0]}, "latitude"),
        ({"resolution_m": 0.0}, "greater than 0"),
        ({"max_cache_gb": -1.0}, "greater than 0"),
        ({"aois": {}}, "at least 1"),
        ({"aois": {"site": {"role": "test", "center": [40.0, -111.0]}}}, "outside"),
        ({"aois": {"Bad-Name": {"role": "test", "center": [33.0, -111.0]}}}, "identifier"),
        ({"region": "Bad Region"}, "pattern"),
        ({"metric_crs": ""}, "at least 1"),
        ({"unknown_key": True}, "Extra inputs"),
    ],
)
def test_invalid_region_configs_are_rejected(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        RegionConfig.model_validate(_region_payload(**overrides))


def test_load_region_config_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        load_region_config(bad)


def test_load_region_config_rejects_unknown_region_name(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_region_config(tmp_path / "does_not_exist.yaml")


def test_relief_config_defaults_to_eight_unique_bands() -> None:
    relief = ReliefConfig()
    assert len(relief.bands) == 8
    assert len(set(relief.bands)) == 8
    with pytest.raises(ValidationError, match="unique"):
        ReliefConfig(bands=("dem", "dem"))
    with pytest.raises(ValidationError):
        ReliefConfig(hillshade_azimuth_deg=360.0)
    with pytest.raises(ValidationError):
        ReliefConfig(svf_radius_m=0.0)


def test_veto_and_proposer_config_validation() -> None:
    veto = VetoConfig()
    assert veto.max_slope_deg == 25.0
    with pytest.raises(ValidationError, match="min_elevation_m"):
        VetoConfig(min_elevation_m=5000.0, max_elevation_m=100.0)
    with pytest.raises(ValidationError, match="min_area_m2"):
        VetoConfig(min_area_m2=500.0, max_area_m2=100.0)

    proposer = ProposerConfig()
    assert proposer.tile_stride <= proposer.tile_size
    with pytest.raises(ValidationError, match="tile_stride"):
        ProposerConfig(tile_size=256, tile_stride=512)
    with pytest.raises(ValidationError, match="greater than 0"):
        ProposerConfig(tile_size=0)


def test_pipeline_config_composes_region_and_stage_defaults() -> None:
    region = _southwest()
    pipeline = PipelineConfig(region=region)
    assert pipeline.region == region
    assert pipeline.relief == ReliefConfig()
    assert pipeline.vetoes == VetoConfig()
    assert pipeline.proposer == ProposerConfig()
    assert pipeline.seed == 42
    assert pipeline.data_root == "data_v2"
    assert pipeline.runs_root == "runs_v2"
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate({"region": region.model_dump(), "extra": 1})
