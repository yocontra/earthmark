"""Strongly typed configuration models for Earthmark v2."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from earthmark.geo import BBox, LatLon

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
REGION_DIR = CONFIG_DIR / "regions"

_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")

type AoiRole = Literal["train", "val", "test", "negative_control"]
type SensitivityLevel = Literal["public", "restricted", "sensitive"]


class FrozenModel(BaseModel):
    """Base model that forbids unknown fields and mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_bbox(bounds: BBox, *, label: str) -> None:
    lon_min, lat_min, lon_max, lat_max = bounds
    if lon_min >= lon_max:
        msg = f"{label} longitude bounds must be increasing: {bounds}"
        raise ValueError(msg)
    if lat_min >= lat_max:
        msg = f"{label} latitude bounds must be increasing: {bounds}"
        raise ValueError(msg)
    if lon_min < -180.0 or lon_max > 180.0:
        msg = f"{label} longitude out of range: {bounds}"
        raise ValueError(msg)
    if lat_min < -90.0 or lat_max > 90.0:
        msg = f"{label} latitude out of range: {bounds}"
        raise ValueError(msg)


class AoiSpec(FrozenModel):
    """One public site or negative-control area of interest."""

    center: LatLon | None = None
    bbox: BBox | None = None
    buffer_m: float = Field(default=1200.0, gt=0.0, le=50_000.0)
    role: AoiRole
    sensitivity: SensitivityLevel = "public"
    project: str = ""
    notes: str = ""

    @field_validator("center")
    @classmethod
    def validate_center(cls, value: LatLon | None) -> LatLon | None:
        if value is None:
            return None
        lat, lon = value
        if not -90.0 <= lat <= 90.0:
            msg = f"center latitude out of range: {lat}"
            raise ValueError(msg)
        if not -180.0 <= lon <= 180.0:
            msg = f"center longitude out of range: {lon}"
            raise ValueError(msg)
        return value

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: BBox | None) -> BBox | None:
        if value is not None:
            _validate_bbox(value, label="AOI bbox")
        return value

    @model_validator(mode="after")
    def exactly_one_extent(self) -> Self:
        if (self.center is None) == (self.bbox is None):
            msg = "AOI must define exactly one of center or bbox"
            raise ValueError(msg)
        return self


class RegionConfig(FrozenModel):
    """Region metadata and curated, role-labelled AOIs."""

    region: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=1)
    metric_crs: str = Field(min_length=1)
    resolution_m: float = Field(default=0.5, gt=0.0)
    bounds: BBox
    max_cache_gb: float = Field(default=4.0, gt=0.0)
    aois: dict[str, AoiSpec] = Field(min_length=1)

    @field_validator("bounds")
    @classmethod
    def validate_bounds(cls, value: BBox) -> BBox:
        _validate_bbox(value, label="region bounds")
        return value

    @model_validator(mode="after")
    def validate_aois(self) -> Self:
        lon_min, lat_min, lon_max, lat_max = self.bounds
        for name, aoi in self.aois.items():
            if _NAME_PATTERN.fullmatch(name) is None:
                msg = f"AOI name must be a lowercase identifier: {name!r}"
                raise ValueError(msg)
            if aoi.center is not None:
                lat, lon = aoi.center
                if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                    msg = f"AOI {name!r} center lies outside region bounds"
                    raise ValueError(msg)
            elif aoi.bbox is not None:
                bbox_lon_min, bbox_lat_min, bbox_lon_max, bbox_lat_max = aoi.bbox
                inside = (
                    lon_min <= bbox_lon_min
                    and bbox_lon_max <= lon_max
                    and lat_min <= bbox_lat_min
                    and bbox_lat_max <= lat_max
                )
                if not inside:
                    msg = f"AOI {name!r} bbox lies outside region bounds"
                    raise ValueError(msg)
        return self

    def aoi(self, name: str) -> AoiSpec:
        """Return one AOI by name."""
        try:
            return self.aois[name]
        except KeyError:
            msg = f"unknown AOI {name!r} in region {self.region!r}"
            raise KeyError(msg) from None

    def aois_for_role(self, role: AoiRole) -> dict[str, AoiSpec]:
        """Return all AOIs assigned to a role, keyed by name."""
        return {name: aoi for name, aoi in self.aois.items() if aoi.role == role}

    def role_names(self, role: AoiRole) -> tuple[str, ...]:
        """Return AOI names assigned to a role in config order."""
        return tuple(name for name, aoi in self.aois.items() if aoi.role == role)


def _resolve_region_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    if candidate.suffix == ".yaml":
        candidate = candidate.with_suffix("")
    return REGION_DIR / f"{candidate.name}.yaml"


def load_region_config(name_or_path: str | Path = "us_southwest") -> RegionConfig:
    """Load and validate a region configuration from YAML."""
    path = _resolve_region_path(name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"expected a mapping in region config {path}"
        raise TypeError(msg)
    return RegionConfig.model_validate(raw)
