"""Typed, serializable domain objects shared across the pipeline."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

BBox = Annotated[tuple[float, float, float, float], Field(description="minx,miny,maxx,maxy")]
LatLon = Annotated[tuple[float, float], Field(description="lat,lon in EPSG:4326")]
Sensitivity = Literal["public", "restricted"]
Rank = Literal["I", "II", "III"]
VerificationLevel = Literal["L0_candidate", "L1_lidar", "L2_corroborated", "L3_reviewed"]
Confidence = Literal["high", "medium", "low"]


class DomainModel(BaseModel):
    """Strict immutable model for records crossing module boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DemTile(DomainModel):
    tile_id: str
    name: str
    url: str
    bbox: BBox
    size_bytes: int = 0
    project: str = ""
    publication_date: str = ""
    crs: str = "EPSG:4326"
    resolution_m: float = 1.0


class LidarTile(DomainModel):
    tile_id: str
    name: str
    url: str
    bbox: BBox
    size_bytes: int = 0
    project: str = ""
    publication_date: str = ""
    format: Literal["laz", "las", "ept"] = "laz"
    quality_level: str = ""
    synthetic_fraction: float | None = None
    class2_fraction: float | None = None
    point_density: float | None = None


class Site(DomainModel):
    site_id: str
    name: str
    region: str
    lat: float
    lon: float
    type: str = "unknown_structure"
    source: str = ""
    source_url: str = ""
    sensitivity: Sensitivity = "public"
    verified: bool = False
    notes: str = ""
    aoi: str = ""


class Feature(DomainModel):
    feature_id: str
    site_id: str
    type: str
    geometry_wkt: str
    confidence: Confidence = "medium"
    annotator: str = "weak"
    date: str = ""
    notes: str = ""
    split: int = -1
    sensitive: bool = False


class Candidate(DomainModel):
    candidate_id: str
    aoi: str
    lon: float
    lat: float
    score: float
    patch_score: float = 0.0
    unet_score: float = 0.0
    rank: Rank = "III"
    area_m2: float = 0.0
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    source: str = ""
    model_run_id: str = ""
    geometry_wkt: str = ""
    bbox_center: tuple[float, float] | None = None
    bbox_size_m: tuple[float, float] | None = None
    predicted_iou: float | None = None
    bbox_center_error_m: float | None = None
    bbox_corner_error_m: float | None = None
    ordinal_rank: int = 0


class Finding(DomainModel):
    finding_id: str
    site_id: str
    name: str
    region: str
    county: str
    lat: float
    lon: float
    public_lat: float | None
    public_lon: float | None
    type: str
    model_score: float
    patch_score: float
    unet_score: float
    rank: Rank
    verification_level: VerificationLevel
    verification_notes: str = ""
    evidence_urls: tuple[str, ...] = ()
    screening_minutes: float = 0.0
    public: bool = False
    sensitive: bool = True
    reviewer: str = ""
    date: str = ""
    model_run_id: str = ""
