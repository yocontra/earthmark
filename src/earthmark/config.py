"""Async config loading with validated, strongly typed models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import anyio
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import BBox, LatLon, Sensitivity

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AoiConfig(FrozenModel):
    center: LatLon | None = None
    bbox: BBox | None = None
    buffer_m: int = Field(default=1500, ge=100, le=50_000)
    role: Literal["test", "train", "validation", "test_extra", "negative"]
    sensitivity: Sensitivity = "public"
    project: str = ""

    @model_validator(mode="after")
    def exactly_one_extent(self) -> AoiConfig:
        if (self.center is None) == (self.bbox is None):
            msg = "AOI must define exactly one of center or bbox"
            raise ValueError(msg)
        return self


class RegionConfig(FrozenModel):
    region: str
    name: str
    state: str
    bounds: BBox
    aois: dict[str, AoiConfig]
    test_sites: tuple[str, ...] = ()
    seed_coordinates: dict[str, LatLon] = Field(default_factory=dict)


class PatchConfig(FrozenModel):
    size: int = 112
    positive_per_feature: int = 10
    negative_per_feature: int = 25
    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-4


class UnetConfig(FrozenModel):
    size: int = 512
    batch_size: int = 8
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 8
    pos_weight: float = 10.0
    sigma_manual: float = 6.0
    sigma_weak: float = 20.0


class GateConfig(FrozenModel):
    recall: float = 0.6
    precision: float = 0.3
    fp_per_km2: float = 2.0
    screening_ratio: float = 20.0
    rank1_precision: float = 0.5


class TrainConfig(FrozenModel):
    seed: int = 42
    patch: PatchConfig = PatchConfig()
    unet: UnetConfig = UnetConfig()
    gates: GateConfig = GateConfig()


class EvalConfig(FrozenModel):
    match_min_m: float = 15.0
    match_diameter_factor: float = 0.5
    bootstrap: int = 1000
    bootstrap_seed: int = 42
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7)
    negative_aois: tuple[str, ...] = ("neg_lava", "neg_ag", "neg_forest")


class WebConfig(FrozenModel):
    site_name: str = "LiDAR Archaeology"
    public_url: str = ""
    image_size: int = 1024
    satellite_service: str = (
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export"
    )
    attribution: str = "USGS The National Map: Orthoimagery"


async def read_yaml(path: Path) -> dict[str, Any]:
    text = await anyio.Path(path).read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        msg = f"expected mapping in {path}"
        raise TypeError(msg)
    return parsed


def _resolve(name: str, *, region: bool = False) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    if region:
        return CONFIG_DIR / "regions" / f"{name}.yaml"
    return CONFIG_DIR / (name if name.endswith(".yaml") else f"{name}.yaml")


async def load_region(region: str = "az") -> RegionConfig:
    return RegionConfig.model_validate(await read_yaml(_resolve(region, region=True)))


async def load_train(path: str = "train_az") -> TrainConfig:
    return TrainConfig.model_validate(await read_yaml(_resolve(path)))


async def load_eval(path: str = "eval") -> EvalConfig:
    return EvalConfig.model_validate(await read_yaml(_resolve(path)))


async def load_web(path: str = "web") -> WebConfig:
    return WebConfig.model_validate(await read_yaml(_resolve(path)))


def project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)
