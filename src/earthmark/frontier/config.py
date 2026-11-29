"""Configuration and small typed value objects for the frontier pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

DEFAULT_CONFIG: Final[Path] = Path("configs/frontier_omni.yaml")
VIEW_NAMES: Final[tuple[str, ...]] = (
    "dem",
    "slrm_5m",
    "svf_5m",
    "positive_openness_5m",
    "slope",
    "hillshade_315",
    "hillshade_45",
    "lrm",
)
LOCALIZER_BANDS: Final[tuple[str, ...]] = VIEW_NAMES[:6]
TYPE_NAMES: Final[tuple[str, ...]] = (
    "enclosure",
    "compound",
    "room_block",
    "mound",
    "linear",
    "hydrology",
    "none",
)
BOUNDARY_LEVELS: Final[int] = 5


@dataclass(frozen=True, slots=True)
class FrontierConfig:
    """Validated view of ``configs/frontier_omni.yaml``."""

    data_root: Path = Path("data/frontier")
    cache_gb: float = 30.0
    tile_px: int = 512
    views: int = 8
    resolution_m: float = 0.5
    seed: int = 42
    localizer: dict[str, Any] = field(default_factory=dict)
    world_model: dict[str, Any] = field(default_factory=dict)
    vlm: dict[str, Any] = field(default_factory=dict)
    jev_teacher: dict[str, Any] = field(default_factory=dict)
    micro_jev: dict[str, Any] = field(default_factory=dict)
    self_play: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG) -> FrontierConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"{path} must contain a YAML mapping"
            raise TypeError(msg)
        data = dict(raw)
        data["data_root"] = Path(data.get("data_root", "data/frontier"))
        if int(data.get("views", 8)) != len(VIEW_NAMES):
            msg = f"views must be {len(VIEW_NAMES)}"
            raise ValueError(msg)
        return cls(**data)

    def gate(self, name: str) -> float:
        value = self.gates.get(name)
        if value is None:
            msg = f"missing gate {name!r}"
            raise KeyError(msg)
        return float(value)


def load_config(path: Path | str | None = None) -> FrontierConfig:
    """Load the frontier config, using the repository default when omitted."""
    return FrontierConfig.load(path or DEFAULT_CONFIG)
