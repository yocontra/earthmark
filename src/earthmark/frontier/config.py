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
_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {"data_root", "views", "seed", "localizer", "micro_jev", "gates"}
)
_SUB_MAP_KEYS: Final[dict[str, frozenset[str]]] = {
    "localizer": frozenset({"epochs", "lr"}),
    "micro_jev": frozenset({"qat_from_epoch"}),
    "gates": frozenset({"chactun_ap", "az_min_area_m2", "az_recall", "az_fp_per_km2"}),
}


@dataclass(frozen=True, slots=True)
class FrontierConfig:
    """Validated view of ``configs/frontier_omni.yaml``."""

    data_root: Path = Path("data/frontier")
    views: int = 8
    seed: int = 42
    localizer: dict[str, Any] = field(default_factory=dict)
    micro_jev: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG) -> FrontierConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"{path} must contain a YAML mapping"
            raise TypeError(msg)
        data = dict(raw)
        unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
        if unknown:
            msg = f"unknown frontier config keys: {unknown}"
            raise ValueError(msg)
        for section, allowed in _SUB_MAP_KEYS.items():
            if section not in data:
                continue
            values = data[section]
            if not isinstance(values, dict):
                msg = f"{section} must be a YAML mapping"
                raise TypeError(msg)
            unknown = sorted({str(key) for key in values} - allowed)
            if unknown:
                msg = f"unknown {section} keys: {unknown}"
                raise ValueError(msg)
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
