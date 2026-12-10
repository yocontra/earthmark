"""Shared source-adapter types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from earthmark.hashing import sha256_file

__all__ = ["SourceTile", "sha256_file"]


@dataclass(frozen=True, slots=True)
class SourceTile:
    """One manifest-ready tile from an external source."""

    tile_id: str
    source: str
    region: str
    biome: str
    split: str
    crs: str
    gsd_m: float
    fov_m: float
    dem_path: str
    label_path: str = ""
    label_kind: str = "unlabeled"
    license: str = ""
    sha256: str = ""
    cached: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        row = {
            "tile_id": self.tile_id,
            "source": self.source,
            "region": self.region,
            "biome": self.biome,
            "split": self.split,
            "crs": self.crs,
            "gsd_m": self.gsd_m,
            "fov_m": self.fov_m,
            "dem_path": self.dem_path,
            "label_path": self.label_path,
            "label_kind": self.label_kind,
            "license": self.license,
            "sha256": self.sha256,
            "cached": self.cached,
        }
        row.update(self.meta)
        return row
