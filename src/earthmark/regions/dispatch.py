"""Dispatch a region config to a local, G-LiHT, or 3DEP source.

No consumer hardcodes Arizona paths or EPSG:32612. A region without an explicit
metric CRS gets a local UTM zone estimated from its AOI centroid.
"""

from __future__ import annotations

from pathlib import Path

from earthmark.config import RegionConfig

from .base import RegionSource
from .local import LocalSource, local_source
from .us_3dep import US3DEP


def get_region_source(cfg: RegionConfig) -> RegionSource:
    source = cfg.source.lower()
    if source == "3dep":
        return US3DEP()  # ty: ignore[invalid-explicit-return]
    if source in {"local", "gliht"}:
        root = Path(cfg.data_root) / "source"
        return local_source(
            root,
            resolution_m=cfg.resolution_m,
            metric_crs=cfg.metric_crs or "",
        )
    msg = f"unsupported region source: {cfg.source}"
    raise ValueError(msg)


__all__ = ["LocalSource", "get_region_source"]
