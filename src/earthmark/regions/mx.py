"""Mexico G-LiHT Yucatan adapter (CC BY 4.0 local COG/LAZ)."""

from __future__ import annotations

from pathlib import Path

from .local import LocalSource, local_source


def gliht_source(root: Path, *, resolution_m: float = 0.5) -> LocalSource:
    """Return a local G-LiHT source; the operator supplies the CC BY 4.0 tiles."""
    return local_source(root, resolution_m=resolution_m, metric_crs="EPSG:32616")
