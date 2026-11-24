"""Coverage audit across AOIs without enumerating the national tile catalog."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import anyio
import pandas as pd

from earthmark.config import RegionConfig
from earthmark.regions.us_3dep import US3DEP


async def build_coverage(cfg: RegionConfig, out: Path) -> Path:
    """Query per-AOI DEM/LPC totals and write a flat CSV plus project inventory."""
    source = US3DEP()
    dem_counts, lidar_counts = await _counts(source, cfg)
    projects = await source.discover_projects()
    rows = [
        {
            "region": cfg.region,
            "aoi": name,
            "role": aoi.role,
            "sensitivity": aoi.sensitivity,
            "dem_tiles": dem_counts.get(name, 0),
            "lidar_tiles": lidar_counts.get(name, 0),
            "project": aoi.project,
        }
        for name, aoi in cfg.aois.items()
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    await anyio.to_thread.run_sync(partial(frame.to_csv, out, index=False))
    inventory = out.parent / "az_projects.txt"
    await anyio.Path(inventory).write_text("\n".join(projects) + "\n", encoding="utf-8")
    return out


async def _counts(source: US3DEP, cfg: RegionConfig) -> tuple[dict[str, int], dict[str, int]]:
    dem = await source.coverage(cfg, kind="dem")
    lidar = await source.coverage(cfg, kind="lidar")
    return dem, lidar
