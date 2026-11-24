"""Protocol implemented by all region adapters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from earthmark.types import DemTile, LidarTile


class RegionSource(Protocol):
    async def query_dem(self, bbox: Sequence[float], max_items: int = 1000) -> list[DemTile]: ...

    async def query_lidar(
        self, bbox: Sequence[float], max_items: int = 1000
    ) -> list[LidarTile]: ...

    async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path: ...
