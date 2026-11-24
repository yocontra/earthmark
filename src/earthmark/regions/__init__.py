from __future__ import annotations

from .us_3dep import US3DEP

__all__ = ["US3DEP", "get_source"]

_SUPPORTED: frozenset[str] = frozenset({"az", "nm", "ut", "co", "us"})


def get_source(region: str = "az") -> US3DEP:
    """Return the region source adapter for a US state/region code."""
    key = region.lower()
    if key in _SUPPORTED:
        return US3DEP()
    msg = f"unsupported region source: {region}"
    raise ValueError(msg)
