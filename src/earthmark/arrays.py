"""Shared array helpers for raster and DEM processing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def fill_nonfinite_nearest(
    values: ArrayLike,
    valid: NDArray[np.bool_] | None = None,
    *,
    max_missing_fraction: float | None = None,
    context: str = "array",
) -> NDArray[np.float64]:
    """Fill missing cells with the nearest valid value using EDT indices."""
    array = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(array)
    if valid is not None:
        mask &= np.asarray(valid, dtype=np.bool_)
    if bool(mask.all()):
        return array.copy()
    if not bool(mask.any()):
        msg = f"{context} has no finite cells"
        raise ValueError(msg)
    if max_missing_fraction is not None:
        missing_fraction = float((~mask).mean())
        if missing_fraction > max_missing_fraction:
            msg = f"{context} is {missing_fraction:.1%} missing; refusing to fill"
            raise ValueError(msg)
    indices: Any = ndimage.distance_transform_edt(
        ~mask,
        return_distances=False,
        return_indices=True,
    )
    rows = np.asarray(indices[0], dtype=np.intp)
    cols = np.asarray(indices[1], dtype=np.intp)
    return np.asarray(array[rows, cols], dtype=np.float64)
