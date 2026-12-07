"""TerrainForge: on-the-fly terrain with exact archaeological masks.

The generator is deliberately procedural: no stored imagery, no human labels,
and every positive primitive has an exact raster mask. Distribution is 70%
positive, 20% modern hard negative, 10% empty. Hard negatives are essential:
they teach the proposal stage that a rectangle is not automatically archaeology.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import cv2
import numpy as np

from earthmark.frontier.views import derive_views, save_montage

if TYPE_CHECKING:
    from pathlib import Path

SIZE: Final[int] = 512
POSITIVE_FRACTION: Final[float] = 0.70
HARD_NEGATIVE_FRACTION: Final[float] = 0.20
MOUND_HEIGHT_M: Final[float] = 0.8
CANAL_DEPTH_M: Final[float] = -0.5
NODATA_FLOOR: Final[float] = -9998.0
MAX_SLOPE_DEG: Final[float] = 18.0
PRIMITIVES: Final[tuple[str, ...]] = (
    "ring",
    "compound",
    "room_block",
    "mound",
    "linear",
    "hydrology",
)


@dataclass(slots=True)
class SyntheticTile:
    """One generated tile and its exact supervision."""

    seed: int
    views: np.ndarray
    mask: np.ndarray
    label: int
    category: str
    primitive: str
    resolution_m: float
    meta: dict[str, Any]


def _fbm(rng: np.random.Generator, size: int, *, octaves: int = 5) -> np.ndarray:
    field = np.zeros((size, size), dtype=np.float32)
    amplitude = 1.0
    total = 0.0
    for octave in range(octaves):
        cells = max(2, 2 ** (octave + 2))
        coarse = rng.normal(size=(cells, cells)).astype(np.float32)
        noise = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
        field += amplitude * noise
        total += amplitude
        amplitude *= 0.52
    field /= max(total, 1e-6)
    return field


def _earth(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    background = _fbm(rng, size, octaves=6) * 1.7
    fine = _fbm(rng, size, octaves=2) * 0.25
    xx = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    yy = np.linspace(-1.0, 1.0, size, dtype=np.float32)[:, None]
    angle = rng.uniform(0.0, math.tau)
    slope = rng.uniform(0.0, MAX_SLOPE_DEG)
    gradient = (
        (math.cos(angle) * xx + math.sin(angle) * yy) * math.tan(math.radians(slope)) * size * 0.5
    )
    dem = (background + fine + gradient + rng.uniform(-2.0, 2.0)).astype(np.float32)
    dem = cv2.GaussianBlur(dem, (0, 0), 0.8)
    valid = np.ones((size, size), dtype=bool)
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.integers(0, size, size=2)
            radius = int(rng.integers(8, 35))
            cv2.circle(valid.view(np.uint8), (int(cx), int(cy)), radius, 0, -1)
    return dem, valid


def _draw_rect(
    dem: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    thickness: int,
    height: float,
) -> None:
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness)
    cv2.rectangle(
        dem,
        (x0, y0),
        (x1, y1),
        float(dem[max(0, y0), max(0, x0)] + height),
        thickness,
    )


def _positive(rng: np.random.Generator, dem: np.ndarray) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Draw visible walls into dem and return the filled outer target mask."""
    size = dem.shape[0]
    walls = np.zeros((size, size), dtype=np.uint8)
    target = np.zeros((size, size), dtype=np.uint8)
    primitive = str(rng.choice(PRIMITIVES))
    meta: dict[str, Any] = {"primitive": primitive}
    cx = int(rng.integers(size // 5, size * 4 // 5))
    cy = int(rng.integers(size // 5, size * 4 // 5))
    wall = int(rng.integers(1, 4))
    height = float(rng.uniform(0.25, 1.2))

    if primitive == "ring":
        radius = int(rng.integers(8, 65))
        cv2.circle(walls, (cx, cy), radius, 255, wall)
        cv2.circle(target, (cx, cy), radius, 255, -1)
        for _ in range(int(rng.integers(0, 4))):
            a0 = rng.uniform(0, 360)
            cv2.ellipse(walls, (cx, cy), (radius, radius), 0, a0, a0 + 25, 0, wall)
        cv2.circle(dem, (cx, cy), radius, float(dem[cy, cx] + height), wall)
        meta.update({"radius_m": radius * 0.5, "gaps": int(rng.integers(0, 4))})
    elif primitive == "compound":
        w = int(rng.integers(20, 160))
        h = int(rng.integers(20, 120))
        x0, y0 = cx - w // 2, cy - h // 2
        x1, y1 = x0 + w, y0 + h
        _draw_rect(dem, walls, x0, y0, x1, y1, wall + 1, height)
        cv2.rectangle(target, (x0, y0), (x1, y1), 255, -1)
        for _ in range(int(rng.integers(0, 5))):
            if rng.random() < 0.5:
                x = int(rng.integers(x0 + 4, max(x0 + 5, x1 - 4)))
                _draw_rect(dem, walls, x, y0, x, y1, wall, height * 0.85)
            else:
                y = int(rng.integers(y0 + 4, max(y0 + 5, y1 - 4)))
                _draw_rect(dem, walls, x0, y, x1, y, wall, height * 0.85)
        meta.update({"width_m": w * 0.5, "height_m": h * 0.5})
    elif primitive == "room_block":
        rooms = int(rng.integers(3, 25))
        x0 = cx - int(rng.integers(30, 100))
        y0 = cy - int(rng.integers(20, 80))
        for _ in range(rooms):
            w = int(rng.integers(8, 30))
            h = int(rng.integers(8, 24))
            x = x0 + int(rng.integers(0, 55))
            y = y0 + int(rng.integers(0, 45))
            _draw_rect(dem, walls, x, y, x + w, y + h, wall, height)
            cv2.rectangle(target, (x, y), (x + w, y + h), 255, -1)
        meta["rooms"] = rooms
    elif primitive == "mound":
        radius = int(rng.integers(12, 90))
        cv2.ellipse(
            target, (cx, cy), (radius, int(radius * rng.uniform(0.6, 1.0))), 0, 0, 360, 255, -1
        )
        dem += (
            cv2.GaussianBlur(target.astype(np.float32) / 255.0, (0, 0), radius * 0.35)
            * MOUND_HEIGHT_M
        )
        meta["radius_m"] = radius * 0.5
    elif primitive == "linear":
        p0 = (int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10)))
        p1 = (int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10)))
        cv2.line(walls, p0, p1, 255, wall + 1)
        cv2.line(target, p0, p1, 255, max(wall + 2, 5))
        cv2.line(dem, p0, p1, float(dem[p0[1], p0[0]] + height), wall + 1)
        meta["length_m"] = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 0.5)
    else:  # hydrology
        pts = np.array(
            [
                [int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10))]
                for _ in range(4)
            ],
            dtype=np.int32,
        )
        cv2.polylines(walls, [pts], isClosed=False, color=255, thickness=wall + 2)
        cv2.polylines(target, [pts], isClosed=False, color=255, thickness=5)
        cv2.polylines(
            dem,
            [pts],
            isClosed=False,
            color=float(dem[pts[0, 1], pts[0, 0]] + CANAL_DEPTH_M),
            thickness=wall + 2,
        )
        meta["length_m"] = float(cv2.arcLength(pts.astype(np.float32), closed=False) * 0.5)

    meta["wall_pixels"] = int((walls > 0).sum())
    return target, primitive, meta


def _hard_negative(rng: np.random.Generator, dem: np.ndarray) -> dict[str, Any]:
    size = dem.shape[0]
    kind = str(
        rng.choice(["pad", "road", "parking", "tank", "quarry", "lava", "tree_throw", "pipeline"])
    )
    meta: dict[str, Any] = {"hard_negative": kind}
    cx = int(rng.integers(size // 6, size * 5 // 6))
    cy = int(rng.integers(size // 6, size * 5 // 6))
    if kind == "pad":
        w, h = int(rng.integers(55, 190)), int(rng.integers(45, 160))
        x0, y0 = cx - w // 2, cy - h // 2
        cv2.rectangle(dem, (x0, y0), (x0 + w, y0 + h), float(dem[cy, cx] + 0.4), -1)
        cv2.rectangle(dem, (x0, y0), (x0 + w, y0 + h), float(dem[cy, cx] + 0.9), 3)
    elif kind == "road":
        p0 = (0, int(rng.integers(0, size)))
        p1 = (size - 1, int(rng.integers(0, size)))
        cv2.line(dem, p0, p1, float(dem[cy, cx] + 0.2), int(rng.integers(10, 22)))
    elif kind == "parking":
        x0, y0 = cx - 90, cy - 60
        cv2.rectangle(dem, (x0, y0), (x0 + 180, y0 + 120), float(dem[cy, cx] + 0.1), -1)
        for x in range(x0 + 5, x0 + 175, 16):
            cv2.line(dem, (x, y0 + 4), (x, y0 + 116), float(dem[cy, cx] + 0.35), 1)
    elif kind == "tank":
        cv2.circle(dem, (cx, cy), int(rng.integers(12, 45)), float(dem[cy, cx] + 2.0), 3)
    elif kind == "quarry":
        radius = int(rng.integers(25, 100))
        cv2.circle(dem, (cx, cy), radius, float(dem[cy, cx] - 3.5), -1)
        cv2.circle(dem, (cx, cy), radius, float(dem[cy, cx] - 2.0), 2)
    elif kind == "lava":
        for _ in range(80):
            x, y = rng.integers(0, size, size=2)
            cv2.circle(
                dem,
                (int(x), int(y)),
                int(rng.integers(2, 12)),
                float(dem[int(y), int(x)] + rng.uniform(0.4, 2.2)),
                -1,
            )
    elif kind == "tree_throw":
        for _ in range(int(rng.integers(8, 25))):
            x, y = rng.integers(20, size - 20, size=2)
            cv2.ellipse(
                dem,
                (int(x), int(y)),
                (int(rng.integers(2, 7)), int(rng.integers(2, 6))),
                int(rng.integers(0, 180)),
                0,
                360,
                float(dem[int(y), int(x)] + 0.5),
                2,
            )
    else:
        pts = np.array(
            [[int(rng.integers(0, size)), int(rng.integers(0, size))] for _ in range(5)], np.int32
        )
        cv2.polylines(dem, [pts], isClosed=False, color=float(dem[cy, cx] - 0.8), thickness=4)
    return meta


def generate(seed: int, *, size: int = SIZE, resolution_m: float = 0.5) -> SyntheticTile:
    """Generate one deterministic synthetic tile."""
    rng = np.random.default_rng(int(seed))
    roll = rng.random()
    if roll < POSITIVE_FRACTION:
        label, category = 1, "positive"
    elif roll < POSITIVE_FRACTION + HARD_NEGATIVE_FRACTION:
        label, category = 1, "hard_negative"
    else:
        label, category = 0, "empty"

    dem, valid = _earth(rng, size)
    mask = np.zeros((size, size), dtype=np.uint8)
    primitive = "none" if label == 0 else "unknown"
    meta: dict[str, Any] = {}
    if category == "positive":
        mask, primitive, meta = _positive(rng, dem)
    elif category == "hard_negative":
        meta = _hard_negative(rng, dem)
        primitive = str(meta["hard_negative"])
    else:
        primitive = "none"

    if rng.random() < 0.35:
        mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.0, 0.6))
    views = derive_views(dem, resolution_m, valid=valid, fast=True)
    binary = mask > 0
    if category == "empty" and binary.any():
        # Empty tiles must not accidentally carry a drawn feature mask.
        binary[:] = False
    meta.update(
        {
            "seed": int(seed),
            "category": category,
            "resolution_m": resolution_m,
            "fov_m": size * resolution_m,
            "mask_pixels": int(binary.sum()),
            "primitive": primitive,
        }
    )
    return SyntheticTile(
        seed=int(seed),
        views=views.astype(np.float32),
        mask=binary.astype(np.float32),
        label=label,
        category=category,
        primitive=primitive,
        resolution_m=resolution_m,
        meta=meta,
    )


def validate(tile: SyntheticTile) -> list[str]:
    """Return human-readable validation errors for one tile."""
    errors: list[str] = []
    if tile.views.shape != (8, SIZE, SIZE):
        errors.append(f"views shape {tile.views.shape} != (8,{SIZE},{SIZE})")
    if not np.isfinite(tile.views).all():
        errors.append("views contain non-finite values")
    if not np.isfinite(tile.mask).all():
        errors.append("mask contains non-finite values")
    if tile.views.min() < -0.01 or tile.views.max() > 1.01:
        errors.append("views outside [0,1]")
    if tile.category == "positive" and tile.mask.sum() == 0:
        errors.append("positive tile has an empty mask")
    if tile.category == "empty" and tile.mask.sum() != 0:
        errors.append("empty tile has a non-empty mask")
    if tile.category == "hard_negative" and tile.mask.sum() != 0:
        errors.append("hard negative has an archaeological mask")
    return errors


def smoke_pack(out_dir: Path, *, count: int = 8, seed: int = 1) -> list[Path]:
    """Write a deterministic smoke pack and raise on invalid tiles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    categories: set[str] = set()
    for index in range(count):
        tile = generate(seed + index)
        errors = validate(tile)
        if errors:
            msg = f"tile {seed + index}: {'; '.join(errors)}"
            raise ValueError(msg)
        categories.add(tile.category)
        np.savez_compressed(
            out_dir / f"tile_{seed + index:06d}.npz",
            views=tile.views,
            mask=tile.mask,
            label=np.asarray(tile.label),
            category=np.asarray(tile.category),
            primitive=np.asarray(tile.primitive),
        )
        save_montage(tile.views, out_dir / f"tile_{seed + index:06d}.png")
        (out_dir / f"tile_{seed + index:06d}.json").write_text(
            json.dumps(tile.meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written.append(out_dir / f"tile_{seed + index:06d}.npz")
    if "positive" not in categories:
        msg = "smoke pack did not produce a positive tile"
        raise ValueError(msg)
    (out_dir / "summary.json").write_text(
        json.dumps({"count": count, "seed": seed, "categories": sorted(categories)}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return written
