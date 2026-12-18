"""Tests for finding packets, the static site, and release gates."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_origin

from earthmark.config import WebConfig
from earthmark.findings import (
    _fetch_satellite,  # ruff: ignore[import-private-name] -- monkeypatching the private fetcher
    verify_finding,
    verify_findings,
)
from earthmark.release import release_check
from earthmark.types import Candidate
from earthmark.web import build_site

if TYPE_CHECKING:
    from pathlib import Path

UTM = "EPSG:32612"
SENSITIVE_LAT = 33.0
SENSITIVE_LON = -111.0


def _image(path: Path, color: tuple[int, int, int], *, fmt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color).save(path, format=fmt)
    return path


def _finding(
    finding_id: str,
    *,
    sensitive: bool,
    lat: float,
    lon: float,
    public_lat: float | None,
    public_lon: float | None,
    rank: str = "I",
) -> dict[str, Any]:
    return {
        "finding_id": finding_id,
        "site_id": "",
        "name": f"Candidate {finding_id}",
        "region": "az",
        "county": "Pinal",
        "lat": lat,
        "lon": lon,
        "public_lat": public_lat,
        "public_lon": public_lon,
        "type": "circular_enclosure",
        "model_score": 0.82,
        "patch_score": 0.75,
        "unet_score": 0.68,
        "rank": rank,
        "verification_level": "L2_corroborated",
        "verification_notes": (
            "Visible in hillshade and LRM. Desk review pending.\n\nSecond paragraph."
        ),
        "evidence_urls": [
            f"verification/{finding_id}/satellite.jpg",
            f"verification/{finding_id}/lidar_1m_hs315.jpg",
            f"verification/{finding_id}/overlay.png",
            f"verification/{finding_id}/lidar_0.5m_hs.jpg",
        ],
        "screening_minutes": 12.5,
        "public": True,
        "sensitive": sensitive,
        "reviewer": "reviewer",
        "date": "2026-11-20",
        "model_run_id": "run-fixture",
    }


def _site_fixture(root: Path) -> tuple[Path, Path]:
    data = root / "data"
    findings_dir = data / "findings"
    findings_dir.mkdir(parents=True)
    (_image(data / "verification" / "F001" / "satellite.jpg", (40, 70, 50), fmt="JPEG"))
    (_image(data / "verification" / "F001" / "lidar_1m_hs315.jpg", (90, 90, 90), fmt="JPEG"))
    (_image(data / "verification" / "F001" / "overlay.png", (120, 60, 30), fmt="PNG"))
    (_image(data / "verification" / "F001" / "lidar_0.5m_hs.jpg", (60, 60, 60), fmt="JPEG"))
    (data / "verification" / "F001" / "context.json").write_text(
        json.dumps({"panel_extent_m": 500.0}), encoding="utf-8"
    )
    (_image(data / "verification" / "F002" / "satellite.jpg", (40, 50, 70), fmt="JPEG"))
    (_image(data / "verification" / "F002" / "lidar_1m_hs315.jpg", (80, 80, 80), fmt="JPEG"))
    (_image(data / "verification" / "F002" / "overlay.png", (100, 40, 40), fmt="PNG"))
    (data / "verification" / "F002" / "lidar_0.5m_hs.jpg").unlink(missing_ok=True)
    payload = {
        "findings": [
            _finding(
                "F001",
                sensitive=False,
                lat=33.4775,
                lon=-111.1343,
                public_lat=33.4775,
                public_lon=-111.1343,
            ),
            _finding(
                "F002",
                sensitive=True,
                lat=SENSITIVE_LAT,
                lon=SENSITIVE_LON,
                public_lat=None,
                public_lon=None,
                rank="II",
            ),
        ]
    }
    findings_path = findings_dir / "public_findings.json"
    findings_path.write_text(json.dumps(payload), encoding="utf-8")

    metrics_dir = root / "metrics"
    metrics_dir.mkdir()
    (metrics_dir / "metrics.json").write_text(
        json.dumps(
            {
                "recall": 0.71,
                "precision": 0.44,
                "fp_per_km2": 1.3,
                "ap": 0.52,
                "per_fold": {"0": {"recall": 0.71, "fp_per_km2": 1.3}},
            }
        ),
        encoding="utf-8",
    )
    _image(metrics_dir / "pr_curve.png", (20, 20, 20), fmt="PNG")
    gallery = metrics_dir / "error_gallery"
    gallery.mkdir()
    _image(gallery / "fp_001.png", (30, 30, 30), fmt="PNG")
    return findings_path, metrics_dir


def _text_tree(root: Path) -> str:
    chunks = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".html", ".css", ".js", ".json"}
    ]
    return "\n".join(chunks)


async def test_build_site_public_and_private(tmp_path: Path) -> None:
    findings_path, metrics_path = _site_fixture(tmp_path)
    out = tmp_path / "dist"
    written = await build_site(findings_path=findings_path, metrics_path=metrics_path, out_dir=out)
    assert written == out.resolve()
    for name in (
        "index.html",
        "methods.html",
        "prior-work.html",
        "transparency.html",
        "about.html",
        "static/style.css",
        "findings/F001.html",
        "findings/F002.html",
    ):
        assert (out / name).exists(), name

    detail = (out / "findings/F001.html").read_text(encoding="utf-8")
    assert 'data-panel="satellite"' in detail
    assert 'data-panel="lidar"' in detail
    assert 'data-panel="model"' in detail
    assert "north" in detail
    assert "scalebar" in detail
    assert "Location withheld" in detail
    assert "33.4775" not in detail

    prior = (out / "prior-work.html").read_text(encoding="utf-8")
    for fact in (
        "629",
        "10 cm",
        "47,410",
        "1,309",
        "303",
        "36",
        "1,200",
        "1,440",
        "field-confirmed",
    ):
        assert fact in prior, fact

    restricted = (out / "findings/F002.html").read_text(encoding="utf-8")
    assert "Location withheld" in restricted
    assert "PRIVATE REVIEW BUILD" not in (out / "index.html").read_text(encoding="utf-8")

    everything = _text_tree(out)
    for leak in (
        "33.0000000",
        "33.0000",
        "111.0000000",
        "111.0000",
        "33.4775",
        "111.1343",
    ):
        assert leak not in everything, leak
    for bad in ("<script src=", "fonts.googleapis", "fonts.gstatic", "@import url("):
        assert bad not in everything, bad

    private_out = tmp_path / "review_site"
    await build_site(
        findings_path=findings_path,
        metrics_path=metrics_path,
        out_dir=private_out,
        include_restricted=True,
    )
    private = (private_out / "findings/F002.html").read_text(encoding="utf-8")
    assert "33.0" in private
    assert "111.0" in private
    private_public = (private_out / "findings/F001.html").read_text(encoding="utf-8")
    assert "33.477500" in private_public
    assert "111.134300" in private_public
    assert "PRIVATE REVIEW BUILD" in (private_out / "index.html").read_text(encoding="utf-8")


def _write_raster_stack(root: Path) -> Path:
    derived = root / "data" / "derived" / "circlestone"
    derived.mkdir(parents=True)
    size = 220
    resolution = 1.0
    transform = from_origin(500_000.0, 3_700_000.0, resolution, resolution)
    yy, xx = np.mgrid[0:size, 0:size]
    dem = 1_200.0 + 0.002 * (xx**2 + yy**2)
    dem -= 1.2 * np.exp(-((np.hypot(xx - 110, yy - 110) - 35.0) ** 2) / (2 * 2.0**2))
    hillshade = np.clip(128 + 18 * np.sin(xx / 12.0), 0, 255)
    lrm = dem - dem.mean()
    slope = np.full((size, size), 4.0)
    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 1,
        "dtype": "float32",
        "crs": UTM,
        "transform": transform,
        "nodata": -999999,
    }
    for name, array in (
        ("dem_1m.tif", dem),
        ("hillshade_315.tif", hillshade),
        ("hillshade_45.tif", hillshade),
        ("slrm_5m.tif", lrm),
        ("lrm_5m.tif", lrm),
        ("slope.tif", slope),
        ("dem_0.5m.tif", dem),
    ):
        with rasterio.open(derived / name, "w", **profile) as dataset:
            dataset.write(array.astype("float32"), 1)
    stack = np.stack([dem, lrm, np.zeros_like(dem), np.zeros_like(dem), slope, hillshade]).astype(
        "float32"
    )
    with rasterio.open(derived / "stack.tif", "w", **{**profile, "count": 6}) as dataset:
        dataset.write(stack)
    return derived / "stack.tif"


def _utm_center() -> tuple[float, float]:
    transformer = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(500_000.0 + 110.0, 3_700_000.0 + 110.0)
    return float(lat), float(lon)


async def test_verify_finding_packet(tmp_path: Path) -> None:
    stack = _write_raster_stack(tmp_path)
    lat, lon = _utm_center()
    candidate = Candidate(
        candidate_id="CAND_0001",
        aoi="circlestone",
        lat=lat,
        lon=lon,
        score=0.9,
        patch_score=0.8,
        unet_score=0.7,
        rank="I",
        area_m2=2_400.0,
        model_run_id="run-fixture",
    )
    finding = await verify_finding(
        candidate, stack=stack, out_dir=tmp_path / "data" / "verification", satellite=False
    )
    packet = tmp_path / "data" / "verification" / "CAND_0001"
    for name in (
        "lidar_1m_hs315.jpg",
        "lidar_1m_hs45.jpg",
        "lidar_1m_lrm.jpg",
        "lidar_0.5m_hs.jpg",
        "lidar_0.5m_lrm.jpg",
        "overlay.png",
    ):
        assert (packet / name).exists(), name
    context = json.loads((packet / "context.json").read_text(encoding="utf-8"))
    assert context["score"]["final"] == pytest.approx(0.9)
    assert context["rank"] == "I"
    assert context["panel_extent_m"] > 0
    assert finding.verification_level == "L1_lidar"
    assert finding.public is False
    assert finding.sensitive is True
    assert finding.public_lat is None
    assert finding.county == "Pinal"
    assert "satellite.jpg" not in finding.evidence_urls

    restricted_candidate = candidate.model_copy(
        update={"candidate_id": "CAND_0002", "aoi": "queen_valley"}
    )
    restricted = await verify_finding(
        restricted_candidate,
        stack=stack,
        out_dir=tmp_path / "data" / "verification",
        satellite=False,
    )
    assert restricted.sensitive is True
    assert restricted.public is False
    assert restricted.public_lat is None
    assert "satellite.jpg" not in restricted.evidence_urls


async def test_verify_finding_falls_back_to_six_band_stack_bands(tmp_path: Path) -> None:
    stack = _write_raster_stack(tmp_path)
    only_dir = tmp_path / "stack_only"
    only_dir.mkdir()
    only_stack = only_dir / "stack.tif"
    only_stack.write_bytes(stack.read_bytes())
    lat, lon = _utm_center()
    candidate = Candidate(
        candidate_id="CAND_FALLBACK",
        aoi="circlestone",
        lat=lat,
        lon=lon,
        score=0.8,
        patch_score=0.7,
        unet_score=0.6,
        rank="I",
        model_run_id="run-fixture",
    )
    await verify_finding(
        candidate,
        stack=only_stack,
        out_dir=tmp_path / "verification_fallback",
        satellite=False,
    )
    packet = tmp_path / "verification_fallback" / "CAND_FALLBACK"
    for name in (
        "lidar_1m_hs315.jpg",
        "lidar_1m_lrm.jpg",
        "lidar_1m_slope.jpg",
        "overlay.png",
    ):
        assert (packet / name).exists(), name


async def test_fetch_satellite_success_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["bboxSR"] == "4326"
        assert params["format"] == "jpg"
        if "fail" in str(request.url):
            return httpx.Response(503, content=b"unavailable")
        return httpx.Response(200, content=b"\xff\xd8\xff" + b"0" * 4096)

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr("earthmark.findings.httpx.AsyncClient", factory)
    config = WebConfig()
    dest = tmp_path / "satellite.jpg"
    ok = await _fetch_satellite(config, (-111.14, 33.47, -111.13, 33.48), dest)
    assert ok is True
    assert dest.stat().st_size > 2_000

    failing = WebConfig(satellite_service="https://example.invalid/fail")
    assert (
        await _fetch_satellite(failing, (-111.14, 33.47, -111.13, 33.48), tmp_path / "x.jpg")
        is False
    )


async def test_verify_findings_writes_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _no_satellite(*args: object, **kwargs: object) -> bool:  # ruff: ignore[unused-async] -- replaces an awaited coroutine
        return False

    monkeypatch.setattr("earthmark.findings._fetch_satellite", _no_satellite)
    stack = _write_raster_stack(tmp_path)
    queen_dir = tmp_path / "data" / "derived" / "queen_valley"
    queen_dir.mkdir(parents=True)
    (queen_dir / "stack.tif").write_bytes(stack.read_bytes())
    for name in ("dem_1m.tif", "hillshade_315.tif", "slrm_5m.tif", "lrm_5m.tif", "slope.tif"):
        (queen_dir / name).write_bytes((stack.parent / name).read_bytes())
    lat, lon = _utm_center()
    candidates = {
        "candidates": [
            {
                "candidate_id": "CAND_0001",
                "aoi": "circlestone",
                "lat": lat,
                "lon": lon,
                "score": 0.9,
                "patch_score": 0.8,
                "unet_score": 0.7,
                "rank": "I",
                "model_run_id": "run-fixture",
            },
            {
                "candidate_id": "CAND_0002",
                "aoi": "queen_valley",
                "lat": SENSITIVE_LAT,
                "lon": SENSITIVE_LON,
                "score": 0.85,
                "patch_score": 0.7,
                "unet_score": 0.6,
                "rank": "II",
                "model_run_id": "run-fixture",
            },
        ]
    }
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(json.dumps(candidates), encoding="utf-8")
    gpkg = await verify_findings(
        candidates_path, out_dir=tmp_path / "data" / "verification", limit=10
    )
    assert gpkg.exists()
    assert (tmp_path / "data" / "findings" / "findings.parquet").exists()
    public_text = (tmp_path / "data" / "findings" / "public_findings.json").read_text(
        encoding="utf-8"
    )
    public_payload = json.loads(public_text)
    assert public_payload["count"] == 0
    assert public_payload["findings"] == []
    assert "111.273" not in public_text
    assert "33.3065" not in public_text
    frame = pd.read_parquet(tmp_path / "data" / "findings" / "findings.parquet")
    assert len(frame) == 2
    assert set(frame["finding_id"]) == {"CAND_0001", "CAND_0002"}


async def test_verify_finding_missing_stack_is_typed(tmp_path: Path) -> None:
    candidate = Candidate(
        candidate_id="CAND_MISSING",
        aoi="circlestone",
        lat=33.47,
        lon=-111.13,
        score=0.4,
        rank="III",
    )
    finding = await verify_finding(
        candidate,
        stack=tmp_path / "nope" / "stack.tif",
        out_dir=tmp_path / "verification",
        satellite=False,
    )
    packet = tmp_path / "verification" / "CAND_MISSING"
    assert (packet / "context.json").exists()
    assert (packet / "notes.md").exists()
    assert finding.verification_level == "L0_candidate"
    assert finding.evidence_urls == ()


async def test_verify_findings_empty_registry(tmp_path: Path) -> None:
    (tmp_path / "data" / "verification").mkdir(parents=True)
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    gpkg = await verify_findings(
        candidates_path, out_dir=tmp_path / "data" / "verification", limit=0
    )
    assert gpkg.exists()
    payload = json.loads(
        (tmp_path / "data" / "findings" / "public_findings.json").read_text(encoding="utf-8")
    )
    assert payload["count"] == 0


async def test_release_check_catches_leaks_and_gaps(tmp_path: Path) -> None:
    dist = tmp_path / "web" / "dist"
    dist.mkdir(parents=True)
    for name in (
        "index.html",
        "methods.html",
        "prior-work.html",
        "transparency.html",
        "about.html",
    ):
        (dist / name).write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# earthmark\n\nDesk verification only.\n", encoding="utf-8"
    )

    registry = tmp_path / "data" / "findings"
    registry.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "finding_id": "F002",
                "lat": SENSITIVE_LAT,
                "lon": SENSITIVE_LON,
                "sensitive": True,
            }
        ]
    ).to_parquet(registry / "findings.parquet", index=False)
    (registry / "public_findings.json").write_text(
        json.dumps({"findings": [{"finding_id": "F002", "sensitive": True}]}), encoding="utf-8"
    )

    errors = await release_check(tmp_path)
    assert any("inspiration" in error for error in errors), errors
    assert any("required document missing: docs/COMPARISON.md" in error for error in errors)
    assert not any("restricted coordinate" in error for error in errors)

    (dist / "leak.html").write_text("<p>-111.0000</p>", encoding="utf-8")
    errors = await release_check(tmp_path)
    assert any("restricted coordinate for F002" in error for error in errors), errors

    (dist / "leak.html").unlink()
    (registry / "public_findings.json").write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "finding_id": "F002",
                        "sensitive": True,
                        "lat": SENSITIVE_LAT,
                        "lon": SENSITIVE_LON,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    errors = await release_check(tmp_path)
    assert any("exposes coordinates" in error for error in errors), errors

    (tmp_path / "tests" / "fixtures").mkdir(parents=True)
    (tmp_path / "tests" / "artifact.tif").write_bytes(b"not really a tif")
    errors = await release_check(tmp_path)
    assert any("forbidden artifact tracked: tests/artifact.tif" in error for error in errors), (
        errors
    )
