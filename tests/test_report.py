"""Offline tests for the discovery explorer HTML renderer and aggregator."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, cast

import pytest

from earthmark.jsonio import read_json, write_json
from earthmark.pipeline.report import build_discovery_explorer, render_discovery_explorer_html


def _novel_row(
    candidate_id: str,
    *,
    lat: float = 32.2,
    lon: float = -111.0,
    combined: float = 0.81,
    proposer: float = 0.9,
    critic: float | None = 0.9,
    plate: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "cell_id": "cell-1",
        "lat": lat,
        "lon": lon,
        "class_name": "enclosure",
        "proposer_score": proposer,
        "critic_arch_prob": critic,
        "combined_score": combined,
        "winning_hypothesis": "archaeological_earthwork",
        "evidence": ["closed circular rim in LRM panel"],
        "falsifying_check": "field survey finds no wall",
        "plate": plate or f"plates/{candidate_id}.png",
        "radius_m": 5.0,
    }


def _known_row(
    candidate_id: str,
    *,
    name: str = "Public Site",
    lat: float = 32.3,
    lon: float = -111.1,
    combined: float = 0.72,
    proposer: float = 0.85,
    critic: float = 0.88,
    plate: str | None = None,
    sensitivity: str = "public",
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "cell_id": "cell-2",
        "lat": lat,
        "lon": lon,
        "class_name": "enclosure",
        "proposer_score": proposer,
        "critic_arch_prob": critic,
        "combined_score": combined,
        "winning_hypothesis": "archaeological_earthwork",
        "evidence": ["matches public site boundary"],
        "falsifying_check": "boundary check matches published site",
        "plate": plate or f"plates/{candidate_id}.png",
        "radius_m": 8.0,
        "matched_known_name": name,
        "matched_sensitivity": sensitivity,
    }


def test_render_discovery_explorer_html_contains_gallery_map_and_escapes() -> None:
    summary = {
        "n_cells_in_state": 12,
        "stride_px": 448,
        "resolution_m": 0.5,
    }
    malicious_id = "cand-</script><script>alert(1)</script>"
    novel = _novel_row(malicious_id, plate="plates/cand.png")
    novel["class_name"] = "enclosure<script>alert(2)</script>"
    novel["evidence"] = ["rim <img src=x onerror=alert(3)>"]
    known = _known_row(
        "known-1",
        name="Public <b>Site</b>",
        plate="plates/known-1.png",
    )
    html = render_discovery_explorer_html(
        title="<b>Explorer</b>",
        summary=summary,
        novel_rows=[novel],
        known_rows=[known],
        redacted_restricted_matches=2,
        corridors=[
            {
                "id": "corridor-1",
                "name": "Upper Verde <script>",
                "bounds": [-111.2, 32.1, -111.0, 32.5],
            }
        ],
    )

    assert "&lt;b&gt;Explorer&lt;/b&gt;" in html
    assert "<b>Explorer</b>" not in html
    assert "cand-&lt;/script&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "<\\/script>" in html
    assert "&lt;img src=x onerror=alert(3)&gt;" in html
    assert "<img src=x onerror=alert(3)>" not in html
    assert "Public &lt;b&gt;Site&lt;/b&gt;" in html
    assert "Public <b>Site</b>" not in html
    assert "Upper Verde &lt;script&gt;" in html
    assert "Upper Verde <script>" not in html

    assert 'src="plates/cand.png"' in html
    assert 'src="plates/known-1.png"' in html
    assert 'loading="lazy"' in html
    assert "leaflet@1.9" in html
    assert "Esri World Imagery" in html
    assert "USGS Topo" in html
    assert "OpenStreetMap" in html
    assert "Google Earth" in html
    assert "Google Maps Satellite" in html
    assert "CalTopo" in html
    assert "map-offline" in html
    assert "Inspect Plate" in html
    assert "Locate on Map" in html
    assert "Copy" in html

    for label in (
        "Tiles Scanned",
        "Area Covered (km²)",
        "Novel Candidates",
        "Known Confirmations",
        "High-Confidence (critic ≥ 0.80)",
        "Restricted Sites Redacted",
    ):
        assert label in html
    for raw_key in (
        "n_cells_in_state",
        "area_covered_km2",
        "n_novel_candidates",
        "n_known_confirmations",
        "proposer_score",
        "critic_arch_prob",
        "combined_score",
    ):
        assert raw_key not in html

    # 12 cells * (448 * 0.5 m)^2 = 0.602112 km^2.
    assert "0.60" in html
    assert 'data-area-km2="0.602112"' in html
    assert "0.810" in html
    assert "0.900" in html
    assert "2 restricted known-site matches were redacted" in html
    assert html.count('class="star"') == 2

    for tab_label in (
        "All",
        "Novel Candidates",
        "Known Confirmations",
        "High Confidence (≥0.80)",
        "Shortlisted",
    ):
        assert tab_label in html
    for control_label in (
        "Min Combined Score",
        "Min Proposer Score",
        "Min Critic Prob",
        "Class",
        "Corridor",
        "Sort",
    ):
        assert control_label in html
    for option_label in (
        "Combined Score",
        "Proposer Score",
        "Critic Prob",
        "Radius",
        "Latitude",
    ):
        assert option_label in html
    for triage_label in (
        "Unreviewed",
        "Confirmed Ruin",
        "Field Check",
        "Likely Natural",
    ):
        assert triage_label in html
    assert "Export Triage JSON" in html
    assert "Export Filtered GeoJSON" in html
    for panel_label in (
        "Fixed-Metric LRM 6 m",
        "Chiba Red Relief",
        "Multi-Azimuth Hillshade",
        "NAIP RGB",
        "Ground-Return Support Density",
        "Detrended Radial Cross-Section",
    ):
        assert panel_label in html


def test_render_discovery_explorer_html_places_badges_above_plate_and_hides_map_loading() -> None:
    summary = {"n_cells_in_state": 2, "stride_px": 448, "resolution_m": 0.5}
    novel = _novel_row("cand-badge", plate="plates/cand-badge.png")
    known = _known_row("known-badge", plate="plates/known-badge.png")
    html = render_discovery_explorer_html(
        title="Polished Explorer",
        summary=summary,
        novel_rows=[novel],
        known_rows=[known],
        redacted_restricted_matches=0,
    )

    cards = re.findall(r"<article\b.*?</article>", html, flags=re.DOTALL)
    assert len(cards) == 2
    card = cards[0]
    badge_strip_idx = card.index('<div class="card-badges">')
    badge_idx = card.index('<span class="badge badge-novel">')
    media_idx = card.index('<div class="card-media">')
    plate_idx = card.index('<img class="plate-thumb"')
    assert badge_strip_idx < badge_idx < media_idx < plate_idx
    assert re.search(
        r'<div class="card-badges">.*?<span class="star".*?</span>\s*</div>\s*'
        r'<div class="card-media">',
        card,
        flags=re.DOTALL,
    )
    media_block = re.search(r'<div class="card-media">.*?</div>', card, flags=re.DOTALL)
    assert media_block is not None
    assert 'class="badge' not in media_block.group(0)
    assert 'class="star"' not in media_block.group(0)

    assert '<div id="map" role="application" aria-label="Interactive discovery map"></div>' in html
    map_block = re.search(r'<div id="map"[^>]*>(.*?)</div>', html, flags=re.DOTALL)
    assert map_block is not None
    assert "Map loading…" not in map_block.group(1)
    assert re.search(r'<div id="map-loading"[^>]*>Map loading…</div>', html)
    assert ".map-loading[hidden] { display: none; }" in html
    assert re.search(r"map\.whenReady\(\(\) => \{\s*hideMapLoading\(\);", html)
    assert re.search(r'typeof L === "undefined"\) \{\s*markMapOffline\(\);', html)
    assert re.search(r"catch \(err\) \{\s*map = null;\s*markMapOffline\(\);", html)
    assert html.count("hideMapLoading();") >= 2


def test_render_discovery_explorer_html_never_leaks_restricted_rows() -> None:
    secret_name = "SECRET_RESTRICTED_SITE_ZULU"
    secret_lat = 32.987654
    secret_lon = -111.123456
    restricted_known = _known_row(
        "known-secret",
        name=secret_name,
        lat=secret_lat,
        lon=secret_lon,
        sensitivity="restricted",
    )
    placeholder_named = _known_row(
        "known-placeholder",
        name="restricted_site",
        lat=33.111111,
        lon=-112.222222,
        sensitivity="public",
    )
    sensitive_novel = _novel_row("novel-secret", lat=secret_lat, lon=secret_lon)
    sensitive_novel["matched_sensitivity"] = "restricted"
    html = render_discovery_explorer_html(
        title="Restricted Safety",
        summary={"n_cells_in_state": 3, "stride_px": 100, "resolution_m": 1.0},
        novel_rows=[sensitive_novel],
        known_rows=[restricted_known, placeholder_named],
        redacted_restricted_matches=4,
    )

    assert secret_name not in html
    assert "SECRET_RESTRICTED_SITE_ZULU" not in html
    assert "known-secret" not in html
    assert "known-placeholder" not in html
    assert "novel-secret" not in html
    assert "32.987654" not in html
    assert "-111.123456" not in html
    assert "33.111111" not in html
    assert "-112.222222" not in html
    assert "4 restricted known-site matches were redacted" in html
    assert 'data-candidate-id="known-secret"' not in html


def _write_scan_dir(
    scan_dir: Path,
    *,
    cells: int,
    redacted: int,
    novel_rows: list[dict[str, Any]],
    known_rows: list[dict[str, Any]],
    corridor: dict[str, Any] | None = None,
) -> None:
    (scan_dir / "plates").mkdir(parents=True, exist_ok=True)
    for row in [*novel_rows, *known_rows]:
        plate = row.get("plate")
        if isinstance(plate, str):
            plate_path = scan_dir / plate
            plate_path.parent.mkdir(parents=True, exist_ok=True)
            plate_path.write_bytes(b"not-a-real-png-but-present")
    payload: dict[str, Any] = {
        "schema": "earthmark.arizona_scan.v1",
        "config": {"stride_px": 448, "resolution_m": 0.5, "tile_size": 512},
        "summary": {
            "n_cells_in_state": cells,
            "n_cells_planned": cells,
            "n_novel_candidates": len(novel_rows),
            "n_known_confirmations": len(known_rows),
            "redacted_restricted_matches": redacted,
            "status_counts": {"empty": cells},
        },
        "novel_candidates": novel_rows,
        "known_confirmations": known_rows,
        "redacted_restricted_matches": redacted,
    }
    if corridor is not None:
        payload["corridors"] = [corridor]
    write_json(scan_dir / "discoveries.json", payload)


def test_build_discovery_explorer_aggregates_dedupes_and_uses_relative_plates(
    tmp_path: Path,
) -> None:
    scan_a = tmp_path / "scan_a"
    scan_b = tmp_path / "scan_b"
    out_dir = tmp_path / "explorer_out"
    secret_name = "SECRET_RESTRICTED_SITE_BRAVO"
    secret_lat = 33.555555
    secret_lon = -112.444444

    novel_a = _novel_row("cand-a", lat=32.2, lon=-111.0, combined=0.9)
    novel_a["corridor"] = "Verde Valley"
    novel_b_close = _novel_row(
        "cand-b-close",
        lat=32.200100,
        lon=-111.0,
        combined=0.6,
    )
    novel_b_far = _novel_row("cand-c-far", lat=32.300000, lon=-111.0, combined=0.7)
    known_a = _known_row(
        "known-a",
        name="Public Site Alpha",
        lat=32.4,
        lon=-111.2,
        combined=0.8,
        critic=0.9,
    )
    known_b_dup = _known_row(
        "known-b-dup",
        name="Public Site Alpha Copy",
        lat=32.400100,
        lon=-111.2,
        combined=0.5,
        critic=0.7,
    )
    leaked_known = _known_row(
        "known-secret",
        name=secret_name,
        lat=secret_lat,
        lon=secret_lon,
        combined=0.99,
        sensitivity="restricted",
    )
    corridor = {
        "id": "corridor-verde",
        "name": "Verde Valley",
        "bounds": [-111.4, 32.0, -111.0, 32.6],
    }
    _write_scan_dir(
        scan_a,
        cells=4,
        redacted=1,
        novel_rows=[novel_a],
        known_rows=[known_a, leaked_known],
        corridor=corridor,
    )
    _write_scan_dir(
        scan_b,
        cells=6,
        redacted=2,
        novel_rows=[novel_b_close, novel_b_far],
        known_rows=[known_b_dup],
    )

    index_path = build_discovery_explorer(
        [scan_a, scan_b],
        out_dir,
        title="Combined <Explorer>",
    )

    assert index_path == out_dir / "index.html"
    assert index_path.is_file()
    combined_path = out_dir / "discoveries_combined.json"
    geojson_path = out_dir / "discoveries_combined.geojson"
    assert combined_path.is_file()
    assert geojson_path.is_file()

    combined = cast("dict[str, Any]", read_json(combined_path))
    summary = cast("dict[str, Any]", combined["summary"])
    assert summary["n_scans"] == 2
    assert summary["n_cells_in_state"] == 10
    assert summary["area_covered_km2"] == pytest.approx(0.50176)
    assert summary["n_novel_candidates"] == 2
    assert summary["n_known_confirmations"] == 1
    assert summary["n_high_confidence"] == 3
    assert summary["redacted_restricted_matches"] == 3
    assert combined["redacted_restricted_matches"] == 3

    novel_rows = cast("list[dict[str, Any]]", combined["novel_candidates"])
    known_rows = cast("list[dict[str, Any]]", combined["known_confirmations"])
    assert {row["candidate_id"] for row in novel_rows} == {"cand-a", "cand-c-far"}
    assert {row["candidate_id"] for row in known_rows} == {"known-a"}
    assert "matched_sensitivity" not in novel_rows[0]

    expected_plate_a = Path(os.path.relpath(scan_a / "plates" / "cand-a.png", out_dir)).as_posix()
    expected_plate_c = Path(
        os.path.relpath(scan_b / "plates" / "cand-c-far.png", out_dir)
    ).as_posix()
    plate_by_id = {row["candidate_id"]: row["plate"] for row in novel_rows}
    assert plate_by_id["cand-a"] == expected_plate_a
    assert plate_by_id["cand-c-far"] == expected_plate_c
    assert (out_dir / plate_by_id["cand-a"]).resolve() == (
        scan_a / "plates" / "cand-a.png"
    ).resolve()
    known_plate = known_rows[0]["plate"]
    assert (
        known_plate == Path(os.path.relpath(scan_a / "plates" / "known-a.png", out_dir)).as_posix()
    )

    corridors = cast("list[dict[str, Any]]", combined["corridors"])
    assert [corridor_item["name"] for corridor_item in corridors] == ["Verde Valley"]

    geojson = cast("dict[str, Any]", read_json(geojson_path))
    features = cast("list[dict[str, Any]]", geojson["features"])
    assert len(features) == 3
    feature_ids = {feature["id"] for feature in features}
    assert feature_ids == {"cand-a", "cand-c-far", "known-a"}
    for feature in features:
        assert feature["geometry"]["type"] == "Point"
        assert len(feature["geometry"]["coordinates"]) == 2

    index_html = index_path.read_text(encoding="utf-8")
    assert "Combined &lt;Explorer&gt;" in index_html
    assert "cand-a" in index_html
    assert "cand-c-far" in index_html
    assert "known-a" in index_html
    assert expected_plate_a in index_html
    assert expected_plate_c in index_html
    assert "Verde Valley" in index_html
    assert "3 restricted known-site matches were redacted" in index_html
    assert secret_name not in index_html
    assert "known-secret" not in index_html
    assert f"{secret_lat:.6f}" not in index_html
    assert f"{secret_lon:.6f}" not in index_html
    for path in (combined_path, geojson_path, index_path):
        text = path.read_text(encoding="utf-8")
        assert secret_name not in text
        assert f"{secret_lat:.6f}" not in text
        assert f"{secret_lon:.6f}" not in text
