"""Static website generation (Jinja2, no Node, no external scripts).

The public build only emits records marked public and never writes a restricted
coordinate.  ``include_restricted=True`` produces a private review site with
exact locations and a deployment warning; that build is never published.
"""

from __future__ import annotations

import asyncio
import html
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import jinja2
import pandas as pd

from .config import ROOT, WebConfig, load_web
from .types import Finding

TEMPLATE_DIR = ROOT / "web" / "templates"
STATIC_DIR = ROOT / "web" / "static"
DEFAULT_PANEL_M = 600.0
MAX_METRIC_ROWS = 60
MAX_GALLERY = 6
LARGE_PANEL_M = 300.0
_TEN = 10
_SHORT_TEXT = 120
_MAX_METRIC_DEPTH = 2
_MAX_FOLD_METRICS = 6
_MAX_LIST_ITEMS = 10
_MAX_NOTE_HEADING = 48
_HEADLINE_METRICS = 4
_MAX_AREA_LABELS = 3
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_COORD_RE = re.compile(r"-?\d{1,3}\.\d{4,}")

RANK_ORDER = {"I": 0, "II": 1, "III": 2}

SITE_DESCRIPTION = (
    "Open candidate detection for ancestral earthworks in public lidar terrain — "
    "Arizona pilot, desk verification only."
)

LEVEL_LABELS = {
    "L0_candidate": "L0 candidate",
    "L1_lidar": "L1 lidar",
    "L2_corroborated": "L2 corroborated",
    "L3_reviewed": "L3 reviewed",
}

#: Human labels for the metrics this pipeline emits.  Unknown keys fall back to
#: a de-underscored form, so new runs still render without code changes.
METRIC_LABELS = {
    "ap": "AP",
    "ap_defined": "AP defined (0/1)",
    "best_epoch": "Best epoch",
    "epochs": "Epochs trained",
    "recall": "Recall",
    "precision": "Precision",
    "fp_per_km2": "False positives / km²",
    "train_loss": "Training loss",
    "train_samples": "Training crops",
    "val_accuracy": "Validation accuracy",
    "val_ap": "Validation AP",
    "val_loss": "Validation loss",
    "val_samples": "Validation crops",
}

_METRIC_ORDER = (
    "val_ap",
    "ap",
    "val_accuracy",
    "precision",
    "recall",
    "fp_per_km2",
    "best_epoch",
    "epochs",
    "val_samples",
    "train_samples",
    "train_loss",
    "val_loss",
    "ap_defined",
)

#: Metrics-file keys that would satisfy each blocking gate, most specific first.
_GATE_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Recall at precision ≥ 0.3",
        ("recall_at_precision_0_3", "recall_at_precision_03", "recall", "val_recall"),
    ),
    (
        "False positives on negative-control AOIs",
        ("fp_per_km2", "false_positives_per_km2", "fp_km2"),
    ),
    (
        "Held-out structures detected within 30 m",
        ("structures_within_30m", "detected_within_30m", "structure_recall_30m"),
    ),
    (
        "Candidates per desk-verified finding",
        ("suggestions_per_finding", "candidates_per_finding", "screening_ratio"),
    ),
    ("Rank I precision", ("rank1_precision", "rank_i_precision", "rank_1_precision")),
)

#: Factual prior-work comparison.  Numbers are fixed by the published sources.
PRIOR_WORK: tuple[dict[str, str], ...] = (
    {
        "work": "Sakai et al. 2024, PNAS",
        "data": "10 cm RGB aerial imagery, 629 km² at Nazca, Peru",
        "method": (
            "ImageNet-pretrained CNN on 112x112 crops; 10 crops per known feature and "
            "25 local negatives; 5 m probability map; 47,410 candidates -> 1,309 "
            "high-potential -> 303 field-confirmed; ~36 suggestions per promising candidate"
        ),
        "openness": "Training data and software restricted; paper open",
        "verification": "303 field-confirmed geoglyphs; 1,200 screening + 1,440 field hours",
    },
    {
        "work": "ADAF (Čož et al. 2026)",
        "data": "0.5 m lidar relief visualizations, Ireland",
        "method": "HRNet / Faster R-CNN; ~10k labeled features; barrows, ringforts, enclosures",
        "openness": "Code Apache-2.0; pretrained weights released",
        "verification": "Expert-labeled benchmark; no Arizona transfer demonstrated",
    },
    {
        "work": "Q2000 (Britton et al. 2026)",
        "data": "1 m lidar hillshade, Maya lowlands",
        "method": "ArcGIS .dlpk object detector; precision ~0.91 on held-out regions",
        "openness": "Model package open; ArcGIS Pro required",
        "verification": "External validation on G-LiHT; no field confirmation",
    },
    {
        "work": "This work (Earthmark)",
        "data": "1 m / 0.5 m lidar terrain, Arizona 295,000 km² → 50-state adapters",
        "method": (
            "Patch classifier + context U-Net; 10:25 crop sampling; coarse-to-fine 5 m "
            "map; hard-negative mining; held-out FP/km² gates"
        ),
        "openness": (
            "Code, weights, eval harness, and website open; precise coordinates withheld "
            "for restricted sites"
        ),
        "verification": (
            "Desk-verified plus user review; FP/km² and screening-efficiency gates; "
            "no field confirmation"
        ),
    },
)

GATES: tuple[tuple[str, str], ...] = (
    ("Recall at precision ≥ 0.3", "≥ 0.6"),
    ("False positives on negative-control AOIs", "≤ 2 / km²"),
    ("Held-out structures detected within 30 m", "≥ 50% (and ≥ 5 of first 10)"),
    ("Candidates per desk-verified finding", "≤ 20 (Nazca reported 36)"),
    ("Rank I precision", "≥ 0.5"),
)


@dataclass(frozen=True, slots=True)
class FindingView:
    finding_id: str
    site_id: str
    name: str
    region: str
    county: str
    type: str
    type_label: str
    rank: str
    verification_level: str
    level_label: str
    area_label: str
    nearest_site: str
    nearest_distance_m: float | None
    verification_notes: str
    notes_html: str
    model_score: float
    patch_score: float
    unet_score: float
    screening_minutes: float
    reviewer: str
    review_status: str
    reviewed: bool
    date: str
    model_run_id: str
    sensitive: bool
    public: bool
    lat: float | None
    lon: float | None
    coordinate_label: str
    withheld: bool
    images: dict[str, str | None]
    panels: tuple[dict[str, str | None], ...]
    extra_images: tuple[dict[str, str], ...]
    thumbnail: str | None
    panel_extent_m: float
    scale_bar_pct: str
    scale_label: str
    page: str


@dataclass(frozen=True, slots=True)
class MetricsView:
    available: bool
    source_label: str
    headline: tuple[tuple[str, str], ...]
    rows: tuple[tuple[str, str], ...]
    per_fold: tuple[tuple[str, str], ...]
    gates: tuple[tuple[str, str, str], ...]
    notes: tuple[str, ...]
    pr_curve: str | None
    gallery: tuple[dict[str, str], ...]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _clean_record(record: dict[str, Any]) -> dict[str, Any] | None:
    payload: dict[str, Any] = {}
    for key in Finding.model_fields:
        if key not in record:
            continue
        value = record[key]
        if key in {"public_lat", "public_lon"} and _is_missing(value):
            payload[key] = None
        elif key == "evidence_urls":
            if isinstance(value, str):
                payload[key] = tuple(part for part in value.split(";") if part)
            elif isinstance(value, (list, tuple)):
                payload[key] = tuple(str(part) for part in value)
            else:
                payload[key] = ()
        elif key in {"public", "sensitive"}:
            payload[key] = bool(value)
        elif key in {
            "model_score",
            "patch_score",
            "unet_score",
            "screening_minutes",
            "lat",
            "lon",
        }:
            payload[key] = 0.0 if _is_missing(value) else float(value)
        else:
            payload[key] = value
    payload.setdefault("public_lat", None)
    payload.setdefault("public_lon", None)
    if _is_missing(record.get("lat")) and _is_missing(record.get("lon")):
        payload.setdefault("sensitive", True)
        payload["lat"] = 0.0
        payload["lon"] = 0.0
        payload.setdefault("public", True)
    try:
        return Finding.model_validate(payload).model_dump(mode="python")
    except ValueError, TypeError:
        return None


def _load_findings_sync(path: Path) -> list[Finding]:
    if path.is_dir():
        for name in ("findings.gpkg", "findings.parquet", "public_findings.json"):
            candidate = path / name
            if candidate.exists():
                path = candidate
                break
    if not path.exists():
        return []
    suffix = path.suffix.lower()
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        records = parsed.get("findings", []) if isinstance(parsed, dict) else parsed
        raw: list[dict[str, Any]] = [dict(item) for item in records]
    elif suffix == ".parquet":
        raw = [dict(item) for item in pd.read_parquet(path).to_dict("records")]
    else:
        frame = gpd.read_file(path)
        raw = [dict(item) for item in frame.to_dict("records")]
        for record, geom in zip(raw, frame.geometry, strict=True):
            if geom is not None and hasattr(geom, "y"):
                record.setdefault("lat", geom.y)
                record.setdefault("lon", geom.x)
    findings: list[Finding] = []
    for record in raw:
        cleaned = _clean_record(record)
        if cleaned is not None:
            findings.append(Finding.model_validate(cleaned))
    return findings


def _data_root(findings_path: Path) -> Path:
    parent = findings_path.parent
    if parent.name in {"findings", "verification"}:
        return parent.parent
    if (parent / "verification").exists():
        return parent
    return parent


def _packet_dir(data_root: Path, finding: Finding) -> Path:
    return data_root / "verification" / finding.finding_id


def _packet_context(data_root: Path, finding: Finding) -> dict[str, Any]:
    path = _packet_dir(data_root, finding) / "context.json"
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _packet_extent(context: dict[str, Any]) -> float:
    value = context.get("panel_extent_m")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    return DEFAULT_PANEL_M


def _nearest_site(context: dict[str, Any]) -> tuple[str, float | None]:
    name = context.get("nearest_known_site")
    distance = context.get("distance_to_nearest_known_site_m")
    site = name.strip() if isinstance(name, str) and name.strip() else ""
    metres = float(distance) if isinstance(distance, (int, float)) and distance > 0 else None
    return site, metres


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return cleaned or "finding"


def _source_path(data_root: Path, findings_path: Path, url: str) -> Path | None:
    relative = Path(url)
    name = relative.name
    if not name or Path(name).suffix.lower() not in _IMAGE_SUFFIXES or ".." in relative.parts:
        return None
    for base in (data_root, findings_path.parent, ROOT / "data"):
        candidate = base / relative
        if candidate.exists():
            return candidate
    return None


def _latlon_variants(lat: float, lon: float) -> tuple[str, ...]:
    values: list[str] = []
    for decimals in (4, 5, 6, 7):
        values.extend([f"{lat:.{decimals}f}", f"{lon:.{decimals}f}"])
    return tuple(values)


def _coordinate_variants(finding: Finding) -> tuple[str, ...]:
    return _latlon_variants(finding.lat, finding.lon)


def _redact(text: str, finding: Finding) -> str:
    redacted = text
    for value in _coordinate_variants(finding):
        redacted = redacted.replace(value, "[withheld]")
    return _COORD_RE.sub("[withheld]", redacted) if finding.sensitive else redacted


def _humanize(value: str) -> str:
    text = value.replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else "—"


def _level_label(level: str) -> str:
    return LEVEL_LABELS.get(level, _humanize(level))


def _area_label(finding: Finding) -> str:
    county = f"{finding.county} County" if finding.county else ""
    region = finding.region.upper() if finding.region else ""
    place = finding.site_id.strip() or county or region or "Arizona"
    tail = ", ".join(part for part in (county, region) if part and part not in place)
    return f"{place}, {tail}" if tail else place


def _display_name(finding: Finding) -> str:
    """Neutral display label; the AOI name is not evidence the candidate is that site."""
    suffix = finding.finding_id.rsplit("-", 1)[-1]
    if suffix.isdigit():
        return f"Candidate {suffix}"
    return finding.name.strip() or finding.finding_id


_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
_SUBHEAD_RE = re.compile(r"^#{2,3}\s+(.*)$")
#: The verification packet emits bare section labels in its registry notes field.
_NOTES_SECTIONS = frozenset(
    {
        "model",
        "evidence rendered",
        "alternative explanations to check",
        "alternative explanations",
        "status",
        "analyst observations",
        "satellite",
    }
)


def _inline_markup(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    return _INLINE_BOLD_RE.sub(r"<strong>\1</strong>", escaped)


def _notes_html(text: str) -> str:
    """Render the packet's plain-markdown notes without trusting their content."""
    if not text.strip():
        return ""
    blocks: list[str] = []
    paragraph: list[str] = []
    bullets: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(f"<p>{' '.join(paragraph)}</p>")
            paragraph.clear()

    def flush_bullets() -> None:
        if bullets:
            items = "".join(f"<li>{item}</li>" for item in bullets)
            blocks.append(f"<ul>{items}</ul>")
            bullets.clear()

    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if line.lower().startswith("# verification notes") or line.lower().startswith(
            "verification notes — "
        ):
            continue
        if line.startswith("# "):
            continue
        subhead = _SUBHEAD_RE.match(line)
        if subhead:
            flush_paragraph()
            flush_bullets()
            blocks.append(f"<h3>{_inline_markup(subhead.group(1))}</h3>")
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            flush_paragraph()
            bullets.append(_inline_markup(bullet.group(1)))
            continue
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        label = line.rstrip(":").lower()
        if label in _NOTES_SECTIONS or (
            line
            and len(line) <= _MAX_NOTE_HEADING
            and not line.endswith((".", ";", ":"))
            and following.startswith(("- ", "* "))
        ):
            flush_paragraph()
            flush_bullets()
            blocks.append(f"<h3>{_inline_markup(line)}</h3>")
            continue
        if not line:
            flush_paragraph()
            flush_bullets()
            continue
        flush_bullets()
        paragraph.append(_inline_markup(line))
    flush_paragraph()
    flush_bullets()
    return "".join(blocks)


# --------------------------------------------------------------------------- #
# Rendering views
# --------------------------------------------------------------------------- #
def _copy_image(source: Path, out_dir: Path, finding_id: str) -> str:
    relative = Path("assets") / "findings" / _safe_name(finding_id) / source.name
    destination = out_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return relative.as_posix()


def _collect_images(
    finding: Finding,
    *,
    data_root: Path,
    findings_path: Path,
    out_dir: Path,
) -> tuple[dict[str, str | None], list[dict[str, str]]]:
    images: dict[str, str | None] = {}
    extra: list[dict[str, str]] = []
    for url in finding.evidence_urls:
        source = _source_path(data_root, findings_path, url)
        if source is None:
            continue
        relative = _copy_image(source, out_dir, finding.finding_id)
        key = Path(url).stem
        if key in {"satellite", "lidar_1m_hs315", "overlay"}:
            images[key] = relative
        else:
            extra.append({"name": source.name, "src": relative})
    return images, extra


def _pick_source(extra: list[dict[str, str]], prefixes: tuple[str, ...]) -> str | None:
    for item in extra:
        if item["name"].startswith(prefixes):
            return item["src"]
    return None


def _display_coords(
    finding: Finding, *, include_restricted: bool
) -> tuple[float | None, float | None, str, bool]:
    """Public builds withhold every candidate location until explicit review.

    The registry's ``public`` and ``sensitive`` flags are not approval flags: the
    current records are unreviewed new-site candidates.  Only the private
    ``--include-restricted`` review build may render exact coordinates.
    """
    if include_restricted:
        return finding.lat, finding.lon, f"{finding.lat:.6f}, {finding.lon:.6f}", False
    return None, None, "Location withheld", True


def _build_view_sync(
    finding: Finding,
    *,
    data_root: Path,
    findings_path: Path,
    out_dir: Path,
    include_restricted: bool,
) -> FindingView:
    safe_id = _safe_name(finding.finding_id)
    images, extra = _collect_images(
        finding, data_root=data_root, findings_path=findings_path, out_dir=out_dir
    )
    lidar_src = images.get("lidar_1m_hs315") or _pick_source(extra, ("lidar_1m_hs", "lidar_1m_lrm"))
    model_src = images.get("overlay") or _pick_source(extra, ("patch_probability", "unet_mask"))
    lat, lon, coordinate_label, withheld = _display_coords(
        finding, include_restricted=include_restricted
    )

    area_label = _area_label(finding)
    alt_area = "the candidate area" if withheld else area_label
    panels = (
        {
            "key": "satellite",
            "label": "Satellite",
            "sublabel": "USGS orthoimagery",
            "src": images.get("satellite"),
            "alt": (
                f"Satellite orthoimagery of {alt_area} at the same extent as the "
                "lidar and model panels"
            ),
        },
        {
            "key": "lidar",
            "label": "Lidar",
            "sublabel": "1 m hillshade, 315° azimuth",
            "src": lidar_src,
            "alt": f"Lidar hillshade of {alt_area}; bare-earth terrain",
        },
        {
            "key": "model",
            "label": "Model",
            "sublabel": "Probability overlay, detection box",
            "src": model_src,
            "alt": (f"Model probability overlay and detection box for the candidate at {alt_area}"),
        },
    )

    context = _packet_context(data_root, finding)
    extent = _packet_extent(context)
    nearest_site, nearest_distance_m = _nearest_site(context)
    scale_m = 100.0 if extent >= LARGE_PANEL_M else 50.0
    scale_pct = f"{scale_m / extent * 100.0:.2f}%"

    notes = (
        finding.verification_notes
        if include_restricted
        else _redact(finding.verification_notes, finding)
    )
    thumbnail = model_src or lidar_src or images.get("satellite")
    reviewer = finding.reviewer.strip()
    review_status = f"Reviewed by {reviewer}" if reviewer else "Review pending"

    return FindingView(
        finding_id=finding.finding_id,
        site_id=finding.site_id,
        name=_display_name(finding),
        region=finding.region,
        county=finding.county,
        type=finding.type,
        type_label=_humanize(finding.type),
        rank=finding.rank,
        verification_level=finding.verification_level,
        level_label=_level_label(finding.verification_level),
        area_label=area_label,
        nearest_site=nearest_site,
        nearest_distance_m=nearest_distance_m,
        verification_notes=notes,
        notes_html=_notes_html(notes),
        model_score=finding.model_score,
        patch_score=finding.patch_score,
        unet_score=finding.unet_score,
        screening_minutes=finding.screening_minutes,
        reviewer=finding.reviewer,
        review_status=review_status,
        reviewed=bool(reviewer),
        date=finding.date,
        model_run_id=finding.model_run_id,
        sensitive=finding.sensitive,
        public=finding.public,
        lat=lat,
        lon=lon,
        coordinate_label=coordinate_label,
        withheld=withheld,
        images=images,
        panels=panels,
        extra_images=tuple(extra),
        thumbnail=thumbnail,
        panel_extent_m=extent,
        scale_bar_pct=scale_pct,
        scale_label=f"{int(scale_m)} m",
        page=f"findings/{safe_id}.html",
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _format_value(value: Any) -> str:  # noqa: PLR0911
    if value is None:
        value = "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        if value.is_integer():
            return f"{value:,.0f}"
        if abs(value) >= _TEN:
            return f"{value:,.2f}"
        return f"{value:.3f}"
    text = str(value)
    return text if len(text) <= _SHORT_TEXT else text[: _SHORT_TEXT - 3] + "…"


def _metric_label(key: str) -> str:
    prefix, _, leaf = key.rpartition(".")
    label = METRIC_LABELS.get(leaf, _humanize(leaf))
    return f"{_humanize(prefix)} / {label}" if prefix else label


def _flatten_metrics(prefix: str, value: Any, rows: list[tuple[str, str]], depth: int = 0) -> None:
    if len(rows) >= MAX_METRIC_ROWS or depth > _MAX_METRIC_DEPTH:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            _flatten_metrics(label, child, rows, depth + 1)
        return
    if isinstance(value, list):
        numeric = all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
        )
        if value and numeric:
            rendered = ", ".join(_format_value(item) for item in value[:_MAX_LIST_ITEMS])
            rows.append((prefix, rendered))
        return
    rows.append((prefix or "value", _format_value(value)))


def _read_metrics(source: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(source.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _metrics_tables(parsed: dict[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    raw: list[tuple[str, str]] = []
    per_fold: list[tuple[str, str]] = []
    for key, value in parsed.items():
        if key in {"per_fold", "folds"} and isinstance(value, dict):
            for fold, metrics in value.items():
                if not isinstance(metrics, dict):
                    continue
                summary = ", ".join(
                    f"{_metric_label(name)} {_format_value(metric)}"
                    for name, metric in list(metrics.items())[:_MAX_FOLD_METRICS]
                )
                per_fold.append((str(fold), summary))
            continue
        _flatten_metrics(str(key), value, raw)

    def order(item: tuple[str, str]) -> tuple[int, str]:
        leaf = item[0].rpartition(".")[2]
        try:
            return (_METRIC_ORDER.index(leaf), item[0])
        except ValueError:
            return (len(_METRIC_ORDER), item[0])

    raw.sort(key=order)
    rows = [(_metric_label(key), value) for key, value in raw]
    return rows, per_fold


def _headline_metrics(parsed: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    picks = ("val_ap", "ap", "val_accuracy", "precision", "recall", "fp_per_km2", "best_epoch")
    headline: list[tuple[str, str]] = []
    for key in picks:
        value = parsed.get(key)
        if isinstance(value, (dict, list)) or value is None:
            continue
        headline.append((METRIC_LABELS.get(key, _humanize(key)), _format_value(value)))
        if len(headline) == _HEADLINE_METRICS:
            break
    return tuple(headline)


def _gate_results(parsed: dict[str, Any]) -> tuple[tuple[str, str, str], ...]:
    lookup = dict(_GATE_KEYS)
    results: list[tuple[str, str, str]] = []
    for gate, target in GATES:
        result = "not reported"
        for key in lookup.get(gate, ()):
            value = parsed.get(key)
            if value is not None and not isinstance(value, (dict, list)):
                result = _format_value(value)
                break
        results.append((gate, target, result))
    return tuple(results)


def _metrics_notes(
    parsed: dict[str, Any], *, pr_curve: str | None, per_fold: list[tuple[str, str]]
) -> tuple[str, ...]:
    notes: list[str] = []
    if not per_fold:
        notes.append("Per-fold results are not present in this metrics file.")
    if pr_curve is None:
        notes.append("No precision-recall curve image was found with this run.")
    gate_keys = {key for _, keys in _GATE_KEYS for key in keys}
    if not gate_keys.intersection(parsed):
        notes.append(
            "Gate metrics — recall at precision, false positives per km², structures detected, "
            "screening ratio, Rank I precision — are not present in this file. The gate table "
            "reports pre-registered targets, not results."
        )
    return tuple(notes)


def _copy_pr_curve(path: Path, source: Path, out_dir: Path) -> str | None:
    for candidate in (path / "pr_curve.png", source.parent / "pr_curve.png"):
        if not candidate.exists():
            continue
        destination = out_dir / "assets" / "pr_curve.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, destination)
        return "assets/pr_curve.png"
    return None


def _copy_gallery(path: Path, source: Path, out_dir: Path) -> tuple[dict[str, str], ...]:
    gallery_dir = path / "error_gallery" if path.is_dir() else source.parent / "error_gallery"
    if not gallery_dir.is_dir():
        return ()
    gallery: list[dict[str, str]] = []
    for image_path in sorted(gallery_dir.iterdir())[:MAX_GALLERY]:
        if image_path.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        destination = out_dir / "assets" / "gallery" / image_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination)
        gallery.append(
            {"name": image_path.stem, "src": destination.relative_to(out_dir).as_posix()}
        )
    return tuple(gallery)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _empty_metrics(label: str) -> MetricsView:
    return MetricsView(
        available=False,
        source_label=label,
        headline=(),
        rows=(),
        per_fold=(),
        gates=tuple((gate, target, "not reported") for gate, target in GATES),
        notes=(label,),
        pr_curve=None,
        gallery=(),
    )


def _build_metrics_sync(path: Path, out_dir: Path) -> MetricsView:
    source = path / "metrics.json" if path.is_dir() else path
    if not source.exists():
        return _empty_metrics("No evaluation metrics found yet.")
    parsed = _read_metrics(source)
    if parsed is None:
        return _empty_metrics(f"Could not read metrics at {source}.")
    rows, per_fold = _metrics_tables(parsed)
    source_label = _display_path(source)
    pr_curve = _copy_pr_curve(path, source, out_dir)
    return MetricsView(
        available=True,
        source_label=source_label,
        headline=_headline_metrics(parsed),
        rows=tuple(rows),
        per_fold=tuple(per_fold),
        gates=_gate_results(parsed),
        notes=_metrics_notes(parsed, pr_curve=pr_curve, per_fold=per_fold),
        pr_curve=pr_curve,
        gallery=_copy_gallery(path, source, out_dir),
    )


# --------------------------------------------------------------------------- #
# Site build
# --------------------------------------------------------------------------- #
async def _web_config() -> WebConfig:
    """Load configs/web.yaml regardless of the working directory."""
    path = ROOT / "configs" / "web.yaml"
    if path.is_file():
        return await load_web(str(path))
    return WebConfig()


def _jinja_env() -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=jinja2.select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _nav_pages() -> tuple[dict[str, str], ...]:
    return (
        {"title": "Atlas", "href": "index.html"},
        {"title": "Methods", "href": "methods.html"},
        {"title": "Prior work", "href": "prior-work.html"},
        {"title": "Transparency", "href": "transparency.html"},
        {"title": "About", "href": "about.html"},
    )


def _copy_static(out_dir: Path) -> None:
    destination = out_dir / "static"
    destination.mkdir(parents=True, exist_ok=True)
    for item in STATIC_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, destination / item.name)


def _assert_no_restricted(out_dir: Path, sensitive: list[tuple[str, float, float]]) -> None:
    if not sensitive:
        return
    leaks: list[str] = []
    for path in out_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".html", ".css", ".js", ".json"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for finding_id, lat, lon in sensitive:
            if any(value in text for value in _latlon_variants(lat, lon)):
                leaks.append(f"{finding_id} in {path.relative_to(out_dir)}")
    if leaks:
        msg = "restricted coordinates leaked into public output: " + ", ".join(sorted(leaks))
        raise RuntimeError(msg)


def _prepare_out_dir(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    for name in ("assets", "findings", "static"):
        shutil.rmtree(resolved / name, ignore_errors=True)
    for name in (
        "index.html",
        "methods.html",
        "prior-work.html",
        "transparency.html",
        "about.html",
    ):
        (resolved / name).unlink(missing_ok=True)
    _copy_static(resolved)
    return resolved


def _write_page(out_dir: Path, relative: str, html: str) -> Path:
    destination = out_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    return destination


def _area_summary(areas: list[str]) -> str:
    if not areas:
        return "—"
    if len(areas) <= _MAX_AREA_LABELS:
        return " · ".join(areas)
    return f"{areas[0]} and {len(areas) - 1} more"


def _date_span(views: list[FindingView]) -> str:
    dates = sorted({view.date for view in views if view.date})
    if not dates:
        return "—"
    return dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"


def _run_label(views: list[FindingView]) -> str:
    runs = sorted({view.model_run_id for view in views if view.model_run_id})
    return " · ".join(runs) if runs else "—"


def _options(
    counts: dict[str, int], labels: dict[str, str] | None = None
) -> tuple[tuple[str, str], ...]:
    label_map = labels or {}
    return tuple(
        (value, label_map.get(value, _humanize(value))) for value in sorted(counts) if value
    )


async def build_site(
    *,
    findings_path: Path,
    metrics_path: Path,
    out_dir: Path,
    include_restricted: bool = False,
) -> Path:
    """Render the static site.  Returns the output directory."""
    config = await _web_config()
    findings = await asyncio.to_thread(_load_findings_sync, findings_path)
    if not include_restricted:
        findings = [item for item in findings if item.public]
    findings.sort(key=lambda item: (RANK_ORDER.get(item.rank, 3), -item.model_score))

    out_dir = await asyncio.to_thread(_prepare_out_dir, out_dir)

    data_root = _data_root(findings_path)
    views: list[FindingView] = [
        await asyncio.to_thread(
            _build_view_sync,
            finding,
            data_root=data_root,
            findings_path=findings_path,
            out_dir=out_dir,
            include_restricted=include_restricted,
        )
        for finding in findings
    ]

    metrics = await asyncio.to_thread(_build_metrics_sync, metrics_path, out_dir)

    rank_counts: dict[str, int] = {"I": 0, "II": 0, "III": 0}
    level_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for view in views:
        rank_counts[view.rank] = rank_counts.get(view.rank, 0) + 1
        level_counts[view.verification_level] = level_counts.get(view.verification_level, 0) + 1
        type_counts[view.type] = type_counts.get(view.type, 0) + 1

    ranked_views = sorted(views, key=lambda item: -item.model_score)
    env = _jinja_env()
    generated = datetime.now(UTC).strftime("%Y-%m-%d")
    areas = sorted({view.area_label for view in views})
    base_context: dict[str, Any] = {
        "site": {
            "name": config.site_name,
            "description": SITE_DESCRIPTION,
            "attribution": config.attribution,
            "public_url": config.public_url,
        },
        "private": include_restricted,
        "generated": generated,
        "pages": _nav_pages(),
        "record_count": len(views),
        "finding_count": len(views),
        "rank_counts": rank_counts,
        "level_counts": level_counts,
        "type_counts": type_counts,
        "type_options": _options(type_counts),
        "level_options": _options(level_counts, LEVEL_LABELS),
        "areas": areas,
        "area_summary": _area_summary(areas),
        "date_span": _date_span(views),
        "model_runs": _run_label(views),
        "prior_work": PRIOR_WORK,
        "gates": GATES,
    }

    hero = next(
        (
            view
            for view in ranked_views
            if view.images.get("satellite")
            and view.images.get("lidar_1m_hs315")
            and view.images.get("overlay")
        ),
        None,
    )
    if hero is None:
        hero = next((view for view in ranked_views if view.images.get("lidar_1m_hs315")), None)
    index_html = env.get_template("index.html").render(
        **base_context,
        root="",
        current="index.html",
        views=views,
        hero=hero,
        metrics=metrics,
    )
    await asyncio.to_thread(_write_page, out_dir, "index.html", index_html)

    finding_template = env.get_template("finding.html")
    for view in views:
        html = finding_template.render(**base_context, root="../", current="", view=view)
        await asyncio.to_thread(_write_page, out_dir, view.page, html)

    for name in ("methods.html", "prior-work.html", "transparency.html", "about.html"):
        template = env.get_template(name)
        extra: dict[str, Any] = {}
        if name == "methods.html":
            extra["metrics"] = metrics
        if name == "transparency.html":
            extra["metrics"] = metrics
            extra["views"] = ranked_views
        html = template.render(**base_context, root="", current=name, **extra)
        await asyncio.to_thread(_write_page, out_dir, name, html)

    if not include_restricted:
        withheld = [(finding.finding_id, finding.lat, finding.lon) for finding in findings]
        await asyncio.to_thread(_assert_no_restricted, out_dir, withheld)
    return out_dir
