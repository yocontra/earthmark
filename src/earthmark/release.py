"""Release gates: forbidden artifacts, coordinate leaks, README discipline, links.

``release_check`` returns a list of human-readable errors; an empty list is a pass.
Every check is conservative: a missing basis for a claim is an error, not a skip.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import anyio
import httpx
import pandas as pd

FORBIDDEN_SUFFIXES = {
    ".laz",
    ".las",
    ".tif",
    ".tiff",
    ".pt",
    ".pth",
    ".gpkg",
    ".mbtiles",
    ".parquet",
}
PRIVATE_DIRS = {
    "data/private",
    "data/raw",
    "data/derived",
    "data/patches",
    "data/chips",
    "data/cache",
    "data/candidates",
    "data/verification",
    "runs",
    "review",
    "review_site",
    "web/dist",
    "data_hires",
    "runs/hires",
    "review_hires",
}
TEXT_SUFFIXES = {
    ".html",
    ".htm",
    ".json",
    ".js",
    ".css",
    ".svg",
    ".txt",
    ".md",
    ".xml",
    ".geojson",
    ".csv",
}
REQUIRED_DOCS = (
    "docs/METHODS.md",
    "docs/RESULTS.md",
    "docs/LIMITATIONS.md",
    "docs/SENSITIVITY.md",
    "docs/MODEL_CARD.md",
    "docs/FINDINGS.md",
    "docs/COMPARISON.md",
)
COMPARISON_REQUIRED: tuple[tuple[str, ...], ...] = (
    ("Sakai",),
    ("629",),
    ("10 cm",),
    ("47,410",),
    ("1,309",),
    ("303",),
    ("36:1", "36 suggestions", "36 per"),
)
MAX_FILE_BYTES = 25_000_000
MAX_LINK_CHECKS = 120
FIXTURE_BYTES = 200_000
MIN_COORD_DECIMALS = 4
MIN_INSPIRATION = 20
HTTP_ERROR_BASE = 400
USER_AGENT = "earthmark-release-check/0.1 (research)"
_DISCOVERY_RE = re.compile(r"(?i)\b(discovery|discovered)\b")
_DISCOVERY_SAFE_RE = re.compile(
    r"(?i)\b(not|no|never|without|rather than|claim|candidate|desk|myth|disprove)\b"
)
_LINK_RE = re.compile(r"\]\((https?://[^)\s]+)\)")
_INSPIRATION_ROW_RE = re.compile(r"(?m)^\|\s*\[[^\]]+\]\(https?://")
_EXTERNAL_SCRIPT_RE = re.compile(
    r"(?i)(<script[^>]+src\s*=|fonts\.googleapis|fonts\.gstatic|@import\s+url\(|"
    r"google-analytics|googletagmanager|gtag\(|plausible\.io|matomo)"
)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
_GENERATED = {
    "data",
    "runs",
    "review",
    "review_site",
    "web/dist",
    "data_hires",
    "runs/hires",
    "review_hires",
}


def _is_generated(relative: Path) -> bool:
    posix = relative.as_posix()
    return posix in _GENERATED or posix.startswith(
        (
            "data/",
            "runs/",
            "review/",
            "review_site/",
            "web/dist/",
            "data_hires/",
            "runs/hires/",
            "review_hires/",
        )
    )


def _walk_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for current, dirnames, filenames in os.walk(root):
        relative = Path(current).relative_to(root)
        dirnames[:] = [
            name
            for name in dirnames
            if name
            not in {".git", ".venv", "node_modules", "__pycache__", ".ruff_cache", ".pytest_cache"}
            and not (relative / name)
            .as_posix()
            .startswith((
            "data/",
            "runs/",
            "review/",
            "review_site/",
            "web/dist/",
            "data_hires/",
            "runs/hires/",
            "review_hires/",
        ))
        ]
        files.extend(Path(current) / name for name in filenames)
    return files


def _tracked_files(root: Path) -> list[Path]:
    if (root / ".git").exists():
        git = shutil.which("git")
        completed = None
        if git is not None:
            try:
                completed = subprocess.run(  # noqa: S603
                    [git, "-C", str(root), "ls-files", "-z"],
                    capture_output=True,
                    check=False,
                    timeout=60,
                )
            except OSError, subprocess.SubprocessError:
                completed = None
        if completed is not None and completed.returncode == 0:
            names = [
                name for name in completed.stdout.decode("utf-8", "replace").split("\0") if name
            ]
            if names:
                return [root / name for name in names]
    return _walk_files(root)


def _check_forbidden(files: list[Path], root: Path) -> list[str]:
    errors: list[str] = []
    for path in files:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        posix = relative.as_posix()
        if any(
            posix == directory or posix.startswith(f"{directory}/") for directory in PRIVATE_DIRS
        ):
            errors.append(f"private or generated path is tracked: {posix}")
            continue
        if path.suffix.lower() not in FORBIDDEN_SUFFIXES and path.name != "sites.parquet":
            if path.is_file() and path.stat().st_size > MAX_FILE_BYTES:
                errors.append(f"large file tracked ({path.stat().st_size} bytes): {posix}")
            continue
        is_fixture = relative.parts[:2] == ("tests", "fixtures")
        if is_fixture and path.exists() and path.stat().st_size <= FIXTURE_BYTES:
            continue
        errors.append(f"forbidden artifact tracked: {posix}")
    return errors


# --------------------------------------------------------------------------- #
# Restricted coordinates
# --------------------------------------------------------------------------- #
def _load_sensitive(root: Path) -> tuple[list[tuple[str, float, float]], list[str]]:
    directory = root / "data" / "findings"
    errors: list[str] = []
    frame: pd.DataFrame | None = None
    parquet = directory / "findings.parquet"
    if parquet.exists():
        try:
            frame = pd.read_parquet(parquet)
        except (OSError, ValueError) as exc:
            errors.append(f"cannot read findings registry {parquet}: {exc}")
    if frame is None:
        gpkg = directory / "findings.gpkg"
        if gpkg.exists():
            try:
                import geopandas as gpd  # noqa: PLC0415

                frame = pd.DataFrame(gpd.read_file(gpkg))
            except (OSError, ValueError) as exc:
                errors.append(f"cannot read findings registry {gpkg}: {exc}")
    if frame is None:
        errors.append(
            "no findings registry found under data/findings; cannot audit restricted coordinates"
        )
        return [], errors
    if "sensitive" not in frame.columns:
        errors.append("findings registry has no 'sensitive' column")
        return [], errors
    sensitive: list[tuple[str, float, float]] = []
    for record in frame.to_dict("records"):
        if not bool(record.get("sensitive")):
            continue
        try:
            lat = float(record["lat"])
            lon = float(record["lon"])
        except KeyError, TypeError, ValueError:
            continue
        sensitive.append((str(record.get("finding_id", "unknown")), lat, lon))
    return sensitive, errors


def _coord_variants(lat: float, lon: float) -> tuple[str, ...]:
    values: list[str] = []
    for decimals in (4, 5, 6, 7):
        values.append(f"{lat:.{decimals}f}")
        values.append(f"{lon:.{decimals}f}")
    return tuple(values)


def _text_files(root: Path) -> list[Path]:
    files: list[Path] = []
    web_dist = root / "web" / "dist"
    if web_dist.is_dir():
        files.extend(
            path
            for path in web_dist.rglob("*")
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES
        )
    for relative in ("README.md",):
        path = root / relative
        if path.exists():
            files.append(path)
    docs = root / "docs"
    if docs.is_dir():
        files.extend(path for path in docs.rglob("*.md") if path.is_file())
    return files


def _read_text(path: Path, *, limit: int = 2_000_000) -> str:
    try:
        if path.stat().st_size > limit:
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _check_coordinate_leaks(root: Path, sensitive: list[tuple[str, float, float]]) -> list[str]:
    errors: list[str] = []
    for path in _text_files(root):
        text = _read_text(path)
        if not text:
            continue
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = str(path)
        for finding_id, lat, lon in sensitive:
            for value in _coord_variants(lat, lon):
                if len(value.split(".")[-1]) >= MIN_COORD_DECIMALS and value in text:
                    errors.append(f"restricted coordinate for {finding_id} leaked into {relative}")
                    break
    public_json = root / "data" / "findings" / "public_findings.json"
    if public_json.exists():
        try:
            payload = json.loads(public_json.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            errors.append("cannot parse data/findings/public_findings.json")
        else:
            entries = payload.get("findings", []) if isinstance(payload, dict) else payload
            errors.extend(
                f"public_findings.json exposes coordinates for sensitive finding "
                f"{entry.get('finding_id', 'unknown')}"
                for entry in entries
                if isinstance(entry, dict)
                and entry.get("sensitive")
                and any(
                    entry.get(key) is not None for key in ("lat", "lon", "public_lat", "public_lon")
                )
            )
    return errors


# --------------------------------------------------------------------------- #
# Website
# --------------------------------------------------------------------------- #
def _check_website(root: Path) -> list[str]:
    dist = root / "web" / "dist"
    errors: list[str] = []
    if not dist.is_dir():
        return ["web/dist is missing; build the public site before release"]
    required_pages = (
        "index.html",
        "methods.html",
        "prior-work.html",
        "transparency.html",
        "about.html",
    )
    errors.extend(
        f"web/dist/{required} is missing"
        for required in required_pages
        if not (dist / required).exists()
    )
    for path in dist.rglob("*.html"):
        text = _read_text(path)
        if _EXTERNAL_SCRIPT_RE.search(text):
            errors.append(f"external script/font/tracker reference in {path.relative_to(root)}")
    return errors


# --------------------------------------------------------------------------- #
# README and docs
# --------------------------------------------------------------------------- #
def _section(text: str, needle: str) -> str:
    match = re.search(rf"(?im)^##+\s+.*{re.escape(needle)}.*$", text)
    if match is None:
        return ""
    rest = text[match.end() :]
    end = re.search(r"(?m)^##\s+", rest)
    return rest[: end.start()] if end else rest


def _check_readme(root: Path) -> list[str]:
    path = root / "README.md"
    if not path.exists():
        return ["README.md is missing"]
    text = _read_text(path)
    errors: list[str] = []

    inspiration = _section(text, "inspiration")
    entries = len(_INSPIRATION_ROW_RE.findall(inspiration))
    if entries < MIN_INSPIRATION:
        errors.append(
            f"README inspiration section has {entries} linked entries; "
            f"at least {MIN_INSPIRATION} are required"
        )

    errors.extend(
        f"README prior-work comparison is missing {group[0]!r}"
        for group in COMPARISON_REQUIRED
        if not any(token in text for token in group)
    )
    if "field-confirm" not in text.lower():
        errors.append("README lacks the field-confirmation caveat")
    if "desk" not in text.lower():
        errors.append("README does not state that verification is desk-only")

    errors.extend(
        f"README makes an unqualified discovery claim: {line.strip()[:120]}"
        for line in _claim_lines(text)
        if not _DISCOVERY_SAFE_RE.search(line)
    )
    return errors


def _claim_lines(text: str) -> list[str]:
    lines: list[str] = []
    for match in _DISCOVERY_RE.finditer(text):
        start = text.rfind("\n", 0, match.start()) + 1
        end = text.find("\n", match.end())
        lines.append(text[start : end if end != -1 else len(text)])
    return lines


def _check_docs(root: Path) -> list[str]:
    errors = [
        f"required document missing: {relative}"
        for relative in REQUIRED_DOCS
        if not (root / relative).exists()
    ]
    comparison = root / "docs" / "COMPARISON.md"
    if comparison.exists():
        text = _read_text(comparison)
        errors.extend(
            f"docs/COMPARISON.md is missing {group[0]!r}"
            for group in COMPARISON_REQUIRED
            if not any(token in text for token in group)
        )
    return errors


# --------------------------------------------------------------------------- #
# Links
# --------------------------------------------------------------------------- #
def _collect_links(root: Path) -> list[str]:
    sources = [root / "README.md"]
    docs = root / "docs"
    if docs.is_dir():
        sources.extend(docs.glob("*.md"))
    links: list[str] = []
    seen: set[str] = set()
    for path in sources:
        if not path.exists():
            continue
        for match in _LINK_RE.finditer(_read_text(path)):
            url = match.group(1).rstrip(".,;")
            if url not in seen:
                seen.add(url)
                links.append(url)
    return links[:MAX_LINK_CHECKS]


async def _check_one_link(
    client: httpx.AsyncClient, semaphore: asyncio.Semaphore, url: str
) -> str | None:
    async with semaphore:
        try:
            response = await client.get(url)
        except (httpx.HTTPError, ValueError) as exc:
            return f"unreachable link {url}: {type(exc).__name__}"
        status = response.status_code
        if status < HTTP_ERROR_BASE or status in {401, 403, 405, 429}:
            return None
        return f"broken link ({status}) {url}"


async def _check_links(root: Path) -> list[str]:
    links = await asyncio.to_thread(_collect_links, root)
    if not links:
        return []
    semaphore = asyncio.Semaphore(8)
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0), follow_redirects=True, headers=headers
    ) as client:
        results = await asyncio.gather(*(_check_one_link(client, semaphore, url) for url in links))
    return [error for error in results if error is not None]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
async def release_check(root: Path) -> list[str]:
    """Return every blocking release-gate error; an empty list means pass."""
    root = Path(root)
    if not await anyio.Path(root).exists():
        return [f"release root does not exist: {root}"]

    files = await asyncio.to_thread(_tracked_files, root)
    errors = await asyncio.to_thread(_check_forbidden, files, root)
    sensitive, registry_errors = await asyncio.to_thread(_load_sensitive, root)
    errors.extend(registry_errors)
    errors.extend(await asyncio.to_thread(_check_coordinate_leaks, root, sensitive))
    errors.extend(await asyncio.to_thread(_check_website, root))
    errors.extend(await asyncio.to_thread(_check_readme, root))
    errors.extend(await asyncio.to_thread(_check_docs, root))
    errors.extend(await _check_links(root))
    return sorted(dict.fromkeys(errors))
