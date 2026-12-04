"""Gate fixed-GSD crops on the authoritative crop audit.

``data_hires/audit/crop_audit.json`` records one status per annotation crop.
Training and AI bootstrap must only consume ``verified`` crops (plus
``existing_labels`` where trusted human labels are the positive source);
``excluded`` and ``unverified`` crops must fail closed instead of leaking into
a dataset. Missing or malformed audit data is itself an error: silently
treating every crop as allowed would defeat the audit.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

AUDIT_RELPATH: Final[Path] = Path("data_hires/audit/crop_audit.json")
STATUS_VERIFIED: Final[str] = "verified"
STATUS_EXISTING_LABELS: Final[str] = "existing_labels"
STATUS_UNVERIFIED: Final[str] = "unverified"
STATUS_EXCLUDED: Final[str] = "excluded"
KNOWN_STATUSES: Final[frozenset[str]] = frozenset(
    {STATUS_VERIFIED, STATUS_EXISTING_LABELS, STATUS_UNVERIFIED, STATUS_EXCLUDED}
)


class CropAuditError(RuntimeError):
    """Raised when the crop audit is missing, malformed, or denies a crop."""


def load_crop_audit(root: Path) -> dict[str, str]:
    """Read ``root/data_hires/audit/crop_audit.json`` as a crop -> status map.

    Fails closed with :class:`CropAuditError` when the file is absent,
    unreadable, not a non-empty JSON object of status records, or contains an
    unknown status.
    """
    path = Path(root) / AUDIT_RELPATH
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        msg = f"crop audit missing: {path}"
        raise CropAuditError(msg) from exc
    except OSError as exc:
        msg = f"crop audit unreadable: {path}: {exc}"
        raise CropAuditError(msg) from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        msg = f"crop audit malformed: {path}: {exc}"
        raise CropAuditError(msg) from exc
    if not isinstance(payload, dict) or not payload:
        msg = f"crop audit malformed: {path}: expected a non-empty object"
        raise CropAuditError(msg)
    statuses: dict[str, str] = {}
    for crop, entry in payload.items():
        if not isinstance(crop, str) or not crop.strip():
            msg = f"crop audit malformed: {path}: invalid crop key {crop!r}"
            raise CropAuditError(msg)
        if not isinstance(entry, dict):
            msg = f"crop audit malformed: {path}: entry for {crop!r} is not an object"
            raise CropAuditError(msg)
        status = entry.get("status")
        if status not in KNOWN_STATUSES:
            msg = (
                f"crop audit malformed: {path}: crop {crop!r} has unknown status {status!r}"
            )
            raise CropAuditError(msg)
        statuses[crop] = str(status)
    return statuses


def verified_crops(root: Path) -> frozenset[str]:
    """Crops whose audit status is exactly ``verified``."""
    statuses = load_crop_audit(root)
    return frozenset(
        crop for crop, status in statuses.items() if status == STATUS_VERIFIED
    )


def trainable_crops(root: Path) -> frozenset[str]:
    """Crops safe for training: ``verified`` plus trusted ``existing_labels``."""
    statuses = load_crop_audit(root)
    return frozenset(
        crop
        for crop, status in statuses.items()
        if status in {STATUS_VERIFIED, STATUS_EXISTING_LABELS}
    )


def filter_audited_crops(
    crops: Iterable[str],
    statuses: Mapping[str, str],
    *,
    allow: Iterable[str] = (),
    include_existing_labels: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """Split ``crops`` into audit-eligible names and rejected names -> status.

    ``allow`` is an explicit escape hatch for audit work; allowlisted crops
    bypass the status check (callers still enforce frozen samples separately).
    Absent audit entries are reported as ``"missing"`` and rejected by default.
    """
    permitted = {STATUS_VERIFIED}
    if include_existing_labels:
        permitted.add(STATUS_EXISTING_LABELS)
    allow_set = frozenset(allow)
    eligible: list[str] = []
    rejected: dict[str, str] = {}
    for crop in sorted(set(crops)):
        status = statuses.get(crop)
        if crop in allow_set or status in permitted:
            eligible.append(crop)
        else:
            rejected[crop] = status if status is not None else "missing"
    return eligible, rejected
