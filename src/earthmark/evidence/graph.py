"""Sealed append-only evidence ledger and privacy-preserving public catalog export."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError, field_validator

from earthmark.config import FrozenModel, SensitivityLevel
from earthmark.geo import round_coords_for_public
from earthmark.hashing import sha256_bytes
from earthmark.jsonio import write_json

if TYPE_CHECKING:
    from collections.abc import Iterable

type HumanReviewStatus = Literal[
    "unreviewed",
    "confirmed_desk",
    "rejected_natural",
    "rejected_modern",
    "rejected_artifact",
]

PUBLIC_CATALOG_SCHEMA = "earthmark.public_catalog.v1"
SEAL_EXCLUDE_FIELD = "record_seal"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class EvidenceRecord(FrozenModel):
    """One immutable evidence record with a content-addressed seal."""

    candidate_id: str = Field(min_length=1)
    site_hint: str = Field(min_length=1)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(gt=0.0)
    proposer_score: float
    class_name: str = Field(min_length=1)
    input_hashes: dict[str, str]
    veto_passed: bool = True
    veto_reasons: list[str] = Field(default_factory=list)
    cross_section_summary: dict[str, Any] = Field(default_factory=dict)
    critic_verdict: dict[str, Any] | None = None
    human_review_status: HumanReviewStatus = "unreviewed"
    sensitivity: SensitivityLevel = "restricted"
    recorded_at: datetime = Field(default_factory=_utc_now)
    record_seal: str = ""

    @field_validator("input_hashes")
    @classmethod
    def validate_input_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject empty hash keys or empty digests."""
        for source, digest in value.items():
            if not source or not digest:
                msg = "input_hashes must map non-empty source names to non-empty digests"
                raise ValueError(msg)
        return value

    def compute_seal(self) -> str:
        """Return the SHA-256 seal over canonical content, excluding the seal field."""
        payload = self.model_dump(mode="json", exclude={SEAL_EXCLUDE_FIELD})
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return sha256_bytes(canonical.encode("utf-8"))

    def sealed(self) -> bool:
        """Return whether the record carries a non-empty seal string."""
        return bool(self.record_seal.strip())

    def verify_seal(self) -> bool:
        """Return whether the stored seal matches the recomputed content seal."""
        return self.sealed() and self.record_seal == self.compute_seal()


class EvidenceLedger:
    """Append-only JSONL ledger of sealed evidence records."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        """Ledger file path."""
        return self._path

    def append(self, record: EvidenceRecord) -> EvidenceRecord:
        """Seal and append one record, returning the sealed record."""
        sealed = record.model_copy(update={SEAL_EXCLUDE_FIELD: record.compute_seal()})
        line = json.dumps(
            sealed.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return sealed

    def read_all(self, *, verify: bool = True) -> list[EvidenceRecord]:
        """Read records, ignoring blank lines and failing closed on bad or tampered lines."""
        if not self._path.exists():
            return []
        records: list[EvidenceRecord] = []
        with self._path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = _parse_ledger_line(line, line_number)
                if verify and not record.verify_seal():
                    msg = f"evidence ledger seal mismatch at line {line_number}"
                    raise ValueError(msg)
                records.append(record)
        return records


def _parse_ledger_line(line: str, line_number: int) -> EvidenceRecord:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        msg = f"evidence ledger line {line_number} is not valid JSON"
        raise ValueError(msg) from exc
    try:
        return EvidenceRecord.model_validate(payload)
    except ValidationError as exc:
        msg = f"evidence ledger line {line_number} is not a valid evidence record"
        raise ValueError(msg) from exc


def export_public_catalog(
    records: Iterable[EvidenceRecord],
    out_path: Path | str,
    *,
    decimals: int = 2,
) -> dict[str, Any]:
    """Write a redacted public catalog, withholding non-public records and rounding coordinates."""
    if decimals < 0:
        msg = f"decimals must be non-negative, got {decimals}"
        raise ValueError(msg)
    entries: list[dict[str, Any]] = []
    withheld = 0
    for record in sorted(records, key=lambda item: (item.candidate_id, item.site_hint)):
        if record.sensitivity != "public":
            withheld += 1
            continue
        lat, lon = round_coords_for_public(record.lat, record.lon, decimals=decimals)
        entries.append(
            {
                "candidate_id": record.candidate_id,
                "site_hint": record.site_hint,
                "lat": lat,
                "lon": lon,
                "radius_m": record.radius_m,
                "class_name": record.class_name,
                "proposer_score": record.proposer_score,
                "veto_passed": record.veto_passed,
                "human_review_status": record.human_review_status,
                "sensitivity": record.sensitivity,
                "recorded_at": record.recorded_at.isoformat(),
            }
        )
    payload: dict[str, Any] = {
        "schema": PUBLIC_CATALOG_SCHEMA,
        "coordinate_decimals": decimals,
        "record_count": len(entries),
        "withheld_count": withheld,
        "records": entries,
    }
    write_json(Path(out_path), payload)
    return payload
