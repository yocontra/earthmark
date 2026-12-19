"""Earthmark: physics-first detection of ancestral earthworks in the US Southwest."""

from earthmark.release import (
    ReleaseSpec,
    export_hf_release_bundle,
    load_proposer_from_release,
    verify_release_checksums,
)

__version__ = "0.2.0"

__all__ = [
    "ReleaseSpec",
    "export_hf_release_bundle",
    "load_proposer_from_release",
    "verify_release_checksums",
]
