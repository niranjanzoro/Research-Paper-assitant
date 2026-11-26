"""Compatibility fingerprinting and diffing for jobs and resume safety."""

from __future__ import annotations

from typing import Any

from paper_analyzer.config import AppConfig
from paper_analyzer.prompts import PROMPT_VERSION
from paper_analyzer.schemas import SCHEMA_REGISTRY, schema_fingerprint


def build_job_fingerprint(
    config: AppConfig,
    source_sha256s: dict[str, str],
) -> dict[str, Any]:
    """Build a complete compatibility fingerprint for a job."""
    return {
        "prompt_version": PROMPT_VERSION,
        "schema_fingerprint": schema_fingerprint(),
        "schema_versions": dict(SCHEMA_REGISTRY),
        "provider": config.primary_provider.name,
        "model": config.primary_provider.model,
        "chunking": {
            "target": config.chunk_token_target,
            "overlap_ratio": config.chunk_overlap_ratio,
        },
        "margins": {
            "margin_ratio": config.header_footer_margin_ratio,
            "repeat_threshold": config.header_footer_repeat_threshold,
        },
        "ingest_version": config.ingest_version,
        "evidence_verifier_version": config.evidence_verifier_version,
        "source_sha256s": dict(sorted(source_sha256s.items())),
    }


def diff_fingerprints(
    stored: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Compare stored and current fingerprints component by component."""
    mismatches: list[dict[str, Any]] = []
    keys = [
        "prompt_version",
        "schema_fingerprint",
        "schema_versions",
        "provider",
        "model",
        "chunking",
        "margins",
        "ingest_version",
        "evidence_verifier_version",
        "source_sha256s",
    ]
    for k in keys:
        if stored.get(k) != current.get(k):
            mismatches.append(
                {
                    "component": k,
                    "stored": stored.get(k),
                    "current": current.get(k),
                }
            )

    if not mismatches:
        return {"compatible": True, "scope": "compatible", "mismatches": []}

    mismatch_names = {m["component"] for m in mismatches}
    if "source_sha256s" in mismatch_names:
        scope = "incompatible_source"
    elif mismatch_names & {"chunking", "margins", "ingest_version"}:
        scope = "full_rerun"
    elif mismatch_names & {"prompt_version", "schema_fingerprint", "schema_versions", "provider", "model"}:
        scope = "partial_stale"
    else:
        scope = "reverify"

    return {
        "compatible": False,
        "scope": scope,
        "mismatches": mismatches,
    }
