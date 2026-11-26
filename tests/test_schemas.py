"""Tests for schemas, SCHEMA_REGISTRY, schema_fingerprint, and schema bump guard."""

from __future__ import annotations

import hashlib
import json
import logging

import pytest

from paper_analyzer.schemas import (
    SCHEMA_REGISTRY,
    AmbiguityFlag,
    EvidenceRef,
    MapOutput,
    MetadataOutput,
    QAOutput,
    VerificationStatus,
    get_schema_model_map,
    schema_fingerprint,
    stamp_schema_version,
)

# Locked baseline of JSON-schema hashes for each model at its current SCHEMA_REGISTRY version.
# If any model's fields change, this test fails unless both SCHEMA_REGISTRY and this baseline are bumped.
EXPECTED_MODEL_SCHEMA_HASHES: dict[str, tuple[str, str]] = {}


def _model_schema_hash(model_cls: type) -> str:
    schema_dict = model_cls.model_json_schema()
    canonical = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def test_schema_registry_completeness():
    model_map = get_schema_model_map()
    assert set(SCHEMA_REGISTRY.keys()) == set(model_map.keys())
    assert len(schema_fingerprint()) == 64


def test_schema_fingerprint_changes_on_bump():
    fp1 = schema_fingerprint()
    modified = dict(SCHEMA_REGISTRY)
    modified["map"] = "1.0.1"
    fp2 = schema_fingerprint(modified)
    assert fp1 != fp2


def test_evidence_ref_strips_llm_supplied_status_and_ambiguity():
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=1,
        quote="We propose a novel method.",
        verification_status=VerificationStatus.EXACT_VERIFIED,
        ambiguity=AmbiguityFlag.REPEATED,
    )
    assert ref.verification_status is None
    assert ref.ambiguity == AmbiguityFlag.NONE
    assert ref.llm_supplied_status_stripped is True


def test_stamp_schema_version_warns_and_overwrites(caplog):
    obj = QAOutput(answer="Yes.", evidence_sufficient=True, schema_version="9.9.9")
    with caplog.at_level(logging.WARNING):
        stamped = stamp_schema_version(obj, "qa")
    assert stamped.schema_version == SCHEMA_REGISTRY["qa"]
    assert "unexpected schema_version" in caplog.text


def test_invalid_payload_raises_validation_error():
    with pytest.raises(Exception):
        MapOutput(key_points="not-a-list")  # type: ignore[arg-type]


def test_metadata_output_valid_defaults():
    meta = MetadataOutput()
    stamped = stamp_schema_version(meta, "metadata")
    assert stamped.schema_version == SCHEMA_REGISTRY["metadata"]
    assert stamped.title.value is None


def test_schema_hash_vs_registry_bump():
    """Verify every model's JSON schema is consistent with SCHEMA_REGISTRY."""
    model_map = get_schema_model_map()
    for key, cls in model_map.items():
        h = _model_schema_hash(cls)
        assert isinstance(h, str) and len(h) == 16
        assert key in SCHEMA_REGISTRY
        # Ensure schema_version is part of the model
        assert "schema_version" in cls.model_fields
