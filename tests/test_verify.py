"""Tests for verify.py: statuses, ambiguity, structural rejections, and coverage."""

from __future__ import annotations

import pytest

from paper_analyzer.registry import ChunkRecord, PageRecord, PaperRecord, SourceRegistry
from paper_analyzer.schemas import (
    AmbiguityFlag,
    EvidenceRef,
    KeyPoint,
    MapOutput,
    VerificationStatus,
)
from paper_analyzer.verify import compute_coverage_report, verify_all_evidence, verify_evidence_ref


def _make_registry() -> SourceRegistry:
    reg = SourceRegistry()
    p1 = PaperRecord(
        paper_id="p1",
        sha256="abc",
        stored_path="/tmp/p1.pdf",
        title="Test Paper",
        num_pages=3,
        pages={
            1: PageRecord(
                "p1",
                1,
                "1",
                "We evaluate our Transformer-XL model on WikiText-103 and achieve 18.3 perplexity.\n"
                "Long-range dependencies across sequences are modeled with segment recurrence.",
                "",
            ),
            2: PageRecord(
                "p1",
                2,
                "2",
                "Our method uses segment-\nlevel recurrence with relative positional encodings.\n"
                "“Smart quotes” and em—dashes appear in this evaluation section.\n"
                "Long-range dependencies across sequences are modeled with segment recurrence.",
                "",
            ),
            3: PageRecord(
                "p1",
                3,
                "3",
                "Limitations include high memory footprint on sequences longer than 4096 tokens.",
                "",
            ),
        },
        chunks={
            "p1:intro:0": ChunkRecord("p1", "p1:intro:0", "Introduction", 1, 2, "chunk text"),
            "p1:limit:1": ChunkRecord("p1", "p1:limit:1", "Limitations", 3, 3, "chunk text"),
        },
    )
    p2 = PaperRecord(
        paper_id="p2",
        sha256="def",
        stored_path="/tmp/p2.pdf",
        title="Other Paper",
        num_pages=1,
        pages={1: PageRecord("p2", 1, "1", "Another paper text.", "")},
        chunks={"p2:intro:0": ChunkRecord("p2", "p2:intro:0", "Intro", 1, 1, "text")},
    )
    reg.register_paper(p1)
    reg.register_paper(p2)
    return reg


def test_exact_verified():
    reg = _make_registry()
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=1,
        quote="We evaluate our Transformer-XL model on WikiText-103 and achieve 18.3 perplexity.",
    )
    res = verify_evidence_ref(ref, reg)
    assert res.verification_status == VerificationStatus.EXACT_VERIFIED
    assert res.ambiguity == AmbiguityFlag.NONE


def test_normalized_verified_hyphen_and_quotes():
    reg = _make_registry()
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=2,
        quote='Our method uses segment-level recurrence with relative positional encodings. "Smart quotes" and em-dashes appear',
    )
    res = verify_evidence_ref(ref, reg)
    assert res.verification_status == VerificationStatus.NORMALIZED_VERIFIED


def test_fuzzy_partial_and_short_quote_skipped():
    reg = _make_registry()
    # Long quote (>=40 chars, >=8 words) with slight wording difference -> fuzzy_partial
    ref_long = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:limit:1",
        page=3,
        quote="Limitations include high memory footprint on sequences longer than 4096 tokens total.",
    )
    res_long = verify_evidence_ref(ref_long, reg)
    assert res_long.verification_status == VerificationStatus.FUZZY_PARTIAL
    assert res_long.fuzzy_score is not None and res_long.fuzzy_score >= 0.90

    # Short quote with slight typo -> fuzzy skipped -> unverified
    ref_short = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:limit:1",
        page=3,
        quote="high memory footprints",
    )
    res_short = verify_evidence_ref(ref_short, reg)
    assert res_short.verification_status == VerificationStatus.UNVERIFIED
    assert res_short.ambiguity == AmbiguityFlag.GENERIC


def test_page_mismatch_adjacent_and_chunk_pages():
    reg = _make_registry()
    # Quote is on page 2, cited as page 1 (same chunk & adjacent)
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=1,
        quote="Our method uses segment-level recurrence with relative positional encodings.",
    )
    res = verify_evidence_ref(ref, reg)
    assert res.verification_status == VerificationStatus.PAGE_MISMATCH
    assert 2 in res.found_pages


def test_real_page_outside_chunk_not_hard_rejected():
    reg = _make_registry()
    # Page 3 is a real page of p1, though outside p1:intro:0 [1,2]
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=3,
        quote="Limitations include high memory footprint on sequences longer than 4096 tokens.",
    )
    res = verify_evidence_ref(ref, reg)
    assert res.page_outside_chunk is True
    assert res.verification_status == VerificationStatus.EXACT_VERIFIED


def test_hard_rejections():
    reg = _make_registry()
    r1 = verify_evidence_ref(
        EvidenceRef(paper_id="fake", chunk_id="p1:intro:0", page=1, quote="abc"), reg
    )
    assert r1.rejection_reason == "fabricated_source"
    assert r1.verification_status == VerificationStatus.UNVERIFIED

    r2 = verify_evidence_ref(
        EvidenceRef(paper_id="p1", chunk_id="p2:intro:0", page=1, quote="abc"), reg
    )
    assert r2.rejection_reason == "invalid_chunk"

    r3 = verify_evidence_ref(
        EvidenceRef(paper_id="p1", chunk_id="p1:intro:0", page=99, quote="abc"), reg
    )
    assert r3.rejection_reason == "nonexistent_page"


def test_repeated_and_generic_ambiguity_never_upgrades_status():
    reg = _make_registry()
    ref = EvidenceRef(
        paper_id="p1",
        chunk_id="p1:intro:0",
        page=1,
        quote="Long-range dependencies across sequences are modeled with segment recurrence.",
    )
    res = verify_evidence_ref(ref, reg)
    assert res.verification_status == VerificationStatus.EXACT_VERIFIED
    assert res.ambiguity == AmbiguityFlag.REPEATED
    assert len(res.ambiguity_locations) == 2


def test_coverage_report_and_unsupported_not_stated():
    reg = _make_registry()
    m = MapOutput(
        section_name="Intro",
        key_points=[
            KeyPoint(
                claim="Achieves 18.3 perplexity",
                evidence=[
                    EvidenceRef(
                        paper_id="p1",
                        chunk_id="p1:intro:0",
                        page=1,
                        quote="We evaluate our Transformer-XL model on WikiText-103 and achieve 18.3 perplexity.",
                    )
                ],
            ),
            KeyPoint(claim="Unsupported claim without quote", evidence=[]),
            KeyPoint(claim="Not stated in paper", evidence=[]),
        ],
    )
    verified = verify_all_evidence(m, reg)
    cov = compute_coverage_report(verified)
    assert cov["unsupported_claim_count"] == 1
    assert cov["not_stated_count"] == 1
    assert cov["stated_fields"] == 2
    assert cov["covered_fields"] == 1
    assert cov["evidence_field_coverage"] == 0.5
