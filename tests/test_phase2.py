"""Tests for Phase 2 features: projects, metadata edits, dedup, cross-paper, drafts, eval gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paper_analyzer.cross_paper import generate_research_draft, run_cross_paper_intelligence
from paper_analyzer.dedup import find_near_duplicates
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.evaluation.run_eval import check_or_record_regression, check_thresholds
from paper_analyzer.metadata import apply_metadata_correction
from paper_analyzer.registry import ChunkRecord, PageRecord, PaperRecord, SourceRegistry
from paper_analyzer.reports import build_markdown_report
from paper_analyzer.schemas import (
    ComparisonOutput,
    ContradictionItem,
    CrossPaperOutput,
    DraftGenerationOutput,
    DraftSentence,
    EvidenceRef,
    NumericComparisonItem,
    NumericValueEntry,
    stamp_schema_version,
)
from paper_analyzer.state_store import StateStore


def test_p2_1_projects_crud_and_owner_isolation(tmp_path: Path):
    store = StateStore(tmp_path / "app.db")
    store.create_project("proj1", "alice", "NLP Papers")
    store.save_document("p1", "alice", "sha1", "/tmp/p1.pdf", "Paper 1", project_id="proj1")
    assert len(store.list_projects("alice")) == 1

    store.rename_project("proj1", "alice", "LLM Papers")
    assert store.list_projects("alice")[0]["name"] == "LLM Papers"

    with pytest.raises(AppError) as exc:
        store.rename_project("proj1", "bob", "Hacked")
    assert exc.value.error_class == ErrorClass.SECURITY_VIOLATION

    store.move_paper_to_project("p1", "alice", None)
    assert store.get_document("p1", "alice")["project_id"] is None

    store.move_paper_to_project("p1", "alice", "proj1")
    unassigned = store.delete_project("proj1", "alice")
    assert unassigned == ["p1"]


def test_p2_2_metadata_correction_preserves_original_and_exports(tmp_path: Path):
    store = StateStore(tmp_path / "app.db")
    meta = {"title": {"value": "Old Title", "source": "pdf_metadata"}}
    updated = apply_metadata_correction("p1", "alice", "title", "Corrected Title", meta, store)
    assert updated["title"]["value"] == "Corrected Title"
    assert updated["title"]["source"] == "user_corrected"
    assert updated["title"]["original_value"] == "Old Title"

    edits = store.get_metadata_edits("p1", "alice")
    assert len(edits) == 1
    assert edits[0]["field_name"] == "title"

    md = build_markdown_report("single-paper", {"metadata": updated})
    assert "Corrected Title" in md
    assert "Old Title" in md


def test_p2_3_near_duplicate_detection():
    text = " ".join(f"token{i}" for i in range(60))
    p1 = PaperRecord("p1", "sha1", "/tmp/1.pdf", "P1", 1, pages={1: PageRecord("p1", 1, "1", text, text)})
    p2 = PaperRecord("p2", "sha2", "/tmp/2.pdf", "P2", 1, pages={1: PageRecord("p2", 1, "1", text + " extra", text + " extra")})
    p3 = PaperRecord("p3", "sha3", "/tmp/3.pdf", "P3", 1, pages={1: PageRecord("p3", 1, "1", "completely different paper content here", "completely different paper content here")})

    dups = find_near_duplicates(p2, [p1, p3], threshold=0.80)
    assert len(dups) == 1
    assert dups[0]["existing_paper_id"] == "p1"
    assert dups[0]["reason"] == "near_duplicate_content"


def test_p2_4_and_p2_5_cross_paper_and_draft_generation():
    reg = SourceRegistry()
    reg.register_paper(
        PaperRecord(
            "p1", "s1", "/tmp/1.pdf", "P1", 1,
            pages={1: PageRecord("p1", 1, "1", "Model A achieves 80% accuracy on MMLU.", "")},
            chunks={"p1:res:0": ChunkRecord("p1", "p1:res:0", "Results", 1, 1, "Model A achieves 80% accuracy on MMLU.")},
        )
    )

    comp_non_comparable = ComparisonOutput(
        papers=["p1", "p2"],
        numeric_comparisons=[
            NumericComparisonItem(metric="Acc", dataset="MMLU", dataset_version=None, values=[NumericValueEntry(paper_id="p1", value_as_written="80%")])
        ],
    )

    def fake_cross(sys_p, usr_p, cls, op):
        return stamp_schema_version(
            CrossPaperOutput(
                papers=["p1", "p2"],
                contradictions=[
                    ContradictionItem(
                        topic="MMLU", paper_a="p1", paper_b="p2",
                        claim_a="80%", claim_b="70%", classification="contradiction", reason="diff"
                    )
                ],
            ),
            "cross_paper",
        )

    cp = run_cross_paper_intelligence([], comp_non_comparable, reg, fake_cross)
    assert cp.contradictions[0].classification == "differing_setups"
    assert "small uploaded collection" in cp.small_collection_caveat.lower()

    def fake_draft(sys_p, usr_p, cls, op):
        return stamp_schema_version(
            DraftGenerationOutput(
                draft_type="literature_review",
                title="Review",
                sentences=[
                    DraftSentence(
                        sentence="Model A achieves 80% on MMLU [p1 p.1].",
                        label="evidence_grounded",
                        evidence=[EvidenceRef(paper_id="p1", chunk_id="p1:res:0", page=1, quote="Model A achieves 80% accuracy on MMLU.")],
                    ),
                    DraftSentence(sentence="Future work should unify benchmarks.", label="evidence_grounded", evidence=[]),
                ],
            ),
            "draft",
        )

    draft = generate_research_draft("literature_review", [], reg, fake_draft)
    assert draft.sentences[0].label == "evidence_grounded"
    assert draft.sentences[1].label == "AI-inferred"
    assert "not a comprehensive field-wide" in draft.small_collection_caveat.lower()


def test_p2_6_evaluation_thresholds_and_regression(tmp_path: Path):
    good = {
        "evidence_page_accuracy": 1.0,
        "quote_verification_accuracy": 1.0,
        "evidence_field_coverage": 1.0,
        "schema_validation_success_rate": 1.0,
        "unsupported_claim_frequency": 0.0,
    }
    assert check_thresholds(good) == []

    bad = dict(good, evidence_page_accuracy=0.5)
    assert len(check_thresholds(bad)) == 1

    bp = tmp_path / "baselines.json"
    assert check_or_record_regression(good, "v4.0", "m1", "fp1", baselines_path=bp, record=True) == []
    regs = check_or_record_regression(bad, "v4.0", "m2", "fp1", baselines_path=bp, record=False)
    assert len(regs) == 1
