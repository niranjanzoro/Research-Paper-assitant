"""Tests for BM25 retrieval and grounded conversational Q&A."""

from __future__ import annotations

from paper_analyzer.qa import BM25Retriever, answer_question, rewrite_followup_query
from paper_analyzer.registry import ChunkRecord, PageRecord, PaperRecord, SourceRegistry
from paper_analyzer.schemas import EvidenceRef, QAOutput, VerificationStatus, stamp_schema_version


def _make_qa_registry() -> SourceRegistry:
    reg = SourceRegistry()
    p1 = PaperRecord(
        paper_id="p1",
        sha256="aaa",
        stored_path="/tmp/p1.pdf",
        title="Attention Paper",
        num_pages=2,
        pages={
            1: PageRecord("p1", 1, "1", "We use Adam optimizer with learning rate 0.001 and batch size 64.", ""),
            2: PageRecord("p1", 2, "2", "On WMT14 En-De, our model achieves 28.4 BLEU score.", ""),
        },
        chunks={
            "p1:training:0": ChunkRecord(
                "p1", "p1:training:0", "Training Setup", 1, 1,
                "We use Adam optimizer with learning rate 0.001 and batch size 64."
            ),
            "p1:results:1": ChunkRecord(
                "p1", "p1:results:1", "Results", 2, 2,
                "On WMT14 En-De, our model achieves 28.4 BLEU score."
            ),
        },
    )
    reg.register_paper(p1)
    return reg


def test_bm25_section_boost():
    reg = _make_qa_registry()
    ret = BM25Retriever(reg)
    hits = ret.retrieve("training batch size", top_k=2)
    assert hits[0][0].chunk_id == "p1:training:0"


def test_followup_rewrite():
    history = [{"role": "user", "content": "What optimizer was used?"}]
    rewritten = rewrite_followup_query("What learning rate did it use?", history)
    assert "optimizer" in rewritten.lower()


def test_qa_insufficient_evidence_returns_standard_message():
    reg = _make_qa_registry()

    def fake_llm(sys_p, usr_p, cls, op):
        return stamp_schema_version(QAOutput(answer="Anything", evidence_sufficient=True), "qa")

    res = answer_question("quantum entanglement dark matter", reg, fake_llm)
    assert res.evidence_sufficient is False
    assert "don't cover this" in res.answer


def test_qa_verified_citation():
    reg = _make_qa_registry()

    def fake_llm(sys_p, usr_p, cls, op):
        out = QAOutput(
            answer="The model achieves 28.4 BLEU [p1 p.2].",
            citations=[
                EvidenceRef(
                    paper_id="p1",
                    chunk_id="p1:results:1",
                    page=2,
                    quote="On WMT14 En-De, our model achieves 28.4 BLEU score.",
                )
            ],
            evidence_sufficient=True,
        )
        return stamp_schema_version(out, "qa")

    res = answer_question("What BLEU score on WMT14?", reg, fake_llm)
    assert res.evidence_sufficient is True
    assert res.citations[0].verification_status == VerificationStatus.EXACT_VERIFIED
