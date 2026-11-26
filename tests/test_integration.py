"""Integration tests across ingest, registry, verify, cache, and Q&A."""

from __future__ import annotations

from pathlib import Path

import fitz

from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.qa import answer_question
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.schemas import EvidenceRef, QAOutput, VerificationStatus, stamp_schema_version


def test_ingest_to_qa_integration(tmp_path: Path):
    pdf_path = tmp_path / "int.pdf"
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "1. Method\nOur GraphRAG pipeline uses BM25 and PyMuPDF for extraction.")
    doc.save(str(pdf_path))
    doc.close()

    paper = ingest_pdf(pdf_path)
    reg = SourceRegistry()
    reg.register_paper(paper)
    cid = next(iter(paper.chunks.keys()))

    def fake_llm(sys_p, usr_p, cls, op):
        return stamp_schema_version(
            QAOutput(
                answer=f"It uses BM25 and PyMuPDF [{paper.paper_id} p.1].",
                citations=[
                    EvidenceRef(
                        paper_id=paper.paper_id,
                        chunk_id=cid,
                        page=1,
                        quote="Our GraphRAG pipeline uses BM25 and PyMuPDF for extraction.",
                    )
                ],
                evidence_sufficient=True,
            ),
            "qa",
        )

    ans = answer_question("What does GraphRAG use?", reg, fake_llm)
    assert ans.evidence_sufficient is True
    assert ans.citations[0].verification_status == VerificationStatus.EXACT_VERIFIED
