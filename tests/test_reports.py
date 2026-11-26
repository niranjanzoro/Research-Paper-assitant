"""Tests for reports.py: Markdown, JSON, PDF, and DOCX builders."""

from __future__ import annotations

import io
import json

import fitz
from docx import Document as DocxDocument

from paper_analyzer.reports import (
    build_docx_report,
    build_json_report,
    build_markdown_report,
    build_pdf_report,
)
from paper_analyzer.schemas import (
    EvidenceRef,
    KeyPoint,
    ReduceApproach,
    ReduceMethodology,
    ReduceOutput,
)


def _sample_data() -> dict:
    red = ReduceOutput(
        title="Sample Paper",
        one_sentence_summary="A summary.",
        eli5_summary="Simple summary.",
        problem_statement="Problem.",
        contributions=[
            KeyPoint(
                claim="Contrib 1",
                evidence=[EvidenceRef(paper_id="p1", chunk_id="p1:intro:0", page=1, quote="We contribute X.")],
            )
        ],
        methodology=ReduceMethodology(approach=ReduceApproach(text="Method", evidence=[])),
    )
    return {
        "metadata": {"title": {"value": "Sample Paper", "source": "pdf_metadata"}},
        "warnings": [{"error_class": "incomplete_extraction", "message": "Partial table on p.2"}],
        "reduce": red,
    }


def test_all_four_report_formats():
    data = _sample_data()
    md = build_markdown_report("single-paper", data, "gemini", "gemini-2.0-flash")
    assert "These ratings are AI assessments, not actual peer-review decisions." in md
    assert "Global novelty cannot be established" in md
    assert "Evidence Field Coverage" in md
    assert "Partial table on p.2" in md

    js = json.loads(build_json_report("single-paper", data, "gemini", "gemini-2.0-flash"))
    assert js["report_type"] == "single-paper"
    assert "coverage" in js

    pdf_bytes = build_pdf_report("single-paper", data)
    assert pdf_bytes.startswith(b"%PDF-")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    assert doc.page_count >= 1
    doc.close()

    docx_bytes = build_docx_report("single-paper", data)
    docx_doc = DocxDocument(io.BytesIO(docx_bytes))
    assert any("Research Paper Analyzer Report" in p.text for p in docx_doc.paragraphs)
