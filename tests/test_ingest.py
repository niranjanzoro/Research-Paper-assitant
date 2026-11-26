"""Tests for ingest.py and metadata.py."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.metadata import LocalMetadataProvider


def _create_synthetic_pdf(path: Path) -> None:
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page(width=612, height=792)
        # Repeating margin header & footer on every page
        page.insert_text((72, 30), "Journal of Synthetic Testing 2025")
        page.insert_text((72, 765), "Confidential Draft Footer")

        if i == 0:
            page.insert_text((72, 120), "1. Introduction", fontsize=14)
            page.insert_text((72, 150), "arXiv:2501.01234 doi: 10.1234/test.2025")
            page.insert_text((72, 170), "Abstract\nThis paper studies synthetic retrieval.")
            page.insert_text((72, 220), "This exact body paragraph repeats across pages to test preservation.")
        elif i == 1:
            page.insert_text((72, 120), "2. Methodology", fontsize=14)
            page.insert_text((72, 150), "This exact body paragraph repeats across pages to test preservation.")
            page.insert_text((72, 180), "Table 1: Benchmark scores across splits.")
            page.insert_text((72, 210), "As shown in Table 1, accuracy is 91.2%.")
        elif i == 2:
            page.insert_text((72, 120), "3. Results", fontsize=14)
            page.insert_text((72, 150), "This exact body paragraph repeats across pages to test preservation.")
            page.insert_text((72, 180), "Garbled math: " + ("^~=|\\*+<> " * 15))
        else:
            page.insert_text((72, 120), "References", fontsize=14)
            page.insert_text((72, 150), "[1] Vaswani et al. Attention is All You Need. 2017.")
    doc.set_metadata({"title": "Synthetic Test Paper", "author": "Alice Researcher"})
    doc.save(str(path))
    doc.close()


def test_ingest_margin_removal_preserves_body_and_references(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    _create_synthetic_pdf(pdf_path)

    paper = ingest_pdf(pdf_path)
    assert paper.num_pages == 4
    # Margin header/footer removed and logged
    assert any(r["text"] == "Journal of Synthetic Testing 2025" for r in paper.removed_lines_log)
    assert any(r["text"] == "Confidential Draft Footer" for r in paper.removed_lines_log)

    # Repeated body paragraph is NOT removed
    all_chunk_text = "\n".join(c.text for c in paper.chunks.values())
    assert "This exact body paragraph repeats across pages" in all_chunk_text

    # References preserved separately and excluded from analytical chunks
    assert "Vaswani et al." in paper.references_text
    assert 4 in paper.references_pages
    assert "Vaswani et al." not in all_chunk_text

    # Captions & warnings
    assert any(c["kind"] == "Table" and c["number"] == "1" for c in paper.captions)
    warning_codes = {w["code"] for w in paper.warnings}
    assert "partial_table" in warning_codes
    assert "garbled_math" in warning_codes


def test_ingest_empty_text_layer_raises(tmp_path: Path):
    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(AppError) as exc:
        ingest_pdf(pdf_path)
    assert exc.value.error_class == ErrorClass.INCOMPLETE_EXTRACTION
    assert exc.value.code == "empty_text_layer"


def test_metadata_extraction_regex_and_pdf_info(tmp_path: Path):
    pdf_path = tmp_path / "meta.pdf"
    _create_synthetic_pdf(pdf_path)
    paper = ingest_pdf(pdf_path)
    meta = LocalMetadataProvider().extract(paper)
    assert meta["title"]["value"] == "Synthetic Test Paper"
    assert meta["title"]["source"] == "pdf_metadata"
    assert meta["authors"]["value"] == "Alice Researcher"
    assert meta["arxiv_id"]["value"] == "2501.01234"
    assert meta["arxiv_id"]["source"] == "regex"
    assert meta["doi"]["value"] == "10.1234/test.2025"
    assert meta["venue"]["source"] == "not_found"
