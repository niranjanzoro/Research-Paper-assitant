"""Tests for PDF extraction, page numbers, header/footer removal, and scanned/empty PDFs."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from errors import AppError, ErrorClass
from ingestion import extract_pdf_bytes, ingest_pdf


def _create_synthetic_pdf(path: Path) -> None:
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 30), "Journal of Synthetic Testing 2025")
        page.insert_text((72, 765), "Confidential Draft Footer")

        if i == 0:
            page.insert_text((72, 120), "1. Introduction", fontsize=14)
            page.insert_text((72, 150), "Abstract\nThis paper studies synthetic retrieval.")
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


def test_ingest_margin_removal_preserves_body_pages_and_references(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    _create_synthetic_pdf(pdf_path)

    paper = ingest_pdf(pdf_path, filename="paper.pdf")
    assert paper.num_pages == 4
    assert paper.filename == "paper.pdf"
    assert paper.title == "Synthetic Test Paper"
    assert paper.authors == "Alice Researcher"
    assert set(paper.pages.keys()) == {1, 2, 3, 4}
    assert paper.pages[1].physical_page == 1
    assert "synthetic retrieval" in paper.pages[1].cleaned_text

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


def test_ingest_empty_text_layer_raises(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(AppError) as exc:
        ingest_pdf(pdf_path)
    assert exc.value.error_class == ErrorClass.INCOMPLETE_EXTRACTION
    assert exc.value.code == "empty_text_layer"


def test_extract_pdf_bytes_stores_and_extracts(tmp_path: Path) -> None:
    pdf_path = tmp_path / "src.pdf"
    _create_synthetic_pdf(pdf_path)
    raw = pdf_path.read_bytes()

    uploads_dir = tmp_path / "uploads"
    paper = extract_pdf_bytes(raw, filename="uploaded_paper.pdf", uploads_dir=uploads_dir)
    assert paper.filename == "uploaded_paper.pdf"
    assert paper.num_pages == 4
    assert Path(paper.stored_path).exists()
    assert Path(paper.stored_path).parent == uploads_dir.resolve()


def test_table_extraction_links_row_and_column_headers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "table_sample.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    # Draw a 3x3 table grid so PyMuPDF find_tables detects it reliably
    for y in (95, 120, 145, 170):
        page.draw_line((60, y), (420, y))
    for x in (60, 200, 295, 420):
        page.draw_line((x, 95), (x, 170))
    # Header row
    page.insert_text((70, 112), "Model")
    page.insert_text((210, 112), "EN-DE")
    page.insert_text((305, 112), "EN-FR")
    # Data rows
    page.insert_text((70, 137), "Base Model")
    page.insert_text((210, 137), "27.3")
    page.insert_text((305, 137), "38.1")
    page.insert_text((70, 162), "Large Model")
    page.insert_text((210, 162), "28.4")
    page.insert_text((305, 162), "41.8")
    doc.save(str(pdf_path))
    doc.close()

    paper = ingest_pdf(pdf_path, filename="table_sample.pdf")
    p1_text = paper.pages[1].cleaned_text
    assert "Model | EN-DE | EN-FR" in p1_text
    assert "Large Model | 28.4 | 41.8" in p1_text
