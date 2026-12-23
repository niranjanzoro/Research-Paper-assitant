"""Tests for Feature 7: Markdown, BibTeX (missing-field flags & escaping), and Excel-safe CSV."""

from __future__ import annotations

from features.arxiv_search import ArxivPaper
from features.comparator import ComparisonCell, ComparisonResult
from features.exporter import (
    escape_bibtex,
    export_bibtex,
    export_bibtex_with_warnings,
    export_comparison_csv,
    export_markdown,
    sanitize_csv_cell,
)
from ingestion.models import PageRecord, PaperRecord
import requests


def _sample_papers() -> list[PaperRecord]:
    p1 = PaperRecord("p1", "lora_2021.pdf", "a" * 64, "u/1.pdf", "LoRA & Tuning_100%", "Edward Hu", 26)
    p1.pages = {1: PageRecord("p1", 1, "1", "arXiv:2106.09685v2\nLoRA paper", "arXiv:2106.09685v2\nLoRA paper")}

    p2 = PaperRecord("p2", "local_draft.pdf", "b" * 64, "u/2.pdf", "local_draft.pdf", "", 5)
    p2.pages = {1: PageRecord("p2", 1, "1", "Draft without metadata", "Draft without metadata")}

    p3 = PaperRecord("p3", "lora_copy.pdf", "c" * 64, "u/3.pdf", "LoRA & Tuning_100%", "Edward Hu", 26)
    p3.pages = {1: PageRecord("p3", 1, "1", "arXiv:2106.09685v2", "arXiv:2106.09685v2")}
    return [p1, p2, p3]


def test_markdown_export_includes_warnings_citations_and_conflicts() -> None:
    p1 = _sample_papers()[0]
    comp = ComparisonResult(
        columns=["Results"],
        paper_ids=["p1"],
        filenames=["lora_2021.pdf"],
        cells={
            "lora_2021.pdf": {
                "Results": ComparisonCell(
                    "p1", "lora_2021.pdf", "Results",
                    "10,000x fewer parameters [lora_2021.pdf, p. 1]",
                    [1], True, "automatically checked",
                    future_work="Combine with other methods [lora_2021.pdf, p. 12]",
                )
            }
        },
    )
    md = export_markdown(
        papers=[p1],
        summaries={"p1": "## Problem\nFull fine-tuning is expensive [lora_2021.pdf, p. 1]."},
        qa_history=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A [lora_2021.pdf, p. 1]."}],
        comparison=comp,
        lit_review_md="## Thematic Literature Review\nTheme [lora_2021.pdf, p. 1].",
    )
    assert "Accuracy Warning" in md
    assert "can miss errors in meaning" in md
    assert "⚠️ Conflict" in md
    assert "[lora_2021.pdf, p. 1]" in md
    assert "Future work:" in md


def test_bibtex_export_matches_arxiv_flags_missing_escapes_and_dedups_keys() -> None:
    papers = _sample_papers()
    arxiv_meta = ArxivPaper(
        arxiv_id="2106.09685v2",
        title="LoRA: Low-Rank Adaptation & 100% Tuning_Test",
        authors=["Edward J. Hu", "Yelong Shen"],
        year="2021",
        abstract="Abstract",
        abs_url="https://arxiv.org/abs/2106.09685v2",
        pdf_url="https://arxiv.org/pdf/2106.09685v2",
    )
    bib = export_bibtex(papers, arxiv_lookup={"2106.09685": arxiv_meta})

    # Matched arXiv metadata used + special chars escaped
    assert "year = {2021}" in bib
    assert r"\& 100\% Tuning\_Test" in bib
    assert "eprint = {2106.09685v2}" in bib

    # Missing fields flagged for local_draft.pdf, never guessed
    assert "% MISSING FIELDS for local_draft.pdf: author, title, year, eprint/journal/doi" in bib

    # Unique citation keys even for duplicate metadata
    assert "@misc{hu2021lora," in bib
    assert "@misc{hu2021lora_2," in bib
    assert r"\_" in escape_bibtex("a_b&c%d")


def test_csv_export_utf8_bom_and_formula_injection_protection() -> None:
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell(" +SUM(A1:A2)") == "' +SUM(A1:A2)"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(1,2)") == "'@SUM(1,2)"
    assert sanitize_csv_cell("Normal text") == "Normal text"

    comp = ComparisonResult(
        columns=["Results"],
        paper_ids=["p1"],
        filenames=["=evil.pdf"],
        cells={
            "=evil.pdf": {
                "Results": ComparisonCell(
                    "p1", "=evil.pdf", "Results", "=HYPERLINK(\"http://bad\") — em-dash", [1], False, "automatically checked"
                )
            }
        },
    )
    raw = export_comparison_csv(comp)
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    text = raw.decode("utf-8-sig")
    assert "'=evil.pdf" in text
    assert "'=HYPERLINK" in text
    assert "— em-dash" in text


def test_bibtex_includes_all_authors_and_reports_failed_lookup(tmp_path) -> None:
    eight_authors = [
        "Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit",
        "Llion Jones", "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin",
    ]
    p_att = PaperRecord("att", "attention_2017.pdf", "a" * 64, "u/a.pdf", "Attention Is All You Need", "", 15)
    p_att.pages = {1: PageRecord("att", 1, "1", "arXiv:1706.03762v7", "arXiv:1706.03762v7")}
    p_fail = PaperRecord("fl", "other.pdf", "b" * 64, "u/b.pdf", "Other Paper Title", "", 5)
    p_fail.pages = {1: PageRecord("fl", 1, "1", "arXiv:9999.99999v1", "arXiv:9999.99999v1")}

    att_meta = ArxivPaper(
        "1706.03762v7", "Attention Is All You Need", eight_authors, "2017",
        "Abstract", "https://arxiv.org/abs/1706.03762v7", "https://arxiv.org/pdf/1706.03762v7",
    )

    def _failing_get(*args, **kwargs):
        raise requests.Timeout("timed out")

    res = export_bibtex_with_warnings(
        [p_att, p_fail],
        arxiv_lookup={"1706.03762": att_meta},
        fetch_missing_arxiv=True,
        cache_dir=tmp_path,
        http_get=_failing_get,
    )
    # All 8 authors present
    for auth in eight_authors:
        assert auth in res.bibtex
    # Lookup failure reported clearly and title preserved from paper.title
    assert len(res.warnings) == 1
    assert "9999.99999v1" in res.warnings[0]
    assert "title = {Other Paper Title}" in res.bibtex
    assert "% MISSING FIELDS for other.pdf: author, year (not guessed)" in res.bibtex
