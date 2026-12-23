"""Tests for Feature 5: thematic literature review and scoped research gaps."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from config import AppConfig
from errors import AppError
from features.comparator import ComparisonCell, ComparisonResult
from features.lit_review import build_lit_review_cache_key, enforce_conflict_coverage, stream_lit_review
from features.qa import verify_cited_pages
from ingestion.models import ChunkRecord, PageRecord, PaperRecord
from llm import GroqClient
from llm.prompts import build_lit_review_prompts
from retrieval import HybridRetriever


def _fake_embed(texts: list[str]) -> list[list[float]]:
    return [[0.5, 0.5, 0.2, 0.1] for _ in texts]


def _make_paper(pid: str, fname: str, sha: str, txt: str) -> PaperRecord:
    p = PaperRecord(pid, fname, sha, f"u/{fname}", fname, "Authors", 1)
    p.pages = {1: PageRecord(pid, 1, "1", txt, txt)}
    p.chunks = {f"{pid}:p1:intro:0": ChunkRecord(pid, f"{pid}:p1:intro:0", fname, "1. Intro", 1, 1, txt)}
    return p


def test_lit_review_requires_2_to_5_papers(tmp_path: Path) -> None:
    cfg = AppConfig(groq_api_key="gsk_test_1234567890", data_dir=tmp_path, uploads_dir=tmp_path / "u", chroma_dir=tmp_path / "c", cache_dir=tmp_path / "ca")
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="lit_val")
    llm = GroqClient(cfg)
    p1 = _make_paper("p1", "a.pdf", "a" * 64, "Sample text")

    with pytest.raises(AppError) as exc:
        stream_lit_review([p1], ret, llm, cfg)
    assert exc.value.code == "invalid_paper_count"


def test_lit_review_prompts_enforce_thematic_and_scoped_gaps() -> None:
    sys_p, usr_p = build_lit_review_prompts(
        ["a.pdf", "b.pdf"],
        "Checked Evidence Table...",
        [{"filename": "a.pdf", "page": 1, "section": "Intro", "text": "Text"}],
    )
    assert "BY THEME" in sys_p
    assert "Suggested from these 2 papers only" in sys_p
    assert "concrete, testable research question" in sys_p
    assert "DO NOT include meta-gaps" in sys_p
    assert "loosely related" in sys_p
    assert "<document_data>" in usr_p


def test_lit_review_streams_caches_and_verifies_citations(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        cache_dir=tmp_path / "ca",
    )
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="lit_stream")
    p1 = _make_paper("p1", "alpha.pdf", "a" * 64, "Transformer achieves 41.8 BLEU on EN-FR.")
    p2 = _make_paper("p2", "beta.pdf", "b" * 64, "RAG uses a Wikipedia index of 21M documents.")
    ret.index_paper(p1)
    ret.index_paper(p2)

    comp = ComparisonResult(
        columns=["Results"],
        paper_ids=["p1", "p2"],
        filenames=["alpha.pdf", "beta.pdf"],
        cells={
            "alpha.pdf": {
                "Results": ComparisonCell(
                    "p1", "alpha.pdf", "Results", "41.8 BLEU [alpha.pdf, p. 1]", [1], False, "automatically checked",
                    [{"filename": "alpha.pdf", "page": 1, "section": "1. Intro", "text": p1.chunks["p1:p1:intro:0"].text}],
                )
            },
            "beta.pdf": {
                "Results": ComparisonCell(
                    "p2", "beta.pdf", "Results", "21M documents [beta.pdf, p. 1]", [1], False, "automatically checked",
                    [{"filename": "beta.pdf", "page": 1, "section": "1. Intro", "text": p2.chunks["p2:p1:intro:0"].text}],
                )
            },
        },
    )

    calls = {"n": 0}
    sample_review = (
        "## Thematic Literature Review\n"
        "- Architecture & Results: Transformer reaches 41.8 BLEU [alpha.pdf, p. 1], while RAG uses 21M documents [beta.pdf, p. 1].\n\n"
        "## Authors' Stated Future Work & Limitations\n"
        "- Not explicitly stated [alpha.pdf, p. 1].\n\n"
        "## Research Gaps (Suggested from these 2 papers only)\n"
        "- Suggested from these 2 papers only: evaluating RAG with Transformer variants."
    )

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=sample_review))])]

    llm = GroqClient(cfg, client_factory=lambda _: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))

    s_it, cached, passages = stream_lit_review([p1, p2], ret, llm, cfg, comparison=comp, use_cache=True)
    assert cached is None
    out = "".join(s_it)
    assert "Suggested from these 2 papers only" in out
    assert calls["n"] == 1

    chk = verify_cited_pages(out, passages)
    assert chk.all_claims_supported is True
    assert chk.status == "verified"

    # Second call hits cache
    s_it2, cached2, _ = stream_lit_review([p1, p2], ret, llm, cfg, comparison=comp, use_cache=True)
    assert cached2 is not None and cached2.from_cache is True
    assert "".join(s_it2) == out
    assert calls["n"] == 1

    assert build_lit_review_cache_key([p1, p2], "m1", "v1.1") != build_lit_review_cache_key([p1, p2], "m2", "v1.1")


def test_enforce_conflict_coverage_injects_omitted_conflict() -> None:
    comp = ComparisonResult(
        columns=["Results"],
        paper_ids=["p1", "p2"],
        filenames=["attention_2017.pdf", "rag_2020.pdf"],
        cells={
            "attention_2017.pdf": {
                "Results": ComparisonCell(
                    "p1", "attention_2017.pdf", "Results",
                    "41.8 BLEU [attention_2017.pdf, p. 1] vs 41.0 BLEU [attention_2017.pdf, p. 8]",
                    [1, 8], True, "automatically checked", [],
                )
            },
            "rag_2020.pdf": {
                "Results": ComparisonCell(
                    "p2", "rag_2020.pdf", "Results", "SOTA [rag_2020.pdf, p. 1]", [1], False, "automatically checked", [],
                )
            },
        },
    )
    incomplete_review = "## Thematic Literature Review\nOnly 41.8 BLEU mentioned.\n\n## Authors' Stated Future Work\nNone."
    fixed = enforce_conflict_coverage(incomplete_review, comp)
    assert "### Reported Conflicts from Evidence Table" in fixed
    assert "41.8" in fixed and "41.0" in fixed
    assert "attention_2017.pdf" in fixed
