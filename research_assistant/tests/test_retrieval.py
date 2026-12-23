"""Tests for hybrid ChromaDB + BM25 retrieval, structured summary caching, pacing, and Q&A citation checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from config import AppConfig
from features import stream_rag_answer, stream_structured_summary, verify_cited_pages
from ingestion.models import ChunkRecord, PageRecord, PaperRecord
from llm import GroqClient
from retrieval import HybridRetriever, RetrievedPassage


def _fake_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        vecs.append([
            1.0 if "hybridrag" in low or "accuracy" in low else 0.1,
            1.0 if "limitation" in low or "scanned" in low else 0.1,
            1.0 if "dataset" in low or "arxiv" in low else 0.1,
            0.5,
        ])
    return vecs


def _sample_paper(paper_id: str = "paper1", filename: str = "sample.pdf", sha: str = "a" * 64) -> PaperRecord:
    p = PaperRecord(
        paper_id=paper_id,
        filename=filename,
        sha256=sha,
        stored_path=f"data/uploads/{filename}",
        title="HybridRAG Study",
        authors="Jane Doe",
        num_pages=3,
    )
    p.pages = {
        1: PageRecord(paper_id, 1, "1", "Intro", "Intro"),
        2: PageRecord(paper_id, 2, "2", "HybridRAG achieves 92.4% accuracy.", "HybridRAG achieves 92.4% accuracy."),
        3: PageRecord(paper_id, 3, "3", "Scanned PDFs are rejected.", "Scanned PDFs are rejected."),
    }
    p.chunks = {
        f"{paper_id}:p1:intro:0": ChunkRecord(paper_id, f"{paper_id}:p1:intro:0", filename, "1. Introduction", 1, 1, "We study retrieval over scientific PDFs."),
        f"{paper_id}:p2:results:1": ChunkRecord(paper_id, f"{paper_id}:p2:results:1", filename, "2. Results", 2, 2, "HybridRAG achieves 92.4% page-citation accuracy."),
        f"{paper_id}:p3:limitations:2": ChunkRecord(paper_id, f"{paper_id}:p3:limitations:2", filename, "3. Limitations", 3, 3, "Scanned image-only PDFs are rejected."),
    }
    return p


def test_hybrid_retriever_indexes_searches_and_removes_both_stores(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        chroma_dir=tmp_path / "chroma",
        embed_fn=_fake_embed,
        collection_name="test_collection",
    )
    paper = _sample_paper()
    assert retriever.index_paper(paper) == 3

    hits = retriever.search("What accuracy does HybridRAG achieve?", top_k=2)
    assert len(hits) == 2
    assert hits[0].filename == "sample.pdf"
    assert hits[0].page == 2
    assert "92.4%" in hits[0].text

    retriever.remove_paper("paper1")
    # Verify BOTH ChromaDB and in-memory BM25 corpus are cleared
    assert retriever._collection.get(where={"paper_id": "paper1"})["ids"] == []
    assert "paper1" not in {c.paper_id for c in retriever._chunks.values()}
    assert retriever.search("HybridRAG", top_k=2) == []


def test_structured_summary_cache_key_includes_hash_model_and_prompt_version(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        main_model="openai/gpt-oss-120b",
        fast_model="openai/gpt-oss-20b",
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )
    calls = {"n": 0}

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="## Problem\nTest [sample.pdf, p. 1]\n"))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="## Results\n92.4% [sample.pdf, p. 2]"))]),
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)
    paper = _sample_paper()

    stream_it, cached = stream_structured_summary(paper, llm, cfg, use_cache=True)
    assert cached is None
    text1 = "".join(stream_it)
    assert calls["n"] == 1

    # Same hash + same models + same prompt version -> cache hit
    stream_it2, cached2 = stream_structured_summary(paper, llm, cfg, use_cache=True)
    assert cached2 is not None and cached2.from_cache is True
    assert "".join(stream_it2) == text1
    assert calls["n"] == 1

    # Different model -> cache miss
    cfg_other_model = AppConfig(
        groq_api_key="gsk_test_1234567890",
        main_model="openai/other-model",
        fast_model="openai/gpt-oss-20b",
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )
    llm2 = GroqClient(cfg_other_model, client_factory=lambda _: fake_client)
    stream_it3, cached3 = stream_structured_summary(paper, llm2, cfg_other_model, use_cache=True)
    assert cached3 is None
    "".join(stream_it3)
    assert calls["n"] == 2


def test_long_paper_section_pacing_and_429_retry(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        llm_max_retries=2,
        llm_backoff_base=0.01,
        section_pace_seconds=0.6,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )
    # 5 large chunks (~750 tokens each) forces multiple section-level batches
    big_txt = " ".join(["attention"] * 750)
    paper = _sample_paper()
    for cid, ch in paper.chunks.items():
        ch.text = big_txt
    paper.chunks["paper1:p4:extra1:3"] = ChunkRecord("paper1", "paper1:p4:extra1:3", "sample.pdf", "4. Extra", 4, 4, big_txt)
    paper.chunks["paper1:p5:extra2:4"] = ChunkRecord("paper1", "paper1:p5:extra2:4", "sample.pdf", "5. Extra", 5, 5, big_txt)

    sleeps: list[float] = []
    calls = {"n": 0}

    class _RateLimitExc(Exception):
        status_code = 429

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            if kwargs.get("stream"):
                return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="## Problem\nDone [sample.pdf, p. 1]"))])]
            if calls["n"] == 2:
                raise _RateLimitExc("429 Too Many Requests")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Section note"))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client, sleep_fn=sleeps.append)

    stream_it, _ = stream_structured_summary(paper, llm, cfg, use_cache=False, sleep_fn=sleeps.append)
    out = "".join(stream_it)
    assert "## Problem" in out
    assert 0.6 in sleeps  # section pacing applied
    assert len(sleeps) == 5  # 4 section paces + 1 429 retry backoff
    assert any(s < 0.6 for s in sleeps)  # 429 backoff sleep applied


def test_two_paper_rag_qa_and_filename_page_citation_verification(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )
    retriever = HybridRetriever(
        chroma_dir=tmp_path / "chroma",
        embed_fn=_fake_embed,
        collection_name="test_qa_col",
    )
    retriever.index_paper(_sample_paper("p1", "alpha.pdf", "a" * 64))
    retriever.index_paper(_sample_paper("p2", "beta.pdf", "b" * 64))

    class _Completions:
        def create(self, **kwargs):
            return [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="Accuracy is 92.4% [alpha.pdf, p. 2]."))]
                )
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)

    stream_it, passages = stream_rag_answer("What is the accuracy?", retriever, llm, cfg)
    answer = "".join(stream_it)
    assert "[alpha.pdf, p. 2]" in answer
    assert len(passages) > 0

    ok_check = verify_cited_pages(answer, passages)
    assert ok_check.all_pages_retrieved is True
    assert ok_check.all_claims_supported is True
    assert ok_check.status == "verified"
    assert ("alpha.pdf", 2) in ok_check.cited_pairs

    bad_check = verify_cited_pages(
        "It was 99% [wrong_file.pdf, p. 2].",
        [RetrievedPassage("c1", "p1", "alpha.pdf", "S", 2, "txt", 1.0)],
    )
    assert bad_check.all_pages_retrieved is False
    assert bad_check.status == "unverified"
    assert "[wrong_file.pdf, p. 2]" in bad_check.unverified_citations

    fw_check = verify_cited_pages(
        "Achieved 92.4% accuracy\u3010alpha.pdf, p.\u202f2\u3011.",
        [RetrievedPassage("c1", "p1", "alpha.pdf", "S", 2, "HybridRAG achieves 92.4% accuracy.", 1.0)],
    )
    assert fw_check.all_claims_supported is True
    assert fw_check.status == "verified"
    assert ("alpha.pdf", 2) in fw_check.cited_pairs

    k_check = verify_cited_pages(
        "Trained with ~37k BPE vocabulary and 4.5M pairs [alpha.pdf, p. 2].",
        [RetrievedPassage("c1", "p1", "alpha.pdf", "S", 2, "Shared vocabulary of 37000 tokens and 4.5 million pairs.", 1.0)],
    )
    assert k_check.all_claims_supported is True
    assert k_check.status == "verified"


def test_wrong_table_attribution_flagged_unverified() -> None:
    passages = [
        RetrievedPassage(
            "c_tbl",
            "p1",
            "attention_2017.pdf",
            "Table 2",
            8,
            "Table 2: Model | EN-DE | EN-FR\nTransformer (big) | 28.4 | 41.8",
            0.9,
        ),
        RetrievedPassage(
            "c_sec61",
            "p1",
            "attention_2017.pdf",
            "6.1 Machine Translation",
            8,
            "On the WMT 2014 English-to-French task, our big model achieves a BLEU score of 41.0.",
            0.8,
        ),
    ]

    # Wrong: attributes 41.0 to Table 2 (neither passage has BOTH Table 2 and 41.0)
    wrong = verify_cited_pages(
        "The big model achieved 41.0 BLEU in Table 2 [attention_2017.pdf, p. 8].",
        passages,
    )
    assert wrong.all_pages_retrieved is True
    assert wrong.all_claims_supported is False
    assert wrong.status == "unverified"

    # Right: attributes 41.8 to Table 2
    right = verify_cited_pages(
        "The big model achieved 41.8 BLEU in Table 2 [attention_2017.pdf, p. 8].",
        passages,
    )
    assert right.all_claims_supported is True
    assert right.status == "verified"


def test_comparison_retrieves_from_each_paper_separately(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        retrieval_top_k=4,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )
    retriever = HybridRetriever(
        chroma_dir=tmp_path / "chroma",
        embed_fn=_fake_embed,
        collection_name="test_compare_col",
    )
    retriever.index_paper(_sample_paper("p1", "alpha.pdf", "a" * 64))
    retriever.index_paper(_sample_paper("p2", "beta.pdf", "b" * 64))

    class _Completions:
        def create(self, **kwargs):
            return [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="alpha [alpha.pdf, p. 2] vs beta [beta.pdf, p. 2]."))]
                )
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)

    _, passages = stream_rag_answer(
        "Compare the architectures of both papers",
        retriever,
        llm,
        cfg,
        paper_id=None,
    )
    filenames = {p.filename for p in passages}
    assert filenames == {"alpha.pdf", "beta.pdf"}


def test_quantitative_results_table_boost(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        chroma_dir=tmp_path / "chroma",
        embed_fn=_fake_embed,
        collection_name="test_quant_boost",
    )
    paper = _sample_paper("p_quant", "bench.pdf", "q" * 64)
    paper.chunks = {
        "c1": ChunkRecord("p_quant", "c1", "bench.pdf", "Intro", 1, 1, "Background on benchmark evaluation and accuracy."),
        "c2": ChunkRecord("p_quant", "c2", "bench.pdf", "Results", 2, 2, "Benchmark results: 88.55 ± 0.04, 87.76 ± 0.03, 94.55 ± 0.04."),
    }
    retriever.index_paper(paper)
    res = retriever.search("What benchmark accuracy is reported?", top_k=1)
    assert len(res) == 1
    assert res[0].chunk_id == "c2"
