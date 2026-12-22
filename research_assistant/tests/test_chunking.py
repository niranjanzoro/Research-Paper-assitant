"""Tests for page-exact, embedding-token-bounded chunking."""

from __future__ import annotations

from ingestion.chunker import build_chunks
from ingestion.tokenizer import count_tokens, get_embedding_tokenizer_and_limit


class _WhitespaceTokenizer:
    """Deterministic lightweight tokenizer for fast unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(w)) % 10000 for w in text.split()]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{tid}" for tid in token_ids)


def test_build_chunks_never_merges_across_pages() -> None:
    lines = [
        {"page": 1, "text": "1. Introduction", "is_heading": True},
        {"page": 1, "text": "Short intro on page one.", "is_heading": False},
        {"page": 2, "text": "2. Methods", "is_heading": True},
        {"page": 2, "text": "Short method on page two.", "is_heading": False},
        {"page": 3, "text": "More method on page three.", "is_heading": False},
    ]

    tok = _WhitespaceTokenizer()
    chunks = build_chunks(
        paper_id="abc123",
        filename="demo.pdf",
        analytical_lines=lines,
        chunk_token_target=380,
        chunk_overlap_ratio=0.15,
        tokenizer=tok,
        max_model_tokens=510,
    )

    assert len(chunks) == 3
    chunk_list = list(chunks.values())
    assert chunk_list[0].page_start == chunk_list[0].page_end == 1
    assert chunk_list[1].page_start == chunk_list[1].page_end == 2
    assert chunk_list[2].page_start == chunk_list[2].page_end == 3
    assert all(ch.filename == "demo.pdf" for ch in chunk_list)


def test_build_chunks_clamps_to_model_limit_and_splits_oversized_line() -> None:
    tok = _WhitespaceTokenizer()
    huge_line = " ".join(f"token{i}" for i in range(120))
    lines = [
        {"page": 1, "text": "1. Dense Section", "is_heading": True},
        {"page": 1, "text": huge_line, "is_heading": False},
    ]

    chunks = build_chunks(
        paper_id="xyz789",
        filename="dense.pdf",
        analytical_lines=lines,
        chunk_token_target=400,  # larger than max_model_tokens=50 -> must clamp to 50
        chunk_overlap_ratio=0.15,
        tokenizer=tok,
        max_model_tokens=50,
    )

    assert len(chunks) >= 3
    for ch in chunks.values():
        assert ch.page_start == ch.page_end == 1
        assert count_tokens(ch.text, tok) <= 50


def test_real_embedding_tokenizer_limit_respected() -> None:
    tok, limit = get_embedding_tokenizer_and_limit("BAAI/bge-small-en-v1.5")
    assert limit == 510  # 512 max_seq_length - 2 special tokens

    lines = [{"page": 1, "text": "1. Long Section", "is_heading": True}]
    for i in range(30):
        lines.append(
            {
                "page": 1,
                "text": f"Sentence {i}: " + ("retrieval evaluation benchmark " * 12),
                "is_heading": False,
            }
        )

    chunks = build_chunks(
        paper_id="real1",
        filename="real.pdf",
        analytical_lines=lines,
        chunk_token_target=380,
        chunk_overlap_ratio=0.15,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        tokenizer=tok,
        max_model_tokens=limit,
    )

    assert len(chunks) >= 2
    for ch in chunks.values():
        assert ch.page_start == ch.page_end == 1
        assert count_tokens(ch.text, tok) <= limit


def test_junk_lines_dropped_and_headings_merged() -> None:
    tok = _WhitespaceTokenizer()
    lines = [
        {"page": 1, "text": "1", "is_heading": True},  # lone number -> dropped
        {"page": 1, "text": "1. Introduction", "is_heading": True},
        {"page": 1, "text": "This paper introduces a new transformer architecture for sequence modeling and translation tasks.", "is_heading": False},
    ]
    chunks = build_chunks(
        paper_id="j1",
        filename="j.pdf",
        analytical_lines=lines,
        chunk_token_target=380,
        tokenizer=tok,
        max_model_tokens=510,
    )
    assert len(chunks) == 1
    only = next(iter(chunks.values()))
    assert "1. Introduction" in only.text
    assert "transformer architecture" in only.text
