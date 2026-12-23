"""Hybrid ChromaDB + BM25 retriever with exact file and page metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import chromadb
from rank_bm25 import BM25Okapi

from ingestion.models import ChunkRecord, PaperRecord
from retrieval.embeddings import embed_texts

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_QUANT_QUERY_RE = re.compile(
    r"\b(accuracy|top-?1|top-?5|score|scores|bleu|f1|perplexity|rate|percentage|"
    r"%|benchmark|results?|table|size|sizes|parameters?|params|latency|flops|epochs?)\b",
    re.IGNORECASE,
)
_NUMERIC_DATA_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*(?:±|%)|\|[^|\n]+\|)")
_QUERY_STOPWORDS = {
    "what", "which", "where", "when", "how", "are", "was", "were", "the",
    "and", "for", "with", "from", "that", "this", "reported", "paper",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class RetrievedPassage:
    """A retrieved chunk with exact file, page, and hybrid relevance score."""

    chunk_id: str
    paper_id: str
    filename: str
    section_name: str
    page: int
    text: str
    score: float


class HybridRetriever:
    """Combines ChromaDB dense vector search and BM25 lexical search via Reciprocal Rank Fusion."""

    def __init__(
        self,
        chroma_dir: Path,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        collection_name: str = "paper_chunks",
    ) -> None:
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_model_name = embedding_model_name
        self._embed_fn = embed_fn or (lambda texts: embed_texts(texts, embedding_model_name))
        self._chunks: dict[str, ChunkRecord] = {}

    def index_paper(self, paper: PaperRecord) -> int:
        """Index all chunks of a paper into ChromaDB and the in-memory BM25 corpus."""
        chunks = list(paper.chunks.values())
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        embeddings = self._embed_fn(texts)
        metadatas = [
            {
                "paper_id": c.paper_id,
                "filename": c.filename,
                "section_name": c.section_name,
                "page": int(c.page_start),
            }
            for c in chunks
        ]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        for c in chunks:
            self._chunks[c.chunk_id] = c
        return len(chunks)

    def remove_paper(self, paper_id: str) -> None:
        """Remove a paper's chunks from ChromaDB and local corpus."""
        to_remove = [cid for cid, c in self._chunks.items() if c.paper_id == paper_id]
        for cid in to_remove:
            self._chunks.pop(cid, None)
        try:
            self._collection.delete(where={"paper_id": paper_id})
        except Exception:
            pass

    def _bm25_ranks(
        self, query: str, candidates: list[ChunkRecord]
    ) -> dict[str, int]:
        q_tokens = _tokenize(query)
        if not q_tokens or not candidates:
            return {}
        corpus_tokens = [_tokenize(c.text) for c in candidates]
        bm25 = BM25Okapi(corpus_tokens)
        scores = list(bm25.get_scores(q_tokens))
        if not any(s > 0 for s in scores):
            scores = [
                float(sum(doc.count(t) for t in q_tokens))
                for doc in corpus_tokens
            ]
        q_set = set(q_tokens)
        scored = []
        for ch, s in zip(candidates, scores):
            if s <= 0:
                continue
            sec_tokens = set(_tokenize(ch.section_name))
            boost = 1.3 if (q_set & sec_tokens) else 1.0
            scored.append((ch.chunk_id, float(s) * boost))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return {cid: rank for rank, (cid, _) in enumerate(scored, start=1)}

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> list[RetrievedPassage]:
        """Search chunks using hybrid ChromaDB + BM25 Reciprocal Rank Fusion."""
        if not query.strip():
            return []

        candidates = [
            c for c in self._chunks.values()
            if paper_id is None or c.paper_id == paper_id
        ]
        if not candidates:
            return []

        n_fetch = min(len(candidates), max(top_k * 5, 40))
        where_filter = {"paper_id": paper_id} if paper_id is not None else None
        q_vec = self._embed_fn([query])[0]
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=n_fetch,
            where=where_filter,
        )

        dense_ids = (res.get("ids") or [[]])[0]
        dense_dists = (res.get("distances") or [[]])[0]
        dense_ranks = {cid: rank for rank, cid in enumerate(dense_ids, start=1)}
        dense_sim = {
            cid: max(0.0, 1.0 - float(dist))
            for cid, dist in zip(dense_ids, dense_dists)
        }

        bm25_ranks = self._bm25_ranks(query, candidates)
        is_quant_query = bool(_QUANT_QUERY_RE.search(query))
        salient_q_tokens = {t for t in _tokenize(query) if t not in _QUERY_STOPWORDS and len(t) >= 2}

        # Combine via Reciprocal Rank Fusion (k=60)
        k_rrf = 60.0
        all_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: list[tuple[str, float]] = []
        for cid in all_ids:
            if cid not in self._chunks:
                continue
            ch = self._chunks[cid]
            score = 0.0
            if cid in dense_ranks:
                score += 1.0 / (k_rrf + dense_ranks[cid])
            if cid in bm25_ranks:
                score += 1.0 / (k_rrf + bm25_ranks[cid])
            # Small tie-breaker from cosine similarity
            score += 0.001 * dense_sim.get(cid, 0.0)
            # General boost for results/table chunks with multiple numeric metrics when query asks for results
            if is_quant_query and len(_NUMERIC_DATA_RE.findall(ch.text)) >= 3:
                chunk_tokens = set(_tokenize(ch.text))
                if salient_q_tokens & chunk_tokens:
                    score += 0.018
            fused.append((cid, score))

        fused.sort(key=lambda pair: pair[1], reverse=True)
        results: list[RetrievedPassage] = []
        for cid, score in fused[:top_k]:
            ch = self._chunks[cid]
            results.append(
                RetrievedPassage(
                    chunk_id=ch.chunk_id,
                    paper_id=ch.paper_id,
                    filename=ch.filename,
                    section_name=ch.section_name,
                    page=ch.page_start,
                    text=ch.text,
                    score=score,
                )
            )
        return results

    def search_per_paper(
        self,
        query: str,
        top_k_per_paper: int = 3,
    ) -> list[RetrievedPassage]:
        """Retrieve top_k_per_paper passages from each indexed paper separately."""
        paper_ids = sorted({c.paper_id for c in self._chunks.values()})
        if not paper_ids:
            return []
        combined: list[RetrievedPassage] = []
        for pid in paper_ids:
            combined.extend(self.search(query, top_k=top_k_per_paper, paper_id=pid))
        combined.sort(key=lambda p: p.score, reverse=True)
        return combined
