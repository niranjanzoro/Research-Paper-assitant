"""BM25 section-aware retrieval and grounded conversational Q&A."""

from __future__ import annotations

import re
from typing import Callable, Optional

from rank_bm25 import BM25Okapi

from paper_analyzer.prompts import build_qa_prompt
from paper_analyzer.registry import ChunkRecord, SourceRegistry
from paper_analyzer.schemas import QAOutput, VerificationStatus, stamp_schema_version
from paper_analyzer.verify import verify_all_evidence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_FOLLOWUP_CUES = {"it", "they", "them", "this", "that", "those", "these", "its", "their"}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """Section-aware BM25 retriever over analytical chunks (references excluded)."""

    def __init__(self, registry: SourceRegistry, paper_id: Optional[str] = None) -> None:
        self.chunks: list[ChunkRecord] = []
        papers = (
            [registry.get_paper(paper_id)]
            if paper_id is not None and registry.get_paper(paper_id) is not None
            else registry.list_papers()
        )
        for p in papers:
            if p is not None:
                self.chunks.extend(p.chunks.values())

        self._corpus_tokens = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[ChunkRecord, float]]:
        """Return top_k (ChunkRecord, score) pairs with section-name boost."""
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scores = list(self._bm25.get_scores(q_tokens))
        # BM25Okapi returns 0 when corpus has <= 2 docs and term appears in 1 doc (IDF = log(1) = 0).
        if not any(s > 0 for s in scores):
            scores = [
                float(sum(doc_tokens.count(t) for t in q_tokens))
                for doc_tokens in self._corpus_tokens
            ]
        ranked: list[tuple[ChunkRecord, float]] = []
        for chunk, base_score in zip(self.chunks, scores):
            sec_tokens = set(_tokenize(chunk.section_name))
            boost = 1.35 if (q_set & sec_tokens) else 1.0
            ranked.append((chunk, float(base_score) * boost))
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]


def rewrite_followup_query(question: str, history: list[dict[str, str]], max_turns: int = 6) -> str:
    """Rewrite follow-up questions into standalone retrieval queries using recent history."""
    recent = history[-max_turns:] if history else []
    if not recent:
        return question
    q_tokens = set(_tokenize(question))
    if not (q_tokens & _FOLLOWUP_CUES) and len(question.split()) >= 6:
        return question
    prior_user = [
        turn["content"]
        for turn in recent
        if turn.get("role") == "user" and turn.get("content")
    ]
    if not prior_user:
        return question
    context = " ".join(prior_user[-2:])
    return f"{context} {question}".strip()


def answer_question(
    question: str,
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[QAOutput], str], QAOutput],
    history: Optional[list[dict[str, str]]] = None,
    paper_id: Optional[str] = None,
    top_k: int = 4,
) -> QAOutput:
    """Retrieve relevant chunks and generate a verified, page-cited Q&A answer."""
    recent_history = (history or [])[-6:]
    standalone_query = rewrite_followup_query(question, recent_history, max_turns=6)

    retriever = BM25Retriever(registry, paper_id=paper_id)
    hits = retriever.retrieve(standalone_query, top_k=top_k)

    if not hits or all(score <= 0.0 for _, score in hits):
        out = QAOutput(
            answer="The paper excerpts I have don't cover this.",
            citations=[],
            explicit_content=[],
            ai_interpretation=[],
            evidence_sufficient=False,
        )
        return stamp_schema_version(out, "qa")  # type: ignore[return-value]

    retrieved_payload = [
        {
            "paper_id": ch.paper_id,
            "chunk_id": ch.chunk_id,
            "section_name": ch.section_name,
            "page_start": ch.page_start,
            "page_end": ch.page_end,
            "text": ch.text,
        }
        for ch, _ in hits
    ]

    sys_p, usr_p = build_qa_prompt(question, retrieved_payload, recent_history)
    raw = llm_call(sys_p, usr_p, QAOutput, "qa")
    verified: QAOutput = verify_all_evidence(raw, registry)

    if not verified.evidence_sufficient:
        if "don't cover this" not in verified.answer.lower():
            verified = verified.model_copy(
                update={"answer": "The paper excerpts I have don't cover this."}
            )
    elif verified.citations and all(
        c.verification_status == VerificationStatus.UNVERIFIED for c in verified.citations
    ):
        verified = verified.model_copy(
            update={
                "evidence_sufficient": False,
                "answer": "The paper excerpts I have don't cover this.",
            }
        )

    return verified
