"""RAG Question Answering with hybrid retrieval, streaming, and claim-level citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator, Optional

from config import AppConfig
from ingestion.models import PaperRecord
from llm import GroqClient, build_qa_prompts
from retrieval import HybridRetriever, RetrievedPassage

_FILE_PAGE_CITE_RE = re.compile(
    r"[\[【]([^\[\]【】,]+?),\s*(?:p\.|page)\s*(\d+)[\]】]",
    re.IGNORECASE,
)
_PAGE_CITE_RE = re.compile(r"\b(?:p\.|page)\s*(\d+)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([kmb])?\b", re.IGNORECASE)
_LABEL_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_COMPARATIVE_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference|differences|both\s+papers|contrast)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "achieved", "achieves", "score", "scores", "reported", "paper", "model",
    "models", "task", "test", "after", "training", "using", "used", "its",
}


@dataclass
class QACitationCheck:
    """Result of verifying cited pages AND number/label support against retrieved passages."""

    cited_pairs: list[tuple[str, int]]
    cited_pages: list[int]
    retrieved_pages: list[int]
    unverified_citations: list[str]
    all_pages_retrieved: bool
    all_claims_supported: bool
    status: str  # "verified" or "unverified"
    unsupported_claims: list[dict[str, object]] = field(default_factory=list)


def _extract_salient_labels(claim_text: str) -> list[str]:
    """Extract salient label tokens (e.g. 'Table', 'BLEU', 'EN-FR', 'Transformer') from a claim."""
    labels: list[str] = []
    # Also capture 'Table N' / 'Figure N' phrases
    for m in re.finditer(r"\b(Table|Figure|Fig\.|Section)\s+\d+(?:\.\d+)?\b", claim_text, re.IGNORECASE):
        labels.append(m.group(0).lower())
    for w in _LABEL_WORD_RE.findall(claim_text):
        low = w.lower()
        if low not in _STOPWORDS and low not in labels:
            labels.append(low)
    return labels


def _number_variants(num_str: str, suffix: str) -> list[str]:
    """Return equivalent numeric string forms (e.g., 37k -> 37000, 4.5M -> 4.5 million)."""
    variants = [num_str]
    suf = suffix.lower()
    if suf in ("k", "m", "b"):
        variants.append(f"{num_str}{suf}")
        word_map = {"k": "thousand", "m": "million", "b": "billion"}
        variants.append(f"{num_str} {word_map[suf]}")
        mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suf]
        try:
            expanded = float(num_str) * mult
            if expanded.is_integer():
                variants.append(str(int(expanded)))
        except ValueError:
            pass
    return variants


def _passage_supports_claim(passage_text: str, numbers: list[tuple[str, str]], labels: list[str]) -> bool:
    """Return True if passage_text contains all claim numbers (incl. k/m/b forms) and matching label."""
    low_passage = passage_text.lower()
    for num_str, suffix in numbers:
        variants = _number_variants(num_str, suffix)
        if not any(re.search(rf"(?<!\d){re.escape(v)}(?!\d)", low_passage) for v in variants):
            return False
    if labels:
        # Prefer matching explicit Table/Section labels if the claim mentions one
        explicit_refs = [lb for lb in labels if lb.startswith(("table ", "figure ", "fig. ", "section "))]
        for ref in explicit_refs:
            if ref not in low_passage:
                return False
        if not any(lb in low_passage for lb in labels):
            return False
    return True


def verify_cited_pages(
    answer_text: str,
    passages: list[RetrievedPassage],
    papers: Optional[list[PaperRecord]] = None,
) -> QACitationCheck:
    """Verify every citation was retrieved AND supports the claim's numbers and labels.

    When `papers` is provided, numbers/labels are checked against the full cleaned text
    of the cited physical page (in addition to retrieved chunks), while still requiring
    the cited (filename, page) to have been retrieved.
    """
    by_pair: dict[tuple[str, int], list[RetrievedPassage]] = {}
    for p in passages:
        by_pair.setdefault((p.filename.lower(), p.page), []).append(p)

    full_page_text: dict[tuple[str, int], str] = {}
    if papers:
        for paper in papers:
            for pno, pg in paper.pages.items():
                full_page_text[(paper.filename.lower(), pno)] = pg.cleaned_text

    retrieved_pages = sorted({p.page for p in passages})
    cited_pairs: list[tuple[str, int]] = []
    unverified: list[str] = []
    unsupported_claims: list[dict[str, object]] = []

    # Check each line containing citations; extract the clause preceding each citation
    for line in answer_text.splitlines():
        line = line.strip()
        if not line:
            continue
        matches = list(_FILE_PAGE_CITE_RE.finditer(line))
        if not matches:
            continue

        prev_end = 0
        for m in matches:
            fname = m.group(1).strip()
            pno = int(m.group(2))
            cited_pairs.append((fname, pno))

            # Use the clause leading up to this citation (or full line if citations are grouped at end)
            clause = line[prev_end:m.start()].strip()
            if len(clause) < 8:
                clause = _FILE_PAGE_CITE_RE.sub("", line).strip()
            prev_end = m.end()

            numbers = _NUMBER_RE.findall(clause)
            labels = _extract_salient_labels(clause)

            key = (fname.lower(), pno)
            matched_passages = by_pair.get(key, [])
            if not matched_passages:
                cite_str = f"[{fname}, p. {pno}]"
                if cite_str not in unverified:
                    unverified.append(cite_str)
                unsupported_claims.append({"claim": clause, "reason": "page_not_retrieved"})
                continue

            candidate_texts = [p.text for p in matched_passages]
            if key in full_page_text:
                candidate_texts.append(full_page_text[key])

            if numbers and not any(
                _passage_supports_claim(txt, numbers, labels) for txt in candidate_texts
            ):
                cite_str = f"[{fname}, p. {pno}]"
                if cite_str not in unverified:
                    unverified.append(cite_str)
                unsupported_claims.append({
                    "claim": clause,
                    "numbers": numbers,
                    "reason": "number_or_label_not_supported_in_cited_passage",
                })

    cited_pages = sorted({int(m.group(1)) for m in _PAGE_CITE_RE.finditer(answer_text)})
    for pno in cited_pages:
        if pno not in retrieved_pages and not any(f"p. {pno}]" in u for u in unverified):
            unverified.append(f"p. {pno}")

    all_pages_retrieved = all(
        (fn.lower(), pg) in by_pair for fn, pg in cited_pairs
    ) and all(pg in retrieved_pages for pg in cited_pages)
    all_claims_supported = len(unsupported_claims) == 0 and all_pages_retrieved

    return QACitationCheck(
        cited_pairs=cited_pairs,
        cited_pages=cited_pages,
        retrieved_pages=retrieved_pages,
        unverified_citations=unverified,
        all_pages_retrieved=all_pages_retrieved,
        all_claims_supported=all_claims_supported,
        status="verified" if all_claims_supported else "unverified",
        unsupported_claims=unsupported_claims,
    )


def stream_rag_answer(
    question: str,
    retriever: HybridRetriever,
    llm: GroqClient,
    config: AppConfig,
    history: Optional[list[dict[str, str]]] = None,
    paper_id: Optional[str] = None,
    top_k: Optional[int] = None,
) -> tuple[Iterator[str], list[RetrievedPassage]]:
    """Retrieve supporting passages (per-paper for comparisons) and stream a cited answer."""
    k = top_k or config.retrieval_top_k
    if paper_id is None and _COMPARATIVE_RE.search(question):
        passages = retriever.search_per_paper(question, top_k_per_paper=max(2, k // 2))
    else:
        passages = retriever.search(question, top_k=k, paper_id=paper_id)

    if not passages:
        return iter(["Not found in the uploaded papers."]), []

    payload = []
    used_tokens = 0
    for p in passages:
        # Use conservative chars/3 estimate for dense numeric/symbolic text
        est = max(1, len(p.text) // 3)
        if payload and used_tokens + est > 2400:
            break
        payload.append(
            {
                "filename": p.filename,
                "page": p.page,
                "section": p.section_name,
                "text": p.text,
            }
        )
        used_tokens += est
    trimmed_history = [
        {"role": m["role"], "content": m["content"][:500]}
        for m in (history or [])[-4:]
    ]
    sys_p, usr_p = build_qa_prompts(question, payload, history=trimmed_history)

    stream_iter = llm.stream(
        system_prompt=sys_p,
        user_prompt=usr_p,
        model=config.main_model,
        temperature=config.temperature_factual,
        max_tokens=1500,
    )
    return stream_iter, passages
