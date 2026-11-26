"""Near-duplicate content detection using normalized text shingling (P2-3)."""

from __future__ import annotations

import hashlib
from typing import Any

from paper_analyzer.registry import PaperRecord
from paper_analyzer.verify import normalize_text


def _shingle_hashes(text: str, k: int = 5) -> set[int]:
    norm = normalize_text(text)
    words = norm.split()
    if len(words) < k:
        return {hash(norm)} if norm else set()
    shingles: set[int] = set()
    for i in range(len(words) - k + 1):
        gram = " ".join(words[i : i + k])
        h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).hexdigest(), 16)
        shingles.add(h)
    return shingles


def jaccard_similarity(paper_a: PaperRecord, paper_b: PaperRecord) -> float:
    """Compute normalized 5-gram shingle Jaccard similarity between two papers."""
    text_a = "\n".join(p.cleaned_text or p.original_text for p in paper_a.pages.values())
    text_b = "\n".join(p.cleaned_text or p.original_text for p in paper_b.pages.values())
    sa = _shingle_hashes(text_a)
    sb = _shingle_hashes(text_b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return round(inter / union, 4) if union else 0.0


def find_near_duplicates(
    candidate: PaperRecord,
    existing_papers: list[PaperRecord],
    threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Return warnings for existing papers with different sha256 but similarity >= threshold."""
    warnings: list[dict[str, Any]] = []
    for other in existing_papers:
        if other.paper_id == candidate.paper_id:
            continue
        if other.sha256 == candidate.sha256:
            warnings.append(
                {
                    "existing_paper_id": other.paper_id,
                    "similarity": 1.0,
                    "reason": "identical_sha256",
                    "message": f"Paper {candidate.paper_id} has identical bytes to {other.paper_id}.",
                }
            )
            continue
        sim = jaccard_similarity(candidate, other)
        if sim >= threshold:
            warnings.append(
                {
                    "existing_paper_id": other.paper_id,
                    "similarity": sim,
                    "reason": "near_duplicate_content",
                    "message": (
                        f"Paper {candidate.paper_id} is a near-duplicate of {other.paper_id} "
                        f"(similarity={sim:.2f} >= {threshold:.2f}). Not merged automatically."
                    ),
                }
            )
    return warnings
