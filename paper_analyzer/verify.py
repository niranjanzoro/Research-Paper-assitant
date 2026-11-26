"""Evidence verification, ambiguity detection, and coverage calculation."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Optional

from rapidfuzz import fuzz

from paper_analyzer.registry import SourceRegistry
from paper_analyzer.schemas import AmbiguityFlag, EvidenceRef, VerificationStatus

MIN_FUZZY_CHARS = 40
MIN_FUZZY_WORDS = 8
FUZZY_THRESHOLD = 0.90

DEFAULT_BOILERPLATE_PHRASES = (
    "in this paper",
    "the results show",
    "in this work",
    "we propose",
    "as shown in",
    "experiments show that",
    "state of the art",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "our", "that", "the",
    "their", "this", "to", "was", "we", "were", "with", "which", "these",
    "those", "can", "also", "such", "than", "then", "into", "over", "using",
}

_HYPHEN_BREAK_RE = re.compile(r"-\s*\r?\n\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def normalize_text(text: str) -> str:
    """Normalize Unicode, quotes, dashes, hyphenation line breaks, whitespace, and case."""
    s = unicodedata.normalize("NFKC", text)
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    s = _HYPHEN_BREAK_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s).strip().lower()
    return s


def _norm_contains(norm_q: str, norm_text: str) -> bool:
    if not norm_q:
        return False
    if norm_q in norm_text:
        return True
    return norm_q.replace("-", "") in norm_text.replace("-", "")


def _find_all_occurrences(
    norm_quote: str, pages_dict: dict[int, str]
) -> list[dict[str, Any]]:
    """Find all occurrences of norm_quote across all pages of a paper."""
    if not norm_quote:
        return []
    locations: list[dict[str, Any]] = []
    compact_q = norm_quote.replace("-", "")
    for pno in sorted(pages_dict.keys()):
        norm_page = normalize_text(pages_dict[pno])
        search_target = norm_page
        search_q = norm_quote
        if norm_quote not in norm_page and compact_q in norm_page.replace("-", ""):
            search_target = norm_page.replace("-", "")
            search_q = compact_q
        start = 0
        while True:
            idx = search_target.find(search_q, start)
            if idx == -1:
                break
            locations.append({"page": pno, "offset": idx})
            start = idx + max(1, len(search_q))
    return locations


def _is_generic_quote(
    quote: str,
    boilerplate_phrases: Iterable[str] = DEFAULT_BOILERPLATE_PHRASES,
) -> bool:
    """Determine if a quote is generic / low-information."""
    stripped = quote.strip()
    words = stripped.split()
    if len(stripped) < MIN_FUZZY_CHARS or len(words) < MIN_FUZZY_WORDS:
        return True

    norm = normalize_text(stripped)
    for phrase in boilerplate_phrases:
        if norm == phrase or (len(words) <= 9 and phrase in norm):
            return True

    tokens = _WORD_RE.findall(stripped)
    non_stop = {t.lower() for t in tokens if t.lower() not in STOPWORDS}
    has_digit = any(ch.isdigit() for ch in stripped)
    has_named_or_acronym = any(
        (len(t) >= 2 and t[0].isupper()) or t.isupper()
        for t in tokens[1:]
    )
    if len(non_stop) < 4 and not has_digit and not has_named_or_acronym:
        return True
    return False


def _fuzzy_match_page(quote: str, page_text: str) -> Optional[tuple[float, str]]:
    """Slide windows of ~1.1x quote length over page_text; return (score, span) if >= 0.90."""
    if len(quote) < MIN_FUZZY_CHARS or len(quote.split()) < MIN_FUZZY_WORDS:
        return None
    norm_q = normalize_text(quote)
    norm_p = normalize_text(page_text)
    if not norm_q or not norm_p:
        return None

    win_len = max(len(norm_q), int(len(norm_q) * 1.1))
    if len(norm_p) <= win_len:
        score = fuzz.ratio(norm_q, norm_p) / 100.0
        if score >= FUZZY_THRESHOLD:
            return (round(score, 4), norm_p)
        return None

    step = max(1, len(norm_q) // 8)
    best_score = 0.0
    best_span = ""
    for start in range(0, len(norm_p) - win_len + 1, step):
        window = norm_p[start : start + win_len]
        score = fuzz.ratio(norm_q, window) / 100.0
        if score > best_score:
            best_score = score
            best_span = window
    # Check tail window
    tail = norm_p[max(0, len(norm_p) - win_len) :]
    tail_score = fuzz.ratio(norm_q, tail) / 100.0
    if tail_score > best_score:
        best_score = tail_score
        best_span = tail

    if best_score >= FUZZY_THRESHOLD:
        return (round(best_score, 4), best_span)
    return None


def _compute_ambiguity(
    quote: str,
    paper_pages: dict[int, str],
    boilerplate_phrases: Iterable[str] = DEFAULT_BOILERPLATE_PHRASES,
) -> tuple[AmbiguityFlag, list[dict[str, Any]]]:
    """Compute ambiguity flag and all normalized occurrence locations."""
    norm_q = normalize_text(quote)
    locations = _find_all_occurrences(norm_q, paper_pages)
    distinct_pages = {loc["page"] for loc in locations}
    is_repeated = len(locations) > 1 or len(distinct_pages) > 1
    is_generic = _is_generic_quote(quote, boilerplate_phrases=boilerplate_phrases)

    if is_repeated and is_generic:
        return AmbiguityFlag.REPEATED_AND_GENERIC, locations
    if is_repeated:
        return AmbiguityFlag.REPEATED, locations
    if is_generic:
        return AmbiguityFlag.GENERIC, locations
    return AmbiguityFlag.NONE, locations


def verify_evidence_ref(
    ref: EvidenceRef,
    registry: SourceRegistry,
    boilerplate_phrases: Iterable[str] = DEFAULT_BOILERPLATE_PHRASES,
) -> EvidenceRef:
    """Validate and assign verification_status and ambiguity to a single EvidenceRef."""
    # Always overwrite any status/ambiguity fields
    out = ref.model_copy(
        update={
            "verification_status": VerificationStatus.UNVERIFIED,
            "ambiguity": AmbiguityFlag.NONE,
            "ambiguity_locations": [],
            "rejection_reason": None,
            "found_pages": [],
            "fuzzy_score": None,
            "matched_span": None,
            "page_outside_chunk": False,
        }
    )

    # Step A: structural validation against registry (HARD rejections only)
    if not registry.has_paper(out.paper_id):
        out.rejection_reason = "fabricated_source"
        return out
    if not registry.has_chunk(out.paper_id, out.chunk_id):
        out.rejection_reason = "invalid_chunk"
        return out
    if not registry.has_page(out.paper_id, out.page):
        out.rejection_reason = "nonexistent_page"
        return out

    chunk = registry.get_chunk(out.chunk_id)
    if chunk is not None and not (chunk.page_start <= out.page <= chunk.page_end):
        out.page_outside_chunk = True

    page_text = registry.get_page_text(out.paper_id, out.page) or ""
    paper_pages = registry.get_paper_pages(out.paper_id)
    quote = out.quote.strip()

    if not quote:
        out.verification_status = VerificationStatus.UNVERIFIED
        out.ambiguity = AmbiguityFlag.GENERIC
        return out

    # Step B.1: Exact substring on ORIGINAL cited page text
    if quote in page_text:
        out.verification_status = VerificationStatus.EXACT_VERIFIED
        amb, locs = _compute_ambiguity(quote, paper_pages, boilerplate_phrases)
        out.ambiguity = amb
        out.ambiguity_locations = locs
        return out

    # Step B.2: Normalized match on cited page
    norm_q = normalize_text(quote)
    norm_page = normalize_text(page_text)
    if _norm_contains(norm_q, norm_page):
        out.verification_status = VerificationStatus.NORMALIZED_VERIFIED
        amb, locs = _compute_ambiguity(quote, paper_pages, boilerplate_phrases)
        out.ambiguity = amb
        out.ambiguity_locations = locs
        return out

    # Step B.3: Fuzzy match on cited page (only >= 40 chars and >= 8 words)
    fuzzy_res = _fuzzy_match_page(quote, page_text)
    if fuzzy_res is not None:
        score, span = fuzzy_res
        out.verification_status = VerificationStatus.FUZZY_PARTIAL
        out.fuzzy_score = score
        out.matched_span = span
        amb, locs = _compute_ambiguity(quote, paper_pages, boilerplate_phrases)
        out.ambiguity = amb
        out.ambiguity_locations = locs
        return out

    # Step B.4: Search chunk's other pages, then adjacent (+/-1) pages within same paper
    candidate_pages: list[int] = []
    if chunk is not None:
        for pno in range(chunk.page_start, chunk.page_end + 1):
            if pno != out.page and pno in paper_pages:
                candidate_pages.append(pno)
    for adj in (out.page - 1, out.page + 1):
        if adj in paper_pages and adj not in candidate_pages:
            candidate_pages.append(adj)

    found_pages: list[int] = []
    for pno in candidate_pages:
        cand_text = paper_pages[pno]
        if quote in cand_text or _norm_contains(norm_q, normalize_text(cand_text)):
            found_pages.append(pno)

    if found_pages:
        out.verification_status = VerificationStatus.PAGE_MISMATCH
        out.found_pages = found_pages
        amb, locs = _compute_ambiguity(quote, paper_pages, boilerplate_phrases)
        out.ambiguity = amb
        out.ambiguity_locations = locs
        return out

    # Step B.5: Unverified
    out.verification_status = VerificationStatus.UNVERIFIED
    amb, locs = _compute_ambiguity(quote, paper_pages, boilerplate_phrases)
    out.ambiguity = amb
    out.ambiguity_locations = locs
    return out


def verify_all_evidence(obj: Any, registry: SourceRegistry) -> Any:
    """Recursively verify all EvidenceRef instances inside a Pydantic model or container."""
    if isinstance(obj, EvidenceRef):
        return verify_evidence_ref(obj, registry)
    if isinstance(obj, list):
        return [verify_all_evidence(item, registry) for item in obj]
    if isinstance(obj, dict):
        return {k: verify_all_evidence(v, registry) for k, v in obj.items()}
    if hasattr(type(obj), "model_fields"):
        fields = type(obj).model_fields
        updates: dict[str, Any] = {}
        for field_name in fields:
            val = getattr(obj, field_name)
            updates[field_name] = verify_all_evidence(val, registry)
        updated = obj.model_copy(update=updates)
        # Apply evidence coverage kind labeling if item has 'evidence' and 'kind'
        if "evidence" in fields and "kind" in fields:
            text_val = (
                getattr(updated, "claim", None)
                or getattr(updated, "name", None)
                or getattr(updated, "text", None)
                or getattr(updated, "finding", None)
                or getattr(updated, "value", None)
                or ""
            )
            if isinstance(text_val, str) and text_val.strip().lower() == "not stated in paper":
                updated = updated.model_copy(update={"kind": "not_stated"})
            elif not getattr(updated, "evidence") and getattr(updated, "kind") == "supported":
                updated = updated.model_copy(update={"kind": "unsupported"})
        return updated
    return obj


def collect_evidence_refs(obj: Any) -> list[EvidenceRef]:
    """Collect all EvidenceRef instances recursively from a model or container."""
    refs: list[EvidenceRef] = []
    if isinstance(obj, EvidenceRef):
        refs.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            refs.extend(collect_evidence_refs(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            refs.extend(collect_evidence_refs(v))
    elif hasattr(type(obj), "model_fields"):
        for field_name in type(obj).model_fields:
            refs.extend(collect_evidence_refs(getattr(obj, field_name)))
    return refs


def collect_evidence_items(obj: Any) -> list[Any]:
    """Collect all claim/field items that carry an `evidence` list and `kind`."""
    items: list[Any] = []
    if isinstance(obj, list):
        for item in obj:
            items.extend(collect_evidence_items(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            items.extend(collect_evidence_items(v))
    elif hasattr(type(obj), "model_fields"):
        fields = type(obj).model_fields
        if "evidence" in fields and "kind" in fields:
            items.append(obj)
        for field_name in fields:
            items.extend(collect_evidence_items(getattr(obj, field_name)))
    return items


def compute_coverage_report(obj: Any) -> dict[str, Any]:
    """Compute verification status counts, ambiguity counts, and evidence_field_coverage."""
    refs = collect_evidence_refs(obj)
    items = collect_evidence_items(obj)

    status_counts = {s.value: 0 for s in VerificationStatus}
    ambiguity_counts = {a.value: 0 for a in AmbiguityFlag}
    rejected_count = 0

    for ref in refs:
        st = ref.verification_status or VerificationStatus.UNVERIFIED
        status_counts[st.value] += 1
        ambiguity_counts[ref.ambiguity.value] += 1
        if ref.rejection_reason is not None:
            rejected_count += 1

    total_refs = len(refs)
    status_percentages = {
        k: round((v / total_refs) * 100.0, 2) if total_refs else 0.0
        for k, v in status_counts.items()
    }

    stated_items = [
        it
        for it in items
        if getattr(it, "kind", None) not in ("not_stated", "assessment", "ai_interpretation")
    ]
    unsupported_count = sum(1 for it in stated_items if getattr(it, "kind", None) == "unsupported")
    not_stated_count = sum(1 for it in items if getattr(it, "kind", None) == "not_stated")

    covered_fields = 0
    for it in stated_items:
        ev_list: list[EvidenceRef] = getattr(it, "evidence", [])
        if any(
            e.rejection_reason is None
            and e.verification_status not in (None, VerificationStatus.UNVERIFIED)
            for e in ev_list
        ):
            covered_fields += 1

    evidence_field_coverage = (
        round(covered_fields / len(stated_items), 4) if stated_items else 1.0
    )

    return {
        "total_refs": total_refs,
        "status_counts": status_counts,
        "status_percentages": status_percentages,
        "rejected_count": rejected_count,
        "ambiguity_counts": ambiguity_counts,
        "ambiguous_total": total_refs - ambiguity_counts[AmbiguityFlag.NONE.value],
        "stated_fields": len(stated_items),
        "covered_fields": covered_fields,
        "unsupported_claim_count": unsupported_count,
        "not_stated_count": not_stated_count,
        "evidence_field_coverage": evidence_field_coverage,
    }
