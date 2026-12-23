"""Thematic literature review and scoped research gaps from uploaded papers only."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from config import AppConfig
from errors import AppError, ErrorClass
from features.comparator import DEFAULT_COLUMNS, ComparisonCell, ComparisonResult, run_comparison
from features.qa import QACitationCheck, verify_cited_pages
from ingestion.models import PaperRecord
from llm import PROMPT_VERSION, GroqClient, build_lit_review_prompts, estimate_tokens
from retrieval import HybridRetriever, RetrievedPassage

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


@dataclass
class LitReviewResult:
    """Cached or freshly generated thematic literature review & scoped research gaps."""

    filenames: list[str]
    review_markdown: str
    citation_check: Optional[QACitationCheck] = None
    from_cache: bool = False


def build_lit_review_cache_key(
    papers: list[PaperRecord],
    main_model: str,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Compute deterministic cache key from sorted paper hashes, model, and prompt version."""
    hashes = sorted(p.sha256.lower().strip() for p in papers)
    raw = json.dumps(
        {"hashes": hashes, "model": main_model, "prompt_version": prompt_version},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_cached_lit_review(cache_dir: Path, key: str) -> Optional[LitReviewResult]:
    path = cache_dir / f"{key}_lit_review.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return LitReviewResult(
            filenames=list(data["filenames"]),
            review_markdown=data["review_markdown"],
            from_cache=True,
        )
    except Exception:
        return None


def _save_cached_lit_review(cache_dir: Path, key: str, result: LitReviewResult) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}_lit_review.json"
    payload = {"filenames": result.filenames, "review_markdown": result.review_markdown}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _format_evidence_table(comparison: ComparisonResult, max_tokens: int = 2400) -> str:
    lines: list[str] = []
    used = 0
    for fname in comparison.filenames:
        lines.append(f"### {fname}")
        for col in comparison.columns:
            cell = comparison.cells[fname][col]
            flag = " [CONFLICT]" if cell.conflict else ""
            entry = f"- **{col}**{flag}: {cell.value}"
            if cell.future_work:
                entry += f"\n- **Future Work (Authors' Stated)**: {cell.future_work}"
            t = estimate_tokens(entry)
            if used + t > max_tokens:
                break
            lines.append(entry)
            used += t
    return "\n".join(lines)


def _collect_passages_for_review(
    papers: list[PaperRecord],
    comparison: ComparisonResult,
    retriever: HybridRetriever,
    max_tokens: int = 1800,
) -> tuple[list[dict[str, object]], list[RetrievedPassage]]:
    """Collect supporting passages from the evidence table plus theme/gap queries within token budget."""
    all_passages: list[RetrievedPassage] = []
    seen: set[str] = set()

    # 1. Passages already attached to the checked evidence table
    for fname in comparison.filenames:
        for col in comparison.columns:
            for sp in comparison.cells[fname][col].supporting_passages:
                key = f"{sp['filename']}:{sp['page']}:{sp['section']}"
                if key not in seen:
                    seen.add(key)
                    all_passages.append(
                        RetrievedPassage(
                            chunk_id=key,
                            paper_id="",
                            filename=str(sp["filename"]),
                            section_name=str(sp["section"]),
                            page=int(sp["page"]),
                            text=str(sp["text"]),
                            score=1.0,
                        )
                    )

    # 2. Supplement with per-paper future-work / limitations / theme passages
    for p in papers:
        for hit in retriever.search("limitations future work contributions results", top_k=2, paper_id=p.paper_id):
            key = f"{hit.filename}:{hit.page}:{hit.section_name}"
            if key not in seen:
                seen.add(key)
                all_passages.append(hit)

    # 3. Fit extra passages into prompt token budget (leaving evidence table intact)
    prompt_passages: list[dict[str, object]] = []
    used = 0
    for p in all_passages:
        t = estimate_tokens(p.text)
        if used + t > max_tokens:
            continue
        prompt_passages.append(
            {"filename": p.filename, "page": p.page, "section": p.section_name, "text": p.text}
        )
        used += t

    return prompt_passages, all_passages


def enforce_conflict_coverage(review_md: str, comparison: ComparisonResult) -> str:
    """Ensure every Conflict cell from the evidence table appears in the review with its values and pages."""
    missing_lines: list[str] = []
    for fname in comparison.filenames:
        for col in comparison.columns:
            cell: ComparisonCell = comparison.cells[fname][col]
            if not cell.conflict:
                continue
            nums = _NUM_RE.findall(cell.value)
            has_fname = fname.lower() in review_md.lower()
            has_all_nums = all(n in review_md for n in nums) if nums else False
            if not (has_fname and has_all_nums):
                missing_lines.append(f"- **Conflict in {fname} ({col}):** {cell.value}")

    if not missing_lines:
        return review_md

    block = "\n\n### Reported Conflicts from Evidence Table\n" + "\n".join(missing_lines)
    # Insert right before Authors' Stated Future Work if present, else append
    anchor = "## Authors' Stated Future Work"
    if anchor in review_md:
        return review_md.replace(anchor, block.lstrip("\n") + "\n\n" + anchor, 1)
    return review_md.rstrip() + block


def stream_lit_review(
    papers: list[PaperRecord],
    retriever: HybridRetriever,
    llm: GroqClient,
    config: AppConfig,
    comparison: Optional[ComparisonResult] = None,
    use_cache: bool = True,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[Iterator[str], Optional[LitReviewResult], list[RetrievedPassage]]:
    """Build or load a thematic literature review & scoped research gaps for 2–5 papers."""
    if len(papers) < 2 or len(papers) > config.max_papers_per_compare:
        raise AppError(
            ErrorClass.INSUFFICIENT_SOURCE_INFORMATION,
            "invalid_paper_count",
            f"Literature review requires 2 to {config.max_papers_per_compare} papers (got {len(papers)}).",
        )

    cache_key = build_lit_review_cache_key(papers, config.main_model, PROMPT_VERSION)
    if use_cache:
        cached = _load_cached_lit_review(config.cache_dir, cache_key)
        if cached is not None:
            return iter([cached.review_markdown]), cached, []

    if comparison is None:
        if progress_cb:
            progress_cb("Building checked evidence table...", 0.25)
        comparison = run_comparison(
            papers=papers,
            columns=list(DEFAULT_COLUMNS),
            retriever=retriever,
            llm=llm,
            config=config,
            use_cache=use_cache,
        )

    if progress_cb:
        progress_cb("Gathering supporting passages...", 0.55)

    evidence_str = _format_evidence_table(comparison, max_tokens=1800)
    extra_payload, all_passages = _collect_passages_for_review(
        papers, comparison, retriever, max_tokens=1200
    )

    sys_p, usr_p = build_lit_review_prompts(
        filenames=[p.filename for p in papers],
        evidence_summary=evidence_str,
        extra_passages=extra_payload,
    )

    if progress_cb:
        progress_cb("Streaming thematic literature review...", 0.80)

    def _stream_and_cache() -> Iterator[str]:
        parts: list[str] = []
        for delta in llm.stream(
            system_prompt=sys_p,
            user_prompt=usr_p,
            model=config.main_model,
            temperature=config.temperature_factual,
            max_tokens=3400,
        ):
            parts.append(delta)
            yield delta
        raw_md = "".join(parts).strip()
        if llm.last_finish_reason == "length":
            # Do not cache a truncated review
            return
        full_md = enforce_conflict_coverage(raw_md, comparison)
        if full_md != raw_md and "### Reported Conflicts from Evidence Table" in full_md:
            # Yield only the newly inserted conflict block without duplicating later sections
            after = full_md.split("### Reported Conflicts from Evidence Table", 1)[1]
            conflict_only = "### Reported Conflicts from Evidence Table" + after.split("\n\n## ", 1)[0]
            yield "\n\n" + conflict_only.strip()
        if full_md and use_cache:
            _save_cached_lit_review(
                config.cache_dir,
                cache_key,
                LitReviewResult(
                    filenames=[p.filename for p in papers],
                    review_markdown=full_md,
                    from_cache=False,
                ),
            )

    return _stream_and_cache(), None, all_passages
