"""Structured paper summarization with page citations, hash+model+prompt caching, and rate-limit pacing."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from config import AppConfig
from ingestion.models import PaperRecord
from llm import (
    PROMPT_VERSION,
    GroqClient,
    build_combined_summary_prompts,
    build_section_summary_prompts,
    estimate_tokens,
)

_HEX_RE = re.compile(r"^[a-f0-9]{16,64}$")


@dataclass
class SummaryResult:
    """Cached or freshly generated structured summary for a paper."""

    paper_id: str
    sha256: str
    filename: str
    main_model: str
    fast_model: str
    prompt_version: str
    summary_markdown: str
    section_notes: list[str]
    from_cache: bool = False


def build_summary_cache_key(
    sha256: str,
    main_model: str,
    fast_model: str,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Compute a deterministic cache key from file SHA-256, model IDs, and prompt version."""
    clean = sha256.lower().strip()
    if not _HEX_RE.match(clean):
        raise ValueError("Invalid sha256 hash for cache key.")
    raw = f"{clean}|{main_model}|{fast_model}|{prompt_version}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_path(
    cache_dir: Path,
    sha256: str,
    main_model: str = "",
    fast_model: str = "",
    prompt_version: str = PROMPT_VERSION,
) -> Path:
    key = build_summary_cache_key(sha256, main_model, fast_model, prompt_version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}_summary.json"


def load_cached_summary(
    cache_dir: Path,
    sha256: str,
    main_model: str,
    fast_model: str,
    prompt_version: str = PROMPT_VERSION,
) -> Optional[SummaryResult]:
    """Load a cached summary matching file SHA-256, models, and prompt version."""
    path = _cache_path(cache_dir, sha256, main_model, fast_model, prompt_version)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("sha256") != sha256.lower().strip()
            or data.get("main_model") != main_model
            or data.get("fast_model") != fast_model
            or data.get("prompt_version") != prompt_version
        ):
            return None
        return SummaryResult(
            paper_id=data["paper_id"],
            sha256=data["sha256"],
            filename=data["filename"],
            main_model=data["main_model"],
            fast_model=data["fast_model"],
            prompt_version=data["prompt_version"],
            summary_markdown=data["summary_markdown"],
            section_notes=list(data.get("section_notes", [])),
            from_cache=True,
        )
    except Exception:
        return None


def save_cached_summary(cache_dir: Path, result: SummaryResult) -> None:
    """Persist a summary to disk keyed by file SHA-256, models, and prompt version."""
    path = _cache_path(
        cache_dir,
        result.sha256,
        result.main_model,
        result.fast_model,
        result.prompt_version,
    )
    payload = asdict(result)
    payload["from_cache"] = False
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _batch_chunks(
    paper: PaperRecord,
    batch_token_target: int = 2500,
) -> list[dict[str, object]]:
    """Group consecutive chunks into larger section-level batches while keeping page markers."""
    chunks = list(paper.chunks.values())
    if not chunks:
        return []

    batches: list[dict[str, object]] = []
    cur_parts: list[str] = []
    cur_tokens = 0
    cur_sections: list[str] = []
    p_start = chunks[0].page_start
    p_end = chunks[0].page_end

    for ch in chunks:
        block = f"[{paper.filename}, p. {ch.page_start} | {ch.section_name}]\n{ch.text}"
        blk_tokens = estimate_tokens(block)
        if cur_parts and cur_tokens + blk_tokens > batch_token_target:
            batches.append({
                "section_label": " / ".join(dict.fromkeys(cur_sections)),
                "page_start": p_start,
                "page_end": p_end,
                "text": "\n\n".join(cur_parts),
            })
            cur_parts = []
            cur_tokens = 0
            cur_sections = []
            p_start = ch.page_start
        cur_parts.append(block)
        cur_tokens += blk_tokens
        cur_sections.append(ch.section_name)
        p_end = ch.page_end

    if cur_parts:
        batches.append({
            "section_label": " / ".join(dict.fromkeys(cur_sections)),
            "page_start": p_start,
            "page_end": p_end,
            "text": "\n\n".join(cur_parts),
        })
    return batches


def _collect_section_notes(
    paper: PaperRecord,
    llm: GroqClient,
    config: AppConfig,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    batch_token_target: int = 2200,
) -> list[str]:
    """Summarize paper in section-level batches using fast_model paced by Groq rate-limit headers."""
    chunks = list(paper.chunks.values())
    if not chunks:
        return [
            f"[{paper.filename}, p. {pno}]\n{pg.cleaned_text}"
            for pno, pg in sorted(paper.pages.items())
            if pg.cleaned_text.strip()
        ]

    total_tokens = sum(estimate_tokens(c.text) for c in chunks)
    if len(chunks) <= 3 and total_tokens <= 1800:
        return [
            f"[{paper.filename}, p. {c.page_start} | {c.section_name}]\n{c.text}"
            for c in chunks
        ]

    batches = _batch_chunks(paper, batch_token_target=batch_token_target)
    notes: list[str] = []
    for idx, batch in enumerate(batches):
        if progress_cb is not None:
            progress_cb(idx + 1, len(batches))
        sys_p, usr_p = build_section_summary_prompts(
            filename=paper.filename,
            section_name=str(batch["section_label"]),
            page_start=int(batch["page_start"]),
            page_end=int(batch["page_end"]),
            text=str(batch["text"]),
        )
        note = llm.complete(
            system_prompt=sys_p,
            user_prompt=usr_p,
            model=config.fast_model,
            temperature=config.temperature_factual,
            max_tokens=1200,
        )
        notes.append(
            f"### {batch['section_label']} ([{paper.filename}, pp. {batch['page_start']}-{batch['page_end']}])\n{note}"
        )
        if idx < len(batches) - 1:
            header_delay = llm.recommended_pace_delay(min_tokens_needed=batch_token_target + 800)
            pace = max(config.section_pace_seconds, header_delay)
            if pace > 0:
                sleep_fn(pace)
    return notes


def normalize_markdown_headings(md: str) -> str:
    """Ensure Markdown headings render properly instead of appearing as literal '##' text."""
    if not md:
        return md
    # Unescape accidental '\#' and unwrap bolded headings like '**## Problem**'
    text = re.sub(r"\\(#{1,6})", r"\1", md)
    text = re.sub(r"\*\*\s*(#{1,6}\s+[^*\n]+?)\s*\*\*", r"\1", text)
    text = re.sub(r"([^\n])\s+(#{2,6}\s+)", r"\1\n\n\2", text)
    text = re.sub(r"^[ \t]+(#{1,6}\s+)", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"<br\s*/?>", "; ", text, flags=re.IGNORECASE)
    return text.strip()


def stream_structured_summary(
    paper: PaperRecord,
    llm: GroqClient,
    config: AppConfig,
    use_cache: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[Iterator[str], Optional[SummaryResult]]:
    """Return (token_stream, cached_result_if_hit)."""
    if use_cache:
        cached = load_cached_summary(
            config.cache_dir,
            paper.sha256,
            config.main_model,
            config.fast_model,
            PROMPT_VERSION,
        )
        if cached is not None:
            return iter([cached.summary_markdown]), cached

    section_notes = _collect_section_notes(
        paper=paper,
        llm=llm,
        config=config,
        sleep_fn=sleep_fn,
        progress_cb=progress_cb,
    )
    sys_p, usr_p = build_combined_summary_prompts(paper.filename, section_notes)

    def _stream_and_cache() -> Iterator[str]:
        parts: list[str] = []
        for delta in llm.stream(
            system_prompt=sys_p,
            user_prompt=usr_p,
            model=config.main_model,
            temperature=config.temperature_factual,
            max_tokens=2400,
        ):
            parts.append(delta)
            yield delta
        full_md = "".join(parts).strip()
        if full_md and use_cache:
            save_cached_summary(
                config.cache_dir,
                SummaryResult(
                    paper_id=paper.paper_id,
                    sha256=paper.sha256,
                    filename=paper.filename,
                    main_model=config.main_model,
                    fast_model=config.fast_model,
                    prompt_version=PROMPT_VERSION,
                    summary_markdown=full_md,
                    section_notes=section_notes,
                    from_cache=False,
                ),
            )

    return _stream_and_cache(), None
