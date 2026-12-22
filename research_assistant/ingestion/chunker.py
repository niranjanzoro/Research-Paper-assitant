"""Page-exact, embedding-token-bounded text chunker."""

from __future__ import annotations

import re
from typing import Any, Optional

from ingestion.models import ChunkRecord
from ingestion.tokenizer import TokenizerLike, count_tokens, get_embedding_tokenizer_and_limit

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_JUNK_LINE_RE = re.compile(r"^[\d.\-–—•|,;:/\\()\[\]]+$")


def _is_junk_line(text: str) -> bool:
    s = text.strip()
    if len(s) <= 2:
        return True
    return bool(_JUNK_LINE_RE.match(s))


def slugify(text: str) -> str:
    """Create a short lowercase identifier slug from a section title."""
    s = _SLUG_RE.sub("_", text.lower().strip()).strip("_")
    return s[:24] or "section"


def _split_long_line(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: TokenizerLike,
) -> list[str]:
    """Split a single line that exceeds max_tokens by token IDs so nothing is truncated."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [text]

    pieces: list[str] = []
    step = max(1, max_tokens - overlap_tokens)
    start = 0
    while start < len(token_ids):
        end = min(len(token_ids), start + max_tokens)
        piece = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if piece:
            pieces.append(piece)
        if end >= len(token_ids):
            break
        start += step
    return pieces


def build_chunks(
    paper_id: str,
    filename: str,
    analytical_lines: list[dict[str, Any]],
    chunk_token_target: int = 380,
    chunk_overlap_ratio: float = 0.15,
    embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    tokenizer: Optional[TokenizerLike] = None,
    max_model_tokens: Optional[int] = None,
) -> dict[str, ChunkRecord]:
    """Build chunks strictly within each physical page and within the embedding token limit.

    - Never merges across different pages, keeping exact page numbers per chunk.
    - Counts tokens with the embedding model's tokenizer and clamps to its max input.
    - Splits oversized lines by token IDs instead of silently truncating.
    """
    if tokenizer is None or max_model_tokens is None:
        tok, limit = get_embedding_tokenizer_and_limit(embedding_model_name)
        tokenizer = tokenizer or tok
        max_model_tokens = max_model_tokens or limit

    target_tokens = min(chunk_token_target, max_model_tokens)
    overlap_tokens = min(int(target_tokens * chunk_overlap_ratio), max(0, target_tokens // 2))

    groups: list[dict[str, Any]] = []
    cur_section = "Introduction"
    cur_page: Optional[int] = None
    cur_lines: list[str] = []

    def _flush_group() -> None:
        if cur_lines and cur_page is not None:
            groups.append({"page": cur_page, "section": cur_section, "lines": list(cur_lines)})
            cur_lines.clear()

    for item in analytical_lines:
        pno = int(item["page"])
        txt = item["text"].strip()
        if not txt or _is_junk_line(txt):
            continue
        is_heading = bool(item.get("is_heading"))

        if cur_page is not None and pno != cur_page:
            _flush_group()

        # Only flush on a new heading if current group already has body lines
        # (prevents heading-only chunks; merges real headings into following text)
        if is_heading and len(cur_lines) > 1:
            _flush_group()

        if is_heading:
            cur_section = txt

        cur_page = pno

        if count_tokens(txt, tokenizer) > target_tokens:
            cur_lines.extend(_split_long_line(txt, target_tokens, overlap_tokens, tokenizer))
        else:
            cur_lines.append(txt)

    _flush_group()

    raw_chunks: list[dict[str, Any]] = []
    for grp in groups:
        lines = grp["lines"]
        pno = grp["page"]
        sec = grp["section"]

        # Quick upper-bound check per line before calling tokenizer on a multi-line group
        approx_line_tokens = sum(count_tokens(ln, tokenizer) for ln in lines)
        if approx_line_tokens <= target_tokens and count_tokens("\n".join(lines), tokenizer) <= target_tokens:
            raw_chunks.append({"page": pno, "section": sec, "lines": lines})
            continue

        start_idx = 0
        n = len(lines)
        while start_idx < n:
            end_idx = start_idx
            chosen: list[str] = []
            while end_idx < n:
                candidate = "\n".join(chosen + [lines[end_idx]])
                if chosen and count_tokens(candidate, tokenizer) > target_tokens:
                    break
                chosen.append(lines[end_idx])
                end_idx += 1

            raw_chunks.append({"page": pno, "section": sec, "lines": chosen})
            if end_idx >= n:
                break

            back_tokens = 0
            new_start = end_idx
            while new_start > start_idx + 1 and back_tokens < overlap_tokens:
                new_start -= 1
                back_tokens += count_tokens(lines[new_start], tokenizer)
            start_idx = new_start

    # Merge tiny chunks ONLY on the exact same page and only if combined fits target_tokens
    merged_chunks: list[dict[str, Any]] = []
    for ch in raw_chunks:
        ch_text = "\n".join(ch["lines"])
        ch_tokens = count_tokens(ch_text, tokenizer)
        if merged_chunks and ch_tokens < 80:
            prev = merged_chunks[-1]
            if prev["page"] == ch["page"]:
                combined_text = "\n".join(prev["lines"] + ch["lines"])
                if count_tokens(combined_text, tokenizer) <= target_tokens:
                    prev["lines"].extend(ch["lines"])
                    continue
        merged_chunks.append(ch)

    chunks_dict: dict[str, ChunkRecord] = {}
    for idx, ch in enumerate(merged_chunks):
        text = "\n".join(ch["lines"]).strip()
        tok_count = count_tokens(text, tokenizer)
        # Drop tiny junk/lone-number chunks (<= 3 tokens and <= 15 chars, or pure punctuation/digits)
        if _is_junk_line(text) or (tok_count <= 3 and len(text) <= 15):
            continue
        slug = slugify(ch["section"])
        cid = f"{paper_id}:p{ch['page']}:{slug}:{idx}"
        if tok_count > max_model_tokens:
            raise ValueError(
                f"Chunk {cid} has {tok_count} tokens, exceeding model limit {max_model_tokens}."
            )
        chunks_dict[cid] = ChunkRecord(
            paper_id=paper_id,
            chunk_id=cid,
            filename=filename,
            section_name=ch["section"],
            page_start=ch["page"],
            page_end=ch["page"],
            text=text,
        )
    return chunks_dict
