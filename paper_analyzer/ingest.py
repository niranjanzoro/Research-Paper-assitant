"""PDF ingestion, margin-only header/footer cleanup, section chunking, and warnings."""

from __future__ import annotations

import hashlib
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import fitz

from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.registry import ChunkRecord, PageRecord, PaperRecord
from paper_analyzer.security import scan_prompt_injection

_CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.|Table)\s+(\d+)[.:]?\s*(.*)$", re.IGNORECASE)
_IN_TEXT_REF_RE = re.compile(r"\b(Figure|Fig\.|Table)\s+(\d+)\b", re.IGNORECASE)
_EQUATION_REF_RE = re.compile(r"(?:\bEq(?:uation)?\.?\s*\(?\d+\)?|\(\d+\))")
_REFERENCES_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|works\s+cited)\s*$", re.IGNORECASE
)
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+[A-Z].{1,80}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    s = _SLUG_RE.sub("_", text.lower().strip()).strip("_")
    return (s[:24] or "section")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _detect_garbled_math(text: str) -> bool:
    if not text.strip():
        return False
    total = len(text)
    private_or_repl = sum(
        1 for ch in text if ("\uE000" <= ch <= "\uF8FF") or ch == "\uFFFD"
    )
    non_alnum_sym = sum(
        1
        for ch in text
        if not ch.isalnum() and not ch.isspace() and ch not in ".,;:!?()-'\"[]"
    )
    return (private_or_repl / total) > 0.02 or (non_alnum_sym / total) > 0.12


def _detect_multicolumn_risk(blocks: list[dict[str, Any]], page_width: float) -> bool:
    """Detect left/right x-clusters with non-monotonic y-order."""
    text_blocks = [b for b in blocks if b.get("text", "").strip() and b.get("bbox")]
    if len(text_blocks) < 4 or page_width <= 0:
        return False
    mid = page_width * 0.45
    left = [b for b in text_blocks if b["bbox"][2] < page_width * 0.55]
    right = [b for b in text_blocks if b["bbox"][0] > mid]
    if len(left) >= 2 and len(right) >= 2:
        # Check if reading order jumps back up vertically
        y_tops = [b["bbox"][1] for b in text_blocks]
        jumps = sum(1 for i in range(1, len(y_tops)) if y_tops[i] + 10 < y_tops[i - 1])
        if jumps >= 1:
            return True
    return False


def ingest_pdf(
    pdf_path: Path,
    paper_id: Optional[str] = None,
    sha256: Optional[str] = None,
    owner: str = "local",
    margin_ratio: float = 0.08,
    repeat_threshold: float = 0.50,
    chunk_token_target: int = 3000,
    chunk_overlap_ratio: float = 0.10,
    extraction_limits_hook: Optional[Callable[[fitz.Document], None]] = None,
) -> PaperRecord:
    """Extract text, blocks, sections, chunks, captions, references, and warnings from a PDF."""
    raw_bytes = pdf_path.read_bytes()
    file_sha = sha256 or hashlib.sha256(raw_bytes).hexdigest()
    pid = paper_id or file_sha[:12]

    doc = fitz.open(str(pdf_path))
    try:
        if extraction_limits_hook is not None:
            extraction_limits_hook(doc)

        num_pages = doc.page_count
        title_meta = (doc.metadata or {}).get("title") or ""

        raw_pages: list[dict[str, Any]] = []
        all_font_sizes: list[float] = []

        for idx in range(num_pages):
            page = doc.load_page(idx)
            pno = idx + 1
            printed_label = page.get_label() or None
            page_dict = page.get_text("dict")
            page_height = float(page.rect.height or 1.0)
            page_width = float(page.rect.width or 1.0)
            original_text = page.get_text("text") or ""

            blocks_info: list[dict[str, Any]] = []
            lines_info: list[dict[str, Any]] = []

            for b in page_dict.get("blocks", []):
                if b.get("type", 0) != 0:
                    continue
                bbox = b.get("bbox", [0, 0, 0, 0])
                block_lines: list[str] = []
                for line in b.get("lines", []):
                    l_bbox = line.get("bbox", bbox)
                    spans = line.get("spans", [])
                    l_text = "".join(s.get("text", "") for s in spans).strip()
                    if not l_text:
                        continue
                    sizes = [float(s.get("size", 10.0)) for s in spans if s.get("text", "").strip()]
                    avg_size = statistics.mean(sizes) if sizes else 10.0
                    all_font_sizes.extend(sizes)
                    lines_info.append(
                        {
                            "text": l_text,
                            "bbox": l_bbox,
                            "font_size": avg_size,
                            "page": pno,
                        }
                    )
                    block_lines.append(l_text)
                if block_lines:
                    blocks_info.append(
                        {
                            "text": "\n".join(block_lines),
                            "bbox": bbox,
                            "page": pno,
                        }
                    )

            raw_pages.append(
                {
                    "physical_page": pno,
                    "printed_page_label": printed_label,
                    "original_text": original_text,
                    "height": page_height,
                    "width": page_width,
                    "blocks": blocks_info,
                    "lines": lines_info,
                }
            )
    finally:
        doc.close()

    # Check if text layer is completely empty
    non_empty_pages = [p for p in raw_pages if len(p["original_text"].strip()) >= 20]
    if not non_empty_pages:
        raise AppError(
            ErrorClass.INCOMPLETE_EXTRACTION,
            "empty_text_layer",
            "PDF has no extractable text layer (likely scanned/image-only).",
            details={"num_pages": num_pages},
        )

    median_font = statistics.median(all_font_sizes) if all_font_sizes else 10.0

    # Identify margin-band repeating lines (>50% of pages)
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for p in raw_pages:
        h = p["height"]
        seen_top: set[str] = set()
        seen_bottom: set[str] = set()
        for ln in p["lines"]:
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            txt = ln["text"].strip()
            if not txt:
                continue
            if y1 <= h * margin_ratio:
                seen_top.add(txt)
            elif y0 >= h * (1.0 - margin_ratio):
                seen_bottom.add(txt)
        for t in seen_top:
            top_counts[t] += 1
        for t in seen_bottom:
            bottom_counts[t] += 1

    min_repeat = max(2, int(num_pages * repeat_threshold) + 1) if num_pages > 1 else num_pages + 1
    repeated_top = {txt for txt, cnt in top_counts.items() if cnt >= min_repeat}
    repeated_bottom = {txt for txt, cnt in bottom_counts.items() if cnt >= min_repeat}

    removed_lines_log: list[dict[str, Any]] = []
    pages_dict: dict[int, PageRecord] = {}
    warnings: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    in_text_refs: list[dict[str, Any]] = []

    scanned_pages: list[int] = []
    garbled_pages: list[int] = []
    multicolumn_pages: list[int] = []
    partial_table_pages: list[int] = []

    analytical_lines: list[dict[str, Any]] = []
    references_lines: list[dict[str, Any]] = []
    references_pages: list[int] = []
    in_references = False

    for p in raw_pages:
        pno = p["physical_page"]
        h = p["height"]
        orig = p["original_text"]

        if len(orig.strip()) < 20:
            scanned_pages.append(pno)
        if _detect_garbled_math(orig):
            garbled_pages.append(pno)
        if _detect_multicolumn_risk(p["blocks"], p["width"]):
            multicolumn_pages.append(pno)

        cleaned_page_lines: list[str] = []
        for ln in p["lines"]:
            txt = ln["text"]
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            in_top_band = y1 <= h * margin_ratio
            in_bottom_band = y0 >= h * (1.0 - margin_ratio)

            if in_top_band and txt in repeated_top:
                removed_lines_log.append(
                    {"page": pno, "band": "top", "text": txt, "reason": "repeated_margin_header"}
                )
                continue
            if in_bottom_band and txt in repeated_bottom:
                removed_lines_log.append(
                    {"page": pno, "band": "bottom", "text": txt, "reason": "repeated_margin_footer"}
                )
                continue

            cleaned_page_lines.append(txt)

            # Captions and references
            cap_m = _CAPTION_RE.match(txt)
            if cap_m:
                kind_cap = "Table" if cap_m.group(1).lower().startswith("tab") else "Figure"
                captions.append(
                    {
                        "kind": kind_cap,
                        "number": cap_m.group(2),
                        "caption": txt,
                        "page": pno,
                    }
                )
                if kind_cap == "Table":
                    partial_table_pages.append(pno)

            for ref_m in _IN_TEXT_REF_RE.finditer(txt):
                in_text_refs.append(
                    {
                        "kind": "Table" if ref_m.group(1).lower().startswith("tab") else "Figure",
                        "number": ref_m.group(2),
                        "page": pno,
                    }
                )

            if _REFERENCES_HEADING_RE.match(txt):
                in_references = True
                if pno not in references_pages:
                    references_pages.append(pno)
                references_lines.append({"page": pno, "text": txt})
                continue

            if in_references:
                if pno not in references_pages:
                    references_pages.append(pno)
                references_lines.append({"page": pno, "text": txt})
            else:
                is_heading = (
                    bool(_NUMBERED_HEADING_RE.match(txt))
                    or (ln["font_size"] >= median_font * 1.15 and len(txt.split()) <= 12)
                    or (txt.isupper() and 3 <= len(txt) <= 60)
                )
                analytical_lines.append(
                    {
                        "page": pno,
                        "text": txt,
                        "bbox": ln["bbox"],
                        "is_heading": is_heading,
                    }
                )

        cleaned_text = "\n".join(cleaned_page_lines)
        pages_dict[pno] = PageRecord(
            paper_id=pid,
            physical_page=pno,
            printed_page_label=p["printed_page_label"],
            original_text=orig,
            cleaned_text=cleaned_text,
        )

    # Attach in-text reference pages to captions
    for cap in captions:
        cap["referenced_on_pages"] = sorted(
            {
                r["page"]
                for r in in_text_refs
                if r["kind"] == cap["kind"] and r["number"] == cap["number"]
            }
        )

    # Emit structured warnings (class incomplete_extraction)
    if scanned_pages:
        warnings.append(
            {
                "error_class": ErrorClass.INCOMPLETE_EXTRACTION.value,
                "code": "scanned_pages",
                "pages": scanned_pages,
                "message": f"Pages {scanned_pages} have little or no extractable text (possibly scanned/image-only).",
            }
        )
    if garbled_pages:
        warnings.append(
            {
                "error_class": ErrorClass.INCOMPLETE_EXTRACTION.value,
                "code": "garbled_math",
                "pages": garbled_pages,
                "message": f"Pages {garbled_pages} show high symbol/private-use glyph density (possible garbled math).",
            }
        )
    if multicolumn_pages:
        warnings.append(
            {
                "error_class": ErrorClass.INCOMPLETE_EXTRACTION.value,
                "code": "multicolumn_risk",
                "pages": multicolumn_pages,
                "message": f"Pages {multicolumn_pages} appear multi-column; reading order may be imperfect.",
            }
        )
    if partial_table_pages:
        warnings.append(
            {
                "error_class": ErrorClass.INCOMPLETE_EXTRACTION.value,
                "code": "partial_table",
                "pages": sorted(set(partial_table_pages)),
                "message": f"Tables detected on pages {sorted(set(partial_table_pages))}; extracted table layout may be partial.",
            }
        )

    inj_hits = scan_prompt_injection("\n".join(p.original_text for p in pages_dict.values()))
    if inj_hits:
        warnings.append(
            {
                "error_class": ErrorClass.SECURITY_VIOLATION.value,
                "code": "prompt_injection_detected",
                "patterns": inj_hits,
                "message": f"Potential prompt-injection pattern(s) detected and neutralized as data: {', '.join(inj_hits)}.",
            }
        )

    # Build sections and chunks
    sections: list[dict[str, Any]] = []
    cur_section = "Introduction"
    cur_items: list[dict[str, Any]] = []

    for item in analytical_lines:
        if item["is_heading"] and cur_items:
            sections.append({"name": cur_section, "items": cur_items})
            cur_section = item["text"]
            cur_items = [item]
        else:
            if item["is_heading"] and not cur_items:
                cur_section = item["text"]
            cur_items.append(item)
    if cur_items:
        sections.append({"name": cur_section, "items": cur_items})

    # Merge tiny sections (< 150 tokens) into neighbor, split large ones (~chunk_token_target with overlap)
    raw_chunks: list[dict[str, Any]] = []
    for sec in sections:
        sec_text = "\n".join(it["text"] for it in sec["items"])
        tokens = _estimate_tokens(sec_text)
        if tokens <= chunk_token_target:
            raw_chunks.append({"name": sec["name"], "items": sec["items"]})
        else:
            # Split by line accumulation with overlap
            overlap_tokens = int(chunk_token_target * chunk_overlap_ratio)
            start_idx = 0
            n = len(sec["items"])
            while start_idx < n:
                acc_tokens = 0
                end_idx = start_idx
                while end_idx < n and acc_tokens < chunk_token_target:
                    acc_tokens += _estimate_tokens(sec["items"][end_idx]["text"])
                    end_idx += 1
                raw_chunks.append({"name": sec["name"], "items": sec["items"][start_idx:end_idx]})
                if end_idx >= n:
                    break
                # Step back for overlap
                back_tokens = 0
                new_start = end_idx
                while new_start > start_idx + 1 and back_tokens < overlap_tokens:
                    new_start -= 1
                    back_tokens += _estimate_tokens(sec["items"][new_start]["text"])
                start_idx = new_start

    # Merge tiny chunks (< 150 tokens)
    merged_chunks: list[dict[str, Any]] = []
    for ch in raw_chunks:
        ch_tokens = _estimate_tokens("\n".join(it["text"] for it in ch["items"]))
        if merged_chunks and ch_tokens < 150:
            prev = merged_chunks[-1]
            prev_tokens = _estimate_tokens("\n".join(it["text"] for it in prev["items"]))
            if prev_tokens + ch_tokens <= int(chunk_token_target * 1.2):
                prev["items"].extend(ch["items"])
                continue
        merged_chunks.append(ch)

    chunks_dict: dict[str, ChunkRecord] = {}
    for idx, ch in enumerate(merged_chunks):
        slug = _slugify(ch["name"])
        cid = f"{pid}:{slug}:{idx}"
        pages_in_chunk = [it["page"] for it in ch["items"]]
        p_start = min(pages_in_chunk) if pages_in_chunk else 1
        p_end = max(pages_in_chunk) if pages_in_chunk else 1
        text = "\n".join(it["text"] for it in ch["items"])
        coords = [{"page": it["page"], "bbox": it["bbox"]} for it in ch["items"]]
        chunks_dict[cid] = ChunkRecord(
            paper_id=pid,
            chunk_id=cid,
            section_name=ch["name"],
            page_start=p_start,
            page_end=p_end,
            text=text,
            block_coords=coords,
        )

    references_text = "\n".join(ln["text"] for ln in references_lines)

    return PaperRecord(
        paper_id=pid,
        sha256=file_sha,
        stored_path=str(pdf_path),
        title=title_meta or pid,
        num_pages=num_pages,
        pages=pages_dict,
        chunks=chunks_dict,
        references_text=references_text,
        references_pages=references_pages,
        captions=captions,
        warnings=warnings,
        removed_lines_log=removed_lines_log,
        owner=owner,
    )
