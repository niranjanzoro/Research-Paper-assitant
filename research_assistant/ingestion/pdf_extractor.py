"""PDF text extraction with page numbers, header/footer cleanup, and warnings."""

from __future__ import annotations

import hashlib
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import fitz

from errors import AppError, ErrorClass
from ingestion.chunker import build_chunks
from ingestion.models import PageRecord, PaperRecord
from security import safe_storage_path, scan_prompt_injection, validate_pdf_bytes

_CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.|Table)\s+(\d+)[.:]?\s*(.*)$", re.IGNORECASE)
_IN_TEXT_REF_RE = re.compile(r"\b(Figure|Fig\.|Table)\s+(\d+)\b", re.IGNORECASE)
_REFERENCES_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|works\s+cited)\s*$", re.IGNORECASE
)
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+[A-Z].{1,80}$")


def _extract_page_tables(page: fitz.Page) -> list[tuple[tuple[float, float, float, float], list[str]]]:
    """Detect tables via PyMuPDF find_tables and reconstruct unclipped row-aligned lines."""
    found = page.find_tables()
    if not found.tables:
        found = page.find_tables(vertical_strategy="text", horizontal_strategy="lines")
    if not found.tables:
        return []

    words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
    results: list[tuple[tuple[float, float, float, float], list[str]]] = []

    for tbl in found.tables:
        tx0, ty0, tx1, ty1 = tbl.bbox
        in_tab = [w for w in words if w[1] >= ty0 - 6 and w[3] <= ty1 + 6]
        if not in_tab:
            continue
        in_tab.sort(key=lambda w: (w[1], w[0]))
        rows: list[list[tuple]] = []
        for w in in_tab:
            if not rows or abs(w[1] - rows[-1][0][1]) > 4.5:
                rows.append([w])
            else:
                rows[-1].append(w)

        table_lines: list[str] = [f"[Table on p. {page.number + 1}]"]
        for row in rows:
            row.sort(key=lambda w: w[0])
            cells: list[str] = []
            cur_cell: list[str] = [row[0][4]]
            prev_x1 = row[0][2]
            for w in row[1:]:
                if w[0] - prev_x1 > 10.0:
                    cells.append(" ".join(cur_cell))
                    cur_cell = [w[4]]
                else:
                    cur_cell.append(w[4])
                prev_x1 = w[2]
            cells.append(" ".join(cur_cell))
            table_lines.append(" | ".join(cells))
        results.append(((0.0, ty0 - 6, float(page.rect.width), ty1 + 6), table_lines))
    return results


def _infer_title_from_page1(lines_info: list[dict[str, Any]]) -> str:
    """Infer paper title from the largest-font block at the top of page 1 when PDF metadata is empty."""
    candidates = [
        ln for ln in lines_info
        if ln.get("text") and not ln["text"].lower().startswith(("arxiv:", "preprint", "published", "provided proper"))
    ]
    if not candidates:
        return ""
    max_size = max(float(ln.get("font_size", 10.0)) for ln in candidates[:12])
    title_lines = [
        ln["text"].strip()
        for ln in candidates[:12]
        if float(ln.get("font_size", 10.0)) >= max_size - 0.5
    ]
    joined = " ".join(title_lines).strip()
    return joined if 4 <= len(joined) <= 220 else ""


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
        y_tops = [b["bbox"][1] for b in text_blocks]
        jumps = sum(1 for i in range(1, len(y_tops)) if y_tops[i] + 10 < y_tops[i - 1])
        if jumps >= 1:
            return True
    return False


def ingest_pdf(
    pdf_path: Path,
    filename: Optional[str] = None,
    paper_id: Optional[str] = None,
    sha256: Optional[str] = None,
    margin_ratio: float = 0.08,
    repeat_threshold: float = 0.50,
    chunk_token_target: int = 380,
    chunk_overlap_ratio: float = 0.15,
    embedding_model_name: str = "BAAI/bge-small-en-v1.5",
) -> PaperRecord:
    """Extract page-numbered text, chunks, captions, references, and warnings from a PDF."""
    raw_bytes = pdf_path.read_bytes()
    file_sha = sha256 or hashlib.sha256(raw_bytes).hexdigest()
    pid = paper_id or file_sha[:12]
    display_name = filename or pdf_path.name

    doc = fitz.open(str(pdf_path))
    try:
        num_pages = doc.page_count
        meta = doc.metadata or {}
        title_meta = (meta.get("title") or "").strip()
        authors_meta = (meta.get("author") or "").strip()

        raw_pages: list[dict[str, Any]] = []
        all_font_sizes: list[float] = []

        for idx in range(num_pages):
            page = doc.load_page(idx)
            pno = idx + 1
            printed_label = page.get_label() or None
            page_dict = page.get_text("dict")
            page_tables = _extract_page_tables(page)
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
                    "tables": page_tables,
                }
            )
    finally:
        doc.close()

    if not title_meta and raw_pages:
        title_meta = _infer_title_from_page1(raw_pages[0]["lines"])

    non_empty_pages = [p for p in raw_pages if len(p["original_text"].strip()) >= 20]
    if not non_empty_pages:
        raise AppError(
            ErrorClass.INCOMPLETE_EXTRACTION,
            "empty_text_layer",
            "PDF has no extractable text layer (likely scanned/image-only).",
            details={"num_pages": num_pages},
        )

    median_font = statistics.median(all_font_sizes) if all_font_sizes else 10.0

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

        table_boxes = p.get("tables", [])
        inserted_tables: set[int] = set()

        cleaned_page_lines: list[str] = []
        for ln in p["lines"]:
            txt = ln["text"]
            y0, y1 = ln["bbox"][1], ln["bbox"][3]

            # Replace unaligned lines inside a detected table bbox with row-aligned table lines
            in_table_idx: Optional[int] = None
            for t_idx, (tbbox, _) in enumerate(table_boxes):
                if y0 >= tbbox[1] and y1 <= tbbox[3]:
                    in_table_idx = t_idx
                    break
            if in_table_idx is not None:
                if in_table_idx not in inserted_tables:
                    inserted_tables.add(in_table_idx)
                    for tline in table_boxes[in_table_idx][1]:
                        cleaned_page_lines.append(tline)
                        if not in_references:
                            analytical_lines.append(
                                {"page": pno, "text": tline, "is_heading": False}
                            )
                continue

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
                        "is_heading": is_heading,
                    }
                )

        pages_dict[pno] = PageRecord(
            paper_id=pid,
            physical_page=pno,
            printed_page_label=p["printed_page_label"],
            original_text=orig,
            cleaned_text="\n".join(cleaned_page_lines),
        )

    for cap in captions:
        cap["referenced_on_pages"] = sorted(
            {
                r["page"]
                for r in in_text_refs
                if r["kind"] == cap["kind"] and r["number"] == cap["number"]
            }
        )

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

    chunks_dict = build_chunks(
        paper_id=pid,
        filename=display_name,
        analytical_lines=analytical_lines,
        chunk_token_target=chunk_token_target,
        chunk_overlap_ratio=chunk_overlap_ratio,
        embedding_model_name=embedding_model_name,
    )
    references_text = "\n".join(ln["text"] for ln in references_lines)

    return PaperRecord(
        paper_id=pid,
        filename=display_name,
        sha256=file_sha,
        stored_path=str(pdf_path),
        title=title_meta or display_name,
        authors=authors_meta,
        num_pages=num_pages,
        pages=pages_dict,
        chunks=chunks_dict,
        references_text=references_text,
        references_pages=references_pages,
        captions=captions,
        warnings=warnings,
        removed_lines_log=removed_lines_log,
    )


def extract_pdf_bytes(
    raw_bytes: bytes,
    filename: str,
    uploads_dir: Path,
    max_size_mb: int = 25,
    max_pages: int = 40,
    margin_ratio: float = 0.08,
    repeat_threshold: float = 0.50,
    chunk_token_target: int = 380,
    chunk_overlap_ratio: float = 0.15,
    embedding_model_name: str = "BAAI/bge-small-en-v1.5",
) -> PaperRecord:
    """Validate uploaded PDF bytes, store safely, and extract page-numbered text."""
    info = validate_pdf_bytes(raw_bytes, max_size_mb=max_size_mb, max_pages=max_pages)
    dest = safe_storage_path(uploads_dir, ".pdf")
    dest.write_bytes(raw_bytes)
    return ingest_pdf(
        dest,
        filename=filename,
        paper_id=info["paper_id"],
        sha256=info["sha256"],
        margin_ratio=margin_ratio,
        repeat_threshold=repeat_threshold,
        chunk_token_target=chunk_token_target,
        chunk_overlap_ratio=chunk_overlap_ratio,
        embedding_model_name=embedding_model_name,
    )
