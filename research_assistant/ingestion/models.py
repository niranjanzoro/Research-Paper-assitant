"""Data models for ingested papers, pages, and chunks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class PageRecord:
    """Extracted text and page numbering for a single physical PDF page."""

    paper_id: str
    physical_page: int
    printed_page_label: Optional[str]
    original_text: str
    cleaned_text: str


@dataclass
class ChunkRecord:
    """Analytical chunk belonging to a paper and physical page range."""

    paper_id: str
    chunk_id: str
    filename: str
    section_name: str
    page_start: int
    page_end: int
    text: str


@dataclass
class PaperRecord:
    """Complete ingested representation of a single PDF paper."""

    paper_id: str
    filename: str
    sha256: str
    stored_path: str
    title: str
    authors: str
    num_pages: int
    pages: dict[int, PageRecord] = field(default_factory=dict)
    chunks: dict[str, ChunkRecord] = field(default_factory=dict)
    references_text: str = ""
    references_pages: list[int] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    removed_lines_log: list[dict[str, Any]] = field(default_factory=list)
