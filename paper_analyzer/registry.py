"""SourceRegistry: single source of truth for papers, chunks, and physical pages."""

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
    section_name: str
    page_start: int
    page_end: int
    text: str
    block_coords: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PaperRecord:
    """Complete ingested representation of a single PDF paper."""

    paper_id: str
    sha256: str
    stored_path: str
    title: str
    num_pages: int
    pages: dict[int, PageRecord] = field(default_factory=dict)
    chunks: dict[str, ChunkRecord] = field(default_factory=dict)
    references_text: str = ""
    references_pages: list[int] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    removed_lines_log: list[dict[str, Any]] = field(default_factory=list)
    owner: str = "local"


class SourceRegistry:
    """Registry holding all valid paper_ids, chunk_ids, physical pages, and page texts."""

    def __init__(self) -> None:
        self._papers: dict[str, PaperRecord] = {}

    def register_paper(self, paper: PaperRecord) -> None:
        """Register or replace a paper in the registry."""
        self._papers[paper.paper_id] = paper

    def unregister_paper(self, paper_id: str) -> None:
        """Remove a paper from the registry if present."""
        self._papers.pop(paper_id, None)

    def has_paper(self, paper_id: str) -> bool:
        """Return True if paper_id is registered."""
        return paper_id in self._papers

    def has_chunk(self, paper_id: str, chunk_id: str) -> bool:
        """Return True if chunk_id exists and belongs to paper_id."""
        paper = self._papers.get(paper_id)
        if paper is None:
            return False
        return chunk_id in paper.chunks

    def has_page(self, paper_id: str, physical_page: int) -> bool:
        """Return True if physical_page exists in paper_id."""
        paper = self._papers.get(paper_id)
        if paper is None:
            return False
        return physical_page in paper.pages

    def get_paper(self, paper_id: str) -> Optional[PaperRecord]:
        """Return PaperRecord or None."""
        return self._papers.get(paper_id)

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        """Return ChunkRecord across registered papers or None."""
        for paper in self._papers.values():
            if chunk_id in paper.chunks:
                return paper.chunks[chunk_id]
        return None

    def get_page_text(self, paper_id: str, physical_page: int) -> Optional[str]:
        """Return original extracted text for a physical page, or None."""
        paper = self._papers.get(paper_id)
        if paper is None:
            return None
        page = paper.pages.get(physical_page)
        return page.original_text if page is not None else None

    def get_paper_pages(self, paper_id: str) -> dict[int, str]:
        """Return {physical_page: original_text} for all pages of a paper."""
        paper = self._papers.get(paper_id)
        if paper is None:
            return {}
        return {pno: rec.original_text for pno, rec in paper.pages.items()}

    def list_papers(self, owner: Optional[str] = None) -> list[PaperRecord]:
        """List registered papers, optionally filtered by owner."""
        if owner is None:
            return list(self._papers.values())
        return [p for p in self._papers.values() if p.owner == owner]
