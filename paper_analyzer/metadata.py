"""Metadata extraction: regex + PDF info first, page-1 LLM second."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional

import fitz

from paper_analyzer.prompts import build_metadata_prompt
from paper_analyzer.registry import PaperRecord
from paper_analyzer.schemas import MetadataOutput

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_ABSTRACT_RE = re.compile(
    r"(?:^|\n)\s*abstract\s*[:.\-]?\s*\n?(.*?)(?=\n\s*(?:1\.?\s+introduction|keywords|index terms)\b)",
    re.IGNORECASE | re.DOTALL,
)


class MetadataProvider(ABC):
    """Extension point interface for bibliographic metadata providers."""

    @abstractmethod
    def extract(
        self,
        paper: PaperRecord,
        llm_call: Optional[Callable[[str, str, type[MetadataOutput]], MetadataOutput]] = None,
    ) -> dict[str, dict[str, Any]]:
        """Extract metadata fields with {value, source} dicts."""


class LocalMetadataProvider(MetadataProvider):
    """Local metadata extractor: PDF info + regex first, page-1 LLM second."""

    def extract(
        self,
        paper: PaperRecord,
        llm_call: Optional[Callable[[str, str, type[MetadataOutput]], MetadataOutput]] = None,
    ) -> dict[str, dict[str, Any]]:
        fields: dict[str, dict[str, Any]] = {
            k: {"value": None, "source": "not_found"}
            for k in ("title", "authors", "year", "abstract", "doi", "arxiv_id", "venue", "keywords")
        }

        # 1. PDF info metadata
        pdf_meta: dict[str, Any] = {}
        pdf_path = Path(paper.stored_path)
        if pdf_path.exists():
            try:
                doc = fitz.open(str(pdf_path))
                pdf_meta = doc.metadata or {}
                doc.close()
            except Exception:
                pdf_meta = {}

        if (pdf_meta.get("title") or "").strip():
            fields["title"] = {"value": pdf_meta["title"].strip(), "source": "pdf_metadata"}
        if (pdf_meta.get("author") or "").strip():
            fields["authors"] = {"value": pdf_meta["author"].strip(), "source": "pdf_metadata"}
        if (pdf_meta.get("keywords") or "").strip():
            fields["keywords"] = {"value": pdf_meta["keywords"].strip(), "source": "pdf_metadata"}

        # 2. Regex on page 1
        page_1 = paper.pages.get(1)
        p1_text = page_1.original_text if page_1 else ""

        doi_m = _DOI_RE.search(p1_text)
        if doi_m:
            fields["doi"] = {"value": doi_m.group(1), "source": "regex"}

        arxiv_m = _ARXIV_RE.search(p1_text)
        if arxiv_m:
            fields["arxiv_id"] = {"value": arxiv_m.group(1), "source": "regex"}

        abs_m = _ABSTRACT_RE.search(p1_text)
        if abs_m and abs_m.group(1).strip():
            fields["abstract"] = {"value": " ".join(abs_m.group(1).split()), "source": "regex"}

        year_m = _YEAR_RE.search(p1_text[:1000])
        if year_m:
            fields["year"] = {"value": year_m.group(1), "source": "regex"}

        # 3. LLM on page 1 for any remaining missing fields
        missing = [k for k, v in fields.items() if v["source"] == "not_found"]
        if missing and llm_call is not None and p1_text.strip():
            sys_p, usr_p = build_metadata_prompt(paper.paper_id, p1_text)
            llm_meta = llm_call(sys_p, usr_p, MetadataOutput)
            for k in missing:
                item = getattr(llm_meta, k, None)
                if item is not None and item.value not in (None, "", "Not stated in paper"):
                    fields[k] = {"value": item.value, "source": "llm_page_1"}

        return fields


def apply_metadata_correction(
    paper_id: str,
    owner: str,
    field_name: str,
    new_value: Any,
    current_metadata: dict[str, dict[str, Any]],
    state_store: Any,
) -> dict[str, dict[str, Any]]:
    """Apply user metadata correction, preserving original_value and recording an audit entry."""
    import uuid

    updated = {k: dict(v) for k, v in current_metadata.items()}
    prev = updated.get(field_name, {"value": None, "source": "not_found"})
    orig_val = prev.get("original_value", prev.get("value"))
    orig_src = prev.get("original_source", prev.get("source"))

    updated[field_name] = {
        "value": new_value,
        "source": "user_corrected",
        "original_value": orig_val,
        "original_source": orig_src,
    }
    state_store.record_metadata_edit(
        edit_id=uuid.uuid4().hex,
        paper_id=paper_id,
        owner=owner,
        field_name=field_name,
        original_value=orig_val,
        original_source=orig_src,
        new_value=new_value,
    )
    return updated
