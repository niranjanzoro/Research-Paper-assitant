"""Export to Markdown, BibTeX (with missing-field flags), and Excel-safe UTF-8 CSV."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from errors import AppError
from features.arxiv_search import ArxivPaper, fetch_arxiv_metadata_by_id
from features.comparator import ComparisonResult
from ingestion.models import PaperRecord


@dataclass
class BibtexExportResult:
    """BibTeX export text paired with any arXiv lookup warnings."""

    bibtex: str
    warnings: list[str] = field(default_factory=list)

_ARXIV_ID_RE = re.compile(r"(?:arXiv:\s*|/)(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula injection (=, +, -, @, tab, CR) by prefixing a single quote."""
    s = "" if value is None else str(value)
    stripped = s.lstrip(" ")
    if stripped.startswith(_FORMULA_PREFIXES):
        return f"'{s}"
    return s


def export_comparison_csv(comparison: ComparisonResult) -> bytes:
    """Export the evidence table as UTF-8-with-BOM CSV safe for Excel and immune to formula injection."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)

    headers = ["Paper"]
    for col in comparison.columns:
        headers.extend([col, f"{col} (Check)", f"{col} (Conflict)"])
    headers.extend(["Future Work", "Heuristic Notes (may be incomplete)"])
    writer.writerow([sanitize_csv_cell(h) for h in headers])

    for fname in comparison.filenames:
        row: list[str] = [sanitize_csv_cell(fname)]
        fw_parts: list[str] = []
        heur_parts: list[str] = []
        for col in comparison.columns:
            cell = comparison.cells[fname][col]
            row.append(sanitize_csv_cell(cell.value))
            row.append(sanitize_csv_cell(cell.check_status))
            row.append(sanitize_csv_cell("CONFLICT" if cell.conflict else "No"))
            if cell.future_work:
                fw_parts.append(cell.future_work)
            if cell.conflict_note and not cell.conflict:
                heur_parts.append(f"{col}: {cell.conflict_note}")
        row.append(sanitize_csv_cell(" | ".join(fw_parts) if fw_parts else "Not found"))
        row.append(sanitize_csv_cell(" | ".join(heur_parts) if heur_parts else "None"))
        writer.writerow(row)

    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def escape_bibtex(text: str) -> str:
    """Escape special BibTeX/LaTeX characters."""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def extract_arxiv_id_from_paper(paper: PaperRecord) -> Optional[str]:
    """Extract an arXiv ID from filename or page 1 text if present."""
    for source in (paper.filename, paper.pages[1].cleaned_text if 1 in paper.pages else ""):
        m = _ARXIV_ID_RE.search(source)
        if m:
            return m.group(1)
    return None


def _base_arxiv_id(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip(), flags=re.IGNORECASE)


def export_bibtex_with_warnings(
    papers: list[PaperRecord],
    arxiv_lookup: Optional[dict[str, ArxivPaper]] = None,
    fetch_missing_arxiv: bool = False,
    cache_dir: Optional[Path] = None,
    http_get: Callable[..., Any] = requests.get,
) -> BibtexExportResult:
    """Generate BibTeX entries, optionally fetching missing arXiv metadata and reporting lookup failures."""
    norm_lookup: dict[str, ArxivPaper] = {}
    if arxiv_lookup:
        for k, v in arxiv_lookup.items():
            norm_lookup[_base_arxiv_id(k)] = v
            norm_lookup[_base_arxiv_id(v.arxiv_id)] = v

    used_keys: set[str] = set()
    entries: list[str] = []
    warnings: list[str] = []

    for paper in papers:
        arxiv_id = extract_arxiv_id_from_paper(paper)
        matched = norm_lookup.get(_base_arxiv_id(arxiv_id)) if arxiv_id else None

        if matched is None and arxiv_id and fetch_missing_arxiv:
            try:
                fetched = fetch_arxiv_metadata_by_id(
                    arxiv_id, cache_dir=cache_dir, http_get=http_get
                )
                if fetched is not None:
                    matched = fetched
                    norm_lookup[_base_arxiv_id(arxiv_id)] = fetched
                else:
                    warnings.append(f"arXiv metadata lookup returned no entry for {paper.filename} ({arxiv_id}).")
            except AppError as exc:
                warnings.append(f"arXiv metadata lookup failed for {paper.filename} ({arxiv_id}): {exc.user_message}")

        if matched is not None:
            title = matched.title
            author = " and ".join(matched.authors) if matched.authors else ""
            year = matched.year if matched.year != "Unknown" else ""
            eprint = matched.arxiv_id
            url = matched.abs_url
        else:
            title = paper.title if paper.title and paper.title != paper.filename else ""
            author = paper.authors.strip()
            year = ""
            eprint = arxiv_id or ""
            url = f"https://arxiv.org/abs/{eprint}" if eprint else ""

        first_author = _SLUG_RE.sub("", (author.split(",")[0].split(" and ")[0].split()[-1] if author else "paper").lower()) or "paper"
        year_part = year or "nd"
        title_word = _SLUG_RE.sub("", (title.split()[0] if title else paper.paper_id[:6]).lower()) or "work"
        base_key = f"{first_author}{year_part}{title_word}"
        cite_key = base_key
        suffix = 2
        while cite_key in used_keys:
            cite_key = f"{base_key}_{suffix}"
            suffix += 1
        used_keys.add(cite_key)

        missing: list[str] = []
        if not author:
            missing.append("author")
        if not title:
            missing.append("title")
        if not year:
            missing.append("year")
        if not eprint:
            missing.append("eprint/journal/doi")

        lines: list[str] = []
        if missing:
            lines.append(f"% MISSING FIELDS for {paper.filename}: {', '.join(missing)} (not guessed)")
        lines.append(f"@misc{{{cite_key},")
        if author:
            lines.append(f"  author = {{{escape_bibtex(author)}}},")
        if title:
            lines.append(f"  title = {{{escape_bibtex(title)}}},")
        if year:
            lines.append(f"  year = {{{escape_bibtex(year)}}},")
        if eprint:
            lines.append(f"  eprint = {{{escape_bibtex(eprint)}}},")
            lines.append("  archivePrefix = {arXiv},")
        if url:
            lines.append(f"  url = {{{escape_bibtex(url)}}},")
        lines.append(f"  note = {{Source file: {escape_bibtex(paper.filename)}}}")
        lines.append("}")
        entries.append("\n".join(lines))

    return BibtexExportResult(bibtex="\n\n".join(entries), warnings=warnings)


def export_bibtex(
    papers: list[PaperRecord],
    arxiv_lookup: Optional[dict[str, ArxivPaper]] = None,
) -> str:
    """Generate BibTeX entries using matched arXiv metadata when available, flagging missing fields."""
    return export_bibtex_with_warnings(papers, arxiv_lookup=arxiv_lookup).bibtex


def export_markdown(
    papers: list[PaperRecord],
    summaries: Optional[dict[str, str]] = None,
    qa_history: Optional[list[dict[str, str]]] = None,
    comparison: Optional[ComparisonResult] = None,
    lit_review_md: Optional[str] = None,
) -> str:
    """Export summaries, Q&A, evidence table, and literature review to Markdown with accuracy warnings."""
    lines: list[str] = [
        "# Research Paper Assistant Export",
        "",
        "> **Accuracy Warning:** Outputs are generated from uploaded papers via Groq. "
        "Automated checks verify page retrieval and number/label presence, but can miss errors in meaning. "
        "Always verify cited passages.",
        "",
        "## Uploaded Papers",
    ]
    for p in papers:
        lines.append(f"- **{p.filename}** — {p.title} ({p.num_pages} pages)")

    if summaries:
        lines.extend(["", "## Structured Summaries"])
        for p in papers:
            if p.paper_id in summaries:
                lines.extend(["", f"### {p.filename}", "", summaries[p.paper_id]])

    if qa_history:
        lines.extend(["", "## Question & Answer History"])
        for turn in qa_history:
            role = "Question" if turn.get("role") == "user" else "Answer"
            lines.append(f"- **{role}:** {turn.get('content', '')}")

    if comparison is not None:
        lines.extend(["", "## Evidence Table"])
        header = "| Paper | " + " | ".join(comparison.columns) + " |"
        sep = "| --- | " + " | ".join(["---"] * len(comparison.columns)) + " |"
        lines.extend([header, sep])
        for fname in comparison.filenames:
            row_vals: list[str] = []
            for col in comparison.columns:
                cell = comparison.cells[fname][col]
                badge = " [⚠️ Conflict]" if cell.conflict else ""
                fw = f" (Future work: {cell.future_work})" if cell.future_work else ""
                clean_val = f"{cell.value}{fw}{badge} ({cell.check_status})".replace("|", "\\|").replace("\n", " ")
                row_vals.append(clean_val)
            lines.append(f"| {fname} | " + " | ".join(row_vals) + " |")

    if lit_review_md:
        lines.extend(["", "## Literature Review & Research Gaps", "", lit_review_md])

    return "\n".join(lines).strip() + "\n"
