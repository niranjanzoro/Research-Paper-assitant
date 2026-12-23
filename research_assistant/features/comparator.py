"""Evidence table comparison for 2 to 5 papers with custom columns, caching, and rate-limit pacing."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from config import AppConfig
from errors import AppError, ErrorClass
from features.qa import verify_cited_pages
from ingestion.models import ChunkRecord, PaperRecord
from llm import (
    PROMPT_VERSION,
    GroqClient,
    build_comparison_prompts,
    build_limitation_judge_prompts,
    estimate_tokens,
)
from retrieval import HybridRetriever, RetrievedPassage

DEFAULT_COLUMNS: list[str] = ["Problem", "Method", "Data", "Results", "Limitations"]
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class ComparisonCell:
    """Single cell in the evidence table for (paper, column)."""

    paper_id: str
    filename: str
    column: str
    value: str
    cited_pages: list[int]
    conflict: bool
    check_status: str  # "automatically checked" or "unverified"
    source_quote: str = ""
    future_work: str = ""
    limitation_judge: str = ""  # "supported", "contradicted", "unclear", or ""
    conflict_note: str = ""
    supporting_passages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ComparisonResult:
    """Complete evidence table comparison across 2–5 papers."""

    columns: list[str]
    paper_ids: list[str]
    filenames: list[str]
    cells: dict[str, dict[str, ComparisonCell]]  # filename -> column -> ComparisonCell
    from_cache: bool = False


def build_comparison_cache_key(
    papers: list[PaperRecord],
    columns: list[str],
    main_model: str,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Compute deterministic cache key from sorted paper hashes, columns, model, and prompt version."""
    hashes = sorted(p.sha256.lower().strip() for p in papers)
    cols = [c.strip() for c in columns]
    raw = json.dumps(
        {"hashes": hashes, "columns": cols, "model": main_model, "prompt_version": prompt_version},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_json_cells(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    m = _FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        data = json.loads(cleaned[start : end + 1])
        if isinstance(data, dict) and isinstance(data.get("cells"), dict):
            return data["cells"]
        if isinstance(data, dict):
            return data
    except Exception:
        return {}
    return {}


def _load_cached_comparison(
    cache_dir: Path,
    key: str,
) -> Optional[ComparisonResult]:
    path = cache_dir / f"{key}_compare.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cells: dict[str, dict[str, ComparisonCell]] = {}
        for fname, col_map in data["cells"].items():
            cells[fname] = {
                col: ComparisonCell(**c_dict)
                for col, c_dict in col_map.items()
            }
        return ComparisonResult(
            columns=list(data["columns"]),
            paper_ids=list(data["paper_ids"]),
            filenames=list(data["filenames"]),
            cells=cells,
            from_cache=True,
        )
    except Exception:
        return None


def _save_cached_comparison(cache_dir: Path, key: str, result: ComparisonResult) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}_compare.json"
    payload = asdict(result)
    payload["from_cache"] = False
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


_SECTION_HINTS: dict[str, tuple[str, ...]] = {
    "problem": ("abstract", "introduction", "motivation", "background"),
    "method": ("method", "methodology", "model", "architecture", "approach", "proposed"),
    "data": ("data", "dataset", "training", "experiment", "corpus", "benchmark"),
    "results": ("abstract", "result", "evaluation", "table", "experiment", "bleu", "performance"),
    "limitations": ("limitation", "discussion", "conclusion", "future work", "weakness"),
}


def _chunk_to_passage(ch: ChunkRecord, score: float = 1.0) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=ch.chunk_id,
        paper_id=ch.paper_id,
        filename=ch.filename,
        section_name=ch.section_name,
        page=ch.page_start,
        text=ch.text,
        score=score,
    )


def judge_limitation_support(
    filename: str,
    claim: str,
    source_quote: str,
    llm: GroqClient,
    config: AppConfig,
) -> str:
    """Second-model judge checking whether source_quote states a limitation of the authors' own method."""
    if not source_quote.strip():
        return "unclear"
    sys_p, usr_p = build_limitation_judge_prompts(filename, claim, source_quote)
    raw = llm.complete(
        system_prompt=sys_p,
        user_prompt=usr_p,
        model=config.fast_model,
        temperature=0.0,
        max_tokens=16,
    ).strip().lower()
    for verdict in ("supported", "contradicted", "unclear"):
        if verdict in raw:
            return verdict
    return "unclear"


_METRIC_WORD_RE = re.compile(
    r"\b(bleu|accuracy|f1|em|rouge(?:-[12l])?|perplexity|auc|precision|recall|wer|cer)\b",
    re.IGNORECASE,
)
_METRIC_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")


def detect_results_conflicts_in_paper(paper: PaperRecord) -> list[dict[str, Any]]:
    """General heuristic conflict check across a paper's pages & tables.

    Scans sentences/rows for standard evaluation metrics paired with numeric values.
    Because a general heuristic cannot know whether two numbers come from different splits
    or baselines, any multi-value metric is flagged as 'possible conflicts, may be incomplete'.
    """
    metric_pages: dict[str, dict[str, set[int]]] = {}

    for pno, pg in sorted(paper.pages.items()):
        for line in pg.cleaned_text.splitlines():
            m_metric = _METRIC_WORD_RE.search(line)
            if not m_metric:
                continue
            metric = m_metric.group(1).lower()
            nums = _METRIC_NUM_RE.findall(line)
            for n in nums:
                # Filter out obvious years or tiny section indices
                if len(n) == 4 and n.startswith(("19", "20")):
                    continue
                if "." not in n and int(n) <= 10:
                    continue
                metric_pages.setdefault(metric, {}).setdefault(n, set()).add(pno)

    conflicts: list[dict[str, Any]] = []
    for metric, val_map in sorted(metric_pages.items()):
        if len(val_map) >= 2:
            summary_parts = [
                f"{val} ([{paper.filename}, {', '.join(f'p. {p}' for p in sorted(pages))}])"
                for val, pages in sorted(val_map.items())[:5]
            ]
            conflicts.append({
                "metric": metric.upper(),
                "values": {v: sorted(ps) for v, ps in val_map.items()},
                "note": f"possible conflicts, may be incomplete — {metric.upper()} values: {', '.join(summary_parts)}",
            })
    return conflicts


def retrieve_for_column(
    paper: PaperRecord,
    column: str,
    retriever: HybridRetriever,
    max_tokens: int = 1200,
) -> list[RetrievedPassage]:
    """Retrieve section-targeted + hybrid passages for a (paper, column) within token budget."""
    col_low = column.strip().lower()
    hints = _SECTION_HINTS.get(col_low)

    selected: list[RetrievedPassage] = []
    seen_ids: set[str] = set()
    used_tokens = 0

    def _add(p: RetrievedPassage) -> None:
        nonlocal used_tokens
        if p.chunk_id in seen_ids:
            return
        t = estimate_tokens(p.text)
        if selected and used_tokens + t > max_tokens:
            return
        seen_ids.add(p.chunk_id)
        selected.append(p)
        used_tokens += t

    if hints:
        # 1. Section-matched chunks first (e.g. Abstract/Intro for Problem, Results/Tables for Results)
        for ch in paper.chunks.values():
            sec_low = ch.section_name.lower()
            txt_head = ch.text[:200].lower()
            if any(h in sec_low or h in txt_head for h in hints):
                _add(_chunk_to_passage(ch, score=1.0))
        # Special case: for Problem, also include page 1-2 chunks if Abstract wasn't explicitly named
        if col_low == "problem" and len(selected) < 2:
            for ch in paper.chunks.values():
                if ch.page_start <= 2:
                    _add(_chunk_to_passage(ch, score=0.9))

    # 2. Supplement with hybrid ChromaDB + BM25 hits
    for q in (column, f"{column} {paper.title}"):
        for hit in retriever.search(query=q, top_k=3, paper_id=paper.paper_id):
            _add(hit)

    return selected


def run_comparison(
    papers: list[PaperRecord],
    columns: list[str],
    retriever: HybridRetriever,
    llm: GroqClient,
    config: AppConfig,
    use_cache: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ComparisonResult:
    """Build a grounded evidence table for 2–5 papers, retrieving per paper and per column."""
    if len(papers) < 2 or len(papers) > config.max_papers_per_compare:
        raise AppError(
            ErrorClass.INSUFFICIENT_SOURCE_INFORMATION,
            "invalid_paper_count",
            f"Comparison requires 2 to {config.max_papers_per_compare} papers (got {len(papers)}).",
        )

    clean_cols = [c.strip() for c in columns if c.strip()]
    if not clean_cols:
        clean_cols = list(DEFAULT_COLUMNS)

    cache_key = build_comparison_cache_key(papers, clean_cols, config.main_model, PROMPT_VERSION)
    if use_cache:
        cached = _load_cached_comparison(config.cache_dir, cache_key)
        if cached is not None:
            return cached

    # Stay well within Groq's 8,000 TPM limit for openai/gpt-oss-120b:
    # batch at most 3 columns per request (~3,000-3,800 input tokens + output <= 8,000)
    col_batch_size = 3
    per_col_budget = 950

    cells: dict[str, dict[str, ComparisonCell]] = {}

    for p_idx, paper in enumerate(papers):
        passages_by_col: dict[str, list[RetrievedPassage]] = {}
        payload_by_col: dict[str, list[dict[str, Any]]] = {}

        for col in clean_cols:
            col_budget = 1200 if col.lower() == "results" else per_col_budget
            merged = retrieve_for_column(paper, col, retriever, max_tokens=col_budget)
            passages_by_col[col] = merged
            payload_by_col[col] = [
                {"page": h.page, "section": h.section_name, "text": h.text}
                for h in merged
            ]

        parsed: dict[str, Any] = {}
        col_batches = [
            clean_cols[i : i + col_batch_size]
            for i in range(0, len(clean_cols), col_batch_size)
        ]
        for b_idx, batch_cols in enumerate(col_batches):
            batch_payload = {c: payload_by_col[c] for c in batch_cols}
            sys_p, usr_p = build_comparison_prompts(paper.filename, batch_cols, batch_payload)
            raw_resp = llm.complete(
                system_prompt=sys_p,
                user_prompt=usr_p,
                model=config.main_model,
                temperature=config.temperature_factual,
                max_tokens=1500,
            )
            parsed.update(_parse_json_cells(raw_resp))
            if b_idx < len(col_batches) - 1 or p_idx < len(papers) - 1:
                pace = max(config.section_pace_seconds, llm.recommended_pace_delay(min_tokens_needed=4000))
                if pace > 0:
                    sleep_fn(pace)

        paper_row: dict[str, ComparisonCell] = {}
        for col in clean_cols:
            raw_cell = parsed.get(col) if isinstance(parsed.get(col), dict) else {}
            val = str(raw_cell.get("value") or "Not found").strip()
            conflict = bool(raw_cell.get("conflict", False))
            source_quote = str(raw_cell.get("source_quote") or "").strip()
            future_work = str(raw_cell.get("future_work") or "").strip()
            limitation_judge = ""
            conflict_note = ""
            cited_pages = [
                int(p) for p in raw_cell.get("cited_pages", []) if isinstance(p, (int, float, str)) and str(p).isdigit()
            ]
            col_passages = passages_by_col[col]

            # Second-model judge for Limitations claims (future_work is kept separate and never discarded)
            if col.lower() == "limitations" and val != "Not found" and not val.lower().startswith("not explicitly stated"):
                limitation_judge = judge_limitation_support(paper.filename, val, source_quote, llm, config)
                if limitation_judge != "supported":
                    val = "Not explicitly stated"

            # General heuristic conflict check (kept separate for user review; does not set model conflict flag)
            if col.lower() == "results":
                det_conflicts = detect_results_conflicts_in_paper(paper)
                if det_conflicts:
                    conflict_note = "; ".join(dc["note"] for dc in det_conflicts[:2])
                elif conflict:
                    conflict_note = "Model flagged conflicting values in this paper."

            if val.lower().startswith("not found"):
                val = "Not found"
                check_status = "automatically checked"
            else:
                chk = verify_cited_pages(val, col_passages, papers=[paper])
                check_status = "automatically checked" if chk.all_claims_supported else "unverified"
                if not cited_pages and chk.cited_pages:
                    cited_pages = chk.cited_pages

            paper_row[col] = ComparisonCell(
                paper_id=paper.paper_id,
                filename=paper.filename,
                column=col,
                value=val,
                cited_pages=sorted(set(cited_pages)),
                conflict=conflict,
                check_status=check_status,
                source_quote=source_quote,
                future_work=future_work,
                limitation_judge=limitation_judge,
                conflict_note=conflict_note,
                supporting_passages=[
                    {
                        "filename": h.filename,
                        "page": h.page,
                        "section": h.section_name,
                        "text": h.text,
                    }
                    for h in col_passages
                ],
            )
        cells[paper.filename] = paper_row

    result = ComparisonResult(
        columns=clean_cols,
        paper_ids=[p.paper_id for p in papers],
        filenames=[p.filename for p in papers],
        cells=cells,
        from_cache=False,
    )
    if use_cache:
        _save_cached_comparison(config.cache_dir, cache_key, result)
    return result
