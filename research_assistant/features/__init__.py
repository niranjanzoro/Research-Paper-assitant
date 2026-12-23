"""Application features package."""

from features.arxiv_search import (
    ArxivPaper,
    ArxivSearchResult,
    build_arxiv_search_query,
    fetch_arxiv_metadata_by_id,
    search_arxiv,
    suggest_arxiv_query,
)
from features.comparator import (
    DEFAULT_COLUMNS,
    ComparisonCell,
    ComparisonResult,
    build_comparison_cache_key,
    run_comparison,
)
from features.exporter import (
    BibtexExportResult,
    escape_bibtex,
    export_bibtex,
    export_bibtex_with_warnings,
    export_comparison_csv,
    export_markdown,
    sanitize_csv_cell,
)
from features.lit_review import (
    LitReviewResult,
    build_lit_review_cache_key,
    stream_lit_review,
)
from features.qa import QACitationCheck, stream_rag_answer, verify_cited_pages
from features.summarizer import (
    SummaryResult,
    load_cached_summary,
    save_cached_summary,
    stream_structured_summary,
)

__all__ = [
    "ArxivPaper",
    "ArxivSearchResult",
    "BibtexExportResult",
    "DEFAULT_COLUMNS",
    "ComparisonCell",
    "ComparisonResult",
    "LitReviewResult",
    "QACitationCheck",
    "SummaryResult",
    "build_arxiv_search_query",
    "fetch_arxiv_metadata_by_id",
    "build_comparison_cache_key",
    "build_lit_review_cache_key",
    "escape_bibtex",
    "export_bibtex",
    "export_bibtex_with_warnings",
    "export_comparison_csv",
    "export_markdown",
    "load_cached_summary",
    "run_comparison",
    "sanitize_csv_cell",
    "save_cached_summary",
    "search_arxiv",
    "stream_lit_review",
    "stream_rag_answer",
    "stream_structured_summary",
    "suggest_arxiv_query",
    "verify_cited_pages",
]
