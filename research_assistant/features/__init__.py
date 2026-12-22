"""Application features package."""

from features.comparator import (
    DEFAULT_COLUMNS,
    ComparisonCell,
    ComparisonResult,
    build_comparison_cache_key,
    run_comparison,
)
from features.qa import QACitationCheck, stream_rag_answer, verify_cited_pages
from features.summarizer import (
    SummaryResult,
    load_cached_summary,
    save_cached_summary,
    stream_structured_summary,
)

__all__ = [
    "DEFAULT_COLUMNS",
    "ComparisonCell",
    "ComparisonResult",
    "QACitationCheck",
    "SummaryResult",
    "build_comparison_cache_key",
    "load_cached_summary",
    "run_comparison",
    "save_cached_summary",
    "stream_rag_answer",
    "stream_structured_summary",
    "verify_cited_pages",
]
