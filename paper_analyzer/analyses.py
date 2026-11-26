"""Structured analytical stages: methodology, quality, research gaps, comparison."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from paper_analyzer.comparison_checks import apply_comparability_checks
from paper_analyzer.prompts import (
    build_comparison_prompt,
    build_gaps_prompt,
    build_methodology_prompt,
    build_quality_prompt,
)
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.schemas import (
    ComparisonOutput,
    GapsOutput,
    MethodologyOutput,
    QualityOutput,
    ReduceOutput,
)
from paper_analyzer.verify import verify_all_evidence

T = TypeVar("T", bound=BaseModel)


def run_methodology_analysis(
    paper_id: str,
    mode: str,
    reduce_out: ReduceOutput,
    selected_chunks: list[dict[str, Any]],
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[MethodologyOutput], str], MethodologyOutput],
) -> MethodologyOutput:
    """Run methodology explanation in 'expert' or 'beginner' mode with verification."""
    clean_mode = "beginner" if mode == "beginner" else "expert"
    sys_p, usr_p = build_methodology_prompt(
        paper_id, clean_mode, reduce_out.model_dump(), selected_chunks
    )
    raw = llm_call(sys_p, usr_p, MethodologyOutput, "methodology")
    raw = raw.model_copy(update={"mode": clean_mode})
    # Enforce unreliable equation guard
    safe_eqs = []
    for eq in raw.equations:
        if not eq.extraction_reliable:
            safe_eqs.append(
                eq.model_copy(
                    update={
                        "plain_explanation": "Equation extraction was flagged unreliable; cannot provide a reliable interpretation."
                    }
                )
            )
        else:
            safe_eqs.append(eq)
    raw = raw.model_copy(update={"equations": safe_eqs})
    return verify_all_evidence(raw, registry)


def run_quality_analysis(
    paper_id: str,
    reduce_out: ReduceOutput,
    selected_chunks: list[dict[str, Any]],
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[QualityOutput], str], QualityOutput],
) -> QualityOutput:
    """Run 6-dimension quality assessment with mandatory AI disclaimer and novelty note."""
    sys_p, usr_p = build_quality_prompt(
        paper_id, reduce_out.model_dump(), selected_chunks
    )
    raw = llm_call(sys_p, usr_p, QualityOutput, "quality")
    raw = raw.model_copy(
        update={
            "disclaimer": "These ratings are AI assessments, not actual peer-review decisions.",
            "novelty_note": (
                "Global novelty cannot be established from the supplied material alone "
                "without an external literature corpus."
            ),
        }
    )
    return verify_all_evidence(raw, registry)


def run_gaps_analysis(
    paper_id: str,
    reduce_out: ReduceOutput,
    selected_chunks: list[dict[str, Any]],
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[GapsOutput], str], GapsOutput],
) -> GapsOutput:
    """Run research gaps analysis keeping author-stated and AI-inferred gaps separate."""
    sys_p, usr_p = build_gaps_prompt(
        paper_id, reduce_out.model_dump(), selected_chunks
    )
    raw = llm_call(sys_p, usr_p, GapsOutput, "gaps")
    return verify_all_evidence(raw, registry)


def run_comparison_analysis(
    paper_summaries: list[dict[str, Any]],
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[ComparisonOutput], str], ComparisonOutput],
) -> ComparisonOutput:
    """Run multi-paper comparison followed by deterministic numerical comparability checks."""
    sys_p, usr_p = build_comparison_prompt(paper_summaries)
    raw = llm_call(sys_p, usr_p, ComparisonOutput, "comparison")
    verified = verify_all_evidence(raw, registry)
    return apply_comparability_checks(verified)
