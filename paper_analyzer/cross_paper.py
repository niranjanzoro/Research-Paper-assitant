"""Phase 2: Cross-paper intelligence (P2-4) and grounded draft generation (P2-5)."""

from __future__ import annotations

import json
from typing import Any, Callable

from paper_analyzer.comparison_checks import check_numeric_item_comparability
from paper_analyzer.prompts import SAFETY_PREAMBLE, wrap_document_data
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.schemas import (
    ComparisonOutput,
    CrossPaperOutput,
    DraftGenerationOutput,
)
from paper_analyzer.verify import verify_all_evidence


def run_cross_paper_intelligence(
    paper_summaries: list[dict[str, Any]],
    comparison: ComparisonOutput,
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[CrossPaperOutput], str], CrossPaperOutput],
) -> CrossPaperOutput:
    """Analyze 2-5 papers for common methods, datasets, clusters, trends, and contradictions."""
    sys_p = (
        f"{SAFETY_PREAMBLE}\n\n"
        "Synthesize cross-paper intelligence across the 2-5 supplied papers. "
        "Return JSON with keys: papers, common_methodologies ([{topic, paper_ids, summary, evidence}]), "
        "shared_datasets ([{topic, paper_ids, summary, evidence}]), "
        "topic_clusters ([{topic, paper_ids, summary, evidence}]), "
        "trends (list of strings), "
        "contradictions ([{topic, paper_a, paper_b, claim_a, claim_b, classification, reason, evidence}])."
    )
    usr_p = wrap_document_data(json.dumps(paper_summaries, ensure_ascii=False))
    raw = llm_call(sys_p, usr_p, CrossPaperOutput, "cross_paper")
    verified: CrossPaperOutput = verify_all_evidence(raw, registry)

    # Enforce deterministic comparability check on contradictions:
    # "contradiction" requires comparable settings in comparison_checks; otherwise "differing_setups"
    has_comparable_numeric = any(
        check_numeric_item_comparability(nc).comparable is True
        for nc in comparison.numeric_comparisons
    )
    updated_contradictions = []
    for c in verified.contradictions:
        if c.classification == "contradiction" and not has_comparable_numeric:
            updated_contradictions.append(
                c.model_copy(
                    update={
                        "classification": "differing_setups",
                        "reason": f"Differing setups (no comparable numeric setup verified): {c.reason}",
                    }
                )
            )
        else:
            updated_contradictions.append(c)

    return verified.model_copy(
        update={
            "contradictions": updated_contradictions,
            "small_collection_caveat": (
                "Findings reflect only this small uploaded collection (2-5 papers) "
                "and are not field-wide generalizations."
            ),
        }
    )


def generate_research_draft(
    draft_type: str,
    paper_summaries: list[dict[str, Any]],
    registry: SourceRegistry,
    llm_call: Callable[[str, str, type[DraftGenerationOutput], str], DraftGenerationOutput],
) -> DraftGenerationOutput:
    """Generate a research problem statement or literature review draft with per-sentence citations."""
    clean_type = "problem_statement" if draft_type == "problem_statement" else "literature_review"
    sys_p = (
        f"{SAFETY_PREAMBLE}\n\n"
        f"Generate a {clean_type} draft based strictly on the supplied papers. "
        "Every sentence MUST be in sentences ([{sentence, label, evidence}]) where label is "
        "'evidence_grounded' (with EvidenceRefs) or 'AI-inferred' (for synthesized/speculative sentences). "
        "Return JSON with keys: draft_type, title, sentences."
    )
    usr_p = wrap_document_data(json.dumps(paper_summaries, ensure_ascii=False))
    raw = llm_call(sys_p, usr_p, DraftGenerationOutput, "draft")
    verified: DraftGenerationOutput = verify_all_evidence(raw, registry)

    # Ensure sentences without evidence are labeled AI-inferred
    fixed_sentences = []
    for s in verified.sentences:
        if not s.evidence and s.label != "AI-inferred":
            fixed_sentences.append(s.model_copy(update={"label": "AI-inferred"}))
        else:
            fixed_sentences.append(s)

    return verified.model_copy(
        update={
            "draft_type": clean_type,
            "sentences": fixed_sentences,
            "small_collection_caveat": (
                "This draft is based solely on the uploaded paper collection and is not a "
                "comprehensive field-wide literature review."
            ),
        }
    )
