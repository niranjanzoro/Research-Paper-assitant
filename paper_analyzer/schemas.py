"""Pydantic v2 schemas, SCHEMA_REGISTRY, and schema_fingerprint()."""

from __future__ import annotations

import hashlib
import json
import logging
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

SCHEMA_REGISTRY: dict[str, str] = {
    "map": "1.0.0",
    "metadata": "1.0.0",
    "reduce": "1.0.0",
    "methodology": "1.0.0",
    "quality": "1.0.0",
    "gaps": "1.0.0",
    "comparison": "1.0.0",
    "qa": "1.0.0",
    "cross_paper": "1.0.0",
    "draft": "1.0.0",
}


def schema_fingerprint(registry: Optional[dict[str, str]] = None) -> str:
    """Return SHA-256 hex digest of the sorted SCHEMA_REGISTRY."""
    reg = registry if registry is not None else SCHEMA_REGISTRY
    canonical = json.dumps(reg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VerificationStatus(str, Enum):
    """Exactly five evidence verification statuses."""

    EXACT_VERIFIED = "exact_verified"
    NORMALIZED_VERIFIED = "normalized_verified"
    FUZZY_PARTIAL = "fuzzy_partial"
    PAGE_MISMATCH = "page_mismatch"
    UNVERIFIED = "unverified"


class AmbiguityFlag(str, Enum):
    """Ambiguity classification separate from VerificationStatus."""

    NONE = "none"
    REPEATED = "repeated"
    GENERIC = "generic"
    REPEATED_AND_GENERIC = "repeated_and_generic"


ItemKind = Literal[
    "supported",
    "not_stated",
    "unsupported",
    "assessment",
    "ai_interpretation",
]


class EvidenceRef(BaseModel):
    """Evidence citation from a paper chunk/page.

    The LLM provides only {paper_id, chunk_id, page, quote}. Any LLM-supplied
    verification_status or ambiguity is stripped on input and assigned solely
    by verify.py.
    """

    paper_id: str
    chunk_id: str
    page: int
    quote: str
    verification_status: Optional[VerificationStatus] = None
    ambiguity: AmbiguityFlag = AmbiguityFlag.NONE
    ambiguity_locations: list[dict[str, Any]] = Field(default_factory=list)
    rejection_reason: Optional[str] = None
    found_pages: list[int] = Field(default_factory=list)
    fuzzy_score: Optional[float] = None
    matched_span: Optional[str] = None
    page_outside_chunk: bool = False
    llm_supplied_status_stripped: bool = False
    claim_id: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _strip_llm_verification_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            had_status = (
                "verification_status" in data and data["verification_status"] is not None
            ) or ("ambiguity" in data and data["ambiguity"] not in (None, "none"))
            if had_status and not data.get("_app_verified"):
                cleaned = dict(data)
                cleaned["verification_status"] = None
                cleaned["ambiguity"] = AmbiguityFlag.NONE
                cleaned["ambiguity_locations"] = []
                cleaned["llm_supplied_status_stripped"] = True
                return cleaned
        return data


class LLMOutputBase(BaseModel):
    """Base model for all schema-bound LLM outputs."""

    schema_version: str = ""


def stamp_schema_version(
    model_obj: LLMOutputBase,
    schema_key: str,
    log: Optional[logging.Logger] = None,
) -> LLMOutputBase:
    """Stamp the authoritative schema_version from SCHEMA_REGISTRY onto an output."""
    expected = SCHEMA_REGISTRY[schema_key]
    active_logger = log or logger
    if model_obj.schema_version and model_obj.schema_version != expected:
        active_logger.warning(
            "LLM emitted unexpected schema_version=%r for %s; overwriting with %r",
            model_obj.schema_version,
            schema_key,
            expected,
        )
    model_obj.schema_version = expected
    return model_obj


# --- MAP ---


class KeyPoint(BaseModel):
    claim: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class NamedEvidenceItem(BaseModel):
    name: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class DatasetItem(BaseModel):
    name: str
    version: Optional[str] = None
    split: Optional[str] = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class MetricNumberItem(BaseModel):
    metric: str
    value_as_written: str
    unit: Optional[str] = None
    context: Optional[str] = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class EquationItem(BaseModel):
    reference: str
    description: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"


class TextEvidenceItem(BaseModel):
    text: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class MapOutput(LLMOutputBase):
    section_name: str = ""
    key_points: list[KeyPoint] = Field(default_factory=list, max_length=8)
    methods_mentioned: list[NamedEvidenceItem] = Field(default_factory=list)
    datasets_or_benchmarks: list[DatasetItem] = Field(default_factory=list)
    baselines: list[NamedEvidenceItem] = Field(default_factory=list)
    metrics_and_numbers: list[MetricNumberItem] = Field(default_factory=list)
    equations: list[EquationItem] = Field(default_factory=list)
    limitations_or_caveats: list[TextEvidenceItem] = Field(default_factory=list)
    author_stated_gaps: list[TextEvidenceItem] = Field(default_factory=list)


# --- METADATA ---


class MetadataFieldLLM(BaseModel):
    value: Optional[Any] = None
    source_hint: Optional[str] = None


class MetadataOutput(LLMOutputBase):
    title: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    authors: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    year: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    abstract: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    doi: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    arxiv_id: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    venue: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)
    keywords: MetadataFieldLLM = Field(default_factory=MetadataFieldLLM)


# --- REDUCE ---


class ReduceApproach(BaseModel):
    text: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class ReduceMethodology(BaseModel):
    approach: ReduceApproach
    datasets: list[NamedEvidenceItem] = Field(default_factory=list)
    baselines: list[NamedEvidenceItem] = Field(default_factory=list)


class FindingItem(BaseModel):
    finding: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class CriticalAssessment(BaseModel):
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    reproducibility_concerns: list[str] = Field(default_factory=list)
    kind: Literal["assessment"] = "assessment"


class ReduceOutput(LLMOutputBase):
    title: str = "Not stated in paper"
    one_sentence_summary: str = ""
    eli5_summary: str = ""
    problem_statement: str = ""
    contributions: list[KeyPoint] = Field(default_factory=list)
    methodology: ReduceMethodology
    results: list[FindingItem] = Field(default_factory=list)
    author_stated_limitations: list[TextEvidenceItem] = Field(default_factory=list)
    critical_assessment: CriticalAssessment = Field(default_factory=CriticalAssessment)
    suggested_followups: list[str] = Field(default_factory=list)


# --- METHODOLOGY ---


class MethodologyStep(BaseModel):
    order: int
    title: str
    explanation: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class AlgorithmItem(BaseModel):
    name: str
    description: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class ParameterItem(BaseModel):
    name: str
    value: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"
    claim_id: Optional[str] = None


class MethodologyEquation(BaseModel):
    reference: str
    page: int
    text_as_extracted: str
    plain_explanation: str
    extraction_reliable: bool = True


class MethodologyOutput(LLMOutputBase):
    mode: Literal["expert", "beginner"] = "expert"
    overview: str = ""
    steps: list[MethodologyStep] = Field(default_factory=list)
    inputs: str = "Not stated in paper"
    outputs: str = "Not stated in paper"
    algorithms: list[AlgorithmItem] = Field(default_factory=list)
    parameters: list[ParameterItem] = Field(default_factory=list)
    training_procedure: str = "Not stated in paper"
    validation_procedure: str = "Not stated in paper"
    testing_procedure: str = "Not stated in paper"
    equations: list[MethodologyEquation] = Field(default_factory=list)


# --- QUALITY ---


class QualityDimension(BaseModel):
    name: Literal[
        "novelty",
        "methodology",
        "experimental_design",
        "results",
        "reproducibility",
        "limitations",
    ]
    score_1_to_5: int = Field(ge=1, le=5)
    confidence: Literal["high", "medium", "low"]
    justification: str
    supporting_evidence: list[EvidenceRef] = Field(default_factory=list)
    author_claims: list[str] = Field(default_factory=list)
    ai_assessment: str = ""


class QualityOutput(LLMOutputBase):
    disclaimer: str = "These ratings are AI assessments, not actual peer-review decisions."
    novelty_note: str = (
        "Global novelty cannot be established from the supplied material alone "
        "without an external literature corpus."
    )
    dimensions: list[QualityDimension] = Field(default_factory=list)
    overall_comment: str = ""


# --- GAPS ---


class InferredGap(BaseModel):
    text: str
    category: Literal[
        "methodological_weakness",
        "missing_experiment",
        "underexplored_dataset",
        "unanswered_question",
    ]
    gap_type: Literal["potential_gap", "demonstrated_limitation"]
    reasoning: str
    confidence: Literal["high", "medium", "low"]
    missing_information: str
    supporting_evidence: list[EvidenceRef] = Field(default_factory=list)
    label: Literal["AI-inferred"] = "AI-inferred"


class FutureDirection(BaseModel):
    text: str
    basis: str
    label: str = "AI-inferred"


class GapsOutput(LLMOutputBase):
    author_stated_gaps: list[TextEvidenceItem] = Field(default_factory=list)
    ai_inferred_gaps: list[InferredGap] = Field(default_factory=list)
    future_directions: list[FutureDirection] = Field(default_factory=list)


# --- COMPARISON ---


class ComparisonCell(BaseModel):
    paper_id: str
    value: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"


class ComparisonRow(BaseModel):
    dimension: str
    cells: list[ComparisonCell] = Field(default_factory=list)


class NumericValueEntry(BaseModel):
    paper_id: str
    value_as_written: str
    unit: Optional[str] = None
    evidence: list[EvidenceRef] = Field(default_factory=list)


class NumericComparisonItem(BaseModel):
    metric: str
    dataset: Optional[str] = None
    dataset_version: Optional[str] = None
    split: Optional[str] = None
    protocol: Optional[str] = None
    metric_definition: Optional[str] = None
    task: Optional[str] = None
    conditions: Optional[str] = None
    units: Optional[str] = None
    implementation_settings: Optional[str] = None
    values: list[NumericValueEntry] = Field(default_factory=list)
    comparable: Optional[bool] = None
    comparability_reason: Optional[str] = None


class ComparisonOutput(LLMOutputBase):
    papers: list[str] = Field(default_factory=list)
    table: list[ComparisonRow] = Field(default_factory=list)
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    numeric_comparisons: list[NumericComparisonItem] = Field(default_factory=list)


# --- QA ---


class QAOutput(LLMOutputBase):
    answer: str
    citations: list[EvidenceRef] = Field(default_factory=list)
    explicit_content: list[str] = Field(default_factory=list)
    ai_interpretation: list[str] = Field(default_factory=list)
    evidence_sufficient: bool = True


# --- PHASE 2: CROSS-PAPER INTELLIGENCE & DRAFTS ---


class CrossPaperFinding(BaseModel):
    topic: str
    paper_ids: list[str] = Field(default_factory=list)
    summary: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    kind: ItemKind = "supported"


class ContradictionItem(BaseModel):
    topic: str
    paper_a: str
    paper_b: str
    claim_a: str
    claim_b: str
    classification: Literal["contradiction", "differing_setups"] = "differing_setups"
    reason: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list)


class CrossPaperOutput(LLMOutputBase):
    papers: list[str] = Field(default_factory=list)
    common_methodologies: list[CrossPaperFinding] = Field(default_factory=list)
    shared_datasets: list[CrossPaperFinding] = Field(default_factory=list)
    topic_clusters: list[CrossPaperFinding] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list)
    contradictions: list[ContradictionItem] = Field(default_factory=list)
    small_collection_caveat: str = (
        "Findings reflect only this small uploaded collection (2-5 papers) and are not field-wide generalizations."
    )


class DraftSentence(BaseModel):
    sentence: str
    label: Literal["evidence_grounded", "AI-inferred"] = "evidence_grounded"
    evidence: list[EvidenceRef] = Field(default_factory=list)


class DraftGenerationOutput(LLMOutputBase):
    draft_type: Literal["problem_statement", "literature_review"] = "literature_review"
    title: str = ""
    sentences: list[DraftSentence] = Field(default_factory=list)
    small_collection_caveat: str = (
        "This draft is based solely on the uploaded paper collection and is not a comprehensive field-wide literature review."
    )


def get_schema_model_map() -> dict[str, type[LLMOutputBase]]:
    """Return mapping of SCHEMA_REGISTRY keys to their Pydantic model classes."""
    return {
        "map": MapOutput,
        "metadata": MetadataOutput,
        "reduce": ReduceOutput,
        "methodology": MethodologyOutput,
        "quality": QualityOutput,
        "gaps": GapsOutput,
        "comparison": ComparisonOutput,
        "qa": QAOutput,
        "cross_paper": CrossPaperOutput,
        "draft": DraftGenerationOutput,
    }
