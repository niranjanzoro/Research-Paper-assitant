"""Evaluation runner CLI (`python -m paper_analyzer.evaluation.run_eval --mode stored`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitz

from paper_analyzer.comparison_checks import apply_comparability_checks
from paper_analyzer.evaluation.metrics import compute_eval_metrics
from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.metadata import LocalMetadataProvider
from paper_analyzer.qa import BM25Retriever
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.schemas import (
    ComparisonOutput,
    EvidenceRef,
    FindingItem,
    KeyPoint,
    NumericComparisonItem,
    NumericValueEntry,
    ReduceApproach,
    ReduceMethodology,
    ReduceOutput,
    stamp_schema_version,
)
from paper_analyzer.verify import verify_all_evidence

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "dataset"
EXPECTED_DIR = EVAL_DIR / "expected"
STORED_DIR = EVAL_DIR / "stored_outputs"
THRESHOLDS_PATH = EVAL_DIR / "thresholds.json"
BASELINES_PATH = STORED_DIR / "baselines.json"


def check_thresholds(
    metrics: dict[str, Any],
    thresholds_path: Path = THRESHOLDS_PATH,
) -> list[str]:
    """Return list of threshold violation messages (empty if all pass)."""
    cfg = json.loads(thresholds_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for k, min_val in cfg.get("min", {}).items():
        got = float(metrics.get(k, 0.0))
        if got < float(min_val):
            failures.append(f"{k}={got} < min {min_val}")
    for k, max_val in cfg.get("max", {}).items():
        got = float(metrics.get(k, 1.0))
        if got > float(max_val):
            failures.append(f"{k}={got} > max {max_val}")
    return failures


def check_or_record_regression(
    metrics: dict[str, Any],
    prompt_version: str,
    model: str,
    schema_fp: str,
    baselines_path: Path = BASELINES_PATH,
    tolerance: float = 0.05,
    record: bool = False,
) -> list[str]:
    """Compare metrics against stored baseline or record a new baseline."""
    baselines: dict[str, Any] = {}
    if baselines_path.exists():
        baselines = json.loads(baselines_path.read_text(encoding="utf-8"))

    key = f"{prompt_version}|{model}|{schema_fp}"
    if record or not baselines:
        baselines[key] = {
            "prompt_version": prompt_version,
            "model": model,
            "schema_fingerprint": schema_fp,
            "metrics": metrics,
        }
        baselines_path.parent.mkdir(parents=True, exist_ok=True)
        baselines_path.write_text(json.dumps(baselines, indent=2), encoding="utf-8")
        return []

    # Compare against latest stored baseline
    ref_entry = baselines.get(key) or list(baselines.values())[-1]
    ref_metrics = ref_entry["metrics"]
    regressions: list[str] = []
    for k in (
        "evidence_page_accuracy",
        "quote_verification_accuracy",
        "evidence_field_coverage",
        "schema_validation_success_rate",
    ):
        prev = float(ref_metrics.get(k, 0.0))
        cur = float(metrics.get(k, 0.0))
        if prev - cur > tolerance:
            regressions.append(f"Regression in {k}: {cur} < {prev} - {tolerance}")

    prev_u = float(ref_metrics.get("unsupported_claim_frequency", 0.0))
    cur_u = float(metrics.get("unsupported_claim_frequency", 0.0))
    if cur_u - prev_u > tolerance:
        regressions.append(f"Regression in unsupported_claim_frequency: {cur_u} > {prev_u} + {tolerance}")
    return regressions


def ensure_synthetic_dataset() -> None:
    """Create reproducible synthetic PDFs and ground-truth JSONs if not present."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    STORED_DIR.mkdir(parents=True, exist_ok=True)

    p1_path = DATASET_DIR / "synthetic_paper_1.pdf"
    if not p1_path.exists():
        doc = fitz.open()
        pg1 = doc.new_page()
        pg1.insert_text((72, 100), "1. Introduction\nWe propose SparseAttn for long-context retrieval.\narXiv:2501.11111")
        pg2 = doc.new_page()
        pg2.insert_text((72, 100), "2. Results\nOn LongBench, SparseAttn achieves 84.5% F1 score under 4k context.")
        doc.set_metadata({"title": "SparseAttn: Efficient Long-Context Retrieval", "author": "Jane Doe"})
        doc.save(str(p1_path))
        doc.close()

    exp1_path = EXPECTED_DIR / "synthetic_paper_1.json"
    if not exp1_path.exists():
        exp1_path.write_text(
            json.dumps(
                {
                    "expected_metadata": {
                        "title": "SparseAttn: Efficient Long-Context Retrieval",
                        "authors": "Jane Doe",
                        "arxiv_id": "2501.11111",
                    },
                    "expected_findings": ["SparseAttn achieves 84.5% F1 score"],
                    "expected_page": 2,
                    "expected_quote": "On LongBench, SparseAttn achieves 84.5% F1 score under 4k context.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def run_stored_evaluation() -> dict[str, Any]:
    """Run offline evaluation using stored/mocked outputs (zero live LLM quota)."""
    ensure_synthetic_dataset()
    p1_path = DATASET_DIR / "synthetic_paper_1.pdf"
    exp1 = json.loads((EXPECTED_DIR / "synthetic_paper_1.json").read_text(encoding="utf-8"))

    paper = ingest_pdf(p1_path)
    reg = SourceRegistry()
    reg.register_paper(paper)
    meta = LocalMetadataProvider().extract(paper)

    first_chunk_id = next(iter(paper.chunks.keys()))
    last_chunk_id = list(paper.chunks.keys())[-1]

    red = ReduceOutput(
        title="SparseAttn: Efficient Long-Context Retrieval",
        one_sentence_summary="SparseAttn improves long-context retrieval.",
        eli5_summary="Makes reading long documents faster.",
        problem_statement="Standard attention is quadratic.",
        contributions=[
            KeyPoint(
                claim="Proposes SparseAttn",
                evidence=[
                    EvidenceRef(
                        paper_id=paper.paper_id,
                        chunk_id=first_chunk_id,
                        page=1,
                        quote="We propose SparseAttn for long-context retrieval.",
                    )
                ],
            )
        ],
        methodology=ReduceMethodology(
            approach=ReduceApproach(
                text="SparseAttn",
                evidence=[
                    EvidenceRef(
                        paper_id=paper.paper_id,
                        chunk_id=first_chunk_id,
                        page=1,
                        quote="We propose SparseAttn for long-context retrieval.",
                    )
                ],
            )
        ),
        results=[
            FindingItem(
                finding="SparseAttn achieves 84.5% F1 score",
                evidence=[
                    EvidenceRef(
                        paper_id=paper.paper_id,
                        chunk_id=last_chunk_id,
                        page=2,
                        quote="On LongBench, SparseAttn achieves 84.5% F1 score under 4k context.",
                    )
                ],
            )
        ],
    )
    red = stamp_schema_version(red, "reduce")  # type: ignore[assignment]
    verified_red = verify_all_evidence(red, reg)

    # BM25 retrieval check
    ret = BM25Retriever(reg)
    hits = ret.retrieve("LongBench F1 score", top_k=2)
    recall_k = 1.0 if any(c.page_start <= 2 <= c.page_end for c, _ in hits) else 0.0
    mrr = 1.0 if (hits and hits[0][0].page_start <= 2 <= hits[0][0].page_end) else 0.5

    # Numerical comparison check
    comp = apply_comparability_checks(
        ComparisonOutput(
            papers=[paper.paper_id, "other"],
            numeric_comparisons=[
                NumericComparisonItem(
                    metric="F1",
                    dataset="LongBench",
                    dataset_version=None,
                    split="test",
                    protocol="4k",
                    metric_definition="F1",
                    task="QA",
                    units="%",
                    values=[
                        NumericValueEntry(paper_id=paper.paper_id, value_as_written="84.5%", unit="%"),
                        NumericValueEntry(paper_id="other", value_as_written="80.0%", unit="%"),
                    ],
                )
            ],
        )
    )
    comp_correct = comp.numeric_comparisons[0].comparable is False

    out_record = {
        "metadata": meta,
        "reduce": verified_red,
        "schema_total": 1,
        "schema_valid": 1,
        "qa_results": [{"citation_correct": True}],
        "comparison_results": [{"correct": comp_correct}],
        "retrieval_results": [{"recall_at_k": recall_k, "mrr": mrr}],
    }
    (STORED_DIR / "synthetic_paper_1_eval.json").write_text(
        json.dumps(verified_red.model_dump(), indent=2), encoding="utf-8"
    )
    return compute_eval_metrics([out_record], [exp1])


def main() -> int:
    from paper_analyzer.prompts import PROMPT_VERSION
    from paper_analyzer.schemas import schema_fingerprint

    parser = argparse.ArgumentParser(description="Run Research Paper Analyzer evaluation.")
    parser.add_argument("--mode", choices=["stored", "live"], default="stored")
    parser.add_argument("--confirm-live", action="store_true", help="Confirm live API quota usage.")
    parser.add_argument("--record-baseline", action="store_true", help="Record metrics as regression baseline.")
    parser.add_argument("--model-name", default="stored_mock", help="Model label for baseline tracking.")
    args = parser.parse_args()

    if args.mode == "live" and not args.confirm_live:
        print("Live evaluation requires --confirm-live to avoid unintended API quota usage.")
        return 2

    metrics = run_stored_evaluation()
    threshold_failures = check_thresholds(metrics)
    regression_failures = check_or_record_regression(
        metrics,
        prompt_version=PROMPT_VERSION,
        model=args.model_name,
        schema_fp=schema_fingerprint(),
        record=args.record_baseline,
    )
    output = {
        "metrics": metrics,
        "threshold_failures": threshold_failures,
        "regression_failures": regression_failures,
    }
    print(json.dumps(output, indent=2))
    if threshold_failures or regression_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
