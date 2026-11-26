"""Evaluation metrics against manual ground truth (never LLM self-evaluation alone)."""

from __future__ import annotations

from typing import Any

from paper_analyzer.schemas import VerificationStatus
from paper_analyzer.verify import collect_evidence_refs, compute_coverage_report


def compute_eval_metrics(
    outputs: list[dict[str, Any]],
    expected_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute evidence, extraction, retrieval, Q&A, comparison, and schema metrics."""
    total_refs = 0
    valid_refs = 0
    exact_or_norm_page_accurate = 0
    quote_verified = 0
    unsupported_claims = 0
    total_stated_claims = 0
    coverage_scores: list[float] = []
    schema_valid_count = 0
    schema_total_count = 0

    finding_tp = 0
    finding_fp = 0
    finding_fn = 0

    meta_correct = 0
    meta_total = 0

    qa_correct = 0
    qa_total = 0

    comp_correct = 0
    comp_total = 0

    bm25_recalls: list[float] = []
    bm25_mrrs: list[float] = []

    for out, exp in zip(outputs, expected_list):
        red = out.get("reduce")
        if red is not None:
            cov = compute_coverage_report(red)
            coverage_scores.append(cov["evidence_field_coverage"])
            unsupported_claims += cov["unsupported_claim_count"]
            total_stated_claims += max(1, cov["stated_fields"])

            refs = collect_evidence_refs(red)
            for r in refs:
                total_refs += 1
                if r.rejection_reason is None:
                    valid_refs += 1
                if r.verification_status in (
                    VerificationStatus.EXACT_VERIFIED,
                    VerificationStatus.NORMALIZED_VERIFIED,
                ):
                    exact_or_norm_page_accurate += 1
                    quote_verified += 1
                elif r.verification_status == VerificationStatus.FUZZY_PARTIAL:
                    quote_verified += 1

            # Finding extraction P/R/F1 against expected findings
            pred_findings = {
                f.finding.lower() if hasattr(f, "finding") else str(f.get("finding", "")).lower()
                for f in (red.results if hasattr(red, "results") else red.get("results", []))
            }
            exp_findings = {f.lower() for f in exp.get("expected_findings", [])}
            for pf in pred_findings:
                if any(ef in pf or pf in ef for ef in exp_findings):
                    finding_tp += 1
                else:
                    finding_fp += 1
            for ef in exp_findings:
                if not any(ef in pf or pf in ef for pf in pred_findings):
                    finding_fn += 1

        # Schema validation success
        schema_total_count += out.get("schema_total", 1)
        schema_valid_count += out.get("schema_valid", 1)

        # Metadata accuracy
        pred_meta = out.get("metadata", {})
        for k, exp_val in exp.get("expected_metadata", {}).items():
            meta_total += 1
            got = pred_meta.get(k, {}).get("value")
            if got is not None and str(got).strip().lower() == str(exp_val).strip().lower():
                meta_correct += 1

        # Q&A citation correctness
        for qa_item in out.get("qa_results", []):
            qa_total += 1
            if qa_item.get("citation_correct"):
                qa_correct += 1

        # Numerical comparison correctness
        for comp_item in out.get("comparison_results", []):
            comp_total += 1
            if comp_item.get("correct"):
                comp_correct += 1

        # BM25 recall@k and MRR
        for ret_item in out.get("retrieval_results", []):
            bm25_recalls.append(float(ret_item.get("recall_at_k", 0.0)))
            bm25_mrrs.append(float(ret_item.get("mrr", 0.0)))

    precision = finding_tp / (finding_tp + finding_fp) if (finding_tp + finding_fp) else 1.0
    recall = finding_tp / (finding_tp + finding_fn) if (finding_tp + finding_fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "num_papers": len(outputs),
        "num_annotations": sum(len(e.get("expected_findings", [])) for e in expected_list),
        "evidence_citation_precision": round(valid_refs / total_refs, 4) if total_refs else 1.0,
        "evidence_page_accuracy": round(exact_or_norm_page_accurate / total_refs, 4) if total_refs else 1.0,
        "quote_verification_accuracy": round(quote_verified / total_refs, 4) if total_refs else 1.0,
        "unsupported_claim_frequency": round(unsupported_claims / total_stated_claims, 4) if total_stated_claims else 0.0,
        "evidence_field_coverage": round(sum(coverage_scores) / len(coverage_scores), 4) if coverage_scores else 1.0,
        "metadata_accuracy": round(meta_correct / meta_total, 4) if meta_total else 1.0,
        "finding_precision": round(precision, 4),
        "finding_recall": round(recall, 4),
        "finding_f1": round(f1, 4),
        "bm25_recall_at_k": round(sum(bm25_recalls) / len(bm25_recalls), 4) if bm25_recalls else 1.0,
        "bm25_mrr": round(sum(bm25_mrrs) / len(bm25_mrrs), 4) if bm25_mrrs else 1.0,
        "qa_citation_correctness": round(qa_correct / qa_total, 4) if qa_total else 1.0,
        "numeric_comparison_correctness": round(comp_correct / comp_total, 4) if comp_total else 1.0,
        "schema_validation_success_rate": round(schema_valid_count / schema_total_count, 4) if schema_total_count else 1.0,
        "caveat": "Dataset is small (synthetic benchmark); metrics are not generalizable across all academic domains.",
    }
