"""Tests for evaluation metrics and stored evaluation runner."""

from __future__ import annotations

from paper_analyzer.evaluation.run_eval import run_stored_evaluation


def test_stored_evaluation_runs_and_reports_metrics():
    metrics = run_stored_evaluation()
    assert metrics["num_papers"] == 1
    assert metrics["evidence_citation_precision"] == 1.0
    assert metrics["evidence_page_accuracy"] == 1.0
    assert metrics["quote_verification_accuracy"] == 1.0
    assert metrics["unsupported_claim_frequency"] == 0.0
    assert metrics["evidence_field_coverage"] == 1.0
    assert "too small" in metrics["caveat"].lower() or "small" in metrics["caveat"].lower()
