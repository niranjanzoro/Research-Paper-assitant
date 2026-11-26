"""Tests for deterministic comparison_checks.py."""

from __future__ import annotations

from paper_analyzer.comparison_checks import apply_comparability_checks
from paper_analyzer.schemas import ComparisonOutput, NumericComparisonItem, NumericValueEntry


def test_comparable_when_all_fields_match():
    comp = ComparisonOutput(
        papers=["p1", "p2"],
        numeric_comparisons=[
            NumericComparisonItem(
                metric="Accuracy",
                dataset="MMLU",
                dataset_version="v1.0",
                split="test",
                protocol="5-shot",
                metric_definition="exact match accuracy",
                task="multiple-choice QA",
                units="%",
                values=[
                    NumericValueEntry(paper_id="p1", value_as_written="78.4%", unit="%"),
                    NumericValueEntry(paper_id="p2", value_as_written="81.2%", unit="%"),
                ],
            )
        ],
    )
    checked = apply_comparability_checks(comp)
    item = checked.numeric_comparisons[0]
    assert item.comparable is True
    assert item.values[0].value_as_written == "78.4%"


def test_not_comparable_on_missing_or_differing_fields():
    comp = ComparisonOutput(
        papers=["p1", "p2"],
        numeric_comparisons=[
            NumericComparisonItem(
                metric="F1",
                dataset="SQuAD",
                dataset_version=None,
                split="dev vs test",
                protocol="zero-shot",
                metric_definition="token F1",
                task="QA",
                units="%",
                values=[
                    NumericValueEntry(paper_id="p1", value_as_written="88.1", unit="%"),
                    NumericValueEntry(paper_id="p2", value_as_written="0.90", unit="ratio"),
                ],
            )
        ],
    )
    checked = apply_comparability_checks(comp)
    item = checked.numeric_comparisons[0]
    assert item.comparable is False
    assert "Not directly comparable" in (item.comparability_reason or "")
    assert "unit mismatch" in (item.comparability_reason or "")
    assert item.values[1].value_as_written == "0.90"
