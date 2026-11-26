"""Deterministic numerical comparability rules for multi-paper comparison."""

from __future__ import annotations

from paper_analyzer.schemas import ComparisonOutput, NumericComparisonItem

REQUIRED_COMPARABILITY_FIELDS = (
    "dataset",
    "dataset_version",
    "split",
    "protocol",
    "metric_definition",
    "task",
    "units",
)


def _is_missing(val: str | None) -> bool:
    if val is None:
        return True
    cleaned = val.strip().lower()
    return cleaned in ("", "not stated in paper", "unknown", "n/a", "none", "null")


def check_numeric_item_comparability(item: NumericComparisonItem) -> NumericComparisonItem:
    """Deterministically evaluate whether a NumericComparisonItem is directly comparable."""
    reasons: list[str] = []

    if len(item.values) < 2:
        reasons.append("fewer than 2 papers reported")

    missing_fields = [
        f for f in REQUIRED_COMPARABILITY_FIELDS if _is_missing(getattr(item, f))
    ]
    if missing_fields:
        reasons.append(f"missing required field(s): {', '.join(missing_fields)}")

    # Check if per-paper units differ
    reported_units = {
        (v.unit or item.units or "").strip().lower()
        for v in item.values
        if (v.unit or item.units)
    }
    if len(reported_units) > 1:
        reasons.append(f"unit mismatch ({', '.join(sorted(reported_units))})")

    # Check if conditions/settings/version/split explicitly record differing values across papers
    for field_name in (
        "dataset_version",
        "split",
        "protocol",
        "metric_definition",
        "conditions",
        "implementation_settings",
    ):
        val = getattr(item, field_name)
        if val and (";" in val or " vs " in val.lower() or "differ" in val.lower()):
            reasons.append(f"differing {field_name}: {val}")

    if reasons:
        return item.model_copy(
            update={
                "comparable": False,
                "comparability_reason": f"Not directly comparable ({'; '.join(reasons)})",
            }
        )

    return item.model_copy(
        update={
            "comparable": True,
            "comparability_reason": "Comparable (matching dataset, version, split, protocol, metric, task, and units)",
        }
    )


def apply_comparability_checks(comparison: ComparisonOutput) -> ComparisonOutput:
    """Apply deterministic comparability checks to all numeric_comparisons."""
    checked = [
        check_numeric_item_comparability(item)
        for item in comparison.numeric_comparisons
    ]
    return comparison.model_copy(update={"numeric_comparisons": checked})
