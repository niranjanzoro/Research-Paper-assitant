"""Tests for error taxonomy and AppError."""

from __future__ import annotations

from errors import ERROR_CLASS_UI, AppError, ErrorClass


def test_all_error_classes_have_ui_mapping() -> None:
    for ec in ErrorClass:
        assert ec in ERROR_CLASS_UI
        icon, label = ERROR_CLASS_UI[ec]
        assert icon
        assert label


def test_app_error_serialization() -> None:
    err = AppError(
        error_class=ErrorClass.PROVIDER_ERROR,
        code="rate_limited",
        user_message="Provider returned 429.",
        retryable=True,
        details={"status": 429},
    )
    d = err.to_dict()
    assert d["error_class"] == "provider_error"
    assert d["code"] == "rate_limited"
    assert d["retryable"] is True
    assert d["details"] == {"status": 429}
