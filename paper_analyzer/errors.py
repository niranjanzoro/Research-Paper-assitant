"""Error taxonomy and unified AppError used across the application."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional


class ErrorClass(str, Enum):
    """Canonical error classes for evidence, extraction, provider, budget, and security."""

    INVALID_EVIDENCE = "invalid_evidence"
    INCOMPLETE_EXTRACTION = "incomplete_extraction"
    PROVIDER_ERROR = "provider_error"
    INSUFFICIENT_SOURCE_INFORMATION = "insufficient_source_information"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    SECURITY_VIOLATION = "security_violation"
    INCOMPATIBLE_JOB = "incompatible_job"


ERROR_CLASS_UI: dict[ErrorClass, tuple[str, str]] = {
    ErrorClass.INVALID_EVIDENCE: ("🔍", "Invalid Evidence"),
    ErrorClass.INCOMPLETE_EXTRACTION: ("⚠️", "Incomplete Extraction"),
    ErrorClass.PROVIDER_ERROR: ("🔌", "LLM Provider Error"),
    ErrorClass.INSUFFICIENT_SOURCE_INFORMATION: ("ℹ️", "Insufficient Source Information"),
    ErrorClass.BUDGET_EXHAUSTED: ("🪙", "Budget Exhausted"),
    ErrorClass.CANCELLED: ("🛑", "Cancelled"),
    ErrorClass.SECURITY_VIOLATION: ("🛡️", "Security Violation"),
    ErrorClass.INCOMPATIBLE_JOB: ("🔄", "Incompatible Job"),
}


class AppError(Exception):
    """Structured application error carrying an ErrorClass and safe user message."""

    def __init__(
        self,
        error_class: ErrorClass,
        code: str,
        user_message: str,
        retryable: bool = False,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(user_message)
        self.error_class = error_class
        self.code = code
        self.user_message = user_message
        self.retryable = retryable
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize error to a plain dictionary for logging, DB, and reports."""
        return {
            "error_class": self.error_class.value,
            "code": self.code,
            "user_message": self.user_message,
            "retryable": self.retryable,
            "details": self.details,
        }
