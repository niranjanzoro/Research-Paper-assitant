"""Error taxonomy and structured AppError for Research Paper Assistant."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional


class ErrorClass(str, Enum):
    """Canonical error classes for extraction, provider, and security."""

    INCOMPLETE_EXTRACTION = "incomplete_extraction"
    PROVIDER_ERROR = "provider_error"
    INSUFFICIENT_SOURCE_INFORMATION = "insufficient_source_information"
    SECURITY_VIOLATION = "security_violation"


ERROR_CLASS_UI: dict[ErrorClass, tuple[str, str]] = {
    ErrorClass.INCOMPLETE_EXTRACTION: ("⚠️", "Incomplete Extraction"),
    ErrorClass.PROVIDER_ERROR: ("🔌", "LLM Provider Error"),
    ErrorClass.INSUFFICIENT_SOURCE_INFORMATION: ("ℹ️", "Insufficient Source Information"),
    ErrorClass.SECURITY_VIOLATION: ("🛡️", "Security Violation"),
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
        """Serialize error to a plain dictionary."""
        return {
            "error_class": self.error_class.value,
            "code": self.code,
            "user_message": self.user_message,
            "retryable": self.retryable,
            "details": self.details,
        }
