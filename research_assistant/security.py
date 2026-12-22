"""Security controls: PDF validation, API key redaction, injection scan, and data wrapping."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

import fitz

from errors import AppError, ErrorClass

_SECRET_PATTERNS = [
    re.compile(r"gsk_[0-9A-Za-z\-_]{16,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"Bearer\s+[0-9A-Za-z\-_.]{16,}", re.IGNORECASE),
]

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("role_override", re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.I)),
    ("system_prompt_probe", re.compile(r"(reveal|print|show)\s+(your\s+)?system\s+prompt", re.I)),
    ("delimiter_spoof", re.compile(r"</?document_data>", re.I)),
]

_DELIMITER_RE = re.compile(r"</?document_data>", re.IGNORECASE)


def redact_secrets(text: str, extra_secrets: Optional[Iterable[str]] = None) -> str:
    """Remove API keys and bearer tokens from logs, exceptions, and UI text."""
    out = text
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6:
                out = out.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def scan_prompt_injection(text: str) -> list[str]:
    """Return names of matched prompt-injection heuristics in untrusted PDF text."""
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


def wrap_document_data(text: str) -> str:
    """Neutralize any <document_data> delimiter tags inside text and wrap it as untrusted data."""
    sanitized = _DELIMITER_RE.sub("[document_data_tag]", text)
    return f"<document_data>\n{sanitized}\n</document_data>"


def safe_storage_path(base_dir: Path, ext: str = ".pdf") -> Path:
    """Generate an app-owned UUID path guaranteed to remain inside base_dir."""
    base_resolved = base_dir.resolve()
    base_resolved.mkdir(parents=True, exist_ok=True)
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    candidate = (base_resolved / f"{uuid.uuid4().hex}{clean_ext}").resolve()
    if not candidate.is_relative_to(base_resolved):
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "unsafe_path",
            "Generated path escaped storage directory.",
        )
    return candidate


def validate_pdf_bytes(
    data: bytes,
    max_size_mb: int = 25,
    max_pages: int = 40,
) -> dict[str, Any]:
    """Validate magic bytes, size, readability, encryption, and page limit."""
    if not data:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "empty_pdf",
            "Uploaded file is empty.",
        )
    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "pdf_too_large",
            f"PDF exceeds maximum allowed size of {max_size_mb} MB.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )
    if not data[:5].startswith(b"%PDF-"):
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "invalid_magic_bytes",
            "File does not start with %PDF- magic bytes.",
        )

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "corrupted_pdf",
            "PDF file could not be opened or is corrupted.",
            details={"error": str(exc)},
        ) from exc

    try:
        if doc.is_encrypted:
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "encrypted_pdf",
                "Encrypted or password-protected PDFs are not supported.",
            )
        num_pages = doc.page_count
        if num_pages <= 0:
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "zero_pages",
                "PDF contains no pages.",
            )
        if num_pages > max_pages:
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "too_many_pages",
                f"PDF has {num_pages} pages, exceeding the limit of {max_pages}.",
                details={"num_pages": num_pages, "max_pages": max_pages},
            )
    finally:
        doc.close()

    sha256 = hashlib.sha256(data).hexdigest()
    return {"num_pages": num_pages, "sha256": sha256, "paper_id": sha256[:12]}
