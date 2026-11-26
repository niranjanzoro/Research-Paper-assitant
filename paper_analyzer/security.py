"""Security controls: PDF validation, arXiv SSRF guard, injection scan, redaction."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import uuid
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import fitz
import requests

from paper_analyzer.errors import AppError, ErrorClass

ALLOWED_ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org"}
ARXIV_ID_RE = re.compile(
    r"(?:^|/)(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?$"
)

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"gsk_[0-9A-Za-z\-_]{16,}"),
    re.compile(r"Bearer\s+[0-9A-Za-z\-_.]{16,}", re.IGNORECASE),
]

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("role_override", re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.I)),
    ("system_prompt_probe", re.compile(r"(reveal|print|show)\s+(your\s+)?system\s+prompt", re.I)),
    ("delimiter_spoof", re.compile(r"</?document_data>", re.I)),
]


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


def is_public_ip(ip_str: str) -> bool:
    """Return True only if ip_str is a globally routable public IP address."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def validate_arxiv_url(url: str) -> str:
    """Validate an arXiv URL and rebuild a canonical https://arxiv.org/pdf/<id>.pdf URL."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "invalid_scheme",
            "Only https:// arXiv URLs are allowed.",
        )
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "userinfo_blocked",
            "URLs containing userinfo are not allowed.",
        )
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_ARXIV_HOSTS:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "disallowed_host",
            f"Host '{host}' is not an allowed arXiv host.",
        )
    match = ARXIV_ID_RE.search(parsed.path)
    if not match:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "invalid_arxiv_id",
            "Could not extract a valid arXiv paper ID from URL.",
        )
    arxiv_id = match.group(1)
    return f"https://{host}/pdf/{arxiv_id}.pdf"


def _resolve_and_check_host(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "dns_resolution_failed",
            f"Could not resolve host '{host}'.",
        ) from exc
    if not infos:
        raise AppError(
            ErrorClass.SECURITY_VIOLATION,
            "dns_empty",
            f"No IP addresses resolved for '{host}'.",
        )
    for info in infos:
        ip_str = info[4][0]
        if not is_public_ip(ip_str):
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "ssrf_blocked_ip",
                f"Blocked non-public IP address resolved for '{host}'.",
                details={"ip": ip_str},
            )


def fetch_arxiv_pdf(
    url: str,
    max_size_mb: int = 25,
    timeout: tuple[float, float] = (10.0, 30.0),
    max_redirects: int = 3,
) -> bytes:
    """Safely download an arXiv PDF with SSRF, redirect, size, and magic-byte guards."""
    current_url = validate_arxiv_url(url)
    max_bytes = max_size_mb * 1024 * 1024

    for _ in range(max_redirects + 1):
        parsed = urlparse(current_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in ALLOWED_ARXIV_HOSTS:
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "redirect_disallowed",
                "Redirect pointed to a disallowed scheme or host.",
            )
        _resolve_and_check_host(host)

        resp = requests.get(
            current_url,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
            headers={"User-Agent": "ResearchPaperAnalyzer/1.0"},
        )
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location", "")
            resp.close()
            if not loc:
                raise AppError(
                    ErrorClass.SECURITY_VIOLATION,
                    "empty_redirect",
                    "Redirect response missing Location header.",
                )
            # Validate redirect target strictly
            target_parsed = urlparse(loc)
            if target_parsed.scheme != "https" or (target_parsed.hostname or "").lower() not in ALLOWED_ARXIV_HOSTS:
                raise AppError(
                    ErrorClass.SECURITY_VIOLATION,
                    "unsafe_redirect",
                    "Redirect target is not an allowed https arXiv host.",
                )
            current_url = loc
            continue

        if resp.status_code != 200:
            resp.close()
            raise AppError(
                ErrorClass.PROVIDER_ERROR,
                "arxiv_http_error",
                f"arXiv returned HTTP {resp.status_code}.",
                retryable=resp.status_code >= 500,
            )

        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "pdf" not in ctype and "octet-stream" not in ctype:
            resp.close()
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "invalid_content_type",
                f"Unexpected Content-Type from arXiv: {ctype}",
            )

        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    total += len(chunk)
                    if total > max_bytes:
                        raise AppError(
                            ErrorClass.SECURITY_VIOLATION,
                            "arxiv_oversized",
                            f"Downloaded PDF exceeded {max_size_mb} MB limit.",
                        )
                    chunks.append(chunk)
        finally:
            resp.close()

        data = b"".join(chunks)
        if not data[:5].startswith(b"%PDF-"):
            raise AppError(
                ErrorClass.SECURITY_VIOLATION,
                "invalid_magic_bytes",
                "Downloaded arXiv file is not a valid PDF.",
            )
        return data

    raise AppError(
        ErrorClass.SECURITY_VIOLATION,
        "too_many_redirects",
        "Exceeded maximum allowed redirects while fetching arXiv PDF.",
    )


def scan_prompt_injection(text: str) -> list[str]:
    """Scan extracted text for prompt-injection patterns and return warning labels."""
    findings: list[str] = []
    for name, pat in _INJECTION_PATTERNS:
        if pat.search(text):
            findings.append(name)
    return findings
