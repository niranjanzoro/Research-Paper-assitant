"""Configuration loader for Research Paper Analyzer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a single OpenAI-compatible LLM provider."""

    name: str
    base_url: str
    api_key: str
    model: str
    supports_json_mode: bool = True
    context_window: int = 128000
    max_output_tokens: int = 4096
    timeout: float = 60.0

    @property
    def is_configured(self) -> bool:
        """Return True if base_url, api_key, and model are all non-empty."""
        return bool(self.base_url.strip() and self.api_key.strip() and self.model.strip())


@dataclass(frozen=True)
class AppConfig:
    """Application-wide configuration."""

    deployment_mode: str
    hosted_auth_header: str
    primary_provider: ProviderConfig
    fallback_provider: Optional[ProviderConfig]
    data_dir: Path
    uploads_dir: Path
    cache_dir: Path
    reports_dir: Path
    tmp_dir: Path
    db_path: Path
    max_pdf_size_mb: int = 25
    max_pdf_pages: int = 40
    max_papers_per_job: int = 5
    header_footer_margin_ratio: float = 0.08
    header_footer_repeat_threshold: float = 0.50
    chunk_token_target: int = 3000
    chunk_overlap_ratio: float = 0.10
    llm_max_concurrency: int = 2
    llm_max_retries: int = 4
    llm_backoff_base: float = 1.0
    llm_backoff_max_delay: float = 30.0
    budget_max_requests_per_job: int = 40
    budget_max_input_tokens_per_job: int = 200000
    budget_max_output_tokens_per_job: int = 50000
    budget_max_requests_per_day: int = 200
    budget_max_repair_retry_per_job: int = 15
    cache_ttl_seconds: int = 604800
    cache_max_size_mb: int = 500
    retention_tmp_ttl_seconds: int = 3600
    retention_abandoned_job_ttl_seconds: int = 604800
    duplicate_similarity_threshold: float = 0.85
    ingest_version: str = "1.0"
    evidence_verifier_version: str = "1.0"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for d in (
            self.data_dir,
            self.uploads_dir,
            self.cache_dir,
            self.reports_dir,
            self.tmp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def load_config(env_file: Optional[Path] = None, base_dir: Optional[Path] = None) -> AppConfig:
    """Load configuration from environment variables and optional .env file."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    root = base_dir or Path.cwd()
    raw_data = Path(os.getenv("DATA_DIR", "data"))
    data_dir = raw_data if raw_data.is_absolute() else (root / raw_data)
    data_dir = data_dir.resolve()

    primary = ProviderConfig(
        name=os.getenv("PRIMARY_PROVIDER_NAME", "gemini").strip() or "gemini",
        base_url=os.getenv(
            "PRIMARY_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ).strip(),
        api_key=os.getenv("PRIMARY_API_KEY", "").strip(),
        model=os.getenv("PRIMARY_MODEL", "gemini-2.0-flash").strip(),
        supports_json_mode=_env_bool("PRIMARY_SUPPORTS_JSON_MODE", True),
        context_window=_env_int("PRIMARY_CONTEXT_WINDOW", 1048576),
        max_output_tokens=_env_int("PRIMARY_MAX_OUTPUT_TOKENS", 8192),
        timeout=_env_float("PRIMARY_TIMEOUT", 60.0),
    )

    fb_url = os.getenv("FALLBACK_BASE_URL", "").strip()
    fb_key = os.getenv("FALLBACK_API_KEY", "").strip()
    fb_model = os.getenv("FALLBACK_MODEL", "").strip()
    fallback: Optional[ProviderConfig] = None
    if fb_url and fb_key and fb_model:
        fallback = ProviderConfig(
            name=os.getenv("FALLBACK_PROVIDER_NAME", "fallback").strip() or "fallback",
            base_url=fb_url,
            api_key=fb_key,
            model=fb_model,
            supports_json_mode=_env_bool("FALLBACK_SUPPORTS_JSON_MODE", True),
            context_window=_env_int("FALLBACK_CONTEXT_WINDOW", 131072),
            max_output_tokens=_env_int("FALLBACK_MAX_OUTPUT_TOKENS", 4096),
            timeout=_env_float("FALLBACK_TIMEOUT", 60.0),
        )

    deployment_mode = os.getenv("DEPLOYMENT_MODE", "local").strip().lower()
    if deployment_mode not in {"local", "hosted"}:
        deployment_mode = "local"

    return AppConfig(
        deployment_mode=deployment_mode,
        hosted_auth_header=os.getenv("HOSTED_AUTH_HEADER", "X-Forwarded-User").strip(),
        primary_provider=primary,
        fallback_provider=fallback,
        data_dir=data_dir,
        uploads_dir=data_dir / "uploads",
        cache_dir=data_dir / "cache",
        reports_dir=data_dir / "reports",
        tmp_dir=data_dir / "tmp",
        db_path=data_dir / "app.db",
        max_pdf_size_mb=_env_int("MAX_PDF_SIZE_MB", 25),
        max_pdf_pages=_env_int("MAX_PDF_PAGES", 40),
        max_papers_per_job=_env_int("MAX_PAPERS_PER_JOB", 5),
        header_footer_margin_ratio=_env_float("HEADER_FOOTER_MARGIN_RATIO", 0.08),
        header_footer_repeat_threshold=_env_float("HEADER_FOOTER_REPEAT_THRESHOLD", 0.50),
        chunk_token_target=_env_int("CHUNK_TOKEN_TARGET", 3000),
        chunk_overlap_ratio=_env_float("CHUNK_OVERLAP_RATIO", 0.10),
        llm_max_concurrency=_env_int("LLM_MAX_CONCURRENCY", 2),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 4),
        llm_backoff_base=_env_float("LLM_BACKOFF_BASE", 1.0),
        llm_backoff_max_delay=_env_float("LLM_BACKOFF_MAX_DELAY", 30.0),
        budget_max_requests_per_job=_env_int("BUDGET_MAX_REQUESTS_PER_JOB", 40),
        budget_max_input_tokens_per_job=_env_int("BUDGET_MAX_INPUT_TOKENS_PER_JOB", 200000),
        budget_max_output_tokens_per_job=_env_int("BUDGET_MAX_OUTPUT_TOKENS_PER_JOB", 50000),
        budget_max_requests_per_day=_env_int("BUDGET_MAX_REQUESTS_PER_DAY", 200),
        budget_max_repair_retry_per_job=_env_int("BUDGET_MAX_REPAIR_RETRY_PER_JOB", 15),
        cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 604800),
        cache_max_size_mb=_env_int("CACHE_MAX_SIZE_MB", 500),
        retention_tmp_ttl_seconds=_env_int("RETENTION_TMP_TTL_SECONDS", 3600),
        retention_abandoned_job_ttl_seconds=_env_int("RETENTION_ABANDONED_JOB_TTL_SECONDS", 604800),
        duplicate_similarity_threshold=_env_float("DUPLICATE_SIMILARITY_THRESHOLD", 0.85),
    )
