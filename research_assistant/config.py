"""Centralized configuration for Research Paper Assistant (Groq-powered)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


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
class AppConfig:
    """Single source of truth for Groq models, limits, and storage paths."""

    groq_api_key: str
    main_model: str = "openai/gpt-oss-120b"
    fast_model: str = "openai/gpt-oss-20b"
    temperature_factual: float = 0.1
    temperature_creative: float = 0.3
    max_input_tokens: int = 24000
    max_output_tokens: int = 4096
    llm_timeout: float = 60.0
    llm_max_retries: int = 4
    llm_backoff_base: float = 1.0
    llm_backoff_max_delay: float = 30.0
    section_pace_seconds: float = 0.6

    # PDF & chunking limits
    max_pdf_size_mb: int = 25
    max_pdf_pages: int = 40
    max_papers_per_compare: int = 5
    header_footer_margin_ratio: float = 0.08
    header_footer_repeat_threshold: float = 0.50
    chunk_token_target: int = 380
    chunk_overlap_ratio: float = 0.15

    # Retrieval settings
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    retrieval_top_k: int = 8

    # Storage paths
    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    chroma_dir: Path = Path("data/chroma")
    cache_dir: Path = Path("data/cache")

    @property
    def has_api_key(self) -> bool:
        return bool(self.groq_api_key.strip())

    def ensure_directories(self) -> None:
        for d in (self.data_dir, self.uploads_dir, self.chroma_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(env_file: Optional[Path] = None, base_dir: Optional[Path] = None) -> AppConfig:
    """Load configuration from environment variables and .env without logging secrets."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    root = base_dir or Path(__file__).resolve().parent
    raw_data = Path(os.getenv("DATA_DIR", "data"))
    data_dir = (raw_data if raw_data.is_absolute() else (root / raw_data)).resolve()

    return AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        max_pdf_size_mb=_env_int("MAX_PDF_SIZE_MB", 25),
        max_pdf_pages=_env_int("MAX_PDF_PAGES", 40),
        max_papers_per_compare=_env_int("MAX_PAPERS_PER_COMPARE", 5),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 4),
        llm_backoff_base=_env_float("LLM_BACKOFF_BASE", 1.0),
        llm_backoff_max_delay=_env_float("LLM_BACKOFF_MAX_DELAY", 30.0),
        data_dir=data_dir,
        uploads_dir=data_dir / "uploads",
        chroma_dir=data_dir / "chroma",
        cache_dir=data_dir / "cache",
    )
