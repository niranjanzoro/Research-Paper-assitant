"""Tests for GroqClient: retries, backoff, streaming, token guard, and secret redaction."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest

from config import AppConfig
from errors import AppError, ErrorClass
from llm import GroqClient


class _FakeHTTPExc(Exception):
    def __init__(self, status_code: int, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


def _make_config(tmp_path: Path, api_key: str = "gsk_test_secret_1234567890") -> AppConfig:
    return AppConfig(
        groq_api_key=api_key,
        llm_max_retries=2,
        llm_backoff_base=0.01,
        llm_backoff_max_delay=1.0,
        max_input_tokens=200,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        cache_dir=tmp_path / "cache",
    )


def test_groq_client_retries_429_and_succeeds(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    attempts = {"count": 0}
    sleeps: list[float] = []

    class _Completions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise _FakeHTTPExc(429, "Rate limited", retry_after="0.2")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer [p. 1]"))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client, sleep_fn=sleeps.append)

    out = llm.complete("sys", "usr")
    assert out == "Grounded answer [p. 1]"
    assert attempts["count"] == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.2


def test_groq_client_redacts_api_key_on_failure(tmp_path: Path) -> None:
    secret = "gsk_super_secret_key_999999"
    cfg = _make_config(tmp_path, api_key=secret)

    class _Completions:
        def create(self, **kwargs):
            raise _FakeHTTPExc(401, f"Invalid key {secret}")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client, sleep_fn=lambda _: None)

    with pytest.raises(AppError) as exc:
        llm.complete("sys", "usr")
    assert exc.value.error_class == ErrorClass.PROVIDER_ERROR
    assert secret not in exc.value.user_message
    assert "[REDACTED]" in exc.value.user_message


def test_groq_client_streaming_and_token_guard(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    class _Completions:
        def create(self, **kwargs):
            assert kwargs["stream"] is True
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)

    chunks = list(llm.stream("sys", "usr"))
    assert "".join(chunks) == "Hello world"

    with pytest.raises(AppError) as exc:
        llm.complete("sys", "x" * 2000)
    assert exc.value.code == "token_limit_exceeded"


def test_groq_client_missing_api_key_raises(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, api_key="")
    llm = GroqClient(cfg)
    with pytest.raises(AppError) as exc:
        llm.complete("sys", "usr")
    assert exc.value.code == "missing_api_key"


def test_groq_client_parses_rate_limit_headers(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    class _RawCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                headers={
                    "x-ratelimit-remaining-requests": "1",
                    "x-ratelimit-reset-requests": "3.5s",
                    "x-ratelimit-remaining-tokens": "500",
                    "x-ratelimit-reset-tokens": "1500ms",
                },
                parse=lambda: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
                ),
            )

    class _Completions:
        with_raw_response = _RawCompletions()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)
    assert llm.complete("sys", "usr") == "ok"
    # Capped by cfg.llm_backoff_max_delay (1.0s in _make_config)
    assert llm.recommended_pace_delay(min_tokens_needed=2000) == 1.0
    assert llm.last_rate_limit["x-ratelimit-reset-requests"] == 3.5


def test_groq_client_tracks_finish_reason_on_stream(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    class _Completions:
        def create(self, **kwargs):
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "), finish_reason=None)]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"), finish_reason="length")]),
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)
    out = "".join(llm.stream("sys", "usr"))
    assert out == "Hello world"
    assert llm.last_finish_reason == "length"


def test_normalize_markdown_headings_fixes_literal_hashes() -> None:
    from features.summarizer import normalize_markdown_headings

    raw = r"Intro text. ## Problem Statement\nSome text. \#\# Method\n  ## Results"
    fixed = normalize_markdown_headings(raw)
    assert "## Problem Statement" in fixed
    assert "\n\n## Problem Statement" in fixed
    assert r"\#" not in fixed
    assert "\n## Results" in fixed
