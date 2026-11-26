"""Tests for llm_client.py: retries, Retry-After, fallback, JSON repair, redaction."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest

from paper_analyzer.budget import BudgetManager
from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.llm_client import LLMClient
from paper_analyzer.llm_gate import LLMGate
from paper_analyzer.schemas import QAOutput


class _FakeAPIError(Exception):
    def __init__(self, status_code: int, message: str = "err", retry_after: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


def _make_config(tmp_path: Path, with_fallback: bool = False) -> AppConfig:
    fb = (
        ProviderConfig(
            name="fallback",
            base_url="https://fallback.example/v1",
            api_key="sk-fallback-secret-123456",
            model="fb-model",
        )
        if with_fallback
        else None
    )
    return AppConfig(
        deployment_mode="local",
        hosted_auth_header="X-Forwarded-User",
        primary_provider=ProviderConfig(
            name="primary",
            base_url="https://primary.example/v1",
            api_key="AIzaPrimarySecretKey1234567890",
            model="pri-model",
        ),
        fallback_provider=fb,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        cache_dir=tmp_path / "cache",
        reports_dir=tmp_path / "reports",
        tmp_dir=tmp_path / "tmp",
        db_path=tmp_path / "app.db",
        llm_max_retries=2,
        llm_backoff_base=0.01,
        llm_backoff_max_delay=0.05,
    )


def _fake_resp(content: str, in_tok: int = 10, out_tok: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
    )


def test_retry_then_succeed_and_repair_json(tmp_path: Path):
    cfg = _make_config(tmp_path)
    bm = BudgetManager(cfg.db_path)
    calls = {"n": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _FakeAPIError(429, "rate limit", retry_after="0.01")
            if calls["n"] == 2:
                return _fake_resp("not valid json")
            return _fake_resp('{"answer":"Fixed","citations":[],"explicit_content":[],"ai_interpretation":[],"evidence_sufficient":true}')

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = LLMClient(cfg, bm, LLMGate(), client_factory=lambda p: fake_client)

    out = client.call_structured("j1", "qa", QAOutput, "sys", "usr")
    assert out.answer == "Fixed"
    assert calls["n"] == 3
    assert bm.get_job_usage("j1")["requests_used"] == 3


def test_fallback_used_only_when_configured_and_key_redacted(tmp_path: Path):
    cfg = _make_config(tmp_path, with_fallback=True)
    bm = BudgetManager(cfg.db_path)

    def factory(provider: ProviderConfig):
        class FakeCompletions:
            def create(self, **kwargs):
                if provider.name == "primary":
                    raise _FakeAPIError(401, f"bad key {provider.api_key}")
                return _fake_resp('{"answer":"From fallback","citations":[],"explicit_content":[],"ai_interpretation":[],"evidence_sufficient":true}')
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    client = LLMClient(cfg, bm, LLMGate(), client_factory=factory)
    out = client.call_structured("j2", "qa", QAOutput, "sys", "usr")
    assert out.answer == "From fallback"
    # Primary error log must have secret redacted
    assert "AIzaPrimarySecretKey" not in str(client.call_logs[0]["error"])


def test_exhaustion_without_fallback_raises_provider_error(tmp_path: Path):
    cfg = _make_config(tmp_path, with_fallback=False)
    bm = BudgetManager(cfg.db_path)

    class FakeCompletions:
        def create(self, **kwargs):
            raise _FakeAPIError(503, "unavailable")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = LLMClient(cfg, bm, LLMGate(), client_factory=lambda p: fake_client)

    with pytest.raises(AppError) as exc:
        client.call_structured("j3", "qa", QAOutput, "sys", "usr")
    assert exc.value.error_class == ErrorClass.PROVIDER_ERROR
