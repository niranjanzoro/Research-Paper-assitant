"""Tests for pipeline.py: partial failure recovery, budget pause/resume, cancellation."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from paper_analyzer.budget import BudgetManager
from paper_analyzer.cache import DiskCache
from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.llm_client import LLMClient
from paper_analyzer.llm_gate import LLMGate
from paper_analyzer.pipeline import check_job_compatibility, run_paper_pipeline
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.state_store import StateStore


def _make_cfg(tmp_path: Path, max_reqs: int = 40) -> AppConfig:
    return AppConfig(
        deployment_mode="local",
        hosted_auth_header="X-Forwarded-User",
        primary_provider=ProviderConfig("mock", "https://ex/v1", "sk-test-1234567890", "mock-model"),
        fallback_provider=None,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        cache_dir=tmp_path / "cache",
        reports_dir=tmp_path / "reports",
        tmp_dir=tmp_path / "tmp",
        db_path=tmp_path / "app.db",
        llm_max_retries=0,
        budget_max_requests_per_job=max_reqs,
    )


def _make_pdf(path: Path) -> Path:
    doc = fitz.open()
    for i in range(2):
        p = doc.new_page()
        p.insert_text((72, 100), f"{i+1}. Section {i+1}\nWe evaluate model X on dataset Y and obtain 90% accuracy.")
    doc.save(str(path))
    doc.close()
    return path


def _fake_resp(payload: dict):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )


def test_pipeline_budget_pause_and_resume_and_compat(tmp_path: Path):
    pdf_path = _make_pdf(tmp_path / "paper.pdf")
    paper = ingest_pdf(pdf_path)

    # First run with tiny budget (1 request) -> pauses on budget
    cfg1 = _make_cfg(tmp_path, max_reqs=1)
    store = StateStore(cfg1.db_path)
    cache = DiskCache(cfg1.cache_dir)
    reg = SourceRegistry()
    bm1 = BudgetManager(cfg1.db_path, max_requests_per_job=1)

    def factory(_p):
        class C:
            def create(self, **kwargs):
                sys_msg = kwargs["messages"][0]["content"]
                if "Extract bibliographic metadata" in sys_msg:
                    return _fake_resp({"title": {"value": "T"}, "authors": {"value": "A"}, "year": {"value": "2025"}, "abstract": {"value": "Abs"}, "doi": {"value": None}, "arxiv_id": {"value": None}, "venue": {"value": "V"}, "keywords": {"value": None}})
                if "Extract structured notes" in sys_msg:
                    return _fake_resp({"section_name": "Sec", "key_points": [], "methods_mentioned": [], "datasets_or_benchmarks": [], "baselines": [], "metrics_and_numbers": [], "equations": [], "limitations_or_caveats": [], "author_stated_gaps": []})
                if "Synthesize" in sys_msg:
                    return _fake_resp({"title": "T", "one_sentence_summary": "S", "eli5_summary": "E", "problem_statement": "P", "contributions": [], "methodology": {"approach": {"text": "Not stated in paper", "evidence": []}, "datasets": [], "baselines": []}, "results": [], "author_stated_limitations": [], "critical_assessment": {"strengths": [], "weaknesses": [], "unanswered_questions": [], "reproducibility_concerns": []}, "suggested_followups": []})
                if "Explain the paper's methodology" in sys_msg:
                    return _fake_resp({"mode": "expert", "overview": "O", "steps": [], "inputs": "I", "outputs": "O", "algorithms": [], "parameters": [], "training_procedure": "T", "validation_procedure": "V", "testing_procedure": "T", "equations": []})
                if "Assess the paper's quality" in sys_msg:
                    return _fake_resp({"disclaimer": "D", "novelty_note": "N", "dimensions": [], "overall_comment": "OK"})
                return _fake_resp({"author_stated_gaps": [], "ai_inferred_gaps": [], "future_directions": []})
        return SimpleNamespace(chat=SimpleNamespace(completions=C()))

    client1 = LLMClient(cfg1, bm1, LLMGate(), client_factory=factory)
    with pytest.raises(AppError) as exc:
        run_paper_pipeline("job1", paper, cfg1, reg, store, cache, client1)
    assert exc.value.error_class == ErrorClass.BUDGET_EXHAUSTED
    assert store.get_job("job1", "local")["status"] == "paused_budget"

    # Resume with higher budget
    cfg2 = _make_cfg(tmp_path, max_reqs=30)
    bm2 = BudgetManager(cfg2.db_path, max_requests_per_job=30)
    client2 = LLMClient(cfg2, bm2, LLMGate(), client_factory=factory)
    diff = check_job_compatibility("job1", "local", cfg2, {paper.paper_id: paper.sha256}, store)
    assert diff["compatible"] is True

    res = run_paper_pipeline("job1", paper, cfg2, reg, store, cache, client2, retry_failed_only=True)
    assert res["status"] == "completed"


def test_pipeline_cancellation(tmp_path: Path):
    pdf_path = _make_pdf(tmp_path / "paper_cancel.pdf")
    paper = ingest_pdf(pdf_path)
    cfg = _make_cfg(tmp_path)
    store = StateStore(cfg.db_path)
    cache = DiskCache(cfg.cache_dir)
    reg = SourceRegistry()
    bm = BudgetManager(cfg.db_path)
    cancel_ev = threading.Event()
    cancel_ev.set()

    client = LLMClient(cfg, bm, LLMGate())
    with pytest.raises(AppError) as exc:
        run_paper_pipeline("job_c", paper, cfg, reg, store, cache, client, cancel_event=cancel_ev)
    assert exc.value.error_class == ErrorClass.CANCELLED
    assert store.get_job("job_c", "local")["status"] == "cancelled"
