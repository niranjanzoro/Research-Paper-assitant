"""End-to-end acceptance test: upload -> ingest -> analyze -> verify -> export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import fitz

from paper_analyzer.budget import BudgetManager
from paper_analyzer.cache import DiskCache
from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.llm_client import LLMClient
from paper_analyzer.llm_gate import LLMGate
from paper_analyzer.pipeline import run_paper_pipeline
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.reports import (
    build_docx_report,
    build_json_report,
    build_markdown_report,
    build_pdf_report,
)
from paper_analyzer.schemas import SCHEMA_REGISTRY, VerificationStatus
from paper_analyzer.security import validate_pdf_bytes
from paper_analyzer.state_store import StateStore
from paper_analyzer.verify import collect_evidence_refs, compute_coverage_report


def test_e2e_acceptance(tmp_path: Path):
    # 1. Create synthetic PDF
    pdf_path = tmp_path / "e2e.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 100), "1. Introduction\nWe introduce FastVerify for grounded scientific extraction.")
    p2 = doc.new_page()
    p2.insert_text((72, 100), "2. Results\nFastVerify achieves 94.2% precision on SciFact.")
    doc.set_metadata({"title": "FastVerify Paper", "author": "Bob Scientist"})
    doc.save(str(pdf_path))
    doc.close()

    raw_bytes = pdf_path.read_bytes()
    info = validate_pdf_bytes(raw_bytes)
    paper = ingest_pdf(pdf_path, paper_id=info["paper_id"], sha256=info["sha256"])

    cfg = AppConfig(
        deployment_mode="local",
        hosted_auth_header="X-Forwarded-User",
        primary_provider=ProviderConfig("mock", "https://ex/v1", "sk-mock-123456", "mock-model"),
        fallback_provider=None,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "uploads",
        cache_dir=tmp_path / "cache",
        reports_dir=tmp_path / "reports",
        tmp_dir=tmp_path / "tmp",
        db_path=tmp_path / "app.db",
    )
    cfg.ensure_directories()
    store = StateStore(cfg.db_path)
    cache = DiskCache(cfg.cache_dir)
    reg = SourceRegistry()
    bm = BudgetManager(cfg.db_path)

    chunks = list(paper.chunks.values())
    c0 = chunks[0].chunk_id
    c1 = chunks[-1].chunk_id

    def factory(_p):
        class C:
            def create(self, **kwargs):
                sys_msg = kwargs["messages"][0]["content"]
                if "Extract bibliographic metadata" in sys_msg:
                    payload = {"title": {"value": "FastVerify Paper"}, "authors": {"value": "Bob Scientist"}, "year": {"value": "2025"}, "abstract": {"value": "Grounded extraction."}, "doi": {"value": None}, "arxiv_id": {"value": None}, "venue": {"value": "ACL"}, "keywords": {"value": None}}
                elif "Extract structured notes" in sys_msg:
                    payload = {
                        "section_name": "Section",
                        "key_points": [
                            {
                                "claim": "Introduces FastVerify",
                                "evidence": [{"paper_id": paper.paper_id, "chunk_id": c0, "page": 1, "quote": "We introduce FastVerify for grounded scientific extraction."}],
                            }
                        ],
                        "methods_mentioned": [],
                        "datasets_or_benchmarks": [],
                        "baselines": [],
                        "metrics_and_numbers": [],
                        "equations": [],
                        "limitations_or_caveats": [],
                        "author_stated_gaps": [],
                    }
                elif "Synthesize" in sys_msg:
                    payload = {
                        "title": "FastVerify Paper",
                        "one_sentence_summary": "Grounded extraction.",
                        "eli5_summary": "Checks quotes.",
                        "problem_statement": "Hallucinations.",
                        "contributions": [{"claim": "FastVerify", "evidence": [{"paper_id": paper.paper_id, "chunk_id": c0, "page": 1, "quote": "We introduce FastVerify for grounded scientific extraction."}]}],
                        "methodology": {"approach": {"text": "FastVerify", "evidence": [{"paper_id": paper.paper_id, "chunk_id": c0, "page": 1, "quote": "We introduce FastVerify for grounded scientific extraction."}]}, "datasets": [], "baselines": []},
                        "results": [{"finding": "94.2% precision", "evidence": [{"paper_id": paper.paper_id, "chunk_id": c1, "page": 2, "quote": "FastVerify achieves 94.2% precision on SciFact."}]}],
                        "author_stated_limitations": [],
                        "critical_assessment": {"strengths": ["Clear"], "weaknesses": [], "unanswered_questions": [], "reproducibility_concerns": []},
                        "suggested_followups": [],
                    }
                elif "Explain the paper's methodology" in sys_msg:
                    payload = {"mode": "expert", "overview": "FastVerify pipeline.", "steps": [], "inputs": "PDF", "outputs": "JSON", "algorithms": [], "parameters": [], "training_procedure": "Not stated in paper", "validation_procedure": "Not stated in paper", "testing_procedure": "SciFact", "equations": []}
                elif "Assess the paper's quality" in sys_msg:
                    payload = {"disclaimer": "D", "novelty_note": "N", "dimensions": [{"name": "novelty", "score_1_to_5": 4, "confidence": "medium", "justification": "Grounded", "supporting_evidence": [], "author_claims": [], "ai_assessment": "Good"}], "overall_comment": "Solid."}
                else:
                    payload = {"author_stated_gaps": [], "ai_inferred_gaps": [], "future_directions": []}
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                    usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20),
                )
        return SimpleNamespace(chat=SimpleNamespace(completions=C()))

    client = LLMClient(cfg, bm, LLMGate(), client_factory=factory)
    res = run_paper_pipeline("e2e_job", paper, cfg, reg, store, cache, client)
    assert res["status"] == "completed"
    assert res["reduce"].schema_version == SCHEMA_REGISTRY["reduce"]

    refs = collect_evidence_refs(res["reduce"])
    assert all(r.verification_status == VerificationStatus.EXACT_VERIFIED for r in refs)
    cov = compute_coverage_report(res["reduce"])
    assert cov["evidence_field_coverage"] == 1.0

    # Exports all 4 formats
    assert "FastVerify Paper" in build_markdown_report("single-paper", res)
    assert json.loads(build_json_report("single-paper", res))["coverage"]["evidence_field_coverage"] == 1.0
    assert build_pdf_report("single-paper", res).startswith(b"%PDF-")
    assert len(build_docx_report("single-paper", res)) > 100
