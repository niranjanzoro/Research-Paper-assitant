"""Tests for state_store.py and retention.py: ownership, cleanup, deletion."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from paper_analyzer.cache import DiskCache
from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.registry import PaperRecord, SourceRegistry
from paper_analyzer.retention import cleanup_abandoned_data, delete_paper
from paper_analyzer.state_store import StateStore


def test_owner_isolation_and_delete_paper(tmp_path: Path):
    store = StateStore(tmp_path / "app.db")
    cache = DiskCache(tmp_path / "cache")
    reg = SourceRegistry()

    pdf_file = tmp_path / "p1.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 test")
    store.save_document("p1", "alice", "sha1", str(pdf_file), "Paper 1")
    reg.register_paper(PaperRecord("p1", "sha1", str(pdf_file), "Paper 1", 1))
    cache.put("k1", {"a": 1}, "map", paper_id="p1")

    with pytest.raises(AppError) as exc:
        store.get_document("p1", "bob")
    assert exc.value.error_class == ErrorClass.SECURITY_VIOLATION

    assert delete_paper("p1", "alice", store, cache, reg) is True
    assert not pdf_file.exists()
    assert not reg.has_paper("p1")
    assert cache.get("k1", "map") is None


def test_cleanup_abandoned_data(tmp_path: Path):
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    old_tmp = tmp_dir / "old.tmp"
    old_tmp.write_text("x", encoding="utf-8")

    cfg = AppConfig(
        deployment_mode="local",
        hosted_auth_header="X-Forwarded-User",
        primary_provider=ProviderConfig("p", "https://ex/v1", "k", "m"),
        fallback_provider=None,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        cache_dir=tmp_path / "c",
        reports_dir=tmp_path / "r",
        tmp_dir=tmp_dir,
        db_path=tmp_path / "app.db",
        retention_tmp_ttl_seconds=10,
        retention_abandoned_job_ttl_seconds=10,
    )
    store = StateStore(cfg.db_path)
    store.create_job("j_old", "local", "p", "m", {}, status="completed")

    future_now = time.time() + 100
    res = cleanup_abandoned_data(cfg, store, now=future_now)
    assert res["removed_tmp_files"] == 1
    assert res["removed_jobs"] == 1
