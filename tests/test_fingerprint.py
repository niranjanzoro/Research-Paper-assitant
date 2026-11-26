"""Tests for fingerprint.py and compatibility diffing."""

from __future__ import annotations

from pathlib import Path

from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.fingerprint import build_job_fingerprint, diff_fingerprints


def _cfg(tmp_path: Path, model: str = "m1", chunk: int = 3000) -> AppConfig:
    return AppConfig(
        deployment_mode="local",
        hosted_auth_header="X-Forwarded-User",
        primary_provider=ProviderConfig("p", "https://ex/v1", "k", model),
        fallback_provider=None,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        cache_dir=tmp_path / "c",
        reports_dir=tmp_path / "r",
        tmp_dir=tmp_path / "t",
        db_path=tmp_path / "app.db",
        chunk_token_target=chunk,
    )


def test_fingerprint_compatible_and_mismatches(tmp_path: Path):
    fp1 = build_job_fingerprint(_cfg(tmp_path, model="m1", chunk=3000), {"p1": "sha1"})
    fp2 = build_job_fingerprint(_cfg(tmp_path, model="m1", chunk=3000), {"p1": "sha1"})
    assert diff_fingerprints(fp1, fp2)["compatible"] is True

    fp_model = build_job_fingerprint(_cfg(tmp_path, model="m2", chunk=3000), {"p1": "sha1"})
    d_model = diff_fingerprints(fp1, fp_model)
    assert d_model["compatible"] is False
    assert d_model["scope"] == "partial_stale"
    assert d_model["mismatches"][0]["component"] == "model"

    fp_chunk = build_job_fingerprint(_cfg(tmp_path, model="m1", chunk=1500), {"p1": "sha1"})
    d_chunk = diff_fingerprints(fp1, fp_chunk)
    assert d_chunk["scope"] == "full_rerun"

    fp_sha = build_job_fingerprint(_cfg(tmp_path), {"p1": "sha_changed"})
    d_sha = diff_fingerprints(fp1, fp_sha)
    assert d_sha["scope"] == "incompatible_source"
