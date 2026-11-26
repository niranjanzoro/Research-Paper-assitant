"""Deletion and abandoned-data cleanup routines."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from paper_analyzer.cache import DiskCache
from paper_analyzer.config import AppConfig
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.state_store import StateStore


def delete_paper(
    paper_id: str,
    owner: str,
    state_store: StateStore,
    cache: DiskCache,
    registry: SourceRegistry,
    reports_dir: Optional[Path] = None,
) -> bool:
    """Delete a paper's stored PDF, registry entry, DB rows, cached analyses, and related reports."""
    doc = state_store.delete_document(paper_id, owner)
    if doc is None:
        return False

    stored_path = Path(doc["stored_path"])
    if stored_path.exists():
        try:
            stored_path.unlink()
        except OSError:
            pass

    registry.unregister_paper(paper_id)
    cache.invalidate_paper(paper_id)

    if reports_dir is not None and reports_dir.exists():
        for rfile in reports_dir.iterdir():
            if rfile.is_file() and paper_id in rfile.name:
                try:
                    rfile.unlink()
                except OSError:
                    pass
    return True


def cleanup_abandoned_data(
    config: AppConfig,
    state_store: StateStore,
    now: Optional[float] = None,
) -> dict[str, int]:
    """Clean up expired temp files and abandoned non-running jobs."""
    cur_now = now if now is not None else time.time()
    removed_tmp = 0
    if config.tmp_dir.exists():
        cutoff = cur_now - config.retention_tmp_ttl_seconds
        for item in config.tmp_dir.iterdir():
            if item.is_file() and item.stat().st_mtime < cutoff:
                try:
                    item.unlink()
                    removed_tmp += 1
                except OSError:
                    pass

    removed_jobs = state_store.delete_expired_jobs(
        config.retention_abandoned_job_ttl_seconds, now=cur_now
    )
    return {"removed_tmp_files": removed_tmp, "removed_jobs": removed_jobs}
