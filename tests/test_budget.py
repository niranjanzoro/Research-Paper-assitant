"""Tests for budget.py: atomic reservations under concurrency, release, commit, rollover."""

from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path

import pytest

from paper_analyzer.budget import BudgetManager
from paper_analyzer.errors import AppError, ErrorClass


def test_atomic_budget_under_concurrent_threads(tmp_path: Path):
    bm = BudgetManager(
        tmp_path / "b.db",
        max_requests_per_job=5,
        max_input_tokens_per_job=100000,
        max_output_tokens_per_job=50000,
        max_requests_per_day=100,
    )
    successes: list[str] = []
    failures: list[ErrorClass] = []
    lock = threading.Lock()

    def worker():
        try:
            rid = bm.reserve("job1", 100, 50)
            with lock:
                successes.append(rid)
        except AppError as exc:
            with lock:
                failures.append(exc.error_class)

    threads = [threading.Thread(target=worker) for _ in range(15)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == 5
    assert len(failures) == 10
    assert all(ec == ErrorClass.BUDGET_EXHAUSTED for ec in failures)


def test_release_and_commit_reconciliation(tmp_path: Path):
    bm = BudgetManager(tmp_path / "b.db", max_requests_per_job=2)
    r1 = bm.reserve("j1", 100, 50)
    bm.release(r1)  # refunded
    r2 = bm.reserve("j1", 100, 50)
    bm.commit(r2, actual_in=120, actual_out=40)
    r3 = bm.reserve("j1", 100, 50)
    bm.commit(r3)

    usage = bm.get_job_usage("j1")
    assert usage["requests_used"] == 2
    assert usage["total_in"] == 220
    assert usage["reported_count"] == 1


def test_daily_rollover(tmp_path: Path):
    current_day = [dt.datetime(2026, 11, 26, tzinfo=dt.timezone.utc)]
    bm = BudgetManager(
        tmp_path / "b.db",
        max_requests_per_job=10,
        max_requests_per_day=2,
        now_fn=lambda: current_day[0],
    )
    bm.reserve("j1", 10, 10)
    bm.reserve("j1", 10, 10)
    with pytest.raises(AppError):
        bm.reserve("j1", 10, 10)

    # Next day resets daily quota
    current_day[0] = dt.datetime(2026, 11, 27, tzinfo=dt.timezone.utc)
    r = bm.reserve("j2", 10, 10)
    assert r
