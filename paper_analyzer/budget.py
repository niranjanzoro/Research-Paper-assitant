"""Atomic SQLite-backed budget reservations and usage ledger."""

from __future__ import annotations

import datetime as dt
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from paper_analyzer.errors import AppError, ErrorClass


class BudgetManager:
    """Enforces per-job and daily request/token budgets using BEGIN IMMEDIATE transactions."""

    def __init__(
        self,
        db_path: Path,
        max_requests_per_job: int = 40,
        max_input_tokens_per_job: int = 200000,
        max_output_tokens_per_job: int = 50000,
        max_requests_per_day: int = 200,
        max_repair_retry_per_job: int = 15,
        now_fn: Optional[Callable[[], dt.datetime]] = None,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_requests_per_job = max_requests_per_job
        self.max_input_tokens_per_job = max_input_tokens_per_job
        self.max_output_tokens_per_job = max_output_tokens_per_job
        self.max_requests_per_day = max_requests_per_day
        self.max_repair_retry_per_job = max_repair_retry_per_job
        self._now_fn = now_fn or (lambda: dt.datetime.now(dt.timezone.utc))
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budget_ledger (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    day_utc TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    est_in INTEGER NOT NULL,
                    est_out INTEGER NOT NULL,
                    actual_in INTEGER,
                    actual_out INTEGER,
                    usage_source TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_budget_job ON budget_ledger(job_id, status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_budget_day ON budget_ledger(day_utc, status);"
            )
        finally:
            conn.close()

    def _today_utc(self) -> str:
        return self._now_fn().strftime("%Y-%m-%d")

    def reserve(
        self,
        job_id: str,
        est_in: int,
        est_out: int,
        kind: str = "primary",
    ) -> str:
        """Atomically check all limits and reserve a request slot inside BEGIN IMMEDIATE."""
        day_utc = self._today_utc()
        res_id = uuid.uuid4().hex
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row_job = conn.execute(
                """
                SELECT
                    COUNT(*) AS reqs,
                    COALESCE(SUM(CASE WHEN kind IN ('retry', 'repair') THEN 1 ELSE 0 END), 0) AS rr_reqs,
                    COALESCE(SUM(COALESCE(actual_in, est_in)), 0) AS in_toks,
                    COALESCE(SUM(COALESCE(actual_out, est_out)), 0) AS out_toks
                FROM budget_ledger
                WHERE job_id = ? AND status != 'released'
                """,
                (job_id,),
            ).fetchone()

            row_day = conn.execute(
                """
                SELECT COUNT(*) AS day_reqs
                FROM budget_ledger
                WHERE day_utc = ? AND status != 'released'
                """,
                (day_utc,),
            ).fetchone()

            job_reqs = int(row_job["reqs"])
            rr_reqs = int(row_job["rr_reqs"])
            in_toks = int(row_job["in_toks"])
            out_toks = int(row_job["out_toks"])
            day_reqs = int(row_day["day_reqs"])

            if job_reqs + 1 > self.max_requests_per_job:
                conn.execute("ROLLBACK")
                raise AppError(
                    ErrorClass.BUDGET_EXHAUSTED,
                    "job_request_limit",
                    f"Job request limit ({self.max_requests_per_job}) reached.",
                )
            if kind in ("retry", "repair") and rr_reqs + 1 > self.max_repair_retry_per_job:
                conn.execute("ROLLBACK")
                raise AppError(
                    ErrorClass.BUDGET_EXHAUSTED,
                    "job_retry_repair_limit",
                    f"Job retry/repair limit ({self.max_repair_retry_per_job}) reached.",
                )
            if in_toks + est_in > self.max_input_tokens_per_job:
                conn.execute("ROLLBACK")
                raise AppError(
                    ErrorClass.BUDGET_EXHAUSTED,
                    "job_input_token_limit",
                    f"Job input token limit ({self.max_input_tokens_per_job}) reached.",
                )
            if out_toks + est_out > self.max_output_tokens_per_job:
                conn.execute("ROLLBACK")
                raise AppError(
                    ErrorClass.BUDGET_EXHAUSTED,
                    "job_output_token_limit",
                    f"Job output token limit ({self.max_output_tokens_per_job}) reached.",
                )
            if day_reqs + 1 > self.max_requests_per_day:
                conn.execute("ROLLBACK")
                raise AppError(
                    ErrorClass.BUDGET_EXHAUSTED,
                    "daily_request_limit",
                    f"Daily request limit ({self.max_requests_per_day}) reached.",
                )

            conn.execute(
                """
                INSERT INTO budget_ledger
                (id, job_id, day_utc, kind, status, est_in, est_out, actual_in, actual_out, usage_source, created_at)
                VALUES (?, ?, ?, ?, 'reserved', ?, ?, NULL, NULL, 'estimated', ?)
                """,
                (res_id, job_id, day_utc, kind, int(est_in), int(est_out), time.time()),
            )
            conn.execute("COMMIT")
            return res_id
        except AppError:
            raise
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def release(self, reservation_id: str) -> None:
        """Refund a reservation ONLY if the request was never sent."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE budget_ledger SET status = 'released' WHERE id = ? AND status = 'reserved'",
                (reservation_id,),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def commit(
        self,
        reservation_id: str,
        actual_in: Optional[int] = None,
        actual_out: Optional[int] = None,
    ) -> None:
        """Commit a sent request and reconcile with provider-reported usage if available."""
        source = (
            "provider_reported"
            if (actual_in is not None or actual_out is not None)
            else "estimated"
        )
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE budget_ledger
                SET status = 'committed',
                    actual_in = COALESCE(?, actual_in),
                    actual_out = COALESCE(?, actual_out),
                    usage_source = ?
                WHERE id = ?
                """,
                (actual_in, actual_out, source, reservation_id),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def get_job_usage(self, job_id: str) -> dict[str, Any]:
        """Return request and token usage summary for a job."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS requests_used,
                    COALESCE(SUM(est_in), 0) AS est_in,
                    COALESCE(SUM(est_out), 0) AS est_out,
                    COALESCE(SUM(COALESCE(actual_in, est_in)), 0) AS total_in,
                    COALESCE(SUM(COALESCE(actual_out, est_out)), 0) AS total_out,
                    COALESCE(SUM(CASE WHEN usage_source = 'provider_reported' THEN 1 ELSE 0 END), 0) AS reported_count
                FROM budget_ledger
                WHERE job_id = ? AND status != 'released'
                """,
                (job_id,),
            ).fetchone()
            used = int(row["requests_used"])
            return {
                "requests_used": used,
                "requests_remaining": max(0, self.max_requests_per_job - used),
                "est_in": int(row["est_in"]),
                "est_out": int(row["est_out"]),
                "total_in": int(row["total_in"]),
                "total_out": int(row["total_out"]),
                "reported_count": int(row["reported_count"]),
            }
        finally:
            conn.close()

    def get_daily_usage(self) -> dict[str, Any]:
        """Return daily request usage summary."""
        day_utc = self._today_utc()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS reqs FROM budget_ledger WHERE day_utc = ? AND status != 'released'",
                (day_utc,),
            ).fetchone()
            used = int(row["reqs"])
            return {
                "day_utc": day_utc,
                "requests_used": used,
                "requests_remaining": max(0, self.max_requests_per_day - used),
            }
        finally:
            conn.close()
