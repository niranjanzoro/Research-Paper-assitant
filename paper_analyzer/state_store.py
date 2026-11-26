"""SQLite persistence for documents, jobs, chunk statuses, results, and reserved feedback table."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from paper_analyzer.errors import AppError, ErrorClass


class StateStore:
    """Owner-scoped SQLite state store separate from Streamlit presentation state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    title TEXT,
                    project_id TEXT,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metadata_edits (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    original_value TEXT,
                    original_source TEXT,
                    new_value TEXT,
                    edited_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    fingerprint_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    error_json TEXT
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    job_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_class TEXT,
                    error TEXT,
                    result_ref TEXT,
                    result_hash TEXT,
                    PRIMARY KEY (job_id, chunk_id)
                );
                CREATE TABLE IF NOT EXISTS job_results (
                    job_id TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    result_hash TEXT NOT NULL,
                    stale INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (job_id, paper_id, operation)
                );
                -- Extension point reserved for future claim-level user feedback (#22, #23)
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    claim_id TEXT NOT NULL,
                    label TEXT,
                    note TEXT,
                    created_at REAL NOT NULL
                );
                """
            )
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "project_id" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN project_id TEXT")

    def save_document(
        self,
        doc_id: str,
        owner: str,
        sha256: str,
        stored_path: str,
        title: str = "",
        project_id: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (id, owner, sha256, stored_path, title, project_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, owner, sha256, stored_path, title, project_id, time.time()),
            )

    def create_project(self, project_id: str, owner: str, name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO projects (id, owner, name, created_at) VALUES (?, ?, ?, ?)",
                (project_id, owner, name, time.time()),
            )

    def list_projects(self, owner: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects WHERE owner = ? ORDER BY created_at DESC", (owner,)
            ).fetchall()
        return [dict(r) for r in rows]

    def rename_project(self, project_id: str, owner: str, new_name: str) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT owner FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                raise AppError(ErrorClass.INCOMPATIBLE_JOB, "project_not_found", "Project not found.")
            if row["owner"] != owner:
                raise AppError(ErrorClass.SECURITY_VIOLATION, "access_denied", "Project belongs to another owner.")
            conn.execute("UPDATE projects SET name = ? WHERE id = ? AND owner = ?", (new_name, project_id, owner))

    def move_paper_to_project(self, doc_id: str, owner: str, project_id: Optional[str]) -> None:
        self.get_document(doc_id, owner)
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET project_id = ? WHERE id = ? AND owner = ?",
                (project_id, doc_id, owner),
            )

    def delete_project(self, project_id: str, owner: str) -> list[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT owner FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                return []
            if row["owner"] != owner:
                raise AppError(ErrorClass.SECURITY_VIOLATION, "access_denied", "Project belongs to another owner.")
            docs = conn.execute(
                "SELECT id FROM documents WHERE project_id = ? AND owner = ?", (project_id, owner)
            ).fetchall()
            doc_ids = [d["id"] for d in docs]
            conn.execute("UPDATE documents SET project_id = NULL WHERE project_id = ? AND owner = ?", (project_id, owner))
            conn.execute("DELETE FROM projects WHERE id = ? AND owner = ?", (project_id, owner))
        return doc_ids

    def record_metadata_edit(
        self,
        edit_id: str,
        paper_id: str,
        owner: str,
        field_name: str,
        original_value: Any,
        original_source: Optional[str],
        new_value: Any,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metadata_edits
                (id, paper_id, owner, field_name, original_value, original_source, new_value, edited_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edit_id,
                    paper_id,
                    owner,
                    field_name,
                    json.dumps(original_value) if original_value is not None else None,
                    original_source,
                    json.dumps(new_value) if new_value is not None else None,
                    time.time(),
                ),
            )

    def get_metadata_edits(self, paper_id: str, owner: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metadata_edits WHERE paper_id = ? AND owner = ? ORDER BY edited_at ASC",
                (paper_id, owner),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_document(self, doc_id: str, owner: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        if row["owner"] != owner:
            raise AppError(ErrorClass.SECURITY_VIOLATION, "access_denied", "Document belongs to another owner.")
        return dict(row)

    def list_documents(self, owner: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE owner = ? ORDER BY created_at DESC", (owner,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str, owner: str) -> Optional[dict[str, Any]]:
        doc = self.get_document(doc_id, owner)
        if doc is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ? AND owner = ?", (doc_id, owner))
            conn.execute("DELETE FROM chunks WHERE paper_id = ?", (doc_id,))
            conn.execute("DELETE FROM job_results WHERE paper_id = ?", (doc_id,))
        return doc

    def create_job(
        self,
        job_id: str,
        owner: str,
        provider: str,
        model: str,
        fingerprint: dict[str, Any],
        status: str = "running",
        stage: str = "init",
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs
                (id, owner, status, stage, provider, model, fingerprint_json, created_at, updated_at, cancel_requested, error_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL)
                """,
                (job_id, owner, status, stage, provider, model, json.dumps(fingerprint), now, now),
            )

    def get_job(self, job_id: str, owner: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        if row["owner"] != owner:
            raise AppError(ErrorClass.SECURITY_VIOLATION, "access_denied", "Job belongs to another owner.")
        d = dict(row)
        d["fingerprint"] = json.loads(d["fingerprint_json"])
        d["error"] = json.loads(d["error_json"]) if d.get("error_json") else None
        return d

    def list_jobs(self, owner: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE owner = ? ORDER BY updated_at DESC", (owner,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["fingerprint"] = json.loads(d["fingerprint_json"])
            out.append(d)
        return out

    def update_job_status(
        self,
        job_id: str,
        status: str,
        stage: Optional[str] = None,
        error: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            if stage is not None:
                conn.execute(
                    "UPDATE jobs SET status = ?, stage = ?, updated_at = ?, error_json = ? WHERE id = ?",
                    (status, stage, time.time(), json.dumps(error) if error else None, job_id),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET status = ?, updated_at = ?, error_json = ? WHERE id = ?",
                    (status, time.time(), json.dumps(error) if error else None, job_id),
                )

    def request_cancel(self, job_id: str, owner: str) -> None:
        self.get_job(job_id, owner)  # enforces ownership
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["cancel_requested"])

    def save_chunk_state(
        self,
        job_id: str,
        chunk_id: str,
        paper_id: str,
        status: str,
        error_class: Optional[str] = None,
        error: Optional[str] = None,
        result_ref: Optional[str] = None,
        result_hash: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunks
                (job_id, chunk_id, paper_id, status, error_class, error, result_ref, result_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, chunk_id, paper_id, status, error_class, error, result_ref, result_hash),
            )

    def get_chunk_states(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE job_id = ?", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def save_job_result(
        self,
        job_id: str,
        paper_id: str,
        operation: str,
        schema_version: str,
        result_json: str,
        result_hash: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO job_results
                (job_id, paper_id, operation, schema_version, result_json, result_hash, stale)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (job_id, paper_id, operation, schema_version, result_json, result_hash),
            )

    def get_job_result(
        self,
        job_id: str,
        paper_id: str,
        operation: str,
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM job_results WHERE job_id = ? AND paper_id = ? AND operation = ? AND stale = 0",
                (job_id, paper_id, operation),
            ).fetchone()
        return dict(row) if row else None

    def mark_stale(self, job_id: str, operations: Optional[list[str]] = None) -> None:
        with self._connect() as conn:
            if operations is None:
                conn.execute("UPDATE job_results SET stale = 1 WHERE job_id = ?", (job_id,))
                conn.execute("UPDATE chunks SET status = 'stale' WHERE job_id = ?", (job_id,))
            else:
                for op in operations:
                    conn.execute(
                        "UPDATE job_results SET stale = 1 WHERE job_id = ? AND operation = ?",
                        (job_id, op),
                    )
                    if op == "map":
                        conn.execute(
                            "UPDATE chunks SET status = 'stale' WHERE job_id = ?", (job_id,)
                        )

    def delete_expired_jobs(self, max_age_seconds: int, now: Optional[float] = None) -> int:
        cutoff = (now if now is not None else time.time()) - max_age_seconds
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status != 'running' AND updated_at < ?",
                (cutoff,),
            ).fetchall()
            ids = [r["id"] for r in rows]
            for jid in ids:
                conn.execute("DELETE FROM chunks WHERE job_id = ?", (jid,))
                conn.execute("DELETE FROM job_results WHERE job_id = ?", (jid,))
                conn.execute("DELETE FROM jobs WHERE id = ?", (jid,))
        return len(ids)
