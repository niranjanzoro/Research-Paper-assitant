"""Disk cache with TTL, size cap, upstream-hash keys, and dependency cascade."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from paper_analyzer.schemas import SCHEMA_REGISTRY

logger = logging.getLogger(__name__)


def canonical_json_hash(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON representation."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_upstream_hash(upstream_hashes: list[str]) -> str:
    """Compute SHA-256 of canonical JSON of upstream result hashes."""
    return canonical_json_hash(upstream_hashes)


def compute_cache_key(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    schema_fp: str,
    operation: str,
    input_hash: str,
    settings: dict[str, Any],
    upstream_hash: str = "",
) -> str:
    """Compute deterministic SHA-256 cache key over all sensitivity dimensions."""
    payload = {
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "schema_fingerprint": schema_fp,
        "operation": operation,
        "input_hash": input_hash,
        "settings": settings,
        "upstream_hash": upstream_hash,
    }
    return canonical_json_hash(payload)


class DiskCache:
    """SQLite-indexed atomic disk cache with TTL, size cap, and cascade invalidation."""

    def __init__(
        self,
        cache_dir: Path,
        ttl_seconds: int = 604800,
        max_size_mb: int = 500,
    ) -> None:
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.db_path = self.cache_dir / "cache_index.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    result_hash TEXT NOT NULL,
                    paper_id TEXT,
                    schema_key TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cache_deps (
                    upstream_key TEXT NOT NULL,
                    dependent_key TEXT NOT NULL,
                    PRIMARY KEY (upstream_key, dependent_key)
                );
                CREATE INDEX IF NOT EXISTS idx_cache_paper ON cache_entries(paper_id);
                """
            )

    def _delete_entry_files_and_row(self, conn: sqlite3.Connection, cache_key: str) -> None:
        row = conn.execute(
            "SELECT file_path FROM cache_entries WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row is not None:
            p = Path(row["file_path"])
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (cache_key,))
        conn.execute(
            "DELETE FROM cache_deps WHERE upstream_key = ? OR dependent_key = ?",
            (cache_key, cache_key),
        )

    def get(self, cache_key: str, schema_key: str) -> Optional[dict[str, Any]]:
        """Retrieve a cached payload if present, non-expired, valid JSON, and schema-matched."""
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM cache_entries WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None

            if (now - float(row["created_at"])) > self.ttl_seconds:
                self._delete_entry_files_and_row(conn, cache_key)
                return None

            expected_ver = SCHEMA_REGISTRY.get(schema_key)
            if row["schema_version"] != expected_ver:
                logger.warning(
                    "Cache schema_version mismatch for %s (%s != %s); invalidating",
                    cache_key,
                    row["schema_version"],
                    expected_ver,
                )
                self._delete_entry_files_and_row(conn, cache_key)
                return None

            file_path = Path(row["file_path"])
            if not file_path.exists():
                self._delete_entry_files_and_row(conn, cache_key)
                return None

            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("schema_version") != expected_ver:
                    raise ValueError("Corrupt or schema-mismatched cache payload")
            except Exception as exc:
                logger.warning("Corrupt cache entry %s (%s); deleting", cache_key, exc)
                self._delete_entry_files_and_row(conn, cache_key)
                return None

            conn.execute(
                "UPDATE cache_entries SET last_accessed = ? WHERE cache_key = ?",
                (now, cache_key),
            )
            return data

    def put(
        self,
        cache_key: str,
        payload: dict[str, Any],
        schema_key: str,
        paper_id: Optional[str] = None,
        upstream_keys: Optional[list[str]] = None,
    ) -> str:
        """Atomically write payload to disk, record dependencies, and enforce size cap."""
        expected_ver = SCHEMA_REGISTRY[schema_key]
        to_store = dict(payload)
        to_store["schema_version"] = expected_ver
        encoded = json.dumps(to_store, ensure_ascii=False, sort_keys=True)
        result_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

        target_path = (self.cache_dir / f"{cache_key}.json").resolve()
        tmp_path = (self.cache_dir / f".tmp_{uuid.uuid4().hex}.json").resolve()
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, target_path)

        size_bytes = target_path.stat().st_size
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cache_entries
                (cache_key, result_hash, paper_id, schema_key, schema_version, file_path, size_bytes, created_at, last_accessed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    result_hash,
                    paper_id,
                    schema_key,
                    expected_ver,
                    str(target_path),
                    size_bytes,
                    now,
                    now,
                ),
            )
            if upstream_keys:
                for uk in upstream_keys:
                    conn.execute(
                        "INSERT OR IGNORE INTO cache_deps (upstream_key, dependent_key) VALUES (?, ?)",
                        (uk, cache_key),
                    )
            self._enforce_size_cap(conn)

        return result_hash

    def _enforce_size_cap(self, conn: sqlite3.Connection) -> None:
        if self.max_size_bytes <= 0:
            return
        total = conn.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM cache_entries"
        ).fetchone()["total"]
        if total <= self.max_size_bytes:
            return
        rows = conn.execute(
            "SELECT cache_key, size_bytes FROM cache_entries ORDER BY last_accessed ASC, created_at ASC"
        ).fetchall()
        for r in rows:
            if total <= self.max_size_bytes:
                break
            self._delete_entry_files_and_row(conn, r["cache_key"])
            total -= int(r["size_bytes"])

    def invalidate_key(self, cache_key: str) -> int:
        """Invalidate a cache entry and cascade to all dependent entries."""
        visited: set[str] = set()
        stack = [cache_key]
        with self._connect() as conn:
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                deps = conn.execute(
                    "SELECT dependent_key FROM cache_deps WHERE upstream_key = ?", (cur,)
                ).fetchall()
                for d in deps:
                    if d["dependent_key"] not in visited:
                        stack.append(d["dependent_key"])
                self._delete_entry_files_and_row(conn, cur)
        return len(visited)

    def invalidate_paper(self, paper_id: str) -> int:
        """Invalidate all cache entries for paper_id and cascade to dependents."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT cache_key FROM cache_entries WHERE paper_id = ?", (paper_id,)
            ).fetchall()
            keys = [r["cache_key"] for r in rows]
        total = 0
        for k in keys:
            total += self.invalidate_key(k)
        return total

    def clear_all(self) -> None:
        """Delete all cached files and index rows."""
        with self._connect() as conn:
            rows = conn.execute("SELECT file_path FROM cache_entries").fetchall()
            for r in rows:
                p = Path(r["file_path"])
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            conn.execute("DELETE FROM cache_entries")
            conn.execute("DELETE FROM cache_deps")
