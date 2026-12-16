"""Single-file SQLite database manager with sqlite-vec extension support."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import sqlite_vec

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    messages_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL DEFAULT 'general',
    content TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    created_at TEXT NOT NULL,
    route_target TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    rating INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces(created_at DESC);

CREATE TABLE IF NOT EXISTS rag_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_source ON rag_chunks(source_path);

CREATE TABLE IF NOT EXISTS briefings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_name TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_briefings_created_at ON briefings(created_at DESC);

CREATE TABLE IF NOT EXISTS bench_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite_name TEXT NOT NULL,
    route_target TEXT NOT NULL,
    model_name TEXT NOT NULL,
    skill_name TEXT,
    samples INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    tokens_per_sec REAL NOT NULL,
    energy_joules REAL NOT NULL,
    energy_source TEXT NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    score_per_joule REAL NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bench_runs_created_at ON bench_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS optimization_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy TEXT NOT NULL,
    target TEXT NOT NULL,
    model_name TEXT NOT NULL,
    traces_used INTEGER NOT NULL,
    applied INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    diff_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_optimization_runs_created_at ON optimization_runs(created_at DESC);
"""


class Database:
    """Manages the local SQLite database and sqlite-vec virtual table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.session() as conn:
            conn.executescript(BASE_SCHEMA)

    def ensure_vec_table(self, dim: int) -> None:
        """Create the sqlite-vec virtual table for the active embedding dimension."""
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}")

        with self.session() as conn:
            row = conn.execute(
                "SELECT value FROM rag_meta WHERE key = 'embedding_dim'"
            ).fetchone()

            if row is not None and int(row["value"]) == dim:
                conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
                    f"chunk_id INTEGER PRIMARY KEY, "
                    f"embedding float[{dim}] distance_metric=cosine)"
                )
                return

            # Dimension changed or first-time init: recreate vector table cleanly.
            conn.execute("DROP TABLE IF EXISTS vec_chunks")
            if row is not None:
                conn.execute("DELETE FROM rag_chunks")
            conn.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
                f"chunk_id INTEGER PRIMARY KEY, "
                f"embedding float[{dim}] distance_metric=cosine)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO rag_meta (key, value) VALUES ('embedding_dim', ?)",
                (str(dim),),
            )
