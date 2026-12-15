"""Local document RAG using Ollama embeddings and sqlite-vec."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import httpx
import sqlite_vec

from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".txt",
        ".rst",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".csv",
        ".sh",
        ".sql",
        ".html",
        ".css",
    }
)

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        ".mypy_cache",
        ".ruff_cache",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...


class OpenAICompatEmbedder:
    """Calls an OpenAI-compatible /embeddings endpoint (e.g., Ollama)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()

        data = sorted(payload["data"], key=lambda item: item["index"])
        return [list(map(float, item["embedding"])) for item in data]


@dataclass(slots=True)
class IndexReport:
    files_scanned: int
    files_indexed: int
    files_skipped: int
    chunks_indexed: int


@dataclass(slots=True)
class SearchHit:
    chunk_id: int
    source_path: str
    chunk_index: int
    content: str
    distance: float

    @property
    def score(self) -> float:
        return max(0.0, round(1.0 - self.distance, 4))


@dataclass(slots=True)
class RAGStats:
    indexed_files: int
    indexed_chunks: int
    embedding_dim: int | None


def chunk_text(text: str, *, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/line/word boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step_overlap = min(overlap, chunk_size // 2)
    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Try to break cleanly near the end of the window
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut > chunk_size // 2:
                    end = start + cut + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        start = max(end - step_overlap, start + 1)

    return chunks


def iter_indexable_files(target: Path) -> list[Path]:
    """Collect supported text/code files under a file or directory path."""
    resolved = target.expanduser().resolve()
    if resolved.is_file():
        return [resolved] if resolved.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if not resolved.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")

    found: list[Path] = []
    for path in sorted(resolved.rglob("*")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(path)
    return found


class LocalRAG:
    """Indexes local files into SQLite + sqlite-vec and performs semantic search."""

    def __init__(
        self,
        db: Database,
        embedder: Embedder,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        default_top_k: int = 5,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.default_top_k = default_top_k

    @classmethod
    def from_config(cls, config: JarvisConfig, db: Database) -> LocalRAG:
        embedder = OpenAICompatEmbedder(
            base_url=config.local.base_url,
            model=config.rag.embedding_model,
            api_key=config.local.api_key or "ollama",
        )
        return cls(
            db=db,
            embedder=embedder,
            chunk_size=config.rag.chunk_size,
            chunk_overlap=config.rag.chunk_overlap,
            default_top_k=config.rag.top_k,
        )

    def _existing_file_hash(self, source_path: str) -> str | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT file_hash FROM rag_chunks WHERE source_path = ? LIMIT 1",
                (source_path,),
            ).fetchone()
        return str(row["file_hash"]) if row is not None else None

    def _delete_source(self, source_path: str) -> None:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT id FROM rag_chunks WHERE source_path = ?",
                (source_path,),
            ).fetchall()
            chunk_ids = [int(r["id"]) for r in rows]
            if chunk_ids:
                has_vec = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
                    ).fetchone()
                    is not None
                )
                if has_vec:
                    placeholders = ",".join("?" for _ in chunk_ids)
                    conn.execute(
                        f"DELETE FROM vec_chunks WHERE chunk_id IN ({placeholders})",
                        chunk_ids,
                    )
                conn.execute("DELETE FROM rag_chunks WHERE source_path = ?", (source_path,))

    async def index_path(self, target: Path, *, force: bool = False) -> IndexReport:
        files = iter_indexable_files(target)
        scanned = len(files)
        indexed = 0
        skipped = 0
        total_chunks = 0

        for file_path in files:
            raw_bytes = file_path.read_bytes()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            source_str = str(file_path)

            if not force and self._existing_file_hash(source_str) == file_hash:
                skipped += 1
                continue

            text = raw_bytes.decode("utf-8", errors="replace")
            chunks = chunk_text(
                text,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            if not chunks:
                skipped += 1
                continue

            embeddings = await self.embedder.embed(chunks)
            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    f"Embedder returned {len(embeddings)} vectors for {len(chunks)} chunks."
                )

            self.db.ensure_vec_table(len(embeddings[0]))
            self._delete_source(source_str)

            now = _utc_now()
            with self.db.session() as conn:
                for idx, (chunk, vector) in enumerate(zip(chunks, embeddings, strict=True)):
                    cur = conn.execute(
                        """
                        INSERT INTO rag_chunks (
                            source_path, file_hash, chunk_index, content, indexed_at
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (source_str, file_hash, idx, chunk, now),
                    )
                    assert cur.lastrowid is not None
                    chunk_id = int(cur.lastrowid)
                    conn.execute(
                        "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, sqlite_vec.serialize_float32(vector)),
                    )

            indexed += 1
            total_chunks += len(chunks)

        return IndexReport(
            files_scanned=scanned,
            files_indexed=indexed,
            files_skipped=skipped,
            chunks_indexed=total_chunks,
        )

    async def search(self, query: str, *, top_k: int | None = None) -> list[SearchHit]:
        cleaned = query.strip()
        if not cleaned:
            return []

        k = top_k or self.default_top_k
        with self.db.session() as conn:
            has_vec = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
                ).fetchone()
                is not None
            )
            if not has_vec:
                return []

        vectors = await self.embedder.embed([cleaned])
        if not vectors:
            return []

        query_blob = sqlite_vec.serialize_float32(vectors[0])
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT v.chunk_id, v.distance, c.source_path, c.chunk_index, c.content
                FROM vec_chunks v
                JOIN rag_chunks c ON c.id = v.chunk_id
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY v.distance ASC
                """,
                (query_blob, k),
            ).fetchall()

        return [
            SearchHit(
                chunk_id=int(row["chunk_id"]),
                source_path=str(row["source_path"]),
                chunk_index=int(row["chunk_index"]),
                content=str(row["content"]),
                distance=float(row["distance"]),
            )
            for row in rows
        ]

    def stats(self) -> RAGStats:
        with self.db.session() as conn:
            row = conn.execute(
                """
                SELECT COUNT(DISTINCT source_path) AS files, COUNT(*) AS chunks
                FROM rag_chunks
                """
            ).fetchone()
            dim_row = conn.execute(
                "SELECT value FROM rag_meta WHERE key = 'embedding_dim'"
            ).fetchone()

        assert row is not None
        return RAGStats(
            indexed_files=int(row["files"] or 0),
            indexed_chunks=int(row["chunks"] or 0),
            embedding_dim=int(dim_row["value"]) if dim_row is not None else None,
        )

    @staticmethod
    def format_hits(hits: list[SearchHit]) -> str:
        if not hits:
            return "No matching documents found in the local knowledge base."
        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            blocks.append(
                f"[{idx}] {hit.source_path} (chunk #{hit.chunk_index}, score {hit.score:.2f})\n"
                f"{hit.content}"
            )
        return "\n\n---\n\n".join(blocks)
