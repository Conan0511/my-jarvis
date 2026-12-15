"""Tests for local document chunking and sqlite-vec semantic RAG search."""

from __future__ import annotations

import math
from pathlib import Path

from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG, chunk_text


class _KeywordEmbedder:
    """Deterministic 4-D embedder for offline sqlite-vec tests."""

    _VOCAB = ("python", "coffee", "docker", "sqlite")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [float(lower.count(word)) + 0.05 for word in self._VOCAB]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


def test_chunk_text_overlap_and_boundaries() -> None:
    text = "\n\n".join(f"Paragraph {i}: " + ("hello world " * 15) for i in range(6))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 320 for c in chunks)


async def test_local_rag_index_incremental_and_search(tmp_path: Path) -> None:
    docs = tmp_path / "notes"
    docs.mkdir()
    py_note = docs / "python_guide.md"
    py_note.write_text(
        "Python async programming with PydanticAI and SQLite vector search.",
        encoding="utf-8",
    )
    coffee_note = docs / "coffee.txt"
    coffee_note.write_text(
        "Pour-over coffee recipe: grind fresh coffee beans medium-fine.",
        encoding="utf-8",
    )
    docker_note = docs / "deploy.md"
    docker_note.write_text(
        "Docker compose configuration for containers and docker networks.",
        encoding="utf-8",
    )

    db = Database(tmp_path / "jarvis.db")
    rag = LocalRAG(db=db, embedder=_KeywordEmbedder(), chunk_size=400, chunk_overlap=50)

    report1 = await rag.index_path(docs)
    assert report1.files_scanned == 3
    assert report1.files_indexed == 3
    assert report1.files_skipped == 0
    assert report1.chunks_indexed == 3

    # Re-indexing unchanged files skips all of them
    report2 = await rag.index_path(docs)
    assert report2.files_indexed == 0
    assert report2.files_skipped == 3

    # Modify one file -> only that file is re-indexed
    coffee_note.write_text(
        "Espresso coffee brewing guide with freshly roasted coffee beans.",
        encoding="utf-8",
    )
    report3 = await rag.index_path(docs)
    assert report3.files_indexed == 1
    assert report3.files_skipped == 2

    # Query sqlite-vec KNN for coffee -> coffee.txt ranks #1
    hits = await rag.search("best coffee brewing recipe", top_k=2)
    assert len(hits) == 2
    assert hits[0].source_path.endswith("coffee.txt")
    assert "Espresso coffee" in hits[0].content
    assert hits[0].score > 0.5

    stats = rag.stats()
    assert stats.indexed_files == 3
    assert stats.indexed_chunks == 3
    assert stats.embedding_dim == 4


async def test_assistant_searches_knowledge_base_tool(tmp_path: Path) -> None:
    doc = tmp_path / "architecture.md"
    doc.write_text("SQLite powers local memory and sqlite vector RAG.", encoding="utf-8")

    db = Database(tmp_path / "jarvis.db")
    rag = LocalRAG(db=db, embedder=_KeywordEmbedder())
    await rag.index_path(doc)

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    deps = build_deps(cfg, working_dir=tmp_path, db=db, rag=rag)

    agent = create_assistant(cfg, model=TestModel(call_tools=["search_knowledge_base"]))
    result = await agent.run("Search my docs for sqlite", deps=deps)
    assert "architecture.md" in str(result.all_messages())
