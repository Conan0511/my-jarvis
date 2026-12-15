"""SQLite-backed session history and long-term personal memory stores."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from myjarvis.memory.db import Database


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class SessionSummary:
    session_id: str
    message_count: int
    created_at: str
    updated_at: str


@dataclass(slots=True)
class MemoryRecord:
    id: int
    category: str
    content: str
    created_at: str
    updated_at: str


class SessionStore:
    """Persists PydanticAI conversation histories in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def load_messages(self, session_id: str) -> list[ModelMessage]:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT messages_json FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return []
        return list(ModelMessagesTypeAdapter.validate_json(row["messages_json"]))

    def save_messages(self, session_id: str, messages: list[ModelMessage]) -> None:
        now = _utc_now()
        payload = ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, created_at, updated_at, message_count, messages_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    message_count = excluded.message_count,
                    messages_json = excluded.messages_json
                """,
                (session_id, now, now, len(messages), payload),
            )

    def list_sessions(self, limit: int = 30) -> list[SessionSummary]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT id, message_count, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            SessionSummary(
                session_id=row["id"],
                message_count=row["message_count"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


class MemoryStore:
    """Stores durable user preferences and personal facts in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def add(self, content: str, category: str = "general") -> MemoryRecord:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        cat = category.strip().lower() or "general"
        now = _utc_now()

        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO memories (category, content, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(content) DO UPDATE SET
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (cat, cleaned, now, now),
            )
            row = conn.execute(
                "SELECT id, category, content, created_at, updated_at "
                "FROM memories WHERE content = ?",
                (cleaned,),
            ).fetchone()

        assert row is not None
        return MemoryRecord(
            id=row["id"],
            category=row["category"],
            content=row["content"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_all(self, limit: int = 50) -> list[MemoryRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            MemoryRecord(
                id=row["id"],
                category=row["category"],
                content=row["content"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def search(self, query: str, limit: int = 10) -> list[MemoryRecord]:
        tokens = [t.strip().lower() for t in query.split() if t.strip()]
        if not tokens:
            return self.list_all(limit=limit)

        clauses = " OR ".join(["LOWER(content) LIKE ? OR LOWER(category) LIKE ?"] * len(tokens))
        params: list[object] = []
        for token in tokens:
            like = f"%{token}%"
            params.extend([like, like])
        params.append(limit)

        with self.db.session() as conn:
            rows = conn.execute(
                f"""
                SELECT id, category, content, created_at, updated_at
                FROM memories
                WHERE {clauses}
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return [
            MemoryRecord(
                id=row["id"],
                category=row["category"],
                content=row["content"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def delete(self, memory_id: int) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0

    def format_for_prompt(self, limit: int = 20) -> str:
        items = self.list_all(limit=limit)
        if not items:
            return ""
        lines = [f"- [{m.category}] {m.content}" for m in items]
        return "Known long-term user memories:\n" + "\n".join(lines)
