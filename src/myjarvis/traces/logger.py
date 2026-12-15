"""SQLite execution trace logger for prompts, tool calls, latency, tokens, and feedback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart

from myjarvis.memory.db import Database


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class TraceRecord:
    id: int
    session_id: str | None
    created_at: str
    route_target: str
    model_name: str
    prompt: str
    response: str
    tool_calls: list[dict[str, Any]]
    latency_ms: int
    input_tokens: int
    output_tokens: int
    rating: int


@dataclass(slots=True)
class TraceStats:
    total_runs: int
    local_runs: int
    cloud_runs: int
    avg_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    positive_ratings: int
    negative_ratings: int

    @property
    def local_ratio(self) -> float:
        return (self.local_runs / self.total_runs) if self.total_runs else 0.0


def extract_tool_calls(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    """Extract tool call names and arguments from PydanticAI run messages."""
    calls: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    calls.append(
                        {
                            "tool": part.tool_name,
                            "args": part.args_as_dict(),
                        }
                    )
    return calls


class TraceLogger:
    """Records and queries agent execution traces in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def log_run(
        self,
        *,
        route_target: str,
        model_name: str,
        prompt: str,
        response: str,
        session_id: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        latency_ms: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> int:
        now = _utc_now()
        tools_json = json.dumps(tool_calls or [], ensure_ascii=False)
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO traces (
                    session_id, created_at, route_target, model_name,
                    prompt, response, tool_calls_json,
                    latency_ms, input_tokens, output_tokens, rating
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    session_id,
                    now,
                    route_target,
                    model_name,
                    prompt,
                    response,
                    tools_json,
                    max(0, int(latency_ms)),
                    max(0, int(input_tokens)),
                    max(0, int(output_tokens)),
                ),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def rate_trace(self, trace_id: int, rating: int) -> bool:
        if rating not in (-1, 0, 1):
            raise ValueError("Rating must be -1, 0, or 1.")
        with self.db.session() as conn:
            cur = conn.execute(
                "UPDATE traces SET rating = ? WHERE id = ?",
                (rating, trace_id),
            )
        return cur.rowcount > 0

    def recent(self, limit: int = 20) -> list[TraceRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, created_at, route_target, model_name,
                       prompt, response, tool_calls_json,
                       latency_ms, input_tokens, output_tokens, rating
                FROM traces
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            TraceRecord(
                id=row["id"],
                session_id=row["session_id"],
                created_at=row["created_at"],
                route_target=row["route_target"],
                model_name=row["model_name"],
                prompt=row["prompt"],
                response=row["response"],
                tool_calls=json.loads(row["tool_calls_json"]),
                latency_ms=row["latency_ms"],
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                rating=row["rating"],
            )
            for row in rows
        ]

    def stats(self) -> TraceStats:
        with self.db.session() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN route_target = 'local' THEN 1 ELSE 0 END) AS local_runs,
                    SUM(CASE WHEN route_target = 'cloud' THEN 1 ELSE 0 END) AS cloud_runs,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                    SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END) AS positive_ratings,
                    SUM(CASE WHEN rating < 0 THEN 1 ELSE 0 END) AS negative_ratings
                FROM traces
                """
            ).fetchone()

        assert row is not None
        return TraceStats(
            total_runs=int(row["total_runs"] or 0),
            local_runs=int(row["local_runs"] or 0),
            cloud_runs=int(row["cloud_runs"] or 0),
            avg_latency_ms=float(row["avg_latency_ms"] or 0.0),
            total_input_tokens=int(row["total_input_tokens"] or 0),
            total_output_tokens=int(row["total_output_tokens"] or 0),
            positive_ratings=int(row["positive_ratings"] or 0),
            negative_ratings=int(row["negative_ratings"] or 0),
        )
