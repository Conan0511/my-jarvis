"""Morning digest generator and SQLite briefings store."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic_ai.models import Model

from myjarvis.agents.assistant import build_deps, build_usage_limits, create_assistant
from myjarvis.core.config import JarvisConfig, ScheduledJobConfig
from myjarvis.core.router import ModelRouter
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore, SessionStore
from myjarvis.traces.logger import TraceLogger, extract_tool_calls


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class BriefingRecord:
    id: int
    job_name: str
    title: str
    content: str
    model_name: str
    created_at: str


class BriefingStore:
    """Stores generated scheduled briefings and monitor reports in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(
        self,
        *,
        job_name: str,
        title: str,
        content: str,
        model_name: str,
    ) -> BriefingRecord:
        now = _utc_now()
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO briefings (job_name, title, content, model_name, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_name, title, content, model_name, now),
            )
            assert cur.lastrowid is not None
            briefing_id = int(cur.lastrowid)

        return BriefingRecord(
            id=briefing_id,
            job_name=job_name,
            title=title,
            content=content,
            model_name=model_name,
            created_at=now,
        )

    def list_recent(self, limit: int = 20) -> list[BriefingRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT id, job_name, title, content, model_name, created_at
                FROM briefings
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            BriefingRecord(
                id=int(r["id"]),
                job_name=str(r["job_name"]),
                title=str(r["title"]),
                content=str(r["content"]),
                model_name=str(r["model_name"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def latest(self, job_name: str | None = None) -> BriefingRecord | None:
        with self.db.session() as conn:
            if job_name:
                row = conn.execute(
                    """
                    SELECT id, job_name, title, content, model_name, created_at
                    FROM briefings
                    WHERE job_name = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (job_name,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, job_name, title, content, model_name, created_at
                    FROM briefings
                    ORDER BY id DESC
                    LIMIT 1
                    """
                ).fetchone()

        if row is None:
            return None
        return BriefingRecord(
            id=int(row["id"]),
            job_name=str(row["job_name"]),
            title=str(row["title"]),
            content=str(row["content"]),
            model_name=str(row["model_name"]),
            created_at=str(row["created_at"]),
        )

    def delete(self, briefing_id: int) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM briefings WHERE id = ?", (briefing_id,))
        return cur.rowcount > 0


async def _gather_local_digest_context(
    config: JarvisConfig,
    db: Database,
    rag: LocalRAG | None = None,
) -> str:
    sections: list[str] = []

    now_local = datetime.now().astimezone()
    sections.append(f"Current local time: {now_local.strftime('%A, %B %d, %Y %H:%M %Z')}")

    memories = MemoryStore(db).list_all(limit=15)
    if memories:
        mem_lines = [f"- ({m.category}) {m.content}" for m in memories]
        sections.append("Saved personal memories:\n" + "\n".join(mem_lines))

    recent_traces = TraceLogger(db).recent(limit=5)
    if recent_traces:
        trace_lines = [
            f"- [{t.created_at}] {t.prompt[:120]}" for t in recent_traces
        ]
        sections.append("Recent user questions/activity:\n" + "\n".join(trace_lines))

    sessions = SessionStore(db).list_sessions(limit=5)
    if sessions:
        sess_lines = [
            f"- Session '{s.session_id}': {s.message_count} messages (updated {s.updated_at})"
            for s in sessions
        ]
        sections.append("Active chat sessions:\n" + "\n".join(sess_lines))

    rag_engine = rag or LocalRAG.from_config(config, db)
    if rag_engine.stats().indexed_chunks > 0 and config.scheduler.digest_topics:
        topic_query = " ".join(config.scheduler.digest_topics)
        try:
            hits = await rag_engine.search(topic_query, top_k=3)
            if hits:
                sections.append(
                    "Relevant excerpts from indexed local notes:\n" + LocalRAG.format_hits(hits)
                )
        except Exception:
            # Don't fail briefing generation if the embedding model isn't running
            pass

    return "\n\n".join(sections)


async def generate_morning_digest(
    config: JarvisConfig,
    db: Database,
    *,
    model: Model | None = None,
    rag: LocalRAG | None = None,
    extra_focus: str | None = None,
) -> BriefingRecord:
    """Generate and persist a local-first daily morning briefing."""
    context = await _gather_local_digest_context(config, db, rag=rag)
    focus_line = f"\nExtra focus requested today: {extra_focus}\n" if extra_focus else ""

    prompt = (
        "Generate a crisp, motivating Morning Briefing in Markdown for the user based on "
        "the local context below.\n"
        "Include:\n"
        "1. **Today's Top 3 Priorities**\n"
        "2. **Context & Carry-Over** (from recent sessions/notes)\n"
        "3. **Suggested Focus Plan** (realistic blocks)\n"
        f"{focus_line}\n"
        f"--- LOCAL CONTEXT ---\n{context}"
    )

    if model is not None:
        chosen_model = model
        route_target = "local"
        model_name = getattr(model, "model_name", "custom")
    else:
        decision = ModelRouter(config).decide(prompt)
        chosen_model = decision.model
        route_target = decision.target
        model_name = decision.model_name

    deps = build_deps(config, db=db, rag=rag, pinned_skill="daily-planner")
    agent = create_assistant(config, model=chosen_model)

    started = time.perf_counter()
    result = await agent.run(prompt, deps=deps, usage_limits=build_usage_limits(config))
    latency_ms = int((time.perf_counter() - started) * 1000)

    usage = result.usage
    TraceLogger(db).log_run(
        session_id="scheduler:morning_digest",
        route_target=route_target,
        model_name=str(model_name),
        prompt="Generate Morning Briefing",
        response=result.output,
        tool_calls=extract_tool_calls(list(result.new_messages())),
        latency_ms=latency_ms,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )

    today_title = f"Morning Briefing — {datetime.now().astimezone().strftime('%Y-%m-%d')}"
    return BriefingStore(db).save(
        job_name="morning_digest",
        title=today_title,
        content=result.output,
        model_name=str(model_name),
    )


async def run_scheduled_job(
    config: JarvisConfig,
    db: Database,
    job: ScheduledJobConfig,
    *,
    model: Model | None = None,
) -> BriefingRecord:
    """Execute a custom scheduled prompt job and store its output as a briefing."""
    if model is not None:
        chosen_model = model
        route_target = "local"
        model_name = getattr(model, "model_name", "custom")
    else:
        decision = ModelRouter(config).decide(job.prompt)
        chosen_model = decision.model
        route_target = decision.target
        model_name = decision.model_name

    deps = build_deps(config, db=db, pinned_skill=job.skill)
    agent = create_assistant(config, model=chosen_model)

    started = time.perf_counter()
    result = await agent.run(job.prompt, deps=deps, usage_limits=build_usage_limits(config))
    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = result.usage

    TraceLogger(db).log_run(
        session_id=f"scheduler:{job.name}",
        route_target=route_target,
        model_name=str(model_name),
        prompt=job.prompt,
        response=result.output,
        tool_calls=extract_tool_calls(list(result.new_messages())),
        latency_ms=latency_ms,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )

    return BriefingStore(db).save(
        job_name=job.name,
        title=f"{job.name} — {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')}",
        content=result.output,
        model_name=str(model_name),
    )
