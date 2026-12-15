"""Tests for SQLite session persistence, long-term memory, and trace logging."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.memory.store import MemoryStore, SessionStore
from myjarvis.traces.logger import TraceLogger, extract_tool_calls


async def test_session_store_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    sessions = SessionStore(db)

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    deps = build_deps(cfg, working_dir=tmp_path, db=db)
    agent = create_assistant(
        cfg, model=TestModel(call_tools=[], custom_output_text="Saved reply!")
    )

    result = await agent.run("Hello session", deps=deps)
    messages = list(result.all_messages())
    sessions.save_messages("work", messages)

    reloaded = sessions.load_messages("work")
    assert len(reloaded) == len(messages)
    assert "Saved reply!" in str(reloaded)

    listed = sessions.list_sessions()
    assert len(listed) == 1
    assert listed[0].session_id == "work"
    assert listed[0].message_count == len(messages)

    assert sessions.delete_session("work") is True
    assert sessions.load_messages("work") == []


def test_memory_store_crud_and_prompt_formatting(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    mem = MemoryStore(db)

    first = mem.add("Prefers Python 3.12 with type hints", category="coding")
    second = mem.add("Lives in Manila timezone", category="personal")

    # Upsert on identical content updates category without duplicating
    updated = mem.add("Prefers Python 3.12 with type hints", category="dev")
    assert updated.id == first.id
    assert updated.category == "dev"

    hits = mem.search("python")
    assert len(hits) == 1
    assert hits[0].id == first.id

    prompt_block = mem.format_for_prompt()
    assert "[dev] Prefers Python 3.12 with type hints" in prompt_block
    assert "[personal] Lives in Manila timezone" in prompt_block

    assert mem.delete(second.id) is True
    assert len(mem.list_all()) == 1


async def test_trace_logger_records_tools_and_stats(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    traces = TraceLogger(db)

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    deps = build_deps(cfg, working_dir=tmp_path, db=db)

    agent = create_assistant(cfg, model=TestModel(call_tools=["remember_fact"]))
    result = await agent.run("Remember that I like dark mode", deps=deps)
    tool_calls = extract_tool_calls(list(result.new_messages()))
    assert any(tc["tool"] == "remember_fact" for tc in tool_calls)

    t1 = traces.log_run(
        session_id="default",
        route_target="local",
        model_name="qwen2.5:3b",
        prompt="Remember that I like dark mode",
        response=result.output,
        tool_calls=tool_calls,
        latency_ms=420,
        input_tokens=50,
        output_tokens=30,
    )
    t2 = traces.log_run(
        session_id="default",
        route_target="cloud",
        model_name="gpt-4o-mini",
        prompt="Complex architecture prompt",
        response="Detailed design",
        latency_ms=1180,
        input_tokens=200,
        output_tokens=400,
    )

    assert traces.rate_trace(t1, 1) is True
    assert traces.rate_trace(t2, -1) is True
    with pytest.raises(ValueError):
        traces.rate_trace(t1, 5)

    stats = traces.stats()
    assert stats.total_runs == 2
    assert stats.local_runs == 1
    assert stats.cloud_runs == 1
    assert stats.local_ratio == 0.5
    assert stats.avg_latency_ms == 800.0
    assert stats.total_input_tokens == 250
    assert stats.total_output_tokens == 430
    assert stats.positive_ratings == 1
    assert stats.negative_ratings == 1

    recent = traces.recent(limit=5)
    assert [r.id for r in recent] == [t2, t1]
