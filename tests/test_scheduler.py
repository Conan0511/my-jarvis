"""Tests for Morning Digest generation, BriefingStore, and APScheduler runner."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.models.test import TestModel

from myjarvis.core.config import JarvisConfig, ScheduledJobConfig
from myjarvis.memory.db import Database
from myjarvis.memory.store import MemoryStore
from myjarvis.scheduler.digest import (
    BriefingStore,
    generate_morning_digest,
    run_scheduled_job,
)
from myjarvis.scheduler.runner import JarvisScheduler
from myjarvis.traces.logger import TraceLogger


async def test_generate_morning_digest_and_store(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    MemoryStore(db).add("Ship Phase 4 web GUI this week", category="goals")

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False

    model = TestModel(
        call_tools=[],
        custom_output_text="## Morning Briefing\n- Priority 1: Ship Phase 4 web GUI",
    )
    briefing = await generate_morning_digest(
        cfg, db, model=model, extra_focus="Test SSE streaming"
    )

    assert briefing.id >= 1
    assert briefing.job_name == "morning_digest"
    assert "Priority 1" in briefing.content

    store = BriefingStore(db)
    latest = store.latest("morning_digest")
    assert latest is not None
    assert latest.id == briefing.id
    assert len(store.list_recent()) == 1

    # Also verify trace was logged
    traces = TraceLogger(db).recent()
    assert len(traces) == 1
    assert traces[0].session_id == "scheduler:morning_digest"

    assert store.delete(briefing.id) is True
    assert store.latest("morning_digest") is None


async def test_run_custom_scheduled_job(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False

    job = ScheduledJobConfig(
        name="evening_recap",
        cron="0 19 * * *",
        prompt="Summarize today's progress",
    )
    rec = await run_scheduled_job(
        cfg,
        db,
        job,
        model=TestModel(call_tools=[], custom_output_text="Evening recap done."),
    )
    assert rec.job_name == "evening_recap"
    assert rec.content == "Evening recap done."


async def test_scheduler_registers_cron_jobs(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    cfg = JarvisConfig()
    cfg.scheduler.morning_digest_cron = "30 7 * * *"
    cfg.scheduler.jobs = [
        ScheduledJobConfig(name="weekly_review", cron="0 18 * * 5", prompt="Review week"),
        ScheduledJobConfig(name="disabled_job", cron="0 9 * * *", prompt="Skip", enabled=False),
    ]

    scheduler = JarvisScheduler(cfg, db)
    scheduler.start()
    try:
        jobs = scheduler.list_jobs()
        ids = {j.id for j in jobs}
        assert "morning_digest" in ids
        assert "job:weekly_review" in ids
        assert "job:disabled_job" not in ids
        assert all(j.next_run_time is not None for j in jobs)
    finally:
        scheduler.shutdown()
