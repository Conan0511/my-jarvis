"""Tests for energy telemetry, efficiency benchmarking, trace optimization, and eval APIs."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from myjarvis.core.config import JarvisConfig
from myjarvis.evals.bench import BenchStore, evaluate_response, run_benchmark
from myjarvis.evals.optimizer import OptimizationStore, RevisionProposal, run_optimization
from myjarvis.evals.telemetry import EnergyMeter, estimate_cost_usd
from myjarvis.memory.db import Database
from myjarvis.server.app import create_app
from myjarvis.traces.logger import TraceLogger


def test_energy_meter_and_cost_estimation() -> None:
    meter = EnergyMeter(fallback_watts=15.0)
    meter.start()
    reading = meter.stop()
    assert reading.duration_seconds > 0
    assert reading.energy_joules >= 0
    assert reading.source in {"rapl", "battery", "estimated"}

    assert estimate_cost_usd(route_target="local", input_tokens=10000, output_tokens=5000) == 0.0
    cloud_cost = estimate_cost_usd(
        route_target="cloud",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cloud_input_cost_per_1m=0.15,
        cloud_output_cost_per_1m=0.60,
    )
    assert cloud_cost == 0.45


def test_evaluate_response_verifiers() -> None:
    ok, _ = evaluate_response("The answer is 15 seconds.", [], {"contains_any": ["15"]})
    assert ok is True

    ok2, reason = evaluate_response("SELECT * FROM traces", [], {"contains_all": ["SELECT", "GROUP BY"]})
    assert ok2 is False
    assert "GROUP BY" in reason

    ok3, _ = evaluate_response("Done", ["list_directory"], {"tool_used": "list_directory"})
    assert ok3 is True

    ok4, _ = evaluate_response("Port is 8765", [], {"regex": r"\b8765\b"})
    assert ok4 is True


async def test_run_benchmark_and_store(tmp_path: Path) -> None:
    suite_file = tmp_path / "mini_suite.json"
    suite_file.write_text(
        json.dumps(
            {
                "name": "mini-v1",
                "tasks": [
                    {
                        "id": "t1",
                        "category": "reasoning",
                        "prompt": "Say 42",
                        "checks": {"contains_any": ["42"]},
                    },
                    {
                        "id": "t2",
                        "category": "writing",
                        "prompt": "Mention quantum",
                        "checks": {"contains_all": ["quantum"]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    db = Database(tmp_path / "jarvis.db")

    rec = await run_benchmark(
        cfg,
        db,
        suite_path=suite_file,
        injected_model=TestModel(call_tools=[], custom_output_text="The answer is 42."),
        working_dir=tmp_path,
    )
    assert rec.id >= 1
    assert rec.suite_name == "mini-v1"
    assert rec.samples == 2
    assert rec.passed == 1
    assert rec.accuracy == 0.5
    assert rec.estimated_cost_usd == 0.0
    assert rec.score_per_joule > 0

    history = BenchStore(db).list_recent()
    assert len(history) == 1
    assert history[0].id == rec.id


async def test_trace_driven_optimization_for_system_and_skill(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    traces = TraceLogger(db)
    t1 = traces.log_run(
        route_target="local",
        model_name="qwen2.5:3b",
        prompt="Explain SQLite WAL mode",
        response="WAL mode enables concurrent reads while writing.",
        latency_ms=300,
    )
    traces.rate_trace(t1, 1)
    t2 = traces.log_run(
        route_target="local",
        model_name="qwen2.5:3b",
        prompt="Fix my Python bug",
        response="Too vague.",
        latency_ms=400,
    )
    traces.rate_trace(t2, -1)

    learned_file = tmp_path / "learned.md"
    skills_dir = tmp_path / "skills"
    (skills_dir / "demo-skill").mkdir(parents=True)
    skill_file = skills_dir / "demo-skill" / "SKILL.md"
    skill_file.write_text(
        "---\nname: demo-skill\ndescription: Demo skill\ntags: [test]\n---\n\nOriginal body.\n",
        encoding="utf-8",
    )

    cfg = JarvisConfig()
    cfg.evals.learned_instructions_path = str(learned_file)
    cfg.skills.directories = [str(skills_dir)]

    fake_model = TestModel(
        call_tools=[],
        custom_output_args=RevisionProposal(
            summary="Added concrete code-fix guardrail from negative traces.",
            revised_markdown="# Improved Guidelines\n- Be concrete when fixing Python bugs.",
        ).model_dump(),
    )

    # 1. Dry-run on system does not write file
    dry = await run_optimization(
        cfg,
        db,
        target="system",
        policy="builtin",
        apply=False,
        injected_model=fake_model,
        working_dir=tmp_path,
    )
    assert dry.record.applied is False
    assert not learned_file.exists()
    assert "+# Improved Guidelines" in dry.record.diff_text

    # 2. Apply on skill preserves YAML frontmatter and creates .bak
    applied = await run_optimization(
        cfg,
        db,
        target="skill:demo-skill",
        policy="builtin",
        apply=True,
        injected_model=fake_model,
        working_dir=tmp_path,
    )
    assert applied.record.applied is True
    assert applied.backup_path is not None and applied.backup_path.is_file()
    new_skill_text = skill_file.read_text(encoding="utf-8")
    assert "name: demo-skill" in new_skill_text
    assert "Be concrete when fixing Python bugs." in new_skill_text

    opt_history = OptimizationStore(db).list_recent()
    assert len(opt_history) == 2


def test_evals_fastapi_endpoints(tmp_path: Path) -> None:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    db = Database(tmp_path / "jarvis.db")
    model = TestModel(call_tools=[], custom_output_text="15")

    app = create_app(
        cfg,
        db=db,
        model_override=model,
        start_scheduler=False,
        static_dir=tmp_path / "no-dist",
    )
    with TestClient(app) as client:
        run_resp = client.post("/api/evals/benchmarks/run", json={"max_samples": 1, "route": "local"})
        assert run_resp.status_code == 200
        body = run_resp.json()
        assert body["samples"] == 1
        assert body["passed"] == 1

        listed = client.get("/api/evals/benchmarks").json()
        assert len(listed) == 1

        opts = client.get("/api/evals/optimizations").json()
        assert isinstance(opts, list)
