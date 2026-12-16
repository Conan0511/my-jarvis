"""Efficiency-first benchmark harness measuring accuracy, latency, tok/s, energy, and cost."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_ai.models import Model

from myjarvis.agents.assistant import build_deps, build_usage_limits, create_assistant
from myjarvis.core.config import JarvisConfig
from myjarvis.core.router import ModelRouter
from myjarvis.evals.telemetry import EnergyMeter, estimate_cost_usd
from myjarvis.memory.db import Database
from myjarvis.traces.logger import extract_tool_calls


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class BenchTask:
    id: str
    category: str
    prompt: str
    checks: dict[str, Any]


@dataclass(slots=True)
class TaskOutcome:
    task_id: str
    category: str
    passed: bool
    reason: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    energy_joules: float
    tools_called: list[str]
    response_preview: str


@dataclass(slots=True)
class BenchRunRecord:
    id: int
    suite_name: str
    route_target: str
    model_name: str
    skill_name: str | None
    samples: int
    passed: int
    accuracy: float
    avg_latency_ms: float
    tokens_per_sec: float
    energy_joules: float
    energy_source: str
    estimated_cost_usd: float
    score_per_joule: float
    details: list[dict[str, Any]]
    created_at: str


def default_suite_path(base_dir: Path | None = None) -> Path:
    candidates = [
        (base_dir or Path.cwd()) / "benchmarks" / "core_tasks.json",
        Path(__file__).resolve().parents[3] / "benchmarks" / "core_tasks.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("Default benchmark suite 'benchmarks/core_tasks.json' not found.")


def load_benchmark_suite(suite_path: Path) -> tuple[str, list[BenchTask]]:
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    suite_name = str(raw.get("name") or suite_path.stem)
    tasks = [
        BenchTask(
            id=str(item["id"]),
            category=str(item.get("category", "general")),
            prompt=str(item["prompt"]),
            checks=dict(item.get("checks", {})),
        )
        for item in raw.get("tasks", [])
    ]
    if not tasks:
        raise ValueError(f"Benchmark suite '{suite_path}' contains no tasks.")
    return suite_name, tasks


def evaluate_response(
    response: str,
    tools_called: list[str],
    checks: dict[str, Any],
) -> tuple[bool, str]:
    """Deterministic task verifier supporting substring, regex, and tool-call checks."""
    lower = response.lower()

    if req_tool := checks.get("tool_used"):
        if str(req_tool) not in tools_called:
            return False, f"expected tool '{req_tool}' (called: {tools_called or 'none'})"

    if all_terms := checks.get("contains_all"):
        missing = [t for t in all_terms if str(t).lower() not in lower]
        if missing:
            return False, f"missing required terms: {missing}"

    if any_terms := checks.get("contains_any"):
        if not any(str(t).lower() in lower for t in any_terms):
            return False, f"none of expected terms matched: {any_terms}"

    if pattern := checks.get("regex"):
        if re.search(str(pattern), response, flags=re.IGNORECASE | re.MULTILINE) is None:
            return False, f"regex not matched: {pattern}"

    return True, "ok"


class BenchStore:
    """Persists and retrieves benchmark runs in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, record: BenchRunRecord) -> BenchRunRecord:
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO bench_runs (
                    suite_name, route_target, model_name, skill_name,
                    samples, passed, accuracy, avg_latency_ms, tokens_per_sec,
                    energy_joules, energy_source, estimated_cost_usd,
                    score_per_joule, details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.suite_name,
                    record.route_target,
                    record.model_name,
                    record.skill_name,
                    record.samples,
                    record.passed,
                    record.accuracy,
                    record.avg_latency_ms,
                    record.tokens_per_sec,
                    record.energy_joules,
                    record.energy_source,
                    record.estimated_cost_usd,
                    record.score_per_joule,
                    json.dumps(record.details, ensure_ascii=False),
                    record.created_at,
                ),
            )
            assert cur.lastrowid is not None
            record.id = int(cur.lastrowid)
        return record

    def list_recent(self, limit: int = 20) -> list[BenchRunRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT * FROM bench_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            BenchRunRecord(
                id=int(r["id"]),
                suite_name=str(r["suite_name"]),
                route_target=str(r["route_target"]),
                model_name=str(r["model_name"]),
                skill_name=str(r["skill_name"]) if r["skill_name"] is not None else None,
                samples=int(r["samples"]),
                passed=int(r["passed"]),
                accuracy=float(r["accuracy"]),
                avg_latency_ms=float(r["avg_latency_ms"]),
                tokens_per_sec=float(r["tokens_per_sec"]),
                energy_joules=float(r["energy_joules"]),
                energy_source=str(r["energy_source"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
                score_per_joule=float(r["score_per_joule"]),
                details=json.loads(r["details_json"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]


async def run_benchmark(
    config: JarvisConfig,
    db: Database,
    *,
    suite_path: Path | None = None,
    max_samples: int | None = None,
    force_cloud: bool = False,
    model_override: str | None = None,
    injected_model: Model | None = None,
    skill_name: str | None = None,
    working_dir: Path | None = None,
) -> BenchRunRecord:
    """Run a benchmark suite, compute Intelligence-Per-Watt metrics, and save results."""
    base_dir = (working_dir or (config.config_path.parent if config.config_path else Path.cwd())).resolve()
    resolved_suite = suite_path.expanduser().resolve() if suite_path else default_suite_path(base_dir)
    suite_name, tasks = load_benchmark_suite(resolved_suite)
    if max_samples is not None and max_samples > 0:
        tasks = tasks[:max_samples]

    if injected_model is not None:
        chosen_model: Model = injected_model
        route_target = "cloud" if force_cloud else "local"
        model_name = model_override or getattr(injected_model, "model_name", "test-model")
    else:
        decision = ModelRouter(config).decide(
            "benchmark",
            force_cloud=force_cloud,
            force_local=not force_cloud,
            model_override=model_override,
        )
        chosen_model = decision.model
        route_target = decision.target
        model_name = decision.model_name

    # Use an isolated scratch DB for benchmark tool calls so tests don't pollute personal memories
    bench_db = Database(db.db_path.parent / ".bench_sandbox.db")
    deps = build_deps(
        config,
        working_dir=base_dir,
        confirm_fn=None,
        db=bench_db,
        pinned_skill=skill_name,
    )
    agent = create_assistant(config, model=chosen_model)
    limits = build_usage_limits(config)

    outcomes: list[TaskOutcome] = []
    total_in_tokens = 0
    total_out_tokens = 0
    total_energy_j = 0.0
    total_duration_s = 0.0
    energy_source = "estimated"

    for task in tasks:
        meter = EnergyMeter(fallback_watts=config.evals.estimated_watts)
        meter.start()
        t0 = time.perf_counter()
        try:
            result = await agent.run(task.prompt, deps=deps, usage_limits=limits)
            response_text = result.output
            tools_called = [tc["tool"] for tc in extract_tool_calls(list(result.new_messages()))]
            usage = result.usage
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            passed, reason = evaluate_response(response_text, tools_called, task.checks)
        except Exception as exc:
            response_text = f"ERROR: {exc}"
            tools_called = []
            in_tok, out_tok = 0, 0
            passed, reason = False, f"runtime error: {exc}"

        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        reading = meter.stop()
        energy_source = reading.source

        total_in_tokens += in_tok
        total_out_tokens += out_tok
        total_energy_j += reading.energy_joules
        total_duration_s += elapsed_s

        outcomes.append(
            TaskOutcome(
                task_id=task.id,
                category=task.category,
                passed=passed,
                reason=reason,
                latency_ms=int(elapsed_s * 1000),
                input_tokens=in_tok,
                output_tokens=out_tok,
                energy_joules=round(reading.energy_joules, 3),
                tools_called=tools_called,
                response_preview=response_text[:160],
            )
        )

    samples = len(outcomes)
    passed_count = sum(1 for o in outcomes if o.passed)
    accuracy = round(passed_count / samples, 4) if samples else 0.0
    avg_latency_ms = round((total_duration_s * 1000.0) / samples, 1) if samples else 0.0
    tokens_per_sec = round(total_out_tokens / total_duration_s, 2) if total_duration_s > 0 else 0.0
    cost_usd = estimate_cost_usd(
        route_target=route_target,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        cloud_input_cost_per_1m=config.evals.cloud_input_cost_per_1m,
        cloud_output_cost_per_1m=config.evals.cloud_output_cost_per_1m,
    )
    score_per_joule = round((accuracy * 100.0) / max(total_energy_j, 0.001), 4)

    record = BenchRunRecord(
        id=0,
        suite_name=suite_name,
        route_target=route_target,
        model_name=str(model_name),
        skill_name=skill_name,
        samples=samples,
        passed=passed_count,
        accuracy=accuracy,
        avg_latency_ms=avg_latency_ms,
        tokens_per_sec=tokens_per_sec,
        energy_joules=round(total_energy_j, 3),
        energy_source=energy_source,
        estimated_cost_usd=cost_usd,
        score_per_joule=score_per_joule,
        details=[asdict(o) for o in outcomes],
        created_at=_utc_now(),
    )
    return BenchStore(db).save(record)
