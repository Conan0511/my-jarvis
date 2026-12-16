"""Local self-optimization of system instructions and Markdown skills from execution traces."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from myjarvis.core.config import JarvisConfig
from myjarvis.core.router import ModelRouter
from myjarvis.evals.bench import BenchStore
from myjarvis.memory.db import Database
from myjarvis.skills.catalog import FRONTMATTER_RE, SkillCatalog
from myjarvis.traces.logger import TraceLogger, TraceRecord

OptimizerPolicy = Literal["builtin", "dspy"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RevisionProposal(BaseModel):
    summary: str = Field(..., description="One-sentence summary of what was improved.")
    revised_markdown: str = Field(
        ...,
        description="Complete revised Markdown instructions (without YAML frontmatter).",
    )


@dataclass(slots=True)
class OptimizationRecord:
    id: int
    policy: str
    target: str
    model_name: str
    traces_used: int
    applied: bool
    summary: str
    diff_text: str
    created_at: str


@dataclass(slots=True)
class OptimizationResult:
    record: OptimizationRecord
    original_text: str
    proposed_text: str
    target_path: Path
    backup_path: Path | None = None


class OptimizationStore:
    """Stores optimization run history in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, record: OptimizationRecord) -> OptimizationRecord:
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO optimization_runs (
                    policy, target, model_name, traces_used,
                    applied, summary, diff_text, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.policy,
                    record.target,
                    record.model_name,
                    record.traces_used,
                    1 if record.applied else 0,
                    record.summary,
                    record.diff_text,
                    record.created_at,
                ),
            )
            assert cur.lastrowid is not None
            record.id = int(cur.lastrowid)
        return record

    def list_recent(self, limit: int = 20) -> list[OptimizationRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT * FROM optimization_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            OptimizationRecord(
                id=int(r["id"]),
                policy=str(r["policy"]),
                target=str(r["target"]),
                model_name=str(r["model_name"]),
                traces_used=int(r["traces_used"]),
                applied=bool(r["applied"]),
                summary=str(r["summary"]),
                diff_text=str(r["diff_text"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]


def _select_training_traces(db: Database, max_traces: int = 20) -> list[TraceRecord]:
    """Prioritize explicitly rated (+1 / -1) traces, then recent runs."""
    recent = TraceLogger(db).recent(limit=max(max_traces * 3, 50))
    rated = [t for t in recent if t.rating != 0]
    unrated = [t for t in recent if t.rating == 0]
    return (rated + unrated)[:max_traces]


def _format_trace_evidence(traces: list[TraceRecord], db: Database) -> str:
    sections: list[str] = []

    positives = [t for t in traces if t.rating > 0]
    negatives = [t for t in traces if t.rating < 0]
    neutrals = [t for t in traces if t.rating == 0][:5]

    if positives:
        lines = [
            f"- PROMPT: {t.prompt[:200]}\n  GOOD RESPONSE: {t.response[:300]}"
            for t in positives[:8]
        ]
        sections.append("Positively rated (+1) interactions to preserve:\n" + "\n".join(lines))

    if negatives:
        lines = [
            f"- PROMPT: {t.prompt[:200]}\n  POOR RESPONSE: {t.response[:300]}"
            for t in negatives[:8]
        ]
        sections.append("Negatively rated (-1) interactions to fix:\n" + "\n".join(lines))

    if not positives and not negatives and neutrals:
        lines = [
            f"- PROMPT: {t.prompt[:200]}\n  RESPONSE: {t.response[:250]}"
            for t in neutrals
        ]
        sections.append("Recent local interactions:\n" + "\n".join(lines))

    recent_bench = BenchStore(db).list_recent(limit=1)
    if recent_bench:
        failed = [d for d in recent_bench[0].details if not d.get("passed")]
        if failed:
            fail_lines = [
                f"- Task '{d['task_id']}' ({d['category']}): failed because {d['reason']}"
                for d in failed[:5]
            ]
            sections.append("Recent benchmark failures to address:\n" + "\n".join(fail_lines))

    return "\n\n".join(sections)


def _split_frontmatter(raw_text: str) -> tuple[str, str]:
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return "", raw_text.strip()
    raw_yaml, body = match.groups()
    return f"---\n{raw_yaml.strip()}\n---\n\n", body.strip()


def _make_diff(old_text: str, new_text: str, label: str) -> str:
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"{label} (before)",
        tofile=f"{label} (after)",
    )
    return "".join(lines) or "(no changes)"


async def _optimize_builtin(
    *,
    target_label: str,
    current_body: str,
    evidence: str,
    model: Model,
) -> RevisionProposal:
    optimizer_agent: Agent[None, RevisionProposal] = Agent(
        model=model,
        output_type=RevisionProposal,
        instructions=(
            "You are a prompt & skill optimization engineer for a local-first AI assistant.\n"
            "Given the current instructions and real local interaction traces, propose a concise, "
            "higher-signal revision that:\n"
            "1. Keeps instructions compact (friendly for 3B-8B local models).\n"
            "2. Reinforces patterns from +1 rated responses.\n"
            "3. Adds explicit guardrails to prevent -1 rated failures and benchmark misses.\n"
            "Return valid structured output with `summary` and `revised_markdown`."
        ),
        defer_model_check=True,
    )
    prompt = (
        f"Target: {target_label}\n\n"
        f"--- CURRENT INSTRUCTIONS ---\n{current_body or '(empty — create initial learned guidelines)'}\n\n"
        f"--- LOCAL TRACE EVIDENCE ---\n{evidence}"
    )
    result = await optimizer_agent.run(prompt)
    return result.output


def _optimize_with_dspy(
    *,
    config: JarvisConfig,
    target_label: str,
    current_body: str,
    traces: list[TraceRecord],
    force_cloud: bool = False,
    model_override: str | None = None,
) -> RevisionProposal:
    """Compile few-shot demonstrations from rated local traces using DSPy BootstrapFewShot."""
    try:
        import dspy
    except ImportError as exc:
        raise RuntimeError(
            "DSPy is not installed. Install with: pip install -e '.[optimize]'"
        ) from exc

    if force_cloud:
        api_key = config.cloud.api_key
        if not api_key:
            raise RuntimeError(f"Missing cloud API key ({config.cloud.api_key_env}).")
        model_name = model_override or config.cloud.model
        api_base = config.cloud.base_url
    else:
        model_name = model_override or config.local.model
        api_base = config.local.base_url
        api_key = config.local.api_key or "ollama"

    positives = [t for t in traces if t.rating > 0]
    trainset_source = positives if len(positives) >= 2 else traces[:6]
    if not trainset_source:
        raise ValueError("Need at least 1 logged trace to run DSPy optimization.")

    lm = dspy.LM(f"openai/{model_name}", api_base=api_base, api_key=api_key)

    class AssistantTurn(dspy.Signature):
        """Answer the user concisely and accurately following local personal AI guidelines."""

        user_prompt: str = dspy.InputField()
        assistant_response: str = dspy.OutputField()

    trainset = [
        dspy.Example(
            user_prompt=t.prompt,
            assistant_response=t.response,
        ).with_inputs("user_prompt")
        for t in trainset_source
    ]

    def metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> bool:
        del trace
        predicted = str(getattr(pred, "assistant_response", "")).strip()
        expected = str(example.assistant_response).strip()
        if not predicted:
            return False
        # Reward non-empty responses with token overlap against positively rated trace
        exp_words = {w.lower() for w in expected.split() if len(w) > 3}
        pred_words = {w.lower() for w in predicted.split() if len(w) > 3}
        if not exp_words:
            return True
        return (len(exp_words & pred_words) / len(exp_words)) >= 0.15

    with dspy.context(lm=lm):
        student = dspy.Predict(AssistantTurn)
        teleprompter = dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=min(3, len(trainset)),
            max_labeled_demos=min(3, len(trainset)),
        )
        compiled = teleprompter.compile(student, trainset=trainset)

    demos = getattr(compiled, "demos", []) or []
    demo_blocks: list[str] = []
    for idx, demo in enumerate(demos[:3], start=1):
        q = str(getattr(demo, "user_prompt", "")).strip()[:220]
        a = str(getattr(demo, "assistant_response", "")).strip()[:280]
        demo_blocks.append(f"{idx}. **User:** {q}\n   **Ideal Reply:** {a}")

    section_header = "## Learned Examples (Compiled via DSPy)"
    base_clean = current_body.split(section_header)[0].strip()
    compiled_section = (
        f"{section_header}\n\n" + "\n\n".join(demo_blocks)
        if demo_blocks
        else f"{section_header}\n\n- Follow concise, grounded responses verified by local traces."
    )
    revised = f"{base_clean}\n\n{compiled_section}".strip() if base_clean else compiled_section

    return RevisionProposal(
        summary=f"Compiled {len(demo_blocks)} DSPy demonstration(s) for {target_label} from {len(trainset)} local trace(s).",
        revised_markdown=revised,
    )


async def run_optimization(
    config: JarvisConfig,
    db: Database,
    *,
    target: str = "system",
    policy: OptimizerPolicy = "builtin",
    apply: bool = False,
    max_traces: int = 20,
    force_cloud: bool = False,
    model_override: str | None = None,
    injected_model: Model | None = None,
    working_dir: Path | None = None,
) -> OptimizationResult:
    """Optimize system learned instructions or a named Markdown skill from local traces."""
    base_dir = (working_dir or (config.config_path.parent if config.config_path else Path.cwd())).resolve()
    traces = _select_training_traces(db, max_traces=max_traces)
    if not traces:
        raise ValueError(
            "No execution traces found in SQLite yet. Chat with Jarvis first (and rate replies with /rate +1|-1)."
        )

    frontmatter = ""
    if target == "system":
        target_path = config.evals.resolved_learned_instructions_path(base_dir=base_dir)
        original_full = target_path.read_text(encoding="utf-8") if target_path.is_file() else ""
        current_body = original_full.strip()
        target_label = "system"
    elif target.startswith("skill:"):
        skill_name = target.split(":", 1)[1].strip()
        catalog = SkillCatalog(config.skills.resolved_directories(base_dir=base_dir))
        skill = catalog.get(skill_name)
        if skill is None:
            raise FileNotFoundError(f"Skill '{skill_name}' not found.")
        target_path = skill.source_path
        original_full = target_path.read_text(encoding="utf-8")
        frontmatter, current_body = _split_frontmatter(original_full)
        target_label = f"skill:{skill.name}"
    else:
        raise ValueError("Target must be 'system' or 'skill:<name>'.")

    if injected_model is not None:
        chosen_model: Model = injected_model
        model_name = model_override or getattr(injected_model, "model_name", "test-model")
    else:
        decision = ModelRouter(config).decide(
            "optimize",
            force_cloud=force_cloud,
            force_local=not force_cloud,
            model_override=model_override,
        )
        chosen_model = decision.model
        model_name = decision.model_name

    if policy == "dspy":
        proposal = _optimize_with_dspy(
            config=config,
            target_label=target_label,
            current_body=current_body,
            traces=traces,
            force_cloud=force_cloud,
            model_override=model_override,
        )
    elif policy == "builtin":
        evidence = _format_trace_evidence(traces, db)
        proposal = await _optimize_builtin(
            target_label=target_label,
            current_body=current_body,
            evidence=evidence,
            model=chosen_model,
        )
    else:
        raise ValueError(f"Unknown optimization policy '{policy}'. Use 'builtin' or 'dspy'.")

    proposed_full = f"{frontmatter}{proposal.revised_markdown.strip()}\n"
    diff_text = _make_diff(original_full, proposed_full, target_label)

    backup_path: Path | None = None
    if apply:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.is_file():
            backup_path = target_path.with_suffix(target_path.suffix + ".bak")
            backup_path.write_text(original_full, encoding="utf-8")
        target_path.write_text(proposed_full, encoding="utf-8")

    record = OptimizationRecord(
        id=0,
        policy=policy,
        target=target_label,
        model_name=str(model_name),
        traces_used=len(traces),
        applied=apply,
        summary=proposal.summary,
        diff_text=diff_text,
        created_at=_utc_now(),
    )
    OptimizationStore(db).save(record)

    return OptimizationResult(
        record=record,
        original_text=original_full,
        proposed_text=proposed_full,
        target_path=target_path,
        backup_path=backup_path,
    )
