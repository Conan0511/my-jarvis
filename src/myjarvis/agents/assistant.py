"""Main local-first personal assistant agent built with PydanticAI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore
from myjarvis.skills.catalog import SkillCatalog
from myjarvis.tools.filesystem import PathAccessError, ScopedFilesystem
from myjarvis.tools.shell import ConfirmFn, ShellRunner
from myjarvis.tools.web import fetch_webpage as _fetch_webpage
from myjarvis.tools.web import search_web as _search_web


@dataclass(slots=True)
class AgentDeps:
    config: JarvisConfig
    fs: ScopedFilesystem
    shell: ShellRunner
    memory: MemoryStore | None = None
    rag: LocalRAG | None = None
    skills: SkillCatalog | None = None
    pinned_skill: str | None = None


def build_deps(
    config: JarvisConfig,
    *,
    working_dir: Path | None = None,
    confirm_fn: ConfirmFn | None = None,
    db: Database | None = None,
    rag: LocalRAG | None = None,
    skills: SkillCatalog | None = None,
    pinned_skill: str | None = None,
) -> AgentDeps:
    """Create runtime dependencies for the assistant agent."""
    cwd = (working_dir or Path.cwd()).resolve()
    allowed_roots = config.resolved_allowed_paths(base_dir=cwd)
    fs = ScopedFilesystem(allowed_roots=allowed_roots, base_dir=cwd)
    shell = ShellRunner(
        working_dir=cwd,
        confirm_required=config.tools.confirm_shell,
        confirm_fn=confirm_fn,
        timeout_seconds=config.tools.shell_timeout_seconds,
    )

    memory_store = MemoryStore(db) if db is not None else None
    rag_engine = (
        rag
        if rag is not None
        else (LocalRAG.from_config(config, db) if db is not None else None)
    )
    skill_catalog = (
        skills
        if skills is not None
        else SkillCatalog(config.skills.resolved_directories(base_dir=cwd))
    )

    return AgentDeps(
        config=config,
        fs=fs,
        shell=shell,
        memory=memory_store,
        rag=rag_engine,
        skills=skill_catalog,
        pinned_skill=pinned_skill,
    )


def build_usage_limits(config: JarvisConfig) -> UsageLimits:
    """Enforce maximum tool/model turns per user request."""
    return UsageLimits(
        request_limit=config.agent.max_tool_steps + 2,
        tool_calls_limit=config.agent.max_tool_steps,
    )


def create_assistant(
    config: JarvisConfig,
    *,
    model: Model | str | None = None,
) -> Agent[AgentDeps, str]:
    """Build the core PydanticAI personal assistant with local tools, memory, RAG, and skills."""
    base_instructions = (
        f"You are {config.agent.name}, a helpful, concise, local-first personal AI assistant "
        "running on the user's own computer.\n"
        "- Use your local tools when the user asks about files, projects, commands, personal docs, or web info.\n"
        "- Use `search_knowledge_base` to retrieve citation-backed excerpts from indexed local documents.\n"
        "- Use `remember_fact` when the user shares a durable preference or personal fact worth remembering.\n"
        "- Use `load_skill` when a task matches a skill in the skills catalog.\n"
        "- Be transparent about actions taken and never invent file contents or command output.\n"
        "- Respect filesystem and shell safety boundaries; if an action is denied or blocked, "
        "explain why concisely."
    )

    agent: Agent[AgentDeps, str] = Agent(
        model=model,
        deps_type=AgentDeps,
        name=config.agent.name,
        instructions=base_instructions,
        defer_model_check=True,
    )

    @agent.instructions
    def inject_learned_instructions(ctx: RunContext[AgentDeps]) -> str:
        path = ctx.deps.config.evals.resolved_learned_instructions_path()
        if not path.is_file():
            return ""
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            return ""
        return "Learned guidelines from previous local optimization:\n\n" + content

    @agent.instructions
    def inject_long_term_memories(ctx: RunContext[AgentDeps]) -> str:
        if ctx.deps.memory is None:
            return ""
        return ctx.deps.memory.format_for_prompt(limit=20)

    @agent.instructions
    def inject_skills_catalog(ctx: RunContext[AgentDeps]) -> str:
        if ctx.deps.skills is None:
            return ""
        blocks: list[str] = []
        catalog_text = ctx.deps.skills.format_catalog_for_prompt()
        if catalog_text:
            blocks.append(catalog_text)
        if ctx.deps.pinned_skill:
            pinned = ctx.deps.skills.get(ctx.deps.pinned_skill)
            if pinned is not None:
                blocks.append(
                    "Active pinned skill (follow these instructions closely):\n\n"
                    + pinned.render_for_agent()
                )
        return "\n\n".join(blocks)

    @agent.tool
    def list_directory(ctx: RunContext[AgentDeps], path: str = ".") -> str:
        """List files and subdirectories inside an allowed directory path."""
        try:
            return ctx.deps.fs.list_dir(path)
        except PathAccessError as exc:
            return str(exc)

    @agent.tool
    def read_file(ctx: RunContext[AgentDeps], path: str) -> str:
        """Read a UTF-8 text file inside an allowed directory."""
        try:
            return ctx.deps.fs.read_file(path)
        except PathAccessError as exc:
            return str(exc)

    @agent.tool
    def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
        """Write text content to a file inside an allowed directory (creates parent dirs)."""
        try:
            return ctx.deps.fs.write_file(path, content)
        except PathAccessError as exc:
            return str(exc)

    @agent.tool
    async def run_shell(ctx: RunContext[AgentDeps], command: str) -> str:
        """Execute a shell command in the workspace (subject to safety rules and confirmation)."""
        return await ctx.deps.shell.run(command)

    @agent.tool
    def remember_fact(
        ctx: RunContext[AgentDeps], fact: str, category: str = "general"
    ) -> str:
        """Save a durable user preference or personal fact to long-term memory."""
        if ctx.deps.memory is None:
            return "Memory storage is not configured."
        record = ctx.deps.memory.add(fact, category=category)
        return f"Saved memory #{record.id} ({record.category}): {record.content}"

    @agent.tool
    def recall_memories(ctx: RunContext[AgentDeps], query: str = "") -> str:
        """Search saved long-term user memories by keyword (or list recent ones if empty)."""
        if ctx.deps.memory is None:
            return "Memory storage is not configured."
        records = ctx.deps.memory.search(query, limit=10)
        if not records:
            return "No matching memories found."
        return "\n".join(f"- #{r.id} ({r.category}) {r.content}" for r in records)

    @agent.tool
    async def search_knowledge_base(
        ctx: RunContext[AgentDeps], query: str, top_k: int = 5
    ) -> str:
        """Search indexed local documents using semantic vector search and return citations."""
        if ctx.deps.rag is None:
            return "Local knowledge base is not configured."
        try:
            hits = await ctx.deps.rag.search(query, top_k=min(max(top_k, 1), 15))
            return LocalRAG.format_hits(hits)
        except Exception as exc:
            return f"Knowledge base search failed: {exc}"

    @agent.tool
    def list_skills(ctx: RunContext[AgentDeps], query: str = "") -> str:
        """List available on-demand Markdown skills (optionally filtered by keyword)."""
        if ctx.deps.skills is None:
            return "Skills catalog is not configured."
        found = ctx.deps.skills.search(query) if query.strip() else ctx.deps.skills.list_skills()
        if not found:
            return "No matching skills found."
        return "\n".join(f"- {s.name}: {s.description}" for s in found)

    @agent.tool
    def load_skill(ctx: RunContext[AgentDeps], name: str) -> str:
        """Load the full instructions for a named skill from the skills catalog."""
        if ctx.deps.skills is None:
            return "Skills catalog is not configured."
        skill = ctx.deps.skills.get(name)
        if skill is None:
            available = ", ".join(s.name for s in ctx.deps.skills.list_skills()) or "(none)"
            return f"Skill '{name}' not found. Available skills: {available}"
        return skill.render_for_agent()

    if config.tools.allow_web_fetch:

        @agent.tool
        async def search_web(
            ctx: RunContext[AgentDeps], query: str, max_results: int = 5
        ) -> str:
            """Search the web using DuckDuckGo and return top results with URLs."""
            del ctx
            try:
                return await _search_web(query, max_results=min(max(max_results, 1), 10))
            except Exception as exc:
                return f"Web search failed: {exc}"

        @agent.tool
        async def fetch_webpage(ctx: RunContext[AgentDeps], url: str) -> str:
            """Fetch a public HTTP/HTTPS webpage and return its extracted plain text."""
            del ctx
            try:
                return await _fetch_webpage(url)
            except Exception as exc:
                return f"Web fetch failed: {exc}"

    return agent
