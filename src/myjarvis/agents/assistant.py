"""Main local-first personal assistant agent built with PydanticAI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from myjarvis.core.config import JarvisConfig
from myjarvis.tools.filesystem import PathAccessError, ScopedFilesystem
from myjarvis.tools.shell import ConfirmFn, ShellRunner
from myjarvis.tools.web import fetch_webpage as _fetch_webpage
from myjarvis.tools.web import search_web as _search_web


@dataclass(slots=True)
class AgentDeps:
    config: JarvisConfig
    fs: ScopedFilesystem
    shell: ShellRunner


def build_deps(
    config: JarvisConfig,
    *,
    working_dir: Path | None = None,
    confirm_fn: ConfirmFn | None = None,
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
    return AgentDeps(config=config, fs=fs, shell=shell)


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
    """Build the core PydanticAI personal assistant with safe local tools."""
    instructions = (
        f"You are {config.agent.name}, a helpful, concise, local-first personal AI assistant "
        "running on the user's own computer.\n"
        "- Use your local tools when the user asks about files, projects, commands, or web info.\n"
        "- Be transparent about actions taken and never invent file contents or command output.\n"
        "- Respect filesystem and shell safety boundaries; if an action is denied or blocked, "
        "explain why concisely."
    )

    agent: Agent[AgentDeps, str] = Agent(
        model=model,
        deps_type=AgentDeps,
        name=config.agent.name,
        instructions=instructions,
        defer_model_check=True,
    )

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
