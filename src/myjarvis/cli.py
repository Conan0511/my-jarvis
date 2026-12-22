"""Typer + Rich command-line interface for MyJarvis."""

from __future__ import annotations

import asyncio
import fcntl
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import typer
import uvicorn
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from myjarvis.agents.assistant import (
    build_deps,
    build_usage_limits,
    create_assistant,
    select_tool_groups,
    trim_message_history,
)
from myjarvis.core.config import (
    CLOUD_PROVIDER_PRESETS,
    SECRETS_ENV_PATH,
    JarvisConfig,
    load_config,
    save_secret_env,
    update_cloud_config_toml,
)
from myjarvis.core.router import ModelRouter
from myjarvis.evals.bench import BenchStore, run_benchmark
from myjarvis.evals.optimizer import OptimizationStore, OptimizerPolicy, run_optimization
from myjarvis.mcp.manager import MCPManager
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore, SessionStore
from myjarvis.scheduler.digest import BriefingStore, generate_morning_digest
from myjarvis.server.app import create_app
from myjarvis.skills.catalog import SkillCatalog
from myjarvis.tools.fastpath import polish_fastpath_reply, try_fastpath_command
from myjarvis.traces.logger import TraceLogger, extract_tool_calls
from myjarvis.voice.audio import (
    AudioPlayer,
    AudioRecorder,
    detect_audio_backends,
    pcm16_peak,
    pcm16_rms,
    pcm16_to_wav_bytes,
)
from myjarvis.voice.loop import VoiceAssistantLoop
from myjarvis.voice.stt import build_stt
from myjarvis.voice.tts import build_tts, download_piper_voice

app = typer.Typer(
    name="jarvis",
    help="MyJarvis — local-first personal AI agent.",
    no_args_is_help=True,
)
memory_app = typer.Typer(help="Manage long-term personal memories.", no_args_is_help=True)
sessions_app = typer.Typer(help="Manage persisted chat sessions.", no_args_is_help=True)
skills_app = typer.Typer(help="Browse, inspect, and install Markdown skills.", no_args_is_help=True)
mcp_app = typer.Typer(help="Inspect and test configured MCP servers.", no_args_is_help=True)
cloud_app = typer.Typer(
    help="Connect a fast cloud brain (Gemini, Groq, OpenRouter, OpenAI).",
    no_args_is_help=True,
)
voice_service_app = typer.Typer(
    help="Run hands-free 'Hey Jarvis' automatically in the background via systemd --user.",
    no_args_is_help=True,
)

app.add_typer(memory_app, name="memory")
app.add_typer(sessions_app, name="sessions")
app.add_typer(skills_app, name="skills")
app.add_typer(mcp_app, name="mcp")
app.add_typer(cloud_app, name="cloud")
app.add_typer(voice_service_app, name="voice-service")

console = Console()


def _open_db(cfg: JarvisConfig) -> Database:
    return Database(cfg.storage.resolved_db_path())


def _open_skills(cfg: JarvisConfig) -> SkillCatalog:
    base = cfg.config_path.parent if cfg.config_path else Path.cwd()
    return SkillCatalog(cfg.skills.resolved_directories(base_dir=base))


def _confirm_shell_command(command: str) -> bool:
    console.print()
    console.print(Panel(command, title="Shell Command Confirmation", border_style="yellow"))
    return Confirm.ask("Run this command?", default=False)


def _format_connection_hint(cfg: JarvisConfig, exc: Exception) -> str:
    return (
        f"[red]Model request failed:[/red] {exc}\n\n"
        f"Make sure your local model server is running at [cyan]{cfg.local.base_url}[/cyan] "
        f"and the model [cyan]{cfg.local.model}[/cyan] is pulled.\n"
        "Run [bold]jarvis doctor[/bold] to diagnose your setup."
    )


async def _run_turn(
    prompt: str,
    *,
    cfg: JarvisConfig,
    db: Database,
    force_cloud: bool,
    force_local: bool,
    model_override: str | None,
    auto_confirm: bool,
    session_id: str | None = None,
    message_history: list | None = None,
    pinned_skill: str | None = None,
    tool_mode: str | None = None,
) -> tuple[list, int]:
    full_history = list(message_history or [])

    # Instant (<50ms) deterministic fast-path for direct laptop commands
    if not force_cloud and pinned_skill is None and (tool_mode or cfg.agent.tool_mode) != "none":
        t_fp = time.perf_counter()
        fp = try_fastpath_command(prompt, cfg)
        if fp is not None:
            latency_ms = max(1, int((time.perf_counter() - t_fp) * 1000))
            reply_text = polish_fastpath_reply(fp.tool_name, fp.response, cfg)
            console.print(f"[dim]route: local • fastpath ({fp.tool_name})[/dim]")
            console.print(reply_text, markup=False, highlight=False)
            fp_msgs = [
                ModelRequest(parts=[UserPromptPart(content=prompt)]),
                ModelResponse(parts=[TextPart(content=reply_text)]),
            ]
            all_messages = [*full_history, *fp_msgs]
            if session_id:
                SessionStore(db).save_messages(session_id, all_messages)
            trace_id = TraceLogger(db).log_run(
                session_id=session_id,
                route_target="local",
                model_name="fastpath",
                prompt=prompt,
                response=reply_text,
                tool_calls=[{"tool": fp.tool_name, "args": fp.tool_args}],
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
            )
            console.print(f"[dim]trace #{trace_id} • {latency_ms}ms • 0 LLM tokens[/dim]")
            return all_messages, trace_id

    effective_tool_mode = tool_mode or cfg.agent.tool_mode
    local_groups = select_tool_groups(
        prompt,
        tool_mode=effective_tool_mode,
        pinned_skill=pinned_skill,
        route_target="local",
        recent_history=full_history,
    )
    router = ModelRouter(cfg)
    effective_max_tokens = (
        max(cfg.local.max_tokens, cfg.tools.tool_max_tokens)
        if local_groups
        else cfg.local.max_tokens
    )
    decision = router.decide(
        prompt,
        force_cloud=force_cloud,
        force_local=force_local,
        model_override=model_override,
        max_tokens=effective_max_tokens,
    )
    tool_groups = select_tool_groups(
        prompt,
        tool_mode=effective_tool_mode,
        pinned_skill=pinned_skill,
        route_target=decision.target,
        recent_history=full_history,
    )

    mcp_toolsets = MCPManager(cfg).build_toolsets() if tool_groups else []

    skill_note = f" • skill: {pinned_skill}" if pinned_skill else ""
    tools_note = f" • tools: {','.join(sorted(tool_groups))}" if tool_groups else " • fast (no tools)"
    mcp_note = f" • mcp: {len(mcp_toolsets)}" if mcp_toolsets else ""
    console.print(
        f"[dim]route: {decision.target} • {decision.model_name} ({decision.reason})"
        f"{tools_note}{skill_note}{mcp_note}[/dim]"
    )

    confirm_fn = (lambda _: True) if auto_confirm else _confirm_shell_command
    skills_catalog = _open_skills(cfg)
    deps = build_deps(
        cfg,
        confirm_fn=confirm_fn,
        db=db,
        skills=skills_catalog,
        pinned_skill=pinned_skill,
    )
    agent = create_assistant(cfg, model=decision.model, tool_groups=tool_groups)
    limits = build_usage_limits(cfg)
    prompt_history = trim_message_history(
        full_history,
        max_messages=(
            max(cfg.agent.max_history_messages, 12)
            if decision.target == "cloud"
            else cfg.agent.max_history_messages
        ),
    )

    started = time.perf_counter()
    active_target = decision.target
    active_model_name = decision.model_name
    try:
        async with agent.run_stream(
            prompt,
            deps=deps,
            message_history=prompt_history,
            usage_limits=limits,
            toolsets=mcp_toolsets or None,
        ) as result:
            collected: list[str] = []
            async for delta in result.stream_text(delta=True):
                collected.append(delta)
                console.print(delta, end="", markup=False, highlight=False)
            console.print()

            response_text = "".join(collected)
            new_messages = list(result.new_messages())
            all_messages = [*full_history, *new_messages]
            usage = result.usage
    except Exception as exc:
        if decision.target == "cloud" and not force_cloud and cfg.cloud.fallback_to_local:
            console.print(
                f"\n[yellow]Cloud brain unavailable ({exc}); falling back to local {cfg.local.model}...[/yellow]"
            )
            local_model = router.build_local_model(max_tokens=effective_max_tokens)
            local_agent = create_assistant(cfg, model=local_model, tool_groups=tool_groups)
            local_history = trim_message_history(
                full_history, max_messages=cfg.agent.max_history_messages
            )
            active_target = "local"
            active_model_name = cfg.local.model
            try:
                async with local_agent.run_stream(
                    prompt,
                    deps=deps,
                    message_history=local_history,
                    usage_limits=limits,
                    toolsets=mcp_toolsets or None,
                ) as result:
                    collected = []
                    async for delta in result.stream_text(delta=True):
                        collected.append(delta)
                        console.print(delta, end="", markup=False, highlight=False)
                    console.print()

                    response_text = "".join(collected)
                    new_messages = list(result.new_messages())
                    all_messages = [*full_history, *new_messages]
                    usage = result.usage
            except Exception as local_exc:
                console.print(_format_connection_hint(cfg, local_exc))
                raise typer.Exit(code=1) from local_exc
        else:
            console.print(_format_connection_hint(cfg, exc))
            raise typer.Exit(code=1) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

    if session_id:
        SessionStore(db).save_messages(session_id, all_messages)

    trace_id = TraceLogger(db).log_run(
        session_id=session_id,
        route_target=active_target,
        model_name=active_model_name,
        prompt=prompt,
        response=response_text,
        tool_calls=extract_tool_calls(new_messages),
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    console.print(
        f"[dim]trace #{trace_id} • {latency_ms}ms • {input_tokens} in / {output_tokens} out[/dim]"
    )
    return all_messages, trace_id


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Question or task for Jarvis."),
    cloud: bool = typer.Option(False, "--cloud", help="Force cloud fallback model."),
    local: bool = typer.Option(False, "--local", help="Force local model."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override model name."),
    skill: str | None = typer.Option(None, "--skill", help="Pin a named Markdown skill."),
    tools: str | None = typer.Option(
        None, "--tools", help="Tool loading mode: 'auto' (fast), 'all', or 'none'."
    ),
    session: str | None = typer.Option(
        None, "--session", "-s", help="Optional session ID to load and save history."
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve shell commands."),
) -> None:
    """Run a single-shot prompt against your local-first agent."""
    cfg = load_config(config_path)
    if skill and _open_skills(cfg).get(skill) is None:
        console.print(f"[red]Skill '{skill}' not found.[/red] Run `jarvis skills list`.")
        raise typer.Exit(code=1)

    db = _open_db(cfg)
    history = SessionStore(db).load_messages(session) if session else None

    asyncio.run(
        _run_turn(
            prompt,
            cfg=cfg,
            db=db,
            force_cloud=cloud,
            force_local=local,
            model_override=model,
            auto_confirm=yes,
            session_id=session,
            message_history=history,
            pinned_skill=skill,
            tool_mode=tools,
        )
    )


@app.command()
def chat(
    session: str = typer.Option("default", "--session", "-s", help="Persistent session name."),
    skill: str | None = typer.Option(None, "--skill", help="Pin a skill for this chat session."),
    cloud: bool = typer.Option(False, "--cloud", help="Start session routed to cloud."),
    local: bool = typer.Option(False, "--local", help="Force local-only routing."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override model name."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve shell commands."),
) -> None:
    """Start a persistent interactive multi-turn chat session."""
    cfg = load_config(config_path)
    db = _open_db(cfg)
    sessions = SessionStore(db)
    memories = MemoryStore(db)
    traces = TraceLogger(db)
    catalog = _open_skills(cfg)

    force_cloud = cloud
    force_local = local
    pinned_skill = skill
    history = sessions.load_messages(session)
    last_trace_id: int | None = None

    restored_note = f"Restored **{len(history)}** messages." if history else "Fresh session."
    if not force_cloud:
        threading.Thread(
            target=lambda: asyncio.run(ModelRouter(cfg).warmup_local_model(model)),
            daemon=True,
        ).start()
    console.print(
        Panel(
            Markdown(
                f"**{cfg.agent.name}** is ready (`{cfg.local.model}` @ `{cfg.local.base_url}`).  \n"
                f"Session: `{session}` • {restored_note} • Skills loaded: **{len(catalog.list_skills())}**\n\n"
                "Commands: `/skills` • `/skill <name|off>` • `/remember <fact>` • `/rate +1|-1` • `/sessions` • `/clear` • `/local` • `/cloud` • `/exit`"
            ),
            title="MyJarvis Chat",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_input = console.input("\n[bold cyan]you>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if user_input == "/clear":
            history.clear()
            sessions.delete_session(session)
            console.print(f"[dim]Cleared session '{session}'.[/dim]")
            continue
        if user_input == "/skills":
            found = catalog.list_skills()
            if not found:
                console.print("[dim]No skills found.[/dim]")
            else:
                for item in found:
                    console.print(f"  • [cyan]{item.name}[/cyan]: {item.description}")
            continue
        if user_input.startswith("/skill "):
            arg = user_input[len("/skill ") :].strip()
            if arg in {"off", "none", "clear"}:
                pinned_skill = None
                console.print("[dim]Unpinned active skill.[/dim]")
            elif catalog.get(arg) is not None:
                pinned_skill = arg
                console.print(f"[green]Pinned skill:[/green] {pinned_skill}")
            else:
                console.print(f"[yellow]Skill '{arg}' not found.[/yellow] Type `/skills` to list.")
            continue
        if user_input == "/sessions":
            items = sessions.list_sessions()
            if not items:
                console.print("[dim]No saved sessions yet.[/dim]")
            else:
                for item in items:
                    console.print(
                        f"  • [cyan]{item.session_id}[/cyan] ({item.message_count} msgs, updated {item.updated_at})"
                    )
            continue
        if user_input.startswith("/remember "):
            fact = user_input[len("/remember ") :].strip()
            if fact:
                rec = memories.add(fact)
                console.print(f"[green]Remembered #{rec.id}:[/green] {rec.content}")
            continue
        if user_input.startswith("/rate "):
            raw_val = user_input[len("/rate ") :].strip()
            if last_trace_id is None:
                console.print("[yellow]No trace yet in this chat to rate.[/yellow]")
                continue
            if raw_val in {"+1", "1", "up", "good"}:
                traces.rate_trace(last_trace_id, 1)
                console.print(f"[green]Rated trace #{last_trace_id} as +1.[/green]")
            elif raw_val in {"-1", "down", "bad"}:
                traces.rate_trace(last_trace_id, -1)
                console.print(f"[yellow]Rated trace #{last_trace_id} as -1.[/yellow]")
            else:
                console.print("[dim]Usage: /rate +1 or /rate -1[/dim]")
            continue
        if user_input == "/cloud":
            force_cloud, force_local = True, False
            console.print("[dim]Switched routing mode to cloud.[/dim]")
            continue
        if user_input == "/local":
            force_cloud, force_local = False, True
            console.print("[dim]Switched routing mode to local-only.[/dim]")
            continue
        if user_input == "/help":
            console.print(
                "[dim]/skills • /skill <name|off> • /remember <fact> • /rate +1|-1 • /sessions • /clear • /local • /cloud • /exit[/dim]"
            )
            continue

        console.print(f"[bold green]{cfg.agent.name.lower()}>[/bold green] ", end="")
        try:
            history, last_trace_id = asyncio.run(
                _run_turn(
                    user_input,
                    cfg=cfg,
                    db=db,
                    force_cloud=force_cloud,
                    force_local=force_local,
                    model_override=model,
                    auto_confirm=yes,
                    session_id=session,
                    message_history=history,
                    pinned_skill=pinned_skill,
                )
            )
        except typer.Exit:
            continue


@app.command()
def index(
    path: Path = typer.Argument(..., help="File or directory to index into local RAG."),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index unchanged files."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Index local notes, docs, or code into sqlite-vec for semantic search."""
    cfg = load_config(config_path)
    db = _open_db(cfg)
    rag = LocalRAG.from_config(cfg, db)

    try:
        report = asyncio.run(rag.index_path(path, force=force))
    except Exception as exc:
        console.print(
            f"[red]Indexing failed:[/red] {exc}\n"
            f"Ensure Ollama is running and embedding model [cyan]{cfg.rag.embedding_model}[/cyan] "
            f"is installed: [bold]ollama pull {cfg.rag.embedding_model}[/bold]"
        )
        raise typer.Exit(code=1) from exc

    console.print(
        Panel(
            f"Scanned: [bold]{report.files_scanned}[/bold] files\n"
            f"Indexed: [green]{report.files_indexed}[/green] files "
            f"([bold]{report.chunks_indexed}[/bold] chunks)\n"
            f"Skipped (unchanged): [dim]{report.files_skipped}[/dim]",
            title="Local RAG Index Complete",
            border_style="green",
        )
    )


@app.command()
def search(
    query: str = typer.Argument(..., help="Semantic search query over indexed documents."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Search your indexed local documents directly."""
    cfg = load_config(config_path)
    db = _open_db(cfg)
    rag = LocalRAG.from_config(cfg, db)

    try:
        hits = asyncio.run(rag.search(query, top_k=top_k))
    except Exception as exc:
        console.print(f"[red]Search failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(LocalRAG.format_hits(hits))


@skills_app.command("list")
def skills_list(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """List all discovered Markdown skills."""
    cfg = load_config(config_path)
    skills = _open_skills(cfg).list_skills()
    if not skills:
        console.print("[dim]No skills found in configured skill directories.[/dim]")
        return

    table = Table(title="Markdown Skills Catalog", header_style="bold cyan")
    table.add_column("Name", style="cyan")
    table.add_column("Tags", style="dim")
    table.add_column("Description")
    table.add_column("Source", style="dim")
    for s in skills:
        table.add_row(s.name, ", ".join(s.tags) or "-", s.description, str(s.source_path))
    console.print(table)


@skills_app.command("show")
def skills_show(
    name: str = typer.Argument(..., help="Name of the skill to view."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Display the full instructions of a Markdown skill."""
    cfg = load_config(config_path)
    skill = _open_skills(cfg).get(name)
    if skill is None:
        console.print(f"[yellow]Skill '{name}' not found.[/yellow]")
        raise typer.Exit(code=1)
    console.print(Panel(Markdown(skill.body), title=f"Skill: {skill.name}", border_style="cyan"))


@skills_app.command("install")
def skills_install(
    source: str = typer.Argument(..., help="Local .md file, folder, or HTTP(S) raw SKILL.md URL."),
    name: str | None = typer.Option(None, "--name", "-n", help="Optional custom skill name."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Install a Markdown skill into your local skills directory."""
    cfg = load_config(config_path)
    catalog = _open_skills(cfg)
    try:
        installed = asyncio.run(catalog.install_from_source(source, name=name))
    except Exception as exc:
        console.print(f"[red]Failed to install skill:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Installed skill '{installed.name}'[/green] → {installed.source_path}"
    )


@mcp_app.command("list")
def mcp_list(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """List configured MCP servers from config.toml."""
    cfg = load_config(config_path)
    servers = MCPManager(cfg).all_servers()
    if not servers:
        console.print(
            "[dim]No MCP servers configured. Add [[mcp.servers]] entries in config.toml.[/dim]"
        )
        return

    table = Table(title="Configured MCP Servers", header_style="bold cyan")
    table.add_column("Name", style="cyan")
    table.add_column("Enabled")
    table.add_column("Transport")
    table.add_column("Target")
    table.add_column("Prefix", style="dim")
    for s in servers:
        target = s.url if s.transport.lower() in {"sse", "http", "streamable-http"} else f"{s.command} {' '.join(s.args)}".strip()
        table.add_row(
            s.name,
            "[green]yes[/green]" if s.enabled else "[dim]no[/dim]",
            s.transport,
            target,
            s.tool_prefix or "-",
        )
    console.print(table)


@mcp_app.command("check")
def mcp_check(
    name: str | None = typer.Argument(None, help="Optional single server name to probe."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Connect to enabled MCP server(s) and list their available tools."""
    cfg = load_config(config_path)
    manager = MCPManager(cfg)
    targets = manager.all_servers() if name else manager.enabled_servers()
    if name:
        targets = [s for s in targets if s.name == name]

    if not targets:
        console.print("[dim]No matching enabled MCP servers to check.[/dim]")
        return

    for server in targets:
        result = asyncio.run(manager.probe_server(server))
        if result.ok:
            tools_str = ", ".join(result.tools) or "(no tools advertised)"
            console.print(
                f"[green]OK[/green] [bold]{result.name}[/bold] ({result.transport}): {tools_str}"
            )
        else:
            console.print(
                f"[red]FAIL[/red] [bold]{result.name}[/bold] ({result.transport}): {result.error}"
            )


@memory_app.command("list")
def memory_list(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """List saved long-term personal memories."""
    cfg = load_config(config_path)
    items = MemoryStore(_open_db(cfg)).list_all()
    if not items:
        console.print("[dim]No long-term memories stored yet.[/dim]")
        return

    table = Table(title="Long-Term Memories", header_style="bold cyan")
    table.add_column("ID", style="dim")
    table.add_column("Category")
    table.add_column("Content")
    table.add_column("Updated", style="dim")
    for item in items:
        table.add_row(str(item.id), item.category, item.content, item.updated_at)
    console.print(table)


@memory_app.command("add")
def memory_add(
    content: str = typer.Argument(..., help="Fact or preference to remember."),
    category: str = typer.Option("general", "--category", "-t", help="Memory category."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Add a fact or preference to long-term memory."""
    cfg = load_config(config_path)
    rec = MemoryStore(_open_db(cfg)).add(content, category=category)
    console.print(f"[green]Saved memory #{rec.id}[/green] ({rec.category}): {rec.content}")


@memory_app.command("forget")
def memory_forget(
    memory_id: int = typer.Argument(..., help="Numeric ID of the memory to delete."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Delete a stored long-term memory by ID."""
    cfg = load_config(config_path)
    deleted = MemoryStore(_open_db(cfg)).delete(memory_id)
    if deleted:
        console.print(f"[green]Deleted memory #{memory_id}.[/green]")
    else:
        console.print(f"[yellow]Memory #{memory_id} not found.[/yellow]")


@sessions_app.command("list")
def sessions_list(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """List saved conversation sessions."""
    cfg = load_config(config_path)
    items = SessionStore(_open_db(cfg)).list_sessions()
    if not items:
        console.print("[dim]No saved sessions yet.[/dim]")
        return

    table = Table(title="Saved Sessions", header_style="bold cyan")
    table.add_column("Session ID")
    table.add_column("Messages")
    table.add_column("Updated", style="dim")
    for item in items:
        table.add_row(item.session_id, str(item.message_count), item.updated_at)
    console.print(table)


@sessions_app.command("delete")
def sessions_delete(
    session_id: str = typer.Argument(..., help="Session ID to delete."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Delete a saved session."""
    cfg = load_config(config_path)
    if SessionStore(_open_db(cfg)).delete_session(session_id):
        console.print(f"[green]Deleted session '{session_id}'.[/green]")
    else:
        console.print(f"[yellow]Session '{session_id}' not found.[/yellow]")


@app.command()
def traces(
    limit: int = typer.Option(15, "--limit", "-n", help="Number of recent traces to display."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Inspect recent execution traces and local-first telemetry stats."""
    cfg = load_config(config_path)
    logger = TraceLogger(_open_db(cfg))
    stats = logger.stats()
    recent = logger.recent(limit=limit)

    console.print(
        Panel(
            f"Runs: [bold]{stats.total_runs}[/bold] "
            f"(Local: [green]{stats.local_runs}[/green] / {stats.local_ratio:.0%} • "
            f"Cloud: [cyan]{stats.cloud_runs}[/cyan])\n"
            f"Avg latency: [bold]{stats.avg_latency_ms:.0f}ms[/bold] • "
            f"Tokens: {stats.total_input_tokens} in / {stats.total_output_tokens} out • "
            f"Ratings: [green]+{stats.positive_ratings}[/green] / [red]-{stats.negative_ratings}[/red]",
            title="Trace Summary",
            border_style="cyan",
        )
    )

    if not recent:
        console.print("[dim]No execution traces logged yet.[/dim]")
        return

    table = Table(title=f"Recent Traces (last {len(recent)})", header_style="bold cyan")
    table.add_column("ID", style="dim")
    table.add_column("Route")
    table.add_column("Model")
    table.add_column("Tools")
    table.add_column("Latency")
    table.add_column("Prompt")
    table.add_column("Rate")

    for rec in recent:
        tool_names = ", ".join(tc["tool"] for tc in rec.tool_calls) or "-"
        short_prompt = rec.prompt if len(rec.prompt) <= 42 else rec.prompt[:39] + "..."
        rate_str = "+1" if rec.rating > 0 else ("-1" if rec.rating < 0 else "0")
        table.add_row(
            str(rec.id),
            rec.route_target,
            rec.model_name,
            tool_names,
            f"{rec.latency_ms}ms",
            short_prompt,
            rate_str,
        )
    console.print(table)


@app.command()
def doctor(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Check Python, config, Ollama, SQLite/RAG, Skills, and MCP readiness."""
    cfg = load_config(config_path)
    router = ModelRouter(cfg)
    status = asyncio.run(router.check_local_health())
    db = _open_db(cfg)
    rag_stats = LocalRAG.from_config(cfg, db).stats()
    trace_stats = TraceLogger(db).stats()
    skills_found = _open_skills(cfg).list_skills()
    mcp_manager = MCPManager(cfg)

    embed_installed = any(
        m == cfg.rag.embedding_model or m.split(":")[0] == cfg.rag.embedding_model.split(":")[0]
        for m in status.available_models
    )

    table = Table(title="MyJarvis Doctor", show_header=True, header_style="bold cyan")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row(
        "Python",
        "[green]OK[/green]",
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    table.add_row(
        "Config",
        "[green]Loaded[/green]" if cfg.config_path else "[yellow]Defaults[/yellow]",
        str(cfg.config_path) if cfg.config_path else "No config.toml found (using defaults)",
    )
    table.add_row(
        "SQLite + vec",
        "[green]Ready[/green]",
        f"{db.db_path} ({trace_stats.total_runs} traces, "
        f"{rag_stats.indexed_files} files / {rag_stats.indexed_chunks} RAG chunks)",
    )
    table.add_row(
        "Skills",
        "[green]Loaded[/green]" if skills_found else "[dim]None[/dim]",
        f"{len(skills_found)} skills (" + (", ".join(s.name for s in skills_found) or "none") + ")",
    )
    table.add_row(
        "MCP Servers",
        "[green]Enabled[/green]" if mcp_manager.enabled_servers() else "[dim]None enabled[/dim]",
        f"{len(mcp_manager.enabled_servers())} enabled / {len(mcp_manager.all_servers())} configured",
    )
    backends = detect_audio_backends()
    tts_backend = LocalTTS(
        piper_voice=cfg.voice.piper_voice,
        voices_dir=cfg.voice.resolved_voices_dir(),
    ).active_backend
    voice_ok = bool(backends.recorder and backends.player)
    table.add_row(
        "Voice Stack",
        "[green]Ready[/green]" if voice_ok else "[yellow]Partial[/yellow]",
        f"mic={backends.recorder or 'none'}, spk={backends.player or 'none'}, "
        f"stt={cfg.voice.whisper_model}, tts={tts_backend}",
    )
    table.add_row(
        "Local Endpoint",
        "[green]Reachable[/green]" if status.reachable else "[red]Unreachable[/red]",
        status.base_url if status.reachable else f"{status.base_url} ({status.error})",
    )
    table.add_row(
        "Local Model",
        "[green]Ready[/green]" if status.model_installed else "[yellow]Missing[/yellow]",
        status.configured_model
        + ("" if status.model_installed else f" (run: ollama pull {status.configured_model})"),
    )
    table.add_row(
        "Embedding Model",
        "[green]Ready[/green]" if embed_installed else "[yellow]Missing[/yellow]",
        cfg.rag.embedding_model
        + ("" if embed_installed else f" (run: ollama pull {cfg.rag.embedding_model})"),
    )
    cloud_ready = cfg.cloud.enabled and bool(cfg.cloud.api_key)
    table.add_row(
        "Cloud Fallback",
        "[green]Enabled[/green]" if cloud_ready else "[dim]Disabled[/dim]",
        f"{cfg.cloud.model} via {cfg.cloud.api_key_env}",
    )

    console.print(table)

    if status.available_models:
        console.print(
            "[dim]Installed local models:[/dim] " + ", ".join(status.available_models)
        )


@app.command()
def digest(
    fresh: bool = typer.Option(False, "--fresh", "-f", help="Generate a brand-new briefing now."),
    focus: str | None = typer.Option(None, "--focus", help="Optional extra focus topic for today."),
    speak: bool = typer.Option(False, "--speak", help="Read the briefing aloud using local TTS."),
    list_all: bool = typer.Option(False, "--list", "-l", help="List previously saved briefings."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """View or generate your local-first Morning Briefing."""
    cfg = load_config(config_path)
    db = _open_db(cfg)
    store = BriefingStore(db)

    if list_all:
        items = store.list_recent(limit=20)
        if not items:
            console.print("[dim]No briefings generated yet. Run `jarvis digest --fresh`.[/dim]")
            return
        table = Table(title="Saved Briefings", header_style="bold cyan")
        table.add_column("ID", style="dim")
        table.add_column("Job")
        table.add_column("Title")
        table.add_column("Model", style="dim")
        table.add_column("Created", style="dim")
        for item in items:
            table.add_row(str(item.id), item.job_name, item.title, item.model_name, item.created_at)
        console.print(table)
        return

    briefing = None if fresh else store.latest("morning_digest")
    if briefing is None:
        console.print("[dim]Generating fresh Morning Briefing locally...[/dim]")
        try:
            briefing = asyncio.run(generate_morning_digest(cfg, db, extra_focus=focus))
        except Exception as exc:
            console.print(_format_connection_hint(cfg, exc))
            raise typer.Exit(code=1) from exc

    console.print(
        Panel(
            Markdown(briefing.content),
            title=f"{briefing.title} ({briefing.model_name})",
            border_style="green",
        )
    )
    if speak:
        tts = LocalTTS(
            piper_voice=cfg.voice.piper_voice,
            voices_dir=cfg.voice.resolved_voices_dir(),
        )
        console.print(f"[dim]Speaking briefing via {tts.active_backend}...[/dim]")
        tts.speak(briefing.content)


@app.command()
def serve(
    host: str | None = typer.Option(None, "--host", help="Bind host (default from config.toml)."),
    port: int | None = typer.Option(None, "--port", "-p", help="Bind port (default from config.toml)."),
    no_scheduler: bool = typer.Option(False, "--no-scheduler", help="Disable background cron jobs."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Start the local FastAPI backend + bundled Web GUI server."""
    cfg = load_config(config_path)
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port
    api_app = create_app(cfg, start_scheduler=not no_scheduler)

    console.print(
        f"[green]MyJarvis server running at[/green] [bold cyan]http://{bind_host}:{bind_port}[/bold cyan]"
    )
    uvicorn.run(api_app, host=bind_host, port=bind_port, log_level="info")


@app.command()
def gui(
    host: str | None = typer.Option(None, "--host", help="Bind host (default from config.toml)."),
    port: int | None = typer.Option(None, "--port", "-p", help="Bind port (default from config.toml)."),
    no_scheduler: bool = typer.Option(False, "--no-scheduler", help="Disable background cron jobs."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Launch MyJarvis locally and open the graphical web interface in your browser."""
    cfg = load_config(config_path)
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port
    url = f"http://{bind_host}:{bind_port}"

    def _open_browser() -> None:
        time.sleep(1.0)
        webbrowser.open(url)

    threading.Thread(target=_open_browser, daemon=True).start()
    api_app = create_app(cfg, start_scheduler=not no_scheduler)
    console.print(f"[green]Launching MyJarvis GUI at[/green] [bold cyan]{url}[/bold cyan]")
    uvicorn.run(api_app, host=bind_host, port=bind_port, log_level="info")


@app.command()
def bench(
    suite: Path | None = typer.Option(None, "--suite", help="Path to custom benchmark JSON suite."),
    max_samples: int | None = typer.Option(None, "--max-samples", "-n", help="Limit tasks run."),
    skill: str | None = typer.Option(None, "--skill", help="Benchmark with a pinned skill."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override model name."),
    cloud: bool = typer.Option(False, "--cloud", help="Run benchmark against cloud model."),
    history: bool = typer.Option(False, "--history", help="Show previous benchmark runs."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Benchmark accuracy, latency, tok/s, energy (J), cost, and Intelligence-Per-Watt."""
    cfg = load_config(config_path)
    db = _open_db(cfg)

    if history:
        runs = BenchStore(db).list_recent(limit=20)
        if not runs:
            console.print("[dim]No benchmark runs recorded yet. Run `jarvis bench`.[/dim]")
            return
        table = Table(title="Benchmark History", header_style="bold cyan")
        table.add_column("ID", style="dim")
        table.add_column("Model")
        table.add_column("Route")
        table.add_column("Skill", style="dim")
        table.add_column("Accuracy")
        table.add_column("Latency")
        table.add_column("Tok/s")
        table.add_column("Energy")
        table.add_column("Score/J")
        table.add_column("Cost")
        for r in runs:
            table.add_row(
                str(r.id),
                r.model_name,
                r.route_target,
                r.skill_name or "-",
                f"{r.accuracy:.0%} ({r.passed}/{r.samples})",
                f"{r.avg_latency_ms:.0f}ms",
                f"{r.tokens_per_sec:.1f}",
                f"{r.energy_joules:.1f}J ({r.energy_source})",
                f"{r.score_per_joule:.2f}",
                f"${r.estimated_cost_usd:.4f}",
            )
        console.print(table)
        return

    console.print("[dim]Running local-first efficiency benchmark...[/dim]")
    try:
        record = asyncio.run(
            run_benchmark(
                cfg,
                db,
                suite_path=suite,
                max_samples=max_samples,
                force_cloud=cloud,
                model_override=model,
                skill_name=skill,
            )
        )
    except Exception as exc:
        console.print(f"[red]Benchmark failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Benchmark #{record.id}: {record.suite_name}", header_style="bold cyan")
    table.add_column("Task")
    table.add_column("Category", style="dim")
    table.add_column("Result")
    table.add_column("Latency")
    table.add_column("Energy")
    table.add_column("Notes")
    for item in record.details:
        status_str = "[green]PASS[/green]" if item["passed"] else "[red]FAIL[/red]"
        table.add_row(
            item["task_id"],
            item["category"],
            status_str,
            f"{item['latency_ms']}ms",
            f"{item['energy_joules']:.2f}J",
            item["reason"],
        )
    console.print(table)

    console.print(
        Panel(
            f"Model: [bold]{record.model_name}[/bold] ({record.route_target}) • "
            f"Accuracy: [bold green]{record.accuracy:.0%}[/bold green] ({record.passed}/{record.samples})\n"
            f"Avg Latency: [bold]{record.avg_latency_ms:.0f}ms[/bold] • "
            f"Throughput: [bold]{record.tokens_per_sec:.1f} tok/s[/bold]\n"
            f"Energy: [bold]{record.energy_joules:.2f} J[/bold] ({record.energy_source}) • "
            f"Score/Joule: [bold cyan]{record.score_per_joule:.3f}[/bold cyan] • "
            f"Est. Cost: [bold]${record.estimated_cost_usd:.4f}[/bold]",
            title="Intelligence-Per-Watt Summary",
            border_style="green",
        )
    )


@app.command()
def optimize(
    target: str = typer.Option("system", "--target", "-t", help="'system' or 'skill:<name>'."),
    skill: str | None = typer.Option(None, "--skill", help="Shortcut for --target skill:<name>."),
    policy: str = typer.Option("builtin", "--policy", "-p", help="'builtin' or 'dspy'."),
    apply: bool = typer.Option(False, "--apply", help="Write optimized instructions (with .bak backup)."),
    max_traces: int = typer.Option(20, "--max-traces", help="Max local traces to analyze."),
    cloud: bool = typer.Option(False, "--cloud", help="Use cloud model for optimization."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override optimizer model."),
    history: bool = typer.Option(False, "--history", help="Show past optimization runs."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Optimize system guidelines or a Markdown skill from your local trace history."""
    cfg = load_config(config_path)
    db = _open_db(cfg)

    if history:
        runs = OptimizationStore(db).list_recent(limit=20)
        if not runs:
            console.print("[dim]No optimization runs recorded yet.[/dim]")
            return
        table = Table(title="Optimization History", header_style="bold cyan")
        table.add_column("ID", style="dim")
        table.add_column("Policy")
        table.add_column("Target")
        table.add_column("Applied")
        table.add_column("Traces")
        table.add_column("Summary")
        for r in runs:
            table.add_row(
                str(r.id),
                r.policy,
                r.target,
                "[green]yes[/green]" if r.applied else "[dim]dry-run[/dim]",
                str(r.traces_used),
                r.summary,
            )
        console.print(table)
        return

    resolved_target = f"skill:{skill}" if skill else target
    if policy not in {"builtin", "dspy"}:
        console.print("[red]Invalid --policy.[/red] Choose 'builtin' or 'dspy'.")
        raise typer.Exit(code=1)

    console.print(
        f"[dim]Optimizing {resolved_target} using policy='{policy}' (apply={apply})...[/dim]"
    )
    try:
        res = asyncio.run(
            run_optimization(
                cfg,
                db,
                target=resolved_target,
                policy=policy,  # type: ignore[arg-type]
                apply=apply,
                max_traces=max_traces,
                force_cloud=cloud,
                model_override=model,
            )
        )
    except Exception as exc:
        console.print(f"[red]Optimization failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    status_line = (
        f"[green]Applied to[/green] {res.target_path}"
        + (f" (backup: {res.backup_path})" if res.backup_path else "")
        if res.record.applied
        else f"[yellow]Dry-run preview[/yellow] — pass [bold]--apply[/bold] to write {res.target_path}"
    )
    console.print(
        Panel(
            f"{res.record.summary}\n\n{status_line}\n\n{res.record.diff_text}",
            title=f"Optimization #{res.record.id} ({res.record.policy} • {res.record.target})",
            border_style="cyan",
        )
    )


@app.command()
def voice(
    mode: str | None = typer.Option(
        None,
        "--mode",
        "-M",
        help="Voice mode: 'wake' (automatic hands-free Hey Jarvis), 'hold' (long-press key & release), 'ptt' (Enter + VAD), or 'once'. Defaults to voice.default_mode in config.toml.",
    ),
    key: str | None = typer.Option(
        None,
        "--key",
        "-k",
        help="Hold-to-talk key for --mode hold (default from config.toml: 'space', or 'v', 't').",
    ),
    session: str = typer.Option("voice", "--session", "-s", help="Persistent session ID."),
    skill: str | None = typer.Option(None, "--skill", help="Optional pinned Markdown skill."),
    cloud: bool = typer.Option(False, "--cloud", help="Force cloud fallback model."),
    local: bool = typer.Option(False, "--local", help="Force local-only model."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override LLM model name."),
    no_speak: bool = typer.Option(False, "--no-speak", help="Print replies without TTS audio."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Start voice mode (hands-free 'Hey Jarvis' wake word or hold-to-talk)."""
    cfg = load_config(config_path)
    effective_mode = (mode or cfg.voice.default_mode or "wake").strip().lower()
    if effective_mode not in {"hold", "wake", "ptt", "once"}:
        console.print("[red]Invalid --mode.[/red] Choose 'wake', 'hold', 'ptt', or 'once'.")
        raise typer.Exit(code=1)

    # Single-instance lock so two voice listeners never double-talk over each other!
    voice_lock_path = Path.home() / ".myjarvis" / "voice.lock"
    voice_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = voice_lock_path.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()
    except BlockingIOError:
        lock_fh.close()
        console.print(
            "[yellow]Jarvis is already listening in another process (likely the background `myjarvis-voice.service`).[/yellow]\n"
            "Just say [bold]'Hey Jarvis'[/bold] out loud — no second terminal needed!\n"
            "[dim]If you want to run in this terminal instead, stop the background service first with: `jarvis voice-service stop`[/dim]"
        )
        raise typer.Exit(code=1) from None

    hold_key = key or cfg.voice.hold_key
    db = _open_db(cfg)
    backends = detect_audio_backends()
    tts = build_tts(cfg)

    def _on_transcript(text: str) -> None:
        console.print(f"\n[bold cyan]you>[/bold cyan] {text}")
        console.print(f"[bold green]{cfg.agent.name.lower()}>[/bold green] ", end="")

    def _on_delta(delta: str) -> None:
        console.print(delta, end="", markup=False, highlight=False)

    loop = VoiceAssistantLoop(
        cfg,
        db,
        session_id=session,
        pinned_skill=skill,
        force_cloud=cloud,
        force_local=local,
        model_override=model,
        speak_replies=not no_speak and cfg.voice.speak_replies,
        tts=tts,
        on_status=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        on_transcript=_on_transcript,
        on_text_delta=_on_delta,
    )

    trigger_hint = (
        f"Hold [bold]{hold_key.upper()}[/bold] to speak (or barge-in while talking) • [bold]ESC[/bold]/[bold]S[/bold] stop talking • [bold]q[/bold] quit"
        if effective_mode == "hold"
        else f"Hands-free wake phrase: [bold]{cfg.voice.wake_word.replace('_', ' ')}[/bold] (local gate, 0 idle API calls) • [bold]Ctrl+C[/bold] to stop"
    )
    stt_label = getattr(loop.stt, "label", f"faster-whisper ({cfg.voice.whisper_model})")
    console.print(
        Panel(
            f"Mode: [bold cyan]{effective_mode}[/bold cyan] • {trigger_hint}\n"
            f"Mic: {backends.recorder or 'none'} • Speaker: {backends.player or 'none'}\n"
            f"STT: {stt_label} • TTS: {tts.active_backend} (stream={cfg.voice.stream_tts})",
            title="MyJarvis Voice Mode",
            border_style="cyan",
        )
    )

    try:
        asyncio.run(loop.warmup(mode=effective_mode))
        if effective_mode == "once":
            turn = asyncio.run(loop.listen_once(require_wake_word=False))
            if turn:
                console.print()
                console.print(
                    f"[dim]trace #{turn.trace_id} • {turn.route_target}/{turn.model_name} • {turn.latency_ms}ms[/dim]"
                )
            return

        while True:
            if effective_mode == "hold":
                keep_running, turn = asyncio.run(loop.listen_hold_once(key=hold_key))
                if not keep_running:
                    console.print("\n[dim]Voice mode stopped.[/dim]")
                    break
            elif effective_mode == "ptt":
                cmd = console.input("\n[dim]Press Enter to talk (or type 'q' to quit)...[/dim] ")
                if cmd.strip().lower() in {"q", "quit", "exit"}:
                    break
                turn = asyncio.run(loop.listen_once(require_wake_word=False))
            else:
                turn = asyncio.run(loop.listen_once(require_wake_word=True))

            if turn is not None:
                console.print()
                console.print(
                    f"[dim]trace #{turn.trace_id} • {turn.route_target}/{turn.model_name} • {turn.latency_ms}ms[/dim]"
                )
    except KeyboardInterrupt:
        console.print("\n[dim]Voice mode stopped.[/dim]")
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except OSError:
            pass


@app.command()
def speak(
    text: str = typer.Argument(..., help="Text to speak aloud via local TTS."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Speak text aloud using your configured local TTS engine (Piper or OS fallback)."""
    cfg = load_config(config_path)
    tts = build_tts(cfg)
    console.print(f"[dim]Speaking via {tts.active_backend}...[/dim]")
    tts.speak(text)


@app.command("voice-setup")
def voice_setup(
    voice_name: str | None = typer.Option(
        None, "--voice", help="Piper voice model name (e.g. en_US-lessac-medium)."
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Download a local neural Piper TTS voice (.onnx + .json) for offline speech."""
    cfg = load_config(config_path)
    chosen = voice_name or cfg.voice.piper_voice
    dest_dir = cfg.voice.resolved_voices_dir()
    console.print(f"[dim]Downloading Piper voice '{chosen}' to {dest_dir}...[/dim]")
    try:
        path = asyncio.run(download_piper_voice(chosen, dest_dir))
    except Exception as exc:
        console.print(f"[red]Download failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Downloaded Piper voice:[/green] {path}")


@app.command("voice-test")
def voice_test(
    seconds: float = typer.Option(3.0, "--seconds", "-d", help="Duration to record (seconds)."),
    playback: bool = typer.Option(False, "--playback", help="Play back what the mic recorded."),
    save: Path | None = typer.Option(None, "--save", help="Optional path to save recorded WAV."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Record a short clip to check mic levels, audio cleanliness, and Whisper transcription."""
    cfg = load_config(config_path)
    recorder = AudioRecorder(sample_rate=cfg.voice.sample_rate)
    player = AudioPlayer()
    stt = build_stt(cfg)
    stt_label = getattr(stt, "label", cfg.voice.whisper_model)

    console.print(
        f"[cyan]Recording for {seconds:.1f}s via {recorder.backend}... Speak clearly now![/cyan]"
    )
    stop_event = threading.Event()
    timer = threading.Timer(seconds, stop_event.set)
    timer.start()
    try:
        pcm = recorder.record_until_stop(stop_event, max_record_s=seconds + 0.5)
    finally:
        timer.cancel()

    duration = len(pcm) / (cfg.voice.sample_rate * 2)
    rms = pcm16_rms(pcm)
    peak = pcm16_peak(pcm)
    console.print(
        f"[dim]Captured {duration:.2f}s ({len(pcm)} bytes) • RMS={rms:.4f} • Peak={peak:.4f}[/dim]"
    )
    if peak < 0.02:
        console.print(
            "[yellow]Mic input looks very quiet.[/yellow] Try raising your mic volume (e.g. `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.85`)."
        )

    if save is not None:
        wav_bytes = pcm16_to_wav_bytes(pcm, sample_rate=cfg.voice.sample_rate)
        save.write_bytes(wav_bytes)
        console.print(f"[green]Saved recording to[/green] {save}")

    if playback and pcm:
        console.print("[dim]Playing back recorded audio...[/dim]")
        player.play_wav(pcm16_to_wav_bytes(pcm, sample_rate=cfg.voice.sample_rate))

    console.print(f"[dim]Transcribing with {stt_label}...[/dim]")
    text = stt.transcribe_pcm16(pcm, sample_rate=cfg.voice.sample_rate)
    console.print(
        Panel(
            text or "(no speech detected)",
            title=f"Transcription ({stt_label})",
            border_style="green" if text else "yellow",
        )
    )


@cloud_app.command("setup")
def cloud_setup(
    provider: str | None = typer.Option(
        None, "--provider", "-p", help="Provider preset: gemini, groq, openrouter, openai, or custom."
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="API key (if omitted, prompts securely without echoing)."
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Override default model name."),
    mode: str = typer.Option(
        "always",
        "--mode",
        help="Routing mode: 'always' (cloud for all LLM turns, local fastpath for OS commands) or 'smart' (complex turns only).",
    ),
    no_test: bool = typer.Option(False, "--no-test", help="Skip live connection test."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Connect a fast cloud brain (Gemini, Groq, OpenRouter, or OpenAI) in 30 seconds."""
    cfg = load_config(config_path)

    if not provider:
        table = Table(title="Cloud Brain Providers (Local fast-path still handles OS commands offline)")
        table.add_column("Provider", style="cyan")
        table.add_column("Default Model")
        table.add_column("Notes")
        table.add_column("Free API Key URL", style="dim")
        for key, info in CLOUD_PROVIDER_PRESETS.items():
            table.add_row(key, info["model"], info["note"], info["signup_url"])
        console.print(table)
        provider = Prompt.ask(
            "Choose provider",
            choices=[*CLOUD_PROVIDER_PRESETS.keys(), "custom"],
            default="gemini",
        )

    prov_key = provider.strip().lower()
    if prov_key in CLOUD_PROVIDER_PRESETS:
        preset = CLOUD_PROVIDER_PRESETS[prov_key]
        base_url = preset["base_url"]
        chosen_model = model or preset["model"]
        api_key_env = preset["api_key_env"]
        console.print(
            f"[dim]Selected {preset['name']} ({chosen_model}). Get a key at: {preset['signup_url']}[/dim]"
        )
    else:
        prov_key = "custom"
        base_url = Prompt.ask("OpenAI-compatible base URL", default=cfg.cloud.base_url)
        chosen_model = model or Prompt.ask("Model name", default=cfg.cloud.model)
        api_key_env = "MYJARVIS_CLOUD_API_KEY"

    chosen_mode = mode.strip().lower()
    if chosen_mode not in {"always", "smart", "long-only"}:
        console.print("[red]Mode must be 'always', 'smart', or 'long-only'.[/red]")
        raise typer.Exit(code=1)

    entered_key = (api_key or "").strip()
    if not entered_key:
        entered_key = Prompt.ask(f"Paste your {api_key_env}", password=True).strip()
    if not entered_key:
        console.print("[red]No API key entered. Cancelled.[/red]")
        raise typer.Exit(code=1)

    secrets_file = save_secret_env(api_key_env, entered_key)
    target_cfg_path = cfg.config_path or (Path.cwd() / "config.toml")
    update_cloud_config_toml(
        target_cfg_path,
        enabled=True,
        provider=prov_key,
        mode=chosen_mode,
        base_url=base_url,
        model=chosen_model,
        api_key_env=api_key_env,
        max_tokens=max(cfg.cloud.max_tokens, 1024),
        fallback_to_local=True,
    )

    console.print(f"[green]Saved API key securely to[/green] {secrets_file} (chmod 600)")
    console.print(f"[green]Updated cloud brain in[/green] {target_cfg_path}")

    if not no_test:
        updated_cfg = load_config(target_cfg_path)
        console.print(f"[dim]Testing live connection to {prov_key} ({chosen_model})...[/dim]")
        t0 = time.perf_counter()
        ok, detail = asyncio.run(ModelRouter(updated_cfg).check_cloud_health())
        ms = int((time.perf_counter() - t0) * 1000)
        if ok:
            console.print(f"[bold green]Connected![/bold green] Reply: '{detail}' ({ms}ms)")
        else:
            console.print(f"[yellow]Connection test failed ({ms}ms):[/yellow] {detail}")
            console.print(
                "[dim]Double-check your API key or model name, then run `jarvis cloud test`.[/dim]"
            )


@cloud_app.command("status")
def cloud_status(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Show active cloud brain configuration and key status."""
    cfg = load_config(config_path)
    key = cfg.cloud.api_key
    masked = f"{key[:4]}...{key[-4:]}" if key and len(key) > 10 else ("set" if key else "missing")
    table = Table(title="Jarvis Cloud Brain Status")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    table.add_row("Enabled", "[green]yes[/green]" if cfg.cloud.enabled else "[yellow]no (local only)[/yellow]")
    table.add_row("Provider", cfg.cloud.provider)
    table.add_row("Model", cfg.cloud.model)
    table.add_row("Routing Mode", cfg.cloud.mode)
    table.add_row("Base URL", cfg.cloud.base_url)
    table.add_row("API Key", f"{cfg.cloud.api_key_env} ({masked})")
    table.add_row("Secrets File", str(SECRETS_ENV_PATH))
    table.add_row("Offline Fallback", f"local Ollama ({cfg.local.model})" if cfg.cloud.fallback_to_local else "disabled")
    console.print(table)


@cloud_app.command("test")
def cloud_test(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Send a tiny live ping to verify your configured cloud brain."""
    cfg = load_config(config_path)
    t0 = time.perf_counter()
    ok, detail = asyncio.run(ModelRouter(cfg).check_cloud_health())
    ms = int((time.perf_counter() - t0) * 1000)
    if ok:
        console.print(f"[bold green]Cloud OK[/bold green] ({cfg.cloud.provider}: {cfg.cloud.model}) • {ms}ms • '{detail}'")
    else:
        console.print(f"[red]Cloud test failed[/red] ({ms}ms): {detail}")
        raise typer.Exit(code=1)


@cloud_app.command("disable")
def cloud_disable(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Switch back to 100% offline local Ollama mode (keeps saved key intact)."""
    cfg = load_config(config_path)
    target_cfg_path = cfg.config_path or (Path.cwd() / "config.toml")
    update_cloud_config_toml(
        target_cfg_path,
        enabled=False,
        provider=cfg.cloud.provider,
        mode=cfg.cloud.mode,
        base_url=cfg.cloud.base_url,
        model=cfg.cloud.model,
        api_key_env=cfg.cloud.api_key_env,
        max_tokens=cfg.cloud.max_tokens,
        fallback_to_local=cfg.cloud.fallback_to_local,
    )
    console.print("[green]Cloud brain disabled. MyJarvis is back to 100% local Ollama mode.[/green]")


_VOICE_SERVICE_NAME = "myjarvis-voice.service"


def _voice_service_unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / _VOICE_SERVICE_NAME


def _render_voice_service_unit(work_dir: Path, jarvis_bin: Path, config_file: Path | None) -> str:
    cfg_arg = f' --config "{config_file}"' if config_file else ""
    return (
        "[Unit]\n"
        "Description=MyJarvis Hands-Free Voice Assistant (Hey Jarvis)\n"
        "After=graphical-session.target pipewire.service pipewire-pulse.service\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={work_dir}\n"
        "Environment=PYTHONUNBUFFERED=1\n"
        f'ExecStart="{jarvis_bin}" voice --mode wake{cfg_arg}\n'
        "Restart=on-failure\n"
        "RestartSec=4\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


@voice_service_app.command("install")
def voice_service_install(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Install & start hands-free 'Hey Jarvis' as an auto-starting background systemd user service."""
    if not shutil.which("systemctl"):
        console.print("[red]systemctl is not available on this system.[/red]")
        raise typer.Exit(code=1)

    cfg = load_config(config_path)
    work_dir = (cfg.config_path.parent if cfg.config_path else Path.cwd()).resolve()
    # Keep symlinked venv path (do NOT resolve sys.executable to /usr/bin/python3)
    jarvis_bin = Path(sys.executable).parent / "jarvis"
    if not jarvis_bin.is_file():
        found = shutil.which("jarvis")
        if not found:
            console.print("[red]Could not locate the `jarvis` executable.[/red]")
            raise typer.Exit(code=1)
        jarvis_bin = Path(found).absolute()
    else:
        jarvis_bin = jarvis_bin.absolute()

    unit_path = _voice_service_unit_path()
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    unit_path.write_text(
        _render_voice_service_unit(work_dir, jarvis_bin, cfg.config_path),
        encoding="utf-8",
    )

    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    res = subprocess.run(
        ["systemctl", "--user", "enable", "--now", _VOICE_SERVICE_NAME],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        console.print(f"[red]Failed to start service:[/red] {res.stderr.strip()}")
        raise typer.Exit(code=1)

    console.print(
        f"[bold green]Installed & started {_VOICE_SERVICE_NAME}![/bold green]\n"
        f"Unit: [cyan]{unit_path}[/cyan]\n"
        "Jarvis is now listening hands-free in the background (and will auto-start on login).\n"
        "Just say [bold]'Hey Jarvis ...'[/bold] anytime! Check logs with: "
        "[dim]journalctl --user -u myjarvis-voice -f[/dim]"
    )


@voice_service_app.command("status")
def voice_service_status() -> None:
    """Check whether the background hands-free voice service is running."""
    if not shutil.which("systemctl"):
        console.print("[red]systemctl is not available.[/red]")
        raise typer.Exit(code=1)
    res = subprocess.run(
        ["systemctl", "--user", "status", _VOICE_SERVICE_NAME, "--no-pager"],
        capture_output=True,
        text=True,
        check=False,
    )
    console.print(res.stdout or res.stderr or "Service not installed.")


@voice_service_app.command("stop")
def voice_service_stop() -> None:
    """Temporarily stop the background hands-free voice service."""
    if not shutil.which("systemctl"):
        console.print("[red]systemctl is not available.[/red]")
        raise typer.Exit(code=1)
    subprocess.run(["systemctl", "--user", "stop", _VOICE_SERVICE_NAME], check=False)
    console.print("[yellow]Stopped background hands-free Jarvis service.[/yellow]")


@voice_service_app.command("uninstall")
def voice_service_uninstall() -> None:
    """Stop, disable auto-start, and remove the background voice systemd user service."""
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "disable", "--now", _VOICE_SERVICE_NAME], check=False)
    unit_path = _voice_service_unit_path()
    if unit_path.is_file():
        unit_path.unlink()
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    console.print("[green]Removed background hands-free Jarvis service.[/green]")


@app.command("show-config")
def show_config(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Display the active resolved configuration."""
    cfg = load_config(config_path)
    console.print(
        Panel(
            cfg.model_dump_json(indent=2),
            title=f"Active Config ({cfg.config_path or 'defaults'})",
            border_style="cyan",
        )
    )


if __name__ == "__main__":
    app()
