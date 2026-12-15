"""Typer + Rich command-line interface for MyJarvis."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from myjarvis.agents.assistant import build_deps, build_usage_limits, create_assistant
from myjarvis.core.config import JarvisConfig, load_config
from myjarvis.core.router import ModelRouter
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore, SessionStore
from myjarvis.traces.logger import TraceLogger, extract_tool_calls

app = typer.Typer(
    name="jarvis",
    help="MyJarvis — local-first personal AI agent.",
    no_args_is_help=True,
)
memory_app = typer.Typer(help="Manage long-term personal memories.", no_args_is_help=True)
sessions_app = typer.Typer(help="Manage persisted chat sessions.", no_args_is_help=True)
app.add_typer(memory_app, name="memory")
app.add_typer(sessions_app, name="sessions")

console = Console()


def _open_db(cfg: JarvisConfig) -> Database:
    return Database(cfg.storage.resolved_db_path())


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
) -> tuple[list, int]:
    router = ModelRouter(cfg)
    decision = router.decide(
        prompt,
        force_cloud=force_cloud,
        force_local=force_local,
        model_override=model_override,
    )

    console.print(
        f"[dim]route: {decision.target} • {decision.model_name} ({decision.reason})[/dim]"
    )

    confirm_fn = (lambda _: True) if auto_confirm else _confirm_shell_command
    deps = build_deps(cfg, confirm_fn=confirm_fn, db=db)
    agent = create_assistant(cfg, model=decision.model)
    limits = build_usage_limits(cfg)

    started = time.perf_counter()
    try:
        async with agent.run_stream(
            prompt,
            deps=deps,
            message_history=message_history,
            usage_limits=limits,
        ) as result:
            collected: list[str] = []
            async for delta in result.stream_text(delta=True):
                collected.append(delta)
                console.print(delta, end="", markup=False, highlight=False)
            console.print()

            response_text = "".join(collected)
            all_messages = list(result.all_messages())
            new_messages = list(result.new_messages())
            usage = result.usage()
    except Exception as exc:
        console.print(_format_connection_hint(cfg, exc))
        raise typer.Exit(code=1) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

    if session_id:
        SessionStore(db).save_messages(session_id, all_messages)

    trace_id = TraceLogger(db).log_run(
        session_id=session_id,
        route_target=decision.target,
        model_name=decision.model_name,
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
    session: str | None = typer.Option(
        None, "--session", "-s", help="Optional session ID to load and save history."
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve shell commands."),
) -> None:
    """Run a single-shot prompt against your local-first agent."""
    cfg = load_config(config_path)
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
        )
    )


@app.command()
def chat(
    session: str = typer.Option("default", "--session", "-s", help="Persistent session name."),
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

    force_cloud = cloud
    force_local = local
    history = sessions.load_messages(session)
    last_trace_id: int | None = None

    restored_note = f"Restored **{len(history)}** messages." if history else "Fresh session."
    console.print(
        Panel(
            Markdown(
                f"**{cfg.agent.name}** is ready (`{cfg.local.model}` @ `{cfg.local.base_url}`).  \n"
                f"Session: `{session}` • {restored_note}\n\n"
                "Commands: `/remember <fact>` • `/rate +1|-1` • `/sessions` • `/clear` • `/local` • `/cloud` • `/exit`"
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
                "[dim]/remember <fact> • /rate +1|-1 • /sessions • /clear • /local • /cloud • /exit[/dim]"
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
    """Check Python, configuration, local Ollama engine, SQLite DB, RAG, and traces."""
    cfg = load_config(config_path)
    router = ModelRouter(cfg)
    status = asyncio.run(router.check_local_health())
    db = _open_db(cfg)
    rag_stats = LocalRAG.from_config(cfg, db).stats()
    trace_stats = TraceLogger(db).stats()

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

    if not status.reachable:
        console.print(
            Panel(
                "To run fully locally with Ollama:\n"
                "  1. Install Ollama:  curl -fsSL https://ollama.com/install.sh | sh\n"
                f"  2. Pull chat model:  ollama pull {cfg.local.model}\n"
                f"  3. Pull RAG embeddings:  ollama pull {cfg.rag.embedding_model}\n"
                "  4. Re-run:  jarvis doctor",
                title="Next Steps",
                border_style="yellow",
            )
        )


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
