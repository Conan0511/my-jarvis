"""Typer + Rich command-line interface for MyJarvis."""

from __future__ import annotations

import asyncio
import sys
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

app = typer.Typer(
    name="jarvis",
    help="MyJarvis — local-first personal AI agent.",
    no_args_is_help=True,
)
console = Console()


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
    force_cloud: bool,
    force_local: bool,
    model_override: str | None,
    auto_confirm: bool,
    message_history: list | None = None,
) -> list:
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
    deps = build_deps(cfg, confirm_fn=confirm_fn)
    agent = create_assistant(cfg, model=decision.model)
    limits = build_usage_limits(cfg)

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
            return list(result.all_messages())
    except Exception as exc:
        console.print(_format_connection_hint(cfg, exc))
        raise typer.Exit(code=1) from exc


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Question or task for Jarvis."),
    cloud: bool = typer.Option(False, "--cloud", help="Force cloud fallback model."),
    local: bool = typer.Option(False, "--local", help="Force local model."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override model name."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve shell commands."),
) -> None:
    """Run a single-shot prompt against your local-first agent."""
    cfg = load_config(config_path)
    asyncio.run(
        _run_turn(
            prompt,
            cfg=cfg,
            force_cloud=cloud,
            force_local=local,
            model_override=model,
            auto_confirm=yes,
        )
    )


@app.command()
def chat(
    cloud: bool = typer.Option(False, "--cloud", help="Start session routed to cloud."),
    local: bool = typer.Option(False, "--local", help="Force local-only routing."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override model name."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve shell commands."),
) -> None:
    """Start an interactive multi-turn chat session."""
    cfg = load_config(config_path)
    force_cloud = cloud
    force_local = local
    history: list = []

    console.print(
        Panel(
            Markdown(
                f"**{cfg.agent.name}** is ready (`{cfg.local.model}` @ `{cfg.local.base_url}`).\n\n"
                "Commands: `/clear` reset history • `/local` use local • `/cloud` use cloud • `/exit` quit"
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
            console.print("[dim]Conversation history cleared.[/dim]")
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
            console.print("[dim]/clear • /local • /cloud • /exit[/dim]")
            continue

        console.print(f"[bold green]{cfg.agent.name.lower()}>[/bold green] ", end="")
        try:
            history = asyncio.run(
                _run_turn(
                    user_input,
                    cfg=cfg,
                    force_cloud=force_cloud,
                    force_local=force_local,
                    model_override=model,
                    auto_confirm=yes,
                    message_history=history,
                )
            )
        except typer.Exit:
            # Keep REPL alive after a failed request
            continue


@app.command()
def doctor(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Check Python, configuration, local Ollama engine, and cloud fallback readiness."""
    cfg = load_config(config_path)
    router = ModelRouter(cfg)
    status = asyncio.run(router.check_local_health())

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
        "Local Endpoint",
        "[green]Reachable[/green]" if status.reachable else "[red]Unreachable[/red]",
        status.base_url if status.reachable else f"{status.base_url} ({status.error})",
    )
    table.add_row(
        "Local Model",
        "[green]Ready[/green]" if status.model_installed else "[yellow]Missing[/yellow]",
        status.configured_model
        + (
            ""
            if status.model_installed
            else f" (run: ollama pull {status.configured_model})"
        ),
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
                f"  2. Pull starter model:  ollama pull {cfg.local.model}\n"
                "  3. Re-run:  jarvis doctor",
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
