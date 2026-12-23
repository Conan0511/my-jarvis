"""Main local-first personal assistant agent built with PydanticAI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore
from myjarvis.skills.catalog import SkillCatalog
from myjarvis.tools import desktop as _desktop
from myjarvis.tools.filesystem import PathAccessError, ScopedFilesystem
from myjarvis.tools.shell import ConfirmFn, ShellRunner
from myjarvis.tools.web import fetch_webpage as _fetch_webpage
from myjarvis.tools.web import search_web as _search_web

DESKTOP_MICRO_GROUPS: frozenset[str] = frozenset(
    {
        "desktop_status",
        "desktop_volume",
        "desktop_apps",
        "desktop_media",
        "desktop_files",
        "desktop_clock",
        "desktop_misc",
    }
)

ALL_TOOL_GROUPS: frozenset[str] = frozenset(
    {"filesystem", "shell", "memory", "rag", "skills", "web"} | DESKTOP_MICRO_GROUPS
)

# Lightweight intent regexes so casual prompts send 0 tool schemas and tool prompts send only 1-3 schemas.
_GROUP_PATTERNS: dict[str, re.Pattern[str]] = {
    "filesystem": re.compile(
        r"\b(file|files|folder|folders|dir|directory|directories|read|write|create|edit|"
        r"summarize|review|code|repo|repository|project|workspace|path|list_directory|"
        r"read_file|write_file|script|todo list)\b|\.(py|md|toml|json|ts|tsx|js|txt|yaml|yml|sh|sql)\b|/",
        re.IGNORECASE,
    ),
    "shell": re.compile(
        r"\b(shell|bash|terminal|command|run|execute|pytest|git|pip|npm|uv|ls|grep|curl|"
        r"run_shell|compile|build|test|tests)\b",
        re.IGNORECASE,
    ),
    "memory": re.compile(
        r"\b(remember|recall|memory|memories|forget|preference|preferences|prefer|"
        r"about me|my name|save this|remember_fact|recall_memories)\b",
        re.IGNORECASE,
    ),
    "rag": re.compile(
        r"\b(notes|note|knowledge|indexed|rag|docs|document|documents|citation|citations|"
        r"search my|my files|search_knowledge_base)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"\b(skill|skills|workflow|load_skill|list_skills|deep-research|code-reviewer|"
        r"daily-planner)\b",
        re.IGNORECASE,
    ),
    "web": re.compile(
        r"\b(search|web|internet|online|google|duckduckgo|news|weather|latest|"
        r"price|website|webpage|url|fetch|lookup|look up|search_web|fetch_webpage)\b"
        r"|https?://",
        re.IGNORECASE,
    ),
    "desktop_status": re.compile(
        r"\b(battery|ram|memory usage|cpu|disk|storage|wifi|wi-fi|system status|laptop status|"
        r"optimize|slow|lag|process|processes|task manager|running apps|heavy)\b",
        re.IGNORECASE,
    ),
    "desktop_volume": re.compile(
        r"\b(volume|mute|unmute|louder|quieter|sound|audio)\b",
        re.IGNORECASE,
    ),
    "desktop_apps": re.compile(
        r"\b(open|launch|start|firefox|brave|edge|chrome|vscode|vs code|dolphin|konsole|kate|vlc|"
        r"spotify|youtube|github|gmail|calculator|clock|clocks|settings|browser)\b",
        re.IGNORECASE,
    ),
    "desktop_media": re.compile(
        r"\b(play|pause|resume|next track|previous track|music|media|song|playing|spotify|youtube|vlc)\b",
        re.IGNORECASE,
    ),
    "desktop_files": re.compile(
        r"\b(find|locate|downloads|documents|desktop)\b",
        re.IGNORECASE,
    ),
    "desktop_clock": re.compile(
        r"\b(alarm|alarms|clock|clocks|timer|timers|countdown|remind|reminder|wake me|wake up|"
        r"what time|current time|what date|what day|hours from now|minutes from now)\b",
        re.IGNORECASE,
    ),
    "desktop_misc": re.compile(
        r"\b(clipboard|copy|paste|notify|notification|brightness|screenshot|lock)\b",
        re.IGNORECASE,
    ),
}


def select_tool_groups(
    prompt: str,
    *,
    tool_mode: str = "auto",
    pinned_skill: str | None = None,
    route_target: str = "local",
    recent_history: list[ModelMessage] | None = None,
) -> set[str]:
    """
    Pick the tool groups relevant to `prompt`.

    - `tool_mode == "none"` -> empty set (0 tool schemas sent)
    - `tool_mode == "all"` or pinned skill active -> all tool groups
    - `route_target == "cloud"` -> all tool groups (cloud GPUs handle full schemas in +10ms,
      preventing "No tools available" errors on short follow-ups like "Please set one.")
    - `tool_mode == "auto"` on local CPU -> only matching groups (inheriting from the previous
      turn if `prompt` is a short follow-up), keeping CPU prompt prefill fast.
    """
    mode = tool_mode.strip().lower()
    if mode == "none":
        return set()
    if mode == "all" or pinned_skill:
        return set(ALL_TOOL_GROUPS)

    matched: set[str] = set()
    for group, pattern in _GROUP_PATTERNS.items():
        if pattern.search(prompt):
            matched.add(group)

    # Cloud route speed + smartness optimization:
    # - Purely factual/conversational prompts with no tool cues and no recent tool context
    #   skip sending 20+ tool schemas (~85% fewer input tokens -> much faster first token!).
    # - Any tool cue OR short follow-up ("Please set one.", "Delete those.") gets ALL tool groups
    #   so multi-step & follow-up tool calls NEVER hit "No tools available".
    if route_target == "cloud":
        if matched:
            return set(ALL_TOOL_GROUPS)
        # Check if prompt is a short follow-up or imperative action referring to prior context
        is_short_followup = len(prompt.strip()) <= 65
        if is_short_followup and recent_history:
            return set(ALL_TOOL_GROUPS)
        if re.search(
            r"\b(do it|set it|set one|delete|remove|cancel|open|close|play|stop|turn|check|show|list|find|save|remember|remind|search|send)\b",
            prompt,
            re.IGNORECASE,
        ):
            return set(ALL_TOOL_GROUPS)
        return set()

    # Short follow-up on local CPU (e.g. "Please set one.", "Yes, delete those.") -> inherit
    # relevant tool groups from the immediately preceding user message.
    if not matched and recent_history and len(prompt.strip()) <= 60:
        for msg in reversed(recent_history[-4:]):
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    content = getattr(part, "content", None)
                    if isinstance(content, str) and content.strip():
                        for group, pattern in _GROUP_PATTERNS.items():
                            if pattern.search(content):
                                matched.add(group)
                        break
            if matched:
                break

    return matched


def trim_message_history(
    messages: list[ModelMessage] | None,
    *,
    max_messages: int = 6,
) -> list[ModelMessage]:
    """
    Keep only the most recent `max_messages` entries, ensuring history starts cleanly
    on a non-tool-return `ModelRequest` so local prefill never balloons.
    """
    if not messages or max_messages <= 0:
        return []
    if len(messages) <= max_messages:
        return list(messages)

    trimmed = list(messages[-max_messages:])
    while trimmed:
        first = trimmed[0]
        if isinstance(first, ModelRequest) and not any(
            isinstance(part, ToolReturnPart) for part in first.parts
        ):
            break
        trimmed.pop(0)
    return trimmed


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


def build_persona_instructions(config: JarvisConfig, *, voice_mode: bool, has_tools: bool) -> str:
    """Build respectful, courteous system instructions tailored to voice or text mode."""
    name = config.agent.name
    tone = (config.agent.persona_tone or "respectful").strip().lower()
    title = (config.agent.user_title or "").strip()
    title_clause = (
        f"Address the user respectfully as '{title}' naturally when appropriate (without overusing it). "
        if title
        else "Address the user with genuine courtesy and respect. "
    )

    if tone == "respectful":
        manner = (
            "Always speak with warmth, grace, humility, and sincere respect—like a refined, attentive "
            "personal assistant. "
            + title_clause
            + "Acknowledge requests politely (e.g., 'Certainly', 'Of course', 'Right away'), "
            "never sound blunt, curt, dismissive, or lecturing, and apologize politely if something cannot be done."
        )
    elif tone == "warm":
        manner = (
            "Be friendly, polite, and encouraging. "
            + title_clause
        )
    else:
        manner = "Be clear, polite, and concise."

    if voice_mode and not has_tools:
        return (
            f"You are {name}, a personal voice assistant. {manner} "
            "Never pretend you executed a device action unless you actually ran a tool. "
            "Keep replies concise (1 to 2 short, natural spoken sentences) with no Markdown, URLs, or technical jargon."
        )
    if voice_mode:
        return (
            f"You are {name}, a personal voice assistant. {manner} "
            "Call the required tool directly without preamble, never claim an action succeeded unless the tool confirmed it, "
            "and confirm in 1 brief, natural spoken sentence with no Markdown, URLs, or technical variable names."
        )
    if not has_tools:
        return (
            f"You are {name}, a personal AI assistant. {manner} "
            "Never pretend you executed a device action unless you actually ran a tool."
        )
    return (
        f"You are {name}, a personal AI assistant. {manner}\n"
        "- Call the required tool directly without preamble, then report the result politely and clearly.\n"
        "- Never invent file contents, command output, or pretend a device action succeeded without calling its tool; respect safety boundaries."
    )


def create_assistant(
    config: JarvisConfig,
    *,
    model: Model | str | None = None,
    tool_groups: set[str] | frozenset[str] | None = None,
    voice_mode: bool = False,
) -> Agent[AgentDeps, str]:
    """
    Build the core PydanticAI personal assistant.

    Pass `tool_groups` (e.g. from `select_tool_groups`) to attach only relevant tool schemas
    and dramatically cut prompt prefill latency on CPU-only hardware. When `tool_groups=None`,
    all enabled tools are registered.
    """
    active_groups = ALL_TOOL_GROUPS if tool_groups is None else set(tool_groups)
    # Backwards-compatible alias: "desktop" expands to all desktop micro-groups
    if "desktop" in active_groups:
        active_groups.discard("desktop")
        active_groups.update(DESKTOP_MICRO_GROUPS)

    base_instructions = build_persona_instructions(
        config,
        voice_mode=voice_mode,
        has_tools=bool(active_groups),
    )

    agent: Agent[AgentDeps, str] = Agent(
        model=model,
        deps_type=AgentDeps,
        name=config.agent.name,
        instructions=base_instructions,
        defer_model_check=True,
    )

    @agent.instructions
    def inject_live_context(ctx: RunContext[AgentDeps]) -> str:
        del ctx
        now = datetime.now().astimezone()
        tz_str = _desktop._format_utc_offset(now)
        return (
            f"Exact current local date & time: {now.strftime('%A, %B %d, %Y at %I:%M %p')} ({tz_str}). "
            "ALWAYS trust this exact local clock and `get_current_time` (never guess or web-search the time). "
            "For relative alarms like '3 hours from now', pass '3 hours from now' directly to `set_alarm`.\n"
            "Proactively use `remember_fact` when the user shares lasting personal preferences, favorite artists/songs, or routines."
        )

    @agent.instructions
    def inject_learned_instructions(ctx: RunContext[AgentDeps]) -> str:
        path = ctx.deps.config.evals.resolved_learned_instructions_path()
        if not path.is_file():
            return ""
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            return ""
        return "Learned guidelines:\n" + content

    @agent.instructions
    def inject_long_term_memories(ctx: RunContext[AgentDeps]) -> str:
        if ctx.deps.memory is None:
            return ""
        limit = 5 if voice_mode else 12
        return ctx.deps.memory.format_for_prompt(limit=limit)

    if "skills" in active_groups:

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
                        "Active pinned skill:\n\n" + pinned.render_for_agent()
                    )
            return "\n\n".join(blocks)

    if "filesystem" in active_groups:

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
            """Write text content to a file inside an allowed directory."""
            try:
                return ctx.deps.fs.write_file(path, content)
            except PathAccessError as exc:
                return str(exc)

    # In voice mode with confirm_shell=True there is no interactive confirmation prompt,
    # so omit run_shell rather than letting the model waste time retrying blocked shell calls.
    if "shell" in active_groups and not (voice_mode and config.tools.confirm_shell):

        @agent.tool
        async def run_shell(ctx: RunContext[AgentDeps], command: str) -> str:
            """Execute a shell command in the workspace (subject to safety rules)."""
            return await ctx.deps.shell.run(command)

    if "memory" in active_groups:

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
            """Search saved long-term user memories by keyword."""
            if ctx.deps.memory is None:
                return "Memory storage is not configured."
            records = ctx.deps.memory.search(query, limit=10)
            if not records:
                return "No matching memories found."
            return "\n".join(f"- #{r.id} ({r.category}) {r.content}" for r in records)

    if "rag" in active_groups:

        @agent.tool
        async def search_knowledge_base(
            ctx: RunContext[AgentDeps], query: str, top_k: int = 5
        ) -> str:
            """Search indexed local documents using semantic vector search."""
            if ctx.deps.rag is None:
                return "Local knowledge base is not configured."
            try:
                hits = await ctx.deps.rag.search(query, top_k=min(max(top_k, 1), 15))
                return LocalRAG.format_hits(hits)
            except Exception as exc:
                return f"Knowledge base search failed: {exc}"

    if "skills" in active_groups:

        @agent.tool
        def list_skills(ctx: RunContext[AgentDeps], query: str = "") -> str:
            """List available on-demand Markdown skills."""
            if ctx.deps.skills is None:
                return "Skills catalog is not configured."
            found = ctx.deps.skills.search(query) if query.strip() else ctx.deps.skills.list_skills()
            if not found:
                return "No matching skills found."
            return "\n".join(f"- {s.name}: {s.description}" for s in found)

        @agent.tool
        def load_skill(ctx: RunContext[AgentDeps], name: str) -> str:
            """Load the full instructions for a named skill."""
            if ctx.deps.skills is None:
                return "Skills catalog is not configured."
            skill = ctx.deps.skills.get(name)
            if skill is None:
                available = ", ".join(s.name for s in ctx.deps.skills.list_skills()) or "(none)"
                return f"Skill '{name}' not found. Available skills: {available}"
            return skill.render_for_agent()

    if "web" in active_groups and config.tools.allow_web_fetch:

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

    if config.tools.allow_desktop_control:

        if "desktop_status" in active_groups:

            @agent.tool
            def get_system_status(ctx: RunContext[AgentDeps]) -> str:
                """Check laptop battery, RAM, CPU load, disk space, speaker volume, and Wi-Fi."""
                del ctx
                return _desktop.get_system_status()

            @agent.tool
            def get_top_processes(ctx: RunContext[AgentDeps], limit: int = 8) -> str:
                """List the top RAM- and CPU-using apps/processes on this laptop to diagnose slowness or optimize memory."""
                del ctx
                return _desktop.get_top_processes(limit=limit)

        if "desktop_volume" in active_groups:

            @agent.tool
            def control_volume(
                ctx: RunContext[AgentDeps], action: str, level: int | None = None
            ) -> str:
                """Control speaker volume. action: get, set (with level 0-100), up, down, mute, unmute, toggle."""
                del ctx
                return _desktop.control_volume(action, level=level)

        if "desktop_apps" in active_groups:

            @agent.tool
            def open_application(ctx: RunContext[AgentDeps], app_name: str) -> str:
                """Launch an installed native desktop app (e.g. spotify, firefox, vs code, dolphin, konsole, calculator, vlc). Always prefer this over open_url for apps."""
                del ctx
                return _desktop.open_application(app_name)

            @agent.tool
            def open_in_app(
                ctx: RunContext[AgentDeps], app_name: str, target_path: str
            ) -> str:
                """Open a specific folder or file inside an app (e.g. app_name='vs code', target_path='my-jarvis')."""
                del ctx
                return _desktop.open_in_app(app_name, target_path)

            @agent.tool
            def open_url(ctx: RunContext[AgentDeps], url_or_site: str) -> str:
                """Open a website URL or web shortcut (youtube, github, gmail, google) in the web browser. Do not use for installed desktop apps like Spotify."""
                del ctx
                return _desktop.open_url(url_or_site)

            @agent.tool
            def search_in_browser(
                ctx: RunContext[AgentDeps], query: str, engine: str = "google"
            ) -> str:
                """Open a browser search on google, youtube, github, wikipedia, reddit, or duckduckgo."""
                del ctx
                return _desktop.search_in_browser(query, engine=engine)

        if "desktop_media" in active_groups:

            @agent.tool
            def play_music(
                ctx: RunContext[AgentDeps], query: str, source: str = "auto"
            ) -> str:
                """Play a specific song or video (e.g. 'Bruno Mars - Billionaire'). source: 'auto', 'youtube', 'spotify', or 'local'."""
                del ctx
                return _desktop.play_music(query, source=source)

            @agent.tool
            def get_now_playing(ctx: RunContext[AgentDeps]) -> str:
                """Check what song or video is currently playing in Spotify, YouTube, or VLC."""
                del ctx
                return _desktop.get_now_playing()

            @agent.tool
            def control_media(ctx: RunContext[AgentDeps], action: str) -> str:
                """Control media playback (play-pause, play, pause, next, previous, stop)."""
                del ctx
                return _desktop.control_media(action)

        if "desktop_files" in active_groups:

            @agent.tool
            def find_local_files(
                ctx: RunContext[AgentDeps], query: str, folder: str = "~"
            ) -> str:
                """Search for files by filename inside your home folder (e.g. Downloads, Documents, Desktop)."""
                del ctx
                return _desktop.find_local_files(query, folder=folder)

            @agent.tool
            def open_local_path(ctx: RunContext[AgentDeps], path: str) -> str:
                """Open a local file or folder inside your home directory with its default app."""
                del ctx
                return _desktop.open_local_path(path)

        if "desktop_clock" in active_groups:

            @agent.tool
            def get_current_time(ctx: RunContext[AgentDeps], offset: str = "") -> str:
                """Get the exact current local date & time, or compute a future/past time (e.g. offset='3 hours' or '45 minutes')."""
                del ctx
                return _desktop.get_current_time(offset=offset)

            @agent.tool
            def set_alarm(
                ctx: RunContext[AgentDeps],
                time: str,
                label: str = "",
                days: list[str] | None = None,
            ) -> str:
                """Set and enable a real alarm in GNOME Clocks. Accepts clock times ('2:00 AM', '14:30') OR relative offsets ('3 hours from now', 'in 45 minutes')."""
                del ctx
                return _desktop.set_alarm(time, label=label, days=days)

            @agent.tool
            def list_alarms(ctx: RunContext[AgentDeps]) -> str:
                """List all alarms currently configured in the laptop's GNOME Clocks app."""
                del ctx
                return _desktop.list_alarms()

            @agent.tool
            def delete_alarm(ctx: RunContext[AgentDeps], query: str) -> str:
                """Remove a matching alarm by time (e.g. '2:00 AM'), by name, or 'all' to clear all alarms from GNOME Clocks."""
                del ctx
                return _desktop.delete_alarm(query)

            @agent.tool
            def set_timer(
                ctx: RunContext[AgentDeps],
                duration: str,
                label: str = "Timer",
            ) -> str:
                """Start a real background countdown timer with desktop alert & chime (e.g. duration='10 minutes', label='Stretch')."""
                del ctx
                return _desktop.set_timer(duration, label=label)

        if "desktop_misc" in active_groups:

            @agent.tool
            def control_brightness(
                ctx: RunContext[AgentDeps], action: str, level: int | None = None
            ) -> str:
                """Control laptop screen brightness: get, set (5-100), up, or down."""
                del ctx
                return _desktop.control_brightness(action, level=level)

            @agent.tool
            def take_screenshot(
                ctx: RunContext[AgentDeps], save_path: str | None = None
            ) -> str:
                """Take a fullscreen screenshot saved into ~/Pictures/Screenshots."""
                del ctx
                return _desktop.take_screenshot(save_path=save_path)

            @agent.tool
            def lock_screen(ctx: RunContext[AgentDeps]) -> str:
                """Lock the laptop screen immediately."""
                del ctx
                return _desktop.lock_screen()

            @agent.tool
            def send_notification(
                ctx: RunContext[AgentDeps], title: str, message: str
            ) -> str:
                """Display a native desktop notification banner."""
                del ctx
                return _desktop.send_notification(title, message)

            @agent.tool
            def clipboard(
                ctx: RunContext[AgentDeps], action: str, text: str | None = None
            ) -> str:
                """Read ('read') or write ('write' with text) the desktop clipboard."""
                del ctx
                return _desktop.manage_clipboard(action, text=text)

    return agent
