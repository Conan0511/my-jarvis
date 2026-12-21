"""Deterministic sub-50ms fast-path executor for unambiguous local laptop commands.

Bypasses multi-second CPU LLM round-trips for direct OS actions (open app/site,
volume, media, system status, file search, clipboard, notifications), while falling
through to the full PydanticAI agent for anything multi-step, ambiguous, or creative.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from myjarvis.core.config import JarvisConfig
from myjarvis.tools import desktop

# Compound/reasoning connectors that indicate the user wants full LLM reasoning, not just a single OS action
_COMPOUND_RE = re.compile(
    r"\b(and then|after that|explain|why|summarize|write|create|code|compare|analyze|summarize|tell me why)\b",
    re.IGNORECASE,
)

# Optional conversational politeness / wake prefixes stripped before matching
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis)[,\s]+)?(?:(?:can|could|would|will)\s+you\s+|please\s+)*",
    re.IGNORECASE,
)

_OPEN_APP_RE = re.compile(
    r"^(?:open|launch|start)\s+(?:(?:the|my|a)\s+)?([a-z0-9 ._+-]{2,40}?)(?:\s+(app|application|program|website|site))?[.!?]*$",
    re.IGNORECASE,
)

_SET_VOL_RE = re.compile(
    r"^(?:please\s+)?(?:set|change|turn)?\s*(?:the\s+)?(?:volume|sound|audio)\s*(?:to|at)?\s*(\d{1,3})\s*%?(?:\s*percent)?[.!?]*$",
    re.IGNORECASE,
)

_VOL_UP_RE = re.compile(
    r"^(?:please\s+)?(?:turn\s+(?:the\s+)?(?:volume|sound)\s+up|volume\s+up|louder|increase\s+(?:the\s+)?volume)(?:\s+by\s+(\d{1,2})\s*%?)?[.!?]*$",
    re.IGNORECASE,
)

_VOL_DOWN_RE = re.compile(
    r"^(?:please\s+)?(?:turn\s+(?:the\s+)?(?:volume|sound)\s+down|volume\s+down|quieter|lower\s+(?:the\s+)?volume|decrease\s+(?:the\s+)?volume)(?:\s+by\s+(\d{1,2})\s*%?)?[.!?]*$",
    re.IGNORECASE,
)

_MUTE_RE = re.compile(
    r"^(?:please\s+)?(mute|unmute)(?:\s+(?:the\s+)?(?:audio|sound|volume|speaker|speakers))?[.!?]*$",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"^(?:please\s+)?(?:(?:check|show|get)\s+(?:my\s+)?|what(?:'s| is)\s+(?:my\s+)?)?"
    r"(?:system\s+status|laptop\s+status|battery(?:\s+level|\s+status)?|"
    r"ram(?:\s+usage)?|disk\s+space|storage|cpu(?:\s+load)?|wifi|wi-fi)"
    r"(?:\s+(?:and|or)\s+(?:battery|ram|disk\s+space|storage|cpu|volume|wifi|wi-fi))?[.!?]*$",
    re.IGNORECASE,
)

_MEDIA_RE = re.compile(
    r"^(?:please\s+)?(pause|play|resume|stop|next|previous|prev)"
    r"(?:\s+(?:the\s+)?(?:music|song|track|video|media))?[.!?]*$",
    re.IGNORECASE,
)

_FIND_FILE_RE = re.compile(
    r"^(?:please\s+)?(?:find|locate|search\s+for)\s+(?:my\s+)?(?:files?\s+(?:named|called|matching)\s+)?(.+?)"
    r"(?:\s+in\s+(?:my\s+)?(downloads|documents|desktop|home|~))?[.!?]*$",
    re.IGNORECASE,
)

_NOTIFY_RE = re.compile(
    r"^(?:please\s+)?(?:send(?:\s+me)?\s+a\s+notification|notify\s+me)(?:\s+(?:saying|that|to))?\s+(.+)[.!?]*$",
    re.IGNORECASE,
)

_CLIPBOARD_READ_RE = re.compile(
    r"^(?:please\s+)?(?:read|show|what(?:'s| is)\s+(?:in|on))\s+(?:my\s+)?clipboard[.!?]*$",
    re.IGNORECASE,
)

_CLIPBOARD_WRITE_RE = re.compile(
    r"^(?:please\s+)?copy\s+(.+?)\s+to\s+(?:my\s+)?clipboard[.!?]*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class FastPathResult:
    tool_name: str
    tool_args: dict
    response: str


def try_fastpath_command(prompt: str, config: JarvisConfig) -> FastPathResult | None:
    """
    Attempt to execute a clear, direct desktop command without invoking the LLM.
    Returns `FastPathResult` on match, or `None` to fall back to the full agent loop.
    """
    if not config.tools.allow_desktop_control or not config.tools.fastpath_enabled:
        return None

    text = _POLITE_PREFIX_RE.sub("", prompt.strip()).strip()
    if not text or len(text) > 140 or _COMPOUND_RE.search(text):
        return None

    # 1. Volume controls
    if m := _SET_VOL_RE.match(text):
        lvl = int(m.group(1))
        return FastPathResult(
            tool_name="control_volume",
            tool_args={"action": "set", "level": lvl},
            response=desktop.control_volume("set", level=lvl),
        )
    if m := _VOL_UP_RE.match(text):
        step = int(m.group(1)) if m.group(1) else 10
        return FastPathResult(
            tool_name="control_volume",
            tool_args={"action": "up", "level": step},
            response=desktop.control_volume("up", level=step),
        )
    if m := _VOL_DOWN_RE.match(text):
        step = int(m.group(1)) if m.group(1) else 10
        return FastPathResult(
            tool_name="control_volume",
            tool_args={"action": "down", "level": step},
            response=desktop.control_volume("down", level=step),
        )
    if m := _MUTE_RE.match(text):
        action = m.group(1).lower()
        return FastPathResult(
            tool_name="control_volume",
            tool_args={"action": action},
            response=desktop.control_volume(action),
        )

    # 2. System status (battery, RAM, disk, CPU, Wi-Fi)
    if _STATUS_RE.match(text):
        return FastPathResult(
            tool_name="get_system_status",
            tool_args={},
            response=desktop.get_system_status(),
        )

    # 3. Media controls (play/pause/next/previous/stop)
    if m := _MEDIA_RE.match(text):
        raw_act = m.group(1).lower()
        action = "play" if raw_act == "resume" else raw_act
        return FastPathResult(
            tool_name="control_media",
            tool_args={"action": action},
            response=desktop.control_media(action),
        )

    # 4. Notifications & clipboard
    if m := _NOTIFY_RE.match(text):
        msg = m.group(1).strip()
        return FastPathResult(
            tool_name="send_notification",
            tool_args={"title": config.agent.name, "message": msg},
            response=desktop.send_notification(config.agent.name, msg),
        )
    if _CLIPBOARD_READ_RE.match(text):
        return FastPathResult(
            tool_name="clipboard",
            tool_args={"action": "read"},
            response=desktop.manage_clipboard("read"),
        )
    if m := _CLIPBOARD_WRITE_RE.match(text):
        clip_text = m.group(1).strip().strip("\"'")
        return FastPathResult(
            tool_name="clipboard",
            tool_args={"action": "write", "text": clip_text},
            response=desktop.manage_clipboard("write", text=clip_text),
        )

    # 5. Open website shortcut / URL OR installed desktop app
    if m := _OPEN_APP_RE.match(text):
        target = m.group(1).strip()
        kind_hint = (m.group(2) or "").lower()
        low = desktop.normalize_app_query(target)
        explicit_app = kind_hint in {"app", "application", "program"}
        explicit_site = kind_hint in {"website", "site"}

        # If the user explicitly asked for a desktop app (e.g. "open my spotify app"),
        # always launch the native desktop app and never open it in a browser.
        if not explicit_site:
            if explicit_app or low in desktop.APP_ALIASES:
                return FastPathResult(
                    tool_name="open_application",
                    tool_args={"app_name": low},
                    response=desktop.open_application(low),
                )
            installed = desktop.discover_desktop_apps()
            if low in installed:
                return FastPathResult(
                    tool_name="open_application",
                    tool_args={"app_name": low},
                    response=desktop.open_application(low),
                )

        if not explicit_app and (
            low in desktop.URL_SHORTCUTS
            or low.startswith(("http://", "https://"))
            or ("." in low and " " not in low and not low.endswith(".py"))
        ):
            return FastPathResult(
                tool_name="open_url",
                tool_args={"url_or_site": target},
                response=desktop.open_url(target),
            )

    # 6. Home file finder (only when explicitly asking to find a file in home/Downloads/Documents/Desktop)
    if m := _FIND_FILE_RE.match(text):
        raw_query = m.group(1).strip()
        folder_raw = m.group(2)
        # Avoid hijacking web searches like "find the weather in Tokyo"
        if folder_raw is not None or re.search(r"\b(file|files|pdf|doc|docx|txt|csv|png|jpg)\b", raw_query, re.I):
            cleaned_q = re.sub(r"\b(files?|named|called)\b", "", raw_query, flags=re.I).strip()
            folder_map = {
                "downloads": "Downloads",
                "documents": "Documents",
                "desktop": "Desktop",
                "home": "~",
                "~": "~",
            }
            folder = folder_map.get((folder_raw or "~").lower(), "~")
            if cleaned_q:
                return FastPathResult(
                    tool_name="find_local_files",
                    tool_args={"query": cleaned_q, "folder": folder},
                    response=desktop.find_local_files(cleaned_q, folder=folder),
                )

    return None
