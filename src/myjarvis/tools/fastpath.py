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

# Compound/reasoning connectors that indicate the user wants full LLM reasoning or multi-step tools
_COMPOUND_RE = re.compile(
    r"\b(and then|after that|explain|why|summarize|write|create|write code|generate code|compare|analyze|tell me why)\b"
    r"|\band\s+(?:set|add|create|open|launch|play|delete|remove|cancel|clear|turn|raise|lower|check|show|list|take|lock|send|copy|find|search|remind)\b",
    re.IGNORECASE,
)

# Optional conversational politeness / wake prefixes stripped before matching
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|hey)[,\s]+)?(?:(?:can|could|would|will)\s+you\s+|please\s+)*",
    re.IGNORECASE,
)

_OPEN_APP_RE = re.compile(
    r"^(?:open|launch|start)\s+(?:(?:the|my|a)\s+)?([a-z0-9 ._+-]{2,40}?)(?:\s+(app|application|program|website|site))?[.!?]*$",
    re.IGNORECASE,
)

_SET_VOL_RE = re.compile(
    r"^(?:please\s+)?(?:set|change|turn|raise|lower|put|adjust)?\s*(?:the\s+|my\s+)?(?:(?:device|system|laptop|speaker)\s+)?(?:volume|sound|audio)\s*(?:to|at)?\s*(\d{1,3})\s*%?(?:\s*percent)?[.!?]*$",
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

_PLAY_ON_SOURCE_RE = re.compile(
    r"^play[,:\s]+(?:on|in|with|via)\s+(?:my\s+|the\s+)?(spotify|youtube|vlc|local)(?:\s+app)?[,:\s]+(?:(?:the\s+)?(?:song|track)\s+)?(.+?)[.!?]*$",
    re.IGNORECASE,
)

_PLAY_SONG_RE = re.compile(
    r"^play[,:\s]+(?:(?:the\s+)?(?:song|track)\s+)?(.+?)(?:\s+(?:on|in|with|via)\s+(?:my\s+|the\s+)?(spotify|youtube|vlc|local)(?:\s+app)?)?[.!?]*$",
    re.IGNORECASE,
)

_NOW_PLAYING_RE = re.compile(
    r"^(?:what(?:'s| is)\s+(?:currently\s+)?playing|what\s+song\s+is\s+(?:this|playing)|now\s+playing)[.!?]*$",
    re.IGNORECASE,
)

_OPEN_IN_APP_RE = re.compile(
    r"^(?:open|launch)\s+(?:the\s+|my\s+)?(.+?)\s+(?:in|with|using)\s+(?:the\s+|my\s+)?([a-z0-9 ._+-]{2,28}?)(?:\s+app)?[.!?]*$",
    re.IGNORECASE,
)

_OPEN_TERM_IN_RE = re.compile(
    r"^open\s+(?:a\s+)?(?:terminal|konsole)\s+(?:in|at)\s+(?:my\s+|the\s+)?(.+?)[.!?]*$",
    re.IGNORECASE,
)

_BROWSER_SEARCH_RE = re.compile(
    r"^(?:search\s+(google|youtube|github|wikipedia|reddit|duckduckgo)\s+(?:for\s+)?(.+?)|"
    r"(google|youtube)\s+(.+?))[.!?]*$",
    re.IGNORECASE,
)

_SET_BRIGHT_RE = re.compile(
    r"^(?:set|change|turn)?\s*(?:the\s+)?(?:screen\s+)?brightness\s*(?:to|at)?\s*(\d{1,3})\s*%?(?:\s*percent)?[.!?]*$",
    re.IGNORECASE,
)

_BRIGHT_STEP_RE = re.compile(
    r"^(?:(?:turn\s+(?:the\s+)?(?:screen\s+)?brightness\s+(up|down))|"
    r"(?:brightness\s+(up|down))|"
    r"(?:(increase|raise|lower|decrease)\s+(?:the\s+)?(?:screen\s+)?brightness)|"
    r"(?:(check|show|get|what(?:'s| is)\s+(?:my\s+)?)(?:screen\s+)?brightness))(?:\s+by\s+(\d{1,2})\s*%?)?[.!?]*$",
    re.IGNORECASE,
)

_SCREENSHOT_RE = re.compile(
    r"^(?:take|capture)\s+(?:a\s+)?screenshot[.!?]*$",
    re.IGNORECASE,
)

_LOCK_RE = re.compile(
    r"^lock\s+(?:my\s+|the\s+)?(?:screen|laptop|computer|pc|session)[.!?]*$",
    re.IGNORECASE,
)

_CURRENT_TIME_RE = re.compile(
    r"^(?:what\s+time\s+is\s+it(?:\s+(?:right\s+now|now))?|"
    r"what(?:'s| is)\s+(?:the\s+)?(?:current\s+)?(?:time|date|day)(?:\s+(?:right\s+now|now|today))?|"
    r"tell\s+me\s+the\s+(?:current\s+)?(?:time|date)|"
    r"what\s+day\s+(?:of\s+the\s+week\s+)?is\s+(?:it|today))[.!?]*$",
    re.IGNORECASE,
)

_RELATIVE_TIME_RE = re.compile(
    r"^what\s+time\s+(?:will\s+it\s+be|is\s+it)\s+"
    r"(?:in\s+(.+?)|(.+?)\s+from\s+now)[.!?]*$",
    re.IGNORECASE,
)

_SET_ALARM_RE = re.compile(
    r"^(?:(?:set|add|create|schedule)\s+(?:an?\s+|my\s+)?alarm(?:\s+(?:on|in)\s+(?:my\s+|the\s+)?clock(?:\s+app)?)?\s+(?:(?:for|at)\s+)?|"
    r"wake\s+me(?:\s+up)?\s+(?:at\s+)?)"
    r"((?:in\s+)?\d+\s*(?:hours?|hrs?|minutes?|mins?)(?:\s+(?:and\s+)?\d+\s*(?:minutes?|mins?))?(?:\s+from\s+now)?|"
    r"\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?|midnight|noon)"
    r"(?:\s+(?:tomorrow|today|tonight|this\s+morning))?"
    r"(?:\s+(?:called|named|labeled|for)\s+(.+?))?[.!?]*$",
    re.IGNORECASE,
)

_LIST_ALARMS_RE = re.compile(
    r"^(?:(?:list|show|check|get)\s+(?:all\s+)?(?:my\s+)?alarms|what\s+alarms\s+(?:do\s+i\s+have|are\s+set))[.!?]*$",
    re.IGNORECASE,
)

_DELETE_ALARM_RE = re.compile(
    r"^(?:delete|remove|cancel|clear)\s+(?:my\s+|the\s+)?(?:alarms?\s+(?:for|at|named|called)\s+)?(.+?)(?:\s+alarms?)?[.!?]*$",
    re.IGNORECASE,
)

_SET_TIMER_RE = re.compile(
    r"^(?:(?:set|start|create)\s+(?:a\s+)?timer\s+(?:for\s+)?(.+?)(?:\s+(?:called|named|for)\s+(.+?))?|"
    r"remind\s+me\s+in\s+(\d+\s*(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?:\s+\d+\s*(?:minutes?|mins?|m|seconds?|secs?|s))?)\s+(?:to\s+)?(.+?))[.!?]*$",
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

_TOP_PROCS_RE = re.compile(
    r"^(?:(?:show|list|check|get)\s+(?:my\s+)?(?:top\s+)?(?:running\s+)?(?:processes|apps|memory\s+hogs)|"
    r"what(?:'s| is)\s+(?:slowing\s+down\s+(?:my\s+)?(?:laptop|device|computer|pc)|using\s+(?:my\s+|the\s+most\s+)?(?:ram|memory|cpu)))[.!?]*$",
    re.IGNORECASE,
)

_MATH_RE = re.compile(
    r"^(?:what(?:'s| is)|calculate|compute|solve)\s+(.+?)[.!?]*$",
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


_ERROR_PREFIXES = (
    "could not",
    "no ",
    "blocked",
    "access denied",
    "unknown ",
    "please ",
    "screenshot failed",
    "media control failed",
    "nothing is currently",
    "path not found",
    "folder not found",
)


def polish_fastpath_reply(tool_name: str, raw_response: str, config: JarvisConfig) -> str:
    """Apply Jarvis's respectful persona framing to instant fast-path tool replies."""
    text = raw_response.strip()
    if not text:
        return text
    tone = (config.agent.persona_tone or "respectful").strip().lower()
    if tone != "respectful":
        return text

    title = (config.agent.user_title or "").strip()
    addr = f", {title}" if title else ""
    low = text.lower()

    if low.startswith(_ERROR_PREFIXES):
        return f"My apologies{addr}. {text}"
    if tool_name in {"get_system_status", "find_local_files", "list_alarms", "get_top_processes"}:
        return f"Here you are{addr}:\n{text}"
    if tool_name in {"get_now_playing", "get_current_time", "calculate"}:
        return f"Of course{addr}. {text}"
    if tool_name in {"play_music", "open_application", "open_url", "open_in_app", "search_in_browser"}:
        return f"Right away{addr}. {text}"
    return f"Certainly{addr}. {text}"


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

    # 2. System status & top processes (battery, RAM, disk, CPU, Wi-Fi, top apps)
    if _STATUS_RE.match(text):
        return FastPathResult(
            tool_name="get_system_status",
            tool_args={},
            response=desktop.get_system_status(),
        )
    if _TOP_PROCS_RE.match(text):
        return FastPathResult(
            tool_name="get_top_processes",
            tool_args={"limit": 5},
            response=desktop.get_top_processes(limit=5),
        )
    if m := _MATH_RE.match(text):
        math_ans = desktop.safe_calculate(m.group(1))
        if math_ans is not None:
            return FastPathResult(
                tool_name="calculate",
                tool_args={"expression": m.group(1).strip()},
                response=math_ans,
            )

    # 3. Media controls (generic play/pause/next/previous/stop + play specific song + now playing)
    if _NOW_PLAYING_RE.match(text):
        return FastPathResult(
            tool_name="get_now_playing",
            tool_args={},
            response=desktop.get_now_playing(),
        )
    if m := _MEDIA_RE.match(text):
        raw_act = m.group(1).lower()
        action = "play" if raw_act == "resume" else raw_act
        return FastPathResult(
            tool_name="control_media",
            tool_args={"action": action},
            response=desktop.control_media(action),
        )
    if m := _PLAY_ON_SOURCE_RE.match(text):
        source = m.group(1).lower()
        song_query = m.group(2).strip(" ,:-")
        if song_query:
            return FastPathResult(
                tool_name="play_music",
                tool_args={"query": song_query, "source": source},
                response=desktop.play_music(song_query, source=source),
            )
    if m := _PLAY_SONG_RE.match(text):
        song_query = m.group(1).strip(" ,:-")
        source = (m.group(2) or "auto").lower()
        if song_query and not re.match(
            r"^(?:that|this|it|something|anything|what\s+you|you\s+just|the\s+one)\b",
            song_query,
            re.IGNORECASE,
        ):
            return FastPathResult(
                tool_name="play_music",
                tool_args={"query": song_query, "source": source},
                response=desktop.play_music(song_query, source=source),
            )

    # 3b. Brightness, screenshot, lock screen
    if m := _SET_BRIGHT_RE.match(text):
        lvl = int(m.group(1))
        return FastPathResult(
            tool_name="control_brightness",
            tool_args={"action": "set", "level": lvl},
            response=desktop.control_brightness("set", level=lvl),
        )
    if m := _BRIGHT_STEP_RE.match(text):
        direction = m.group(1) or m.group(2) or m.group(3)
        check_hit = m.group(4)
        step = int(m.group(5)) if m.group(5) else 10
        if check_hit:
            return FastPathResult(
                tool_name="control_brightness",
                tool_args={"action": "get"},
                response=desktop.control_brightness("get"),
            )
        act = "up" if (direction or "").lower() in {"up", "increase", "raise"} else "down"
        return FastPathResult(
            tool_name="control_brightness",
            tool_args={"action": act, "level": step},
            response=desktop.control_brightness(act, level=step),
        )
    if _SCREENSHOT_RE.match(text):
        return FastPathResult(
            tool_name="take_screenshot",
            tool_args={},
            response=desktop.take_screenshot(),
        )
    if _LOCK_RE.match(text):
        return FastPathResult(
            tool_name="lock_screen",
            tool_args={},
            response=desktop.lock_screen(),
        )

    # 3c. Clock time, alarms & countdown timers (exact local clock + GNOME Clocks + systemd-run)
    if _CURRENT_TIME_RE.match(text):
        return FastPathResult(
            tool_name="get_current_time",
            tool_args={},
            response=desktop.get_current_time(),
        )
    if m := _RELATIVE_TIME_RE.match(text):
        offset_part = (m.group(1) or m.group(2) or "").strip()
        if offset_part and desktop._parse_duration_seconds(offset_part) is not None:
            return FastPathResult(
                tool_name="get_current_time",
                tool_args={"offset": offset_part},
                response=desktop.get_current_time(offset=offset_part),
            )
    if _LIST_ALARMS_RE.match(text):
        return FastPathResult(
            tool_name="list_alarms",
            tool_args={},
            response=desktop.list_alarms(),
        )
    if m := _SET_ALARM_RE.match(text):
        time_part = m.group(1).strip()
        label_part = (m.group(2) or "").strip()
        return FastPathResult(
            tool_name="set_alarm",
            tool_args={"time_str": time_part, "label": label_part},
            response=desktop.set_alarm(time_part, label=label_part),
        )
    if "alarm" in text.lower() and (m := _DELETE_ALARM_RE.match(text)):
        target_alarm = m.group(1).strip()
        if target_alarm and target_alarm.lower() not in {"those", "them", "it", "that", "these", "one"}:
            return FastPathResult(
                tool_name="delete_alarm",
                tool_args={"query": target_alarm},
                response=desktop.delete_alarm(target_alarm),
            )
    if m := _SET_TIMER_RE.match(text):
        duration_part = (m.group(1) or m.group(3) or "").strip()
        timer_label = (m.group(2) or m.group(4) or "Timer").strip()
        if duration_part and desktop._parse_duration_seconds(duration_part) is not None:
            return FastPathResult(
                tool_name="set_timer",
                tool_args={"duration_str": duration_part, "label": timer_label},
                response=desktop.set_timer(duration_part, label=timer_label),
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

    # 4b. Browser search ("Search YouTube for ...", "Google ...")
    if m := _BROWSER_SEARCH_RE.match(text):
        engine = (m.group(1) or m.group(3) or "google").lower()
        query = (m.group(2) or m.group(4) or "").strip()
        if query:
            return FastPathResult(
                tool_name="search_in_browser",
                tool_args={"query": query, "engine": engine},
                response=desktop.search_in_browser(query, engine=engine),
            )

    # 5a. Open a folder/file in a specific app ("Open my-jarvis in VS Code", "Open terminal in Downloads")
    if m := _OPEN_TERM_IN_RE.match(text):
        folder_target = m.group(1).strip()
        return FastPathResult(
            tool_name="open_in_app",
            tool_args={"app_name": "konsole", "target_path": folder_target},
            response=desktop.open_in_app("konsole", folder_target),
        )
    if m := _OPEN_IN_APP_RE.match(text):
        target_path = m.group(1).strip()
        app_name = m.group(2).strip()
        return FastPathResult(
            tool_name="open_in_app",
            tool_args={"app_name": app_name, "target_path": target_path},
            response=desktop.open_in_app(app_name, target_path),
        )

    # 5b. Open website shortcut / URL OR installed desktop app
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
