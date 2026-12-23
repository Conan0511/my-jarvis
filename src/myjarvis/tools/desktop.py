"""Safe Linux/Wayland/KDE laptop control tools (apps, URLs, volume, media, status, files, clipboard)."""

from __future__ import annotations

import ast
import concurrent.futures
import operator
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote_plus, urlparse

import httpx

DESKTOP_APP_DIRS: tuple[Path, ...] = (
    Path("/usr/share/applications"),
    Path("/usr/local/share/applications"),
    Path("/var/lib/snapd/desktop/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
    Path.home() / ".local/share/flatpak/exports/share/applications",
    Path.home() / ".local/share/applications",
)

# Common spoken aliases -> desktop ID / executable search hints
APP_ALIASES: dict[str, tuple[str, ...]] = {
    "browser": ("firefox", "brave", "microsoft-edge", "chromium", "google-chrome"),
    "firefox": ("firefox",),
    "brave": ("brave_brave", "brave-browser", "brave"),
    "edge": ("microsoft-edge", "com.microsoft.Edge"),
    "chrome": ("google-chrome", "chromium"),
    "vscode": ("code",),
    "vs code": ("code",),
    "visual studio code": ("code",),
    "code": ("code",),
    "files": ("org.kde.dolphin", "dolphin", "nautilus", "thunar"),
    "file manager": ("org.kde.dolphin", "dolphin", "nautilus"),
    "dolphin": ("org.kde.dolphin", "dolphin"),
    "terminal": ("org.kde.konsole", "konsole", "gnome-terminal", "kitty", "alacritty"),
    "konsole": ("org.kde.konsole", "konsole"),
    "calculator": ("org.kde.kcalc", "kcalc", "gnome-calculator"),
    "editor": ("org.kde.kate", "kate", "code"),
    "kate": ("org.kde.kate", "kate"),
    "vlc": ("vlc",),
    "spotify": ("spotify_spotify", "com.spotify.Client", "spotify"),
    "clock": ("org.gnome.clocks", "gnome-clocks", "kclock"),
    "clocks": ("org.gnome.clocks", "gnome-clocks", "kclock"),
    "alarm": ("org.gnome.clocks", "gnome-clocks", "kclock"),
    "discord": ("discord", "com.discordapp.Discord"),
    "telegram": ("telegram", "org.telegram.desktop"),
    "settings": ("systemsettings", "gnome-control-center"),
}

URL_SHORTCUTS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "reddit": "https://www.reddit.com",
    "chatgpt": "https://chatgpt.com",
    "wikipedia": "https://www.wikipedia.org",
}

SKIP_SEARCH_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".cache",
        ".npm",
        ".cargo",
        ".rustup",
        "Trash",
        ".local",
    }
)


def _run_cmd(cmd: list[str], *, input_text: str | None = None, timeout: float = 3.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"


def _read_battery_status() -> str:
    root = Path("/sys/class/power_supply")
    if not root.is_dir():
        return "unknown"
    for bat in sorted(root.glob("BAT*")):
        cap_file = bat / "capacity"
        stat_file = bat / "status"
        try:
            cap = cap_file.read_text(encoding="utf-8").strip() if cap_file.is_file() else "?"
            stat = stat_file.read_text(encoding="utf-8").strip() if stat_file.is_file() else "unknown"
            return f"{cap}% ({stat})"
        except OSError:
            continue
    return "AC / no battery"


def _read_memory_status() -> str:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return "unknown"
    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            num = parts[1].strip().split()[0]
            if num.isdigit():
                values[parts[0]] = int(num)
    total_kb = values.get("MemTotal", 0)
    avail_kb = values.get("MemAvailable", 0)
    if total_kb <= 0:
        return "unknown"
    used_gb = (total_kb - avail_kb) / (1024 * 1024)
    total_gb = total_kb / (1024 * 1024)
    pct = int(round(((total_kb - avail_kb) / total_kb) * 100))
    return f"{used_gb:.1f}/{total_gb:.1f} GB ({pct}% used)"


def _read_wifi_ssid() -> str:
    if not shutil.which("nmcli"):
        return "unknown"
    # Read active connections from NetworkManager memory (instant ~10ms, never triggers a slow Wi-Fi radio rescan)
    code, out, _ = _run_cmd(
        ["nmcli", "-t", "-f", "TYPE,NAME", "connection", "show", "--active"],
        timeout=1.5,
    )
    if code != 0 or not out:
        return "disconnected"
    for line in out.splitlines():
        if line.startswith("802-11-wireless:"):
            ssid = line.split(":", 1)[1].strip()
            return ssid or "connected"
    return "disconnected"


def get_volume_text() -> str:
    if shutil.which("wpctl"):
        code, out, _ = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        if code == 0 and out:
            match = re.search(r"Volume:\s*([0-9.]+)", out)
            muted = "[MUTED]" in out
            if match:
                pct = int(round(float(match.group(1)) * 100))
                return f"{pct}% (muted)" if muted else f"{pct}%"
    if shutil.which("pactl"):
        code, out, _ = _run_cmd(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
        if code == 0 and out:
            match = re.search(r"(\d+%)", out)
            if match:
                return match.group(1)
    return "unknown"


def get_system_status() -> str:
    """Return a concise snapshot of battery, CPU load, RAM, disk, volume, and Wi-Fi."""
    battery = _read_battery_status()
    ram = _read_memory_status()
    try:
        load1, _, _ = os.getloadavg()
        cpu_str = f"load {load1:.2f} ({os.cpu_count() or 1} threads)"
    except OSError:
        cpu_str = "unknown"

    usage = shutil.disk_usage(Path.home())
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    disk_str = f"{free_gb:.1f} GB free / {total_gb:.1f} GB"
    vol = get_volume_text()
    wifi = _read_wifi_ssid()

    return (
        f"Battery: {battery}\n"
        f"RAM: {ram}\n"
        f"CPU: {cpu_str}\n"
        f"Disk (~): {disk_str}\n"
        f"Volume: {vol}\n"
        f"Wi-Fi: {wifi}"
    )


def get_top_processes(limit: int = 8) -> str:
    """List the top RAM- and CPU-using processes on this laptop for diagnostics & optimization."""
    cap = max(3, min(limit, 15))
    code, out, err = _run_cmd(
        ["ps", "-eo", "pid,pcpu,pmem,rss,comm", "--sort=-rss", "--no-headers"],
        timeout=3.0,
    )
    if code != 0 or not out:
        return f"Could not inspect running processes: {err or 'ps unavailable'}"

    lines: list[str] = []
    for raw in out.splitlines()[:cap]:
        parts = raw.split(None, 4)
        if len(parts) < 5:
            continue
        pid, cpu_p, mem_p, rss_kb, comm = parts
        try:
            mb = int(rss_kb) / 1024.0
            lines.append(f"- {comm} (PID {pid}): {mb:.0f} MB RAM ({mem_p}%), {cpu_p}% CPU")
        except ValueError:
            lines.append(f"- {comm} (PID {pid}): {mem_p}% RAM, {cpu_p}% CPU")
    return "Top memory-using processes:\n" + "\n".join(lines) if lines else "No process info available."


def control_volume(action: str, level: int | None = None) -> str:
    """Control system speaker volume: get, set (0-100), up, down, mute, unmute, toggle."""
    act = action.strip().lower()
    if act == "get":
        return f"Current volume: {get_volume_text()}"

    step = max(1, min(level if level is not None else 10, 50))

    if shutil.which("wpctl"):
        if act == "set":
            if level is None:
                return "Please specify a volume level between 0 and 100."
            clamped = max(0, min(int(level), 100))
            _run_cmd(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped}%"])
            return f"Volume set to {get_volume_text()}."
        if act == "up":
            _run_cmd(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"{step}%+"])
            return f"Volume raised to {get_volume_text()}."
        if act == "down":
            _run_cmd(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{step}%-"])
            return f"Volume lowered to {get_volume_text()}."
        if act == "mute":
            _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"])
            return f"Audio muted ({get_volume_text()})."
        if act == "unmute":
            _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"])
            return f"Audio unmuted ({get_volume_text()})."
        if act == "toggle":
            _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"])
            return f"Toggled mute ({get_volume_text()})."
        return f"Unknown volume action '{action}'. Use get, set, up, down, mute, unmute, or toggle."

    if shutil.which("pactl"):
        if act == "set" and level is not None:
            clamped = max(0, min(int(level), 100))
            _run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{clamped}%"])
            return f"Volume set to {get_volume_text()}."
        if act == "up":
            _run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"+{step}%"])
            return f"Volume raised to {get_volume_text()}."
        if act == "down":
            _run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"-{step}%"])
            return f"Volume lowered to {get_volume_text()}."
        if act in {"mute", "unmute", "toggle"}:
            val = "1" if act == "mute" else ("0" if act == "unmute" else "toggle")
            _run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", val])
            return f"Audio {act}: {get_volume_text()}."

    return "No volume controller (wpctl or pactl) is available on this system."


_APP_CATALOG_CACHE: dict[tuple[Path, ...], tuple[float, dict[str, tuple[str, str]]]] = {}


def discover_desktop_apps(
    dirs: tuple[Path, ...] = DESKTOP_APP_DIRS,
) -> dict[str, tuple[str, str]]:
    """
    Scan standard .desktop directories (cached for 60s to avoid repeated disk walks).
    Returns mapping of lowercase lookup keys -> (display_name, desktop_id).
    """
    now = time.monotonic()
    if dirs == DESKTOP_APP_DIRS:
        cached = _APP_CATALOG_CACHE.get(dirs)
        if cached is not None and (now - cached[0]) < 60.0:
            return cached[1]

    catalog: dict[str, tuple[str, str]] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.glob("*.desktop")):
            desktop_id = entry.stem
            display_name = desktop_id
            try:
                for line in entry.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("Name="):
                        display_name = line.split("=", 1)[1].strip()
                        break
            except OSError:
                continue
            for key in (desktop_id.lower(), display_name.lower()):
                catalog.setdefault(key, (display_name, desktop_id))
    if dirs == DESKTOP_APP_DIRS:
        _APP_CATALOG_CACHE[dirs] = (now, catalog)
    return catalog


def normalize_app_query(app_name: str) -> str:
    """Strip common spoken filler words like 'my', 'the', and trailing 'app'/'application'."""
    q = app_name.strip().lower()
    q = re.sub(r"^(?:the|my|a)\s+", "", q)
    q = re.sub(r"\s+(?:app|application|program|software|desktop app)$", "", q)
    return q.strip()


def open_application(app_name: str) -> str:
    """Safely launch an installed Linux desktop application by friendly name or .desktop ID."""
    query = normalize_app_query(app_name)
    if not query:
        return "Please specify an application name to open."

    catalog = discover_desktop_apps()
    candidates = list(APP_ALIASES.get(query, ())) + [query]

    # 1. Exact or substring match against installed .desktop files
    matched: tuple[str, str] | None = None
    for cand in candidates:
        if cand in catalog:
            matched = catalog[cand]
            break
    if matched is None:
        for cand in candidates:
            for key, info in catalog.items():
                if cand in key:
                    matched = info
                    break
            if matched is not None:
                break

    if matched is not None and shutil.which("gtk-launch"):
        display_name, desktop_id = matched
        subprocess.Popen(
            ["gtk-launch", desktop_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return f"Launched {display_name} ({desktop_id})."

    # 2. Safe fallback: check allowlisted alias executables directly on PATH
    for cand in candidates:
        exe = shutil.which(cand)
        if exe and cand in {c for vals in APP_ALIASES.values() for c in vals}:
            subprocess.Popen(
                [exe],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return f"Launched {cand}."

    return f"Could not find installed application matching '{app_name}'."


def open_url(url_or_site: str) -> str:
    """Open a public HTTP/HTTPS website or shortcut (youtube, github, gmail, etc.) in your browser."""
    raw = url_or_site.strip()
    if not raw:
        return "Please specify a website or URL to open."

    lower = raw.lower()
    if lower in URL_SHORTCUTS:
        target = URL_SHORTCUTS[lower]
    elif "://" not in raw:
        if "." in raw and " " not in raw:
            target = f"https://{raw}"
        else:
            return (
                f"'{raw}' does not look like a valid URL or site shortcut "
                f"({', '.join(sorted(URL_SHORTCUTS))})."
            )
    else:
        target = raw

    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return f"Blocked unsafe URL '{target}'. Only http:// and https:// URLs are allowed."

    opener = shutil.which("xdg-open") or shutil.which("kioclient")
    if not opener:
        return "No URL opener (xdg-open) is available."

    cmd = [opener, target] if opener.endswith("xdg-open") else [opener, "exec", target]
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return f"Opened {target} in your browser."


def control_media(action: str) -> str:
    """Control playing media (YouTube, Spotify, VLC) via playerctl or MPRIS2 D-Bus (qdbus6)."""
    act = action.strip().lower().replace("_", "-").replace(" ", "-")
    mpris_map = {
        "play-pause": "PlayPause",
        "toggle": "PlayPause",
        "play": "Play",
        "pause": "Pause",
        "next": "Next",
        "previous": "Previous",
        "prev": "Previous",
        "stop": "Stop",
    }
    if act not in mpris_map:
        return "Unknown media action. Use play-pause, play, pause, next, previous, or stop."

    if shutil.which("playerctl"):
        pc_act = "play-pause" if act in {"play-pause", "toggle"} else ("previous" if act == "prev" else act)
        code, _, err = _run_cmd(["playerctl", pc_act])
        if code == 0:
            return f"Media command '{pc_act}' sent."
        return f"Media control failed: {err or 'no active player'}"

    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if qdbus:
        code, out, _ = _run_cmd([qdbus])
        players = [
            line.strip()
            for line in out.splitlines()
            if line.strip().startswith("org.mpris.MediaPlayer2.")
        ]
        if not players:
            return "No active media player found."
        method = mpris_map[act]
        for player in players:
            _run_cmd([qdbus, player, "/org/mpris/MediaPlayer2", f"org.mpris.MediaPlayer2.Player.{method}"])
        return f"Sent '{method}' to {len(players)} active media player(s)."

    return "No media controller (playerctl or qdbus6) available."


def find_local_files(
    query: str,
    *,
    folder: str = "~",
    max_results: int = 10,
) -> str:
    """Safely search for files by name inside the user's home directory."""
    home = Path.home().resolve()
    root = Path(folder).expanduser()
    if not root.is_absolute():
        root = home / root
    root = root.resolve()

    if root != home and not root.is_relative_to(home):
        return f"Access denied: file search is restricted to your home folder ({home})."
    if not root.is_dir():
        return f"Folder not found: {root}"

    terms = [t.lower() for t in query.strip().split() if t.strip()]
    if not terms:
        return "Please provide a filename or keyword to search for."

    matches: list[str] = []
    limit = min(max(max_results, 1), 30)

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune heavy/hidden directories in-place for fast search
        dirnames[:] = [
            d for d in dirnames if d not in SKIP_SEARCH_DIRS and not d.startswith(".")
        ]
        for fname in filenames:
            low = fname.lower()
            if all(term in low for term in terms):
                full = Path(dirpath) / fname
                try:
                    size_kb = full.stat().st_size / 1024.0
                    matches.append(f"- {full} ({size_kb:.1f} KB)")
                except OSError:
                    matches.append(f"- {full}")
                if len(matches) >= limit:
                    return "\n".join(matches)

    if not matches:
        return f"No files matching '{query}' found under {root}."
    return "\n".join(matches)


def open_local_path(path_str: str) -> str:
    """Open a local file or folder inside your home directory with the default desktop app."""
    home = Path.home().resolve()
    target = Path(path_str).expanduser()
    if not target.is_absolute():
        target = home / target
    target = target.resolve()

    if target != home and not target.is_relative_to(home):
        return f"Access denied: can only open paths inside {home}."
    if not target.exists():
        return f"Path not found: {target}"

    opener = shutil.which("xdg-open")
    if not opener:
        return "xdg-open is not available."

    subprocess.Popen(
        [opener, str(target)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return f"Opened {target}."


def send_notification(title: str, message: str) -> str:
    """Show a native Linux desktop notification."""
    if not shutil.which("notify-send"):
        return "notify-send is not installed."
    _run_cmd(["notify-send", title[:80], message[:300]])
    return f"Notification sent: {title}"


def manage_clipboard(action: str, text: str | None = None) -> str:
    """Read ('read') or write ('write') the desktop clipboard (Wayland / KDE Klipper / X11)."""
    act = action.strip().lower()
    if act == "read":
        if shutil.which("wl-paste"):
            code, out, _ = _run_cmd(["wl-paste", "--no-newline"])
            if code == 0:
                return out[:4000] or "(clipboard is empty)"
        qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
        if qdbus:
            code, out, _ = _run_cmd([qdbus, "org.kde.klipper", "/klipper", "getClipboardContents"])
            if code == 0:
                return out[:4000] or "(clipboard is empty)"
        if shutil.which("xclip"):
            code, out, _ = _run_cmd(["xclip", "-o", "-selection", "clipboard"])
            if code == 0:
                return out[:4000] or "(clipboard is empty)"
        return "No clipboard reader available."

    if act == "write":
        if text is None:
            return "Provide text to copy to the clipboard."
        if shutil.which("wl-copy"):
            _run_cmd(["wl-copy"], input_text=text)
            return f"Copied {len(text)} characters to clipboard."
        qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
        if qdbus:
            code, _, _ = _run_cmd(
                [qdbus, "org.kde.klipper", "/klipper", "setClipboardContents", text]
            )
            if code == 0:
                return f"Copied {len(text)} characters to clipboard."
        if shutil.which("xclip"):
            _run_cmd(["xclip", "-i", "-selection", "clipboard"], input_text=text)
            return f"Copied {len(text)} characters to clipboard."
        return "No clipboard writer available."

    return "Unknown clipboard action. Use 'read' or 'write'."


_SEARCH_ENGINE_URLS: dict[str, str] = {
    "google": "https://www.google.com/search?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "github": "https://github.com/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
    "duckduckgo": "https://duckduckgo.com/?q={q}",
}

_AUDIO_EXTS: frozenset[str] = frozenset({".mp3", ".flac", ".wav", ".ogg", ".m4a", ".opus", ".mp4", ".mkv", ".webm"})
_YT_VIDEO_ID_RE = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')
_SPOTIFY_TRACK_ID_RE = re.compile(r"^[A-Za-z0-9]{22}$")
_SPOTIFY_MPRIS_SVC = "org.mpris.MediaPlayer2.spotify"
_SPOTIFY_MPRIS_PATH = "/org/mpris/MediaPlayer2"
_SPOTIFY_TOKEN_CACHE: dict[str, float | str] = {"token": "", "expires_at": 0.0}


def _find_local_media_file(query: str) -> Path | None:
    """Look for a matching local audio/video file in ~/Music, ~/Videos, or ~/Downloads."""
    terms = [t.lower() for t in re.split(r"[\s\-_,]+", query.strip()) if len(t) >= 2]
    if not terms:
        return None
    home = Path.home().resolve()
    for sub in ("Music", "Videos", "Downloads"):
        folder = home / sub
        if not folder.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_SEARCH_DIRS]
            for fname in filenames:
                p = Path(dirpath) / fname
                if p.suffix.lower() not in _AUDIO_EXTS:
                    continue
                low = fname.lower()
                if all(term in low for term in terms):
                    return p
    return None


def _resolve_youtube_watch_url(query: str, timeout: float = 5.0) -> str | None:
    """Resolve the top YouTube video watch URL for a song/video query (no API key needed)."""
    search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    try:
        resp = httpx.get(
            search_url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
        )
        resp.raise_for_status()
        match = _YT_VIDEO_ID_RE.search(resp.text)
        if match:
            return f"https://www.youtube.com/watch?v={match.group(1)}"
    except Exception:
        return None
    return None


def _resolve_spotify_via_web_api(query: str, timeout: float = 4.0) -> tuple[str, str] | None:
    """Resolve exact `spotify:track:<id>` via official Spotify Client Credentials if configured."""
    client_id = (os.getenv("SPOTIFY_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("SPOTIFY_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        return None

    try:
        now = time.monotonic()
        token = str(_SPOTIFY_TOKEN_CACHE.get("token") or "")
        expires_at = float(_SPOTIFY_TOKEN_CACHE.get("expires_at") or 0.0)
        if not token or now >= expires_at - 30.0:
            tok_resp = httpx.post(
                "https://accounts.spotify.com/api/token",
                data={"grant_type": "client_credentials"},
                auth=(client_id, client_secret),
                timeout=timeout,
            )
            tok_resp.raise_for_status()
            tok_data = tok_resp.json()
            token = str(tok_data.get("access_token") or "")
            ttl = float(tok_data.get("expires_in") or 3600)
            if not token:
                return None
            _SPOTIFY_TOKEN_CACHE["token"] = token
            _SPOTIFY_TOKEN_CACHE["expires_at"] = now + ttl

        search_resp = httpx.get(
            "https://api.spotify.com/v1/search",
            params={"q": query, "type": "track", "limit": 1},
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )
        search_resp.raise_for_status()
        items = search_resp.json().get("tracks", {}).get("items", [])
        if not items:
            return None
        track = items[0]
        track_id = str(track.get("id") or "")
        if not _SPOTIFY_TRACK_ID_RE.match(track_id):
            return None
        title = str(track.get("name") or query).strip()
        artists = ", ".join(a.get("name", "") for a in track.get("artists", []) if a.get("name"))
        label = f"{title} — {artists}" if artists else title
        return f"spotify:track:{track_id}", label
    except Exception:
        return None


def _resolve_spotify_via_genius(query: str, timeout: float = 4.0) -> tuple[str, str] | None:
    """Resolve `spotify:track:<id>` without API keys using Genius's public song metadata JSON."""
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
    try:
        with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
            resp = client.get(
                "https://genius.com/api/search/song",
                params={"q": query, "per_page": 2},
            )
            resp.raise_for_status()
            sections = resp.json().get("response", {}).get("sections", [])
            hits = sections[0].get("hits", []) if sections else []
            for hit in hits[:2]:
                song_id = hit.get("result", {}).get("id")
                if not song_id:
                    continue
                detail = client.get(f"https://genius.com/api/songs/{song_id}")
                if detail.status_code != 200:
                    continue
                song = detail.json().get("response", {}).get("song", {})
                track_id = str(song.get("spotify_uuid") or "").strip()
                if not track_id:
                    for media in song.get("media", []):
                        if media.get("provider") == "spotify" and media.get("url"):
                            candidate = str(media["url"]).rstrip("/").split("/")[-1].split("?")[0]
                            if _SPOTIFY_TRACK_ID_RE.match(candidate):
                                track_id = candidate
                                break
                if _SPOTIFY_TRACK_ID_RE.match(track_id):
                    title = str(song.get("title") or query).strip()
                    artist = str(song.get("primary_artist", {}).get("name") or "").strip()
                    label = f"{title} — {artist}" if artist else title
                    return f"spotify:track:{track_id}", label
    except Exception:
        return None
    return None


_CANON_SONG_CACHE: dict[str, tuple[str, str] | None] = {}
_SPOTIFY_TRACK_CACHE: dict[str, tuple[str, str] | None] = {}


def _canonicalize_song_query(query: str, timeout: float = 2.5) -> tuple[str, str] | None:
    """
    Use free zero-auth iTunes / Deezer fuzzy search (cached) to fix phonetic voice misspellings
    (e.g. 'The Beginning by Flood Mangoes' -> ('The Beginning', 'Flawed Mangoes')).
    """
    cleaned = re.sub(r"\s+", " ", query.strip())
    if not cleaned:
        return None
    cache_key = cleaned.lower()
    if cache_key in _CANON_SONG_CACHE:
        return _CANON_SONG_CACHE[cache_key]

    result: tuple[str, str] | None = None
    try:
        resp = httpx.get(
            "https://itunes.apple.com/search",
            params={"term": cleaned, "entity": "song", "limit": 1},
            timeout=timeout,
        )
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                track = str(results[0].get("trackName") or "").strip()
                artist = str(results[0].get("artistName") or "").strip()
                if track and artist:
                    result = (track, artist)
    except Exception:
        pass
    if result is None:
        try:
            resp = httpx.get(
                "https://api.deezer.com/search",
                params={"q": cleaned, "limit": 1},
                timeout=timeout,
            )
            if resp.status_code == 200:
                items = resp.json().get("data", [])
                if items:
                    track = str(items[0].get("title") or "").strip()
                    artist = str(items[0].get("artist", {}).get("name") or "").strip()
                    if track and artist:
                        result = (track, artist)
        except Exception:
            pass

    if len(_CANON_SONG_CACHE) >= 128:
        _CANON_SONG_CACHE.pop(next(iter(_CANON_SONG_CACHE)))
    _CANON_SONG_CACHE[cache_key] = result
    return result


def _resolve_spotify_track(query: str) -> tuple[str, str] | None:
    """Resolve a spoken song query to `(spotify:track:<id>, display_label)` in parallel with caching."""
    cache_key = query.strip().lower()
    if cache_key in _SPOTIFY_TRACK_CACHE:
        return _SPOTIFY_TRACK_CACHE[cache_key]

    # 1. Official Spotify Web API first if configured (~150ms, 100% catalog + fuzzy)
    hit = _resolve_spotify_via_web_api(query)
    if hit is not None:
        _SPOTIFY_TRACK_CACHE[cache_key] = hit
        return hit

    # 2. Run iTunes fuzzy autocorrect & Genius raw lookup concurrently to cut wait time in half
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_canon = pool.submit(_canonicalize_song_query, query)
        f_genius_raw = pool.submit(_resolve_spotify_via_genius, query, 2.8)
        raw_hit = f_genius_raw.result()
        if raw_hit is not None:
            _SPOTIFY_TRACK_CACHE[cache_key] = raw_hit
            return raw_hit
        canon = f_canon.result()

    if canon is not None:
        canon_q = f"{canon[0]} {canon[1]}"
        if canon_q.lower() != cache_key:
            hit = _resolve_spotify_via_web_api(canon_q) or _resolve_spotify_via_genius(canon_q, 2.8)
            if hit is not None:
                _SPOTIFY_TRACK_CACHE[cache_key] = hit
                return hit

    _SPOTIFY_TRACK_CACHE[cache_key] = None
    return None


def _is_spotify_mpris_active() -> bool:
    """Return True if the Spotify desktop app is currently registered on MPRIS2 D-Bus."""
    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if not qdbus:
        return False
    code, out, _ = _run_cmd([qdbus], timeout=1.5)
    return code == 0 and any(line.strip() == _SPOTIFY_MPRIS_SVC for line in out.splitlines())


def _open_spotify_uri_via_mpris(uri: str) -> bool:
    """Ask the running Spotify desktop app to open & immediately play a `spotify:track:` URI."""
    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if not qdbus:
        return False
    code, _, _ = _run_cmd(
        [qdbus, _SPOTIFY_MPRIS_SVC, _SPOTIFY_MPRIS_PATH, "org.mpris.MediaPlayer2.Player.OpenUri", uri],
        timeout=2.5,
    )
    return code == 0


def _schedule_mpris_autoplay_after_launch(uri: str, max_wait_seconds: float = 12.0) -> None:
    """Wait briefly in the background for cold-launched Spotify to appear on D-Bus, then play URI."""
    def _worker() -> None:
        deadline = time.monotonic() + max_wait_seconds
        while time.monotonic() < deadline:
            if _is_spotify_mpris_active():
                time.sleep(0.6)
                _open_spotify_uri_via_mpris(uri)
                return
            time.sleep(0.5)

    threading.Thread(target=_worker, daemon=True, name="jarvis-spotify-autoplay").start()


def _launch_spotify_uri(uri: str, *, allow_bg_autoplay: bool = True) -> bool:
    """Launch the native Spotify desktop app with a `spotify:` URI."""
    spotify_bin = shutil.which("spotify")
    opener = shutil.which("xdg-open") or shutil.which("kioclient")
    if spotify_bin:
        subprocess.Popen(
            [spotify_bin, f"--uri={uri}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    elif opener:
        cmd = [opener, uri] if opener.endswith("xdg-open") else [opener, "exec", uri]
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        return False

    if allow_bg_autoplay and uri.startswith("spotify:track:") and (shutil.which("qdbus6") or shutil.which("qdbus")):
        _schedule_mpris_autoplay_after_launch(uri)
    return True


def play_music(query: str, source: str = "auto") -> str:
    """
    Play a specific song or video across local files (VLC), Spotify desktop app, or YouTube.

    - `source="spotify"`: resolves a direct `spotify:track:<id>` URI and starts playback immediately
      via Spotify's MPRIS2 D-Bus `OpenUri` (or launches Spotify + auto-plays), falling back to
      `spotify:search:` only if no direct track ID can be resolved.
    - `source="youtube"`: resolves the top YouTube watch URL and opens it for immediate playback.
    - `source="local"`: finds a matching local media file in ~/Music, ~/Videos, or ~/Downloads and plays in VLC.
    - `source="auto"`: checks local ~/Music first, then plays directly in Spotify if it is already
      running, otherwise auto-plays the top YouTube match in your browser.
    """
    cleaned = query.strip()
    if not cleaned:
        return "Please tell me what song or video you want to play."

    src = source.strip().lower()
    opener = shutil.which("xdg-open") or shutil.which("kioclient")

    if src == "spotify":
        resolved = _resolve_spotify_track(cleaned)
        if resolved is not None:
            track_uri, label = resolved
            if _is_spotify_mpris_active() and _open_spotify_uri_via_mpris(track_uri):
                return f"Playing '{label}' on Spotify."
            if _launch_spotify_uri(track_uri):
                return f"Starting '{label}' on Spotify."
            return "Spotify launcher is not available."

        # Fallback to Spotify search (using fuzzy-corrected title/artist when available)
        canon = _canonicalize_song_query(cleaned)
        search_term = f"{canon[0]} {canon[1]}" if canon else cleaned
        search_label = f"{canon[0]} by {canon[1]}" if canon else cleaned
        search_uri = f"spotify:search:{quote_plus(search_term)}"
        if _launch_spotify_uri(search_uri, allow_bg_autoplay=False):
            return f"Opened '{search_label}' in Spotify search."
        return "Spotify launcher is not available."

    if src in {"local", "vlc", "auto"}:
        local_match = _find_local_media_file(cleaned)
        if local_match is not None:
            vlc = shutil.which("vlc")
            player_cmd = [vlc, str(local_match)] if vlc else ([opener, str(local_match)] if opener else None)
            if player_cmd:
                subprocess.Popen(
                    player_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return f"Playing local file '{local_match.name}' in {'VLC' if vlc else 'default player'}."
        if src in {"local", "vlc"}:
            return f"No local media file matching '{cleaned}' found in Music, Videos, or Downloads."

    # If Spotify is already open on desktop and source is "auto", play directly inside Spotify
    if src == "auto" and _is_spotify_mpris_active():
        resolved = _resolve_spotify_track(cleaned)
        if resolved is not None:
            track_uri, label = resolved
            if _open_spotify_uri_via_mpris(track_uri):
                return f"Playing '{label}' on Spotify."

    # YouTube auto-play (for source="youtube" or source="auto" fallback)
    watch_url = _resolve_youtube_watch_url(cleaned)
    target_url = watch_url or f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"
    if not opener:
        return f"Resolved URL: {target_url} (no browser opener available)."
    cmd = [opener, target_url] if opener.endswith("xdg-open") else [opener, "exec", target_url]
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    if watch_url:
        return f"Playing '{cleaned}' on YouTube."
    return f"Opened YouTube search for '{cleaned}'."


def get_now_playing() -> str:
    """Query active MPRIS2 media players (Spotify, YouTube/browser, VLC) for current track info."""
    if shutil.which("playerctl"):
        code, out, _ = _run_cmd(["playerctl", "metadata", "--format", "{{status}}: {{title}} — {{artist}}"])
        if code == 0 and out:
            return out

    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if not qdbus:
        return "No media status backend (playerctl or qdbus6) available."

    code, out, _ = _run_cmd([qdbus], timeout=2.0)
    players = [
        line.strip()
        for line in out.splitlines()
        if line.strip().startswith("org.mpris.MediaPlayer2.")
    ]
    if not players:
        return "Nothing is currently playing."

    summaries: list[str] = []
    for player in players:
        short_name = player.replace("org.mpris.MediaPlayer2.", "").split(".")[0]
        _, status, _ = _run_cmd(
            [qdbus, player, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlaybackStatus"],
            timeout=1.5,
        )
        _, meta, _ = _run_cmd(
            [qdbus, player, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.Metadata"],
            timeout=1.5,
        )
        title = ""
        artist = ""
        for line in meta.splitlines():
            if line.startswith("xesam:title:"):
                title = line.split(":", 2)[2].strip()
            elif line.startswith("xesam:artist:"):
                artist = line.split(":", 2)[2].strip()
        if title:
            label = f"{title} — {artist}" if artist else title
            summaries.append(f"{status or 'Active'} on {short_name}: {label}")

    return "\n".join(summaries) if summaries else "Nothing is currently playing."


def search_in_browser(query: str, engine: str = "google") -> str:
    """Open a live search query in your browser (google, youtube, github, wikipedia, reddit, duckduckgo)."""
    cleaned = query.strip()
    if not cleaned:
        return "Please provide a search query."
    eng = engine.strip().lower()
    template = _SEARCH_ENGINE_URLS.get(eng, _SEARCH_ENGINE_URLS["google"])
    url = template.format(q=quote_plus(cleaned))
    return open_url(url)


def _resolve_user_target_path(target_name: str) -> Path | None:
    """Resolve friendly folder names or relative paths safely inside $HOME."""
    home = Path.home().resolve()
    raw = target_name.strip().strip("\"'")
    low = raw.lower()

    shortcuts = {
        "home": home,
        "~": home,
        "downloads": home / "Downloads",
        "documents": home / "Documents",
        "desktop": home / "Desktop",
        "music": home / "Music",
        "pictures": home / "Pictures",
        "videos": home / "Videos",
        "my-jarvis": Path.cwd().resolve(),
        "jarvis": Path.cwd().resolve(),
    }
    if low in shortcuts and shortcuts[low].exists():
        return shortcuts[low].resolve()

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        for base in (Path.cwd(), home, home / "Downloads", home / "Documents", home / "Desktop", home / "Downloads" / "Coding Projects"):
            probe = (base / candidate).resolve()
            if probe.exists() and (probe == home or probe.is_relative_to(home)):
                return probe
        return None

    resolved = candidate.resolve()
    if resolved.exists() and (resolved == home or resolved.is_relative_to(home)):
        return resolved
    return None


def open_in_app(app_name: str, target_path: str) -> str:
    """Open a specific folder or file inside a chosen app (VS Code, Dolphin, Konsole, Kate, VLC)."""
    resolved = _resolve_user_target_path(target_path)
    if resolved is None:
        return f"Could not find '{target_path}' inside your home folder."

    app = normalize_app_query(app_name)
    cmd: list[str] | None = None

    if app in {"vscode", "vs code", "visual studio code", "code"}:
        exe = shutil.which("code")
        if exe:
            cmd = [exe, str(resolved)]
    elif app in {"dolphin", "files", "file manager"}:
        exe = shutil.which("dolphin") or shutil.which("nautilus")
        if exe:
            cmd = [exe, str(resolved)]
    elif app in {"konsole", "terminal"}:
        exe = shutil.which("konsole")
        target_dir = resolved if resolved.is_dir() else resolved.parent
        if exe:
            cmd = [exe, "--workdir", str(target_dir)]
    elif app in {"kate", "editor"}:
        exe = shutil.which("kate") or shutil.which("code")
        if exe:
            cmd = [exe, str(resolved)]
    elif app == "vlc":
        exe = shutil.which("vlc")
        if exe:
            cmd = [exe, str(resolved)]
    elif app in {"firefox", "brave", "edge", "browser"}:
        exe = shutil.which("firefox") or shutil.which("xdg-open")
        if exe:
            cmd = [exe, str(resolved)]

    if cmd is None:
        opener = shutil.which("xdg-open")
        if not opener:
            return f"Could not launch '{app_name}' for {resolved}."
        cmd = [opener, str(resolved)]

    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return f"Opened {resolved.name} in {app_name}."


_KDE_BRIGHTNESS_SVC = "org.kde.Solid.PowerManagement"
_KDE_BRIGHTNESS_PATH = "/org/kde/Solid/PowerManagement/Actions/BrightnessControl"


def control_brightness(action: str, level: int | None = None) -> str:
    """Control laptop screen brightness (get, set 5-100%, up, down) via KDE PowerDevil or brightnessctl."""
    act = action.strip().lower()
    step = max(5, min(level if level is not None else 10, 50))
    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")

    if qdbus:
        c1, cur_s, _ = _run_cmd([qdbus, _KDE_BRIGHTNESS_SVC, _KDE_BRIGHTNESS_PATH, "brightness"])
        c2, max_s, _ = _run_cmd([qdbus, _KDE_BRIGHTNESS_SVC, _KDE_BRIGHTNESS_PATH, "brightnessMax"])
        if c1 == 0 and c2 == 0 and cur_s.isdigit() and max_s.isdigit() and int(max_s) > 0:
            cur_val = int(cur_s)
            max_val = int(max_s)
            cur_pct = int(round((cur_val / max_val) * 100))

            if act == "get":
                return f"Current screen brightness: {cur_pct}%."
            if act == "set":
                if level is None:
                    return "Please specify a brightness percentage between 5 and 100."
                target_pct = max(5, min(int(level), 100))
            elif act == "up":
                target_pct = min(100, cur_pct + step)
            elif act == "down":
                target_pct = max(5, cur_pct - step)
            else:
                return "Unknown brightness action. Use get, set, up, or down."

            new_raw = int(round((target_pct / 100.0) * max_val))
            _run_cmd([qdbus, _KDE_BRIGHTNESS_SVC, _KDE_BRIGHTNESS_PATH, "setBrightness", str(new_raw)])
            return f"Screen brightness set to {target_pct}%."

    if shutil.which("brightnessctl"):
        if act == "get":
            _, cur, _ = _run_cmd(["brightnessctl", "g"])
            _, mx, _ = _run_cmd(["brightnessctl", "m"])
            if cur.isdigit() and mx.isdigit() and int(mx) > 0:
                return f"Current screen brightness: {int(round(int(cur) / int(mx) * 100))}%."
        elif act == "set" and level is not None:
            pct = max(5, min(int(level), 100))
            _run_cmd(["brightnessctl", "s", f"{pct}%"])
            return f"Screen brightness set to {pct}%."
        elif act == "up":
            _run_cmd(["brightnessctl", "s", f"+{step}%"])
            return f"Brightness raised by {step}%."
        elif act == "down":
            _run_cmd(["brightnessctl", "s", f"{step}%-"])
            return f"Brightness lowered by {step}%."

    return "No screen brightness controller (KDE PowerDevil or brightnessctl) is available."


def take_screenshot(save_path: str | None = None) -> str:
    """Capture a fullscreen screenshot via KDE spectacle (or grim) into ~/Pictures/Screenshots."""
    home = Path.home().resolve()
    if save_path:
        dest = Path(save_path).expanduser()
        if not dest.is_absolute():
            dest = (home / "Pictures" / "Screenshots" / dest).resolve()
        else:
            dest = dest.resolve()
        if dest != home and not dest.is_relative_to(home):
            return f"Access denied: screenshots must be saved inside {home}."
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = home / "Pictures" / "Screenshots" / f"jarvis-{stamp}.png"

    dest.parent.mkdir(parents=True, exist_ok=True)

    if shutil.which("spectacle"):
        code, _, err = _run_cmd(["spectacle", "-b", "-n", "-f", "-o", str(dest)], timeout=8.0)
        if code == 0 and dest.is_file():
            return f"Screenshot saved to {dest}."
        return f"Screenshot failed: {err or 'spectacle error'}"

    if shutil.which("grim"):
        code, _, err = _run_cmd(["grim", str(dest)], timeout=8.0)
        if code == 0 and dest.is_file():
            return f"Screenshot saved to {dest}."
        return f"Screenshot failed: {err or 'grim error'}"

    return "No Wayland screenshot tool (spectacle or grim) is installed."


def lock_screen() -> str:
    """Lock the current Linux/Wayland desktop session."""
    if shutil.which("loginctl"):
        code, _, _ = _run_cmd(["loginctl", "lock-session"])
        if code == 0:
            return "Screen locked."
    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if qdbus:
        code, _, _ = _run_cmd([qdbus, "org.freedesktop.ScreenSaver", "/ScreenSaver", "Lock"])
        if code == 0:
            return "Screen locked."
    return "No screen locker (loginctl or KDE ScreenSaver) is available."


# ---------------------------------------------------------------------------
# Native Clock, Alarms (GNOME Clocks GSettings) & Countdown Timers (systemd-run)
# ---------------------------------------------------------------------------

_DEFAULT_ALARM_SOUND_URI = "resource:///org/gnome/clocks/sounds/alarms/beep-beep.oga"
_DAY_NAME_TO_INT: dict[str, int] = {
    "mon": 1, "monday": 1, "mondays": 1,
    "tue": 2, "tues": 2, "tuesday": 2, "tuesdays": 2,
    "wed": 3, "wednesday": 3, "wednesdays": 3,
    "thu": 4, "thur": 4, "thurs": 4, "thursday": 4, "thursdays": 4,
    "fri": 5, "friday": 5, "fridays": 5,
    "sat": 6, "saturday": 6, "saturdays": 6,
    "sun": 7, "sunday": 7, "sundays": 7,
}
_INT_TO_DAY_SHORT: dict[int, str] = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}

_GVARIANT_ENTRY_RE = re.compile(r"\{([^{}]*)\}")
_GVARIANT_KV_RE = re.compile(r"'([^']+)'\s*:\s*<((?:[^<>']|'(?:\\.|[^'\\])*')*)>")


def _gvariant_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


def _gvariant_unescape(text: str) -> str:
    return text.replace("\\'", "'").replace("\\\\", "\\")


def _parse_gnome_clocks_alarms(raw: str) -> list[dict]:
    """Parse `gsettings get org.gnome.clocks alarms` GVariant `aa{sv}` output into Python dicts."""
    text = raw.strip()
    if not text or text in {"[]", "@aa{sv} []"}:
        return []

    alarms: list[dict] = []
    for entry_match in _GVARIANT_ENTRY_RE.finditer(text):
        body = entry_match.group(1)
        item: dict = {}
        for kv in _GVARIANT_KV_RE.finditer(body):
            key = kv.group(1)
            val_raw = kv.group(2).strip()
            if val_raw.startswith("'") and val_raw.endswith("'"):
                item[key] = _gvariant_unescape(val_raw[1:-1])
            elif val_raw in {"true", "false"}:
                item[key] = val_raw == "true"
            elif val_raw.startswith("@ai") or val_raw.startswith("["):
                item[key] = [int(n) for n in re.findall(r"\d+", val_raw)]
            elif re.fullmatch(r"-?\d+", val_raw):
                item[key] = int(val_raw)
            else:
                item[key] = val_raw
        if "hour" in item and "minute" in item:
            alarms.append(item)
    return alarms


def _serialize_gnome_clocks_alarms(alarms: list[dict]) -> str:
    """Serialize Python alarm dicts back into valid GNOME Clocks GVariant `aa{sv}` syntax."""
    if not alarms:
        return "@aa{sv} []"

    rendered_items: list[str] = []
    for alarm in alarms:
        parts: list[str] = []
        for key, val in alarm.items():
            if isinstance(val, bool):
                v_str = "true" if val else "false"
            elif isinstance(val, int):
                v_str = str(val)
            elif isinstance(val, list):
                if not val:
                    v_str = "@ai []"
                else:
                    v_str = "[" + ", ".join(str(int(d)) for d in val) + "]"
            else:
                v_str = f"'{_gvariant_escape(str(val))}'"
            parts.append(f"'{key}': <{v_str}>")
        rendered_items.append("{" + ", ".join(parts) + "}")
    return "[" + ", ".join(rendered_items) + "]"


def _format_clock_time(hour: int, minute: int) -> str:
    suffix = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {suffix}"


def _format_utc_offset(dt: datetime) -> str:
    offset = dt.utcoffset()
    if offset is None:
        return "local time"
    total_mins = int(offset.total_seconds() // 60)
    sign = "+" if total_mins >= 0 else "-"
    hrs, mins = divmod(abs(total_mins), 60)
    return f"UTC{sign}{hrs:02d}:{mins:02d}"


def get_current_time(offset: str = "") -> str:
    """Return the exact local clock time and date (optionally offset by e.g. '3 hours' or '45 minutes')."""
    now = datetime.now().astimezone()
    tz_str = _format_utc_offset(now)
    now_clock = _format_clock_time(now.hour, now.minute)
    now_date = now.strftime("%A, %B %d, %Y")

    cleaned_offset = offset.strip()
    if cleaned_offset:
        secs = _parse_duration_seconds(cleaned_offset)
        if secs is not None:
            is_past = bool(re.search(r"\b(ago|before|earlier)\b", cleaned_offset, re.I))
            delta = timedelta(seconds=-secs if is_past else secs)
            target = now + delta
            target_clock = _format_clock_time(target.hour, target.minute)
            target_date = target.strftime("%A, %B %d, %Y")
            direction = "ago" if is_past else "from now"
            return (
                f"It is currently {now_clock} ({tz_str}). "
                f"{cleaned_offset} {direction} is {target_clock} on {target_date}."
            )

    return f"It is currently {now_clock} on {now_date} ({tz_str})."


def parse_spoken_time(time_str: str, *, now: datetime | None = None) -> tuple[int, int] | None:
    """
    Parse spoken/typed time strings including both clock times ('2:00 a.m.', '14:30', 'noon')
    and relative offsets ('3 hours from now', 'in 45 minutes', '1 hour 30 minutes from now').
    """
    cleaned = time_str.strip().lower().replace(".", "")

    # 1. Relative offset ("in 3 hours", "3 hours from now", "45 minutes from now")
    if re.search(r"\b(from now|later)\b", cleaned) or re.match(r"^in\s+\d+", cleaned):
        secs = _parse_duration_seconds(cleaned)
        if secs is not None:
            ref = now or datetime.now().astimezone()
            target = ref + timedelta(seconds=secs)
            return target.hour, target.minute

    cleaned = re.sub(r"\b(tomorrow|today|tonight|this morning|in the morning|at night)\b", "", cleaned).strip()
    if cleaned == "midnight":
        return 0, 0
    if cleaned == "noon":
        return 12, 0

    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", cleaned)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2)) if m.group(2) is not None else 0
    meridiem = m.group(3)

    if minute < 0 or minute > 59:
        return None
    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    else:
        if hour < 0 or hour > 23:
            return None
    return hour, minute


def _reload_gnome_clocks_service() -> None:
    """Reload the running GNOME Clocks background daemon so new GSettings alarms take effect immediately."""
    clocks_bin = shutil.which("gnome-clocks")
    if not clocks_bin:
        return
    # Quit existing gnome-clocks service gracefully so it reloads alarms from GSettings on restart
    if shutil.which("pkill"):
        _run_cmd(["pkill", "-x", "gnome-clocks"], timeout=2.0)
        time.sleep(0.25)
    subprocess.Popen(
        [clocks_bin, "--gapplication-service"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def set_alarm(
    time_str: str,
    *,
    label: str = "",
    days: list[str] | None = None,
) -> str:
    """Create and enable a real alarm in the native GNOME Clocks application."""
    parsed = parse_spoken_time(time_str)
    if parsed is None:
        return f"Could not understand alarm time '{time_str}'. Try e.g. '2:00 AM' or '18:30'."
    hour, minute = parsed

    if not shutil.which("gsettings"):
        return "gsettings is not available to configure GNOME Clocks alarms."

    code, raw, err = _run_cmd(["gsettings", "get", "org.gnome.clocks", "alarms"], timeout=3.0)
    if code != 0:
        return f"Could not read GNOME Clocks alarms: {err or 'schema unavailable'}"

    alarms = _parse_gnome_clocks_alarms(raw)
    day_ints: list[int] = []
    if days:
        for d in days:
            mapped = _DAY_NAME_TO_INT.get(d.strip().lower())
            if mapped and mapped not in day_ints:
                day_ints.append(mapped)
        day_ints.sort()

    pretty_time = _format_clock_time(hour, minute)
    alarm_name = label.strip() or f"{pretty_time} Alarm"

    # Update existing alarm at same time + days if present, otherwise append a new active alarm
    updated_existing = False
    for existing in alarms:
        if existing.get("hour") == hour and existing.get("minute") == minute and existing.get("days", []) == day_ints:
            existing["active"] = True
            if label.strip():
                existing["name"] = alarm_name
            updated_existing = True
            break

    if not updated_existing:
        alarms.append(
            {
                "name": alarm_name,
                "id": uuid.uuid4().hex,
                "active": True,
                "hour": hour,
                "minute": minute,
                "days": day_ints,
                "snooze_minutes": 10,
                "ring_minutes": 5,
                "sound_uri": _DEFAULT_ALARM_SOUND_URI,
            }
        )

    serialized = _serialize_gnome_clocks_alarms(alarms)
    w_code, _, w_err = _run_cmd(["gsettings", "set", "org.gnome.clocks", "alarms", serialized], timeout=3.0)
    if w_code != 0:
        return f"Could not save alarm to GNOME Clocks: {w_err}"

    _reload_gnome_clocks_service()
    repeat_note = (
        f" (repeating {', '.join(_INT_TO_DAY_SHORT[d] for d in day_ints)})"
        if day_ints
        else ""
    )
    verb = "Enabled existing" if updated_existing else "Set"
    return f"{verb} alarm '{alarm_name}' for {pretty_time}{repeat_note} in your Clock app."


def list_alarms() -> str:
    """List all alarms currently configured in the native GNOME Clocks application."""
    if not shutil.which("gsettings"):
        return "gsettings is not available to read GNOME Clocks alarms."

    code, raw, err = _run_cmd(["gsettings", "get", "org.gnome.clocks", "alarms"], timeout=3.0)
    if code != 0:
        return f"Could not read GNOME Clocks alarms: {err or 'schema unavailable'}"

    alarms = _parse_gnome_clocks_alarms(raw)
    if not alarms:
        return "You have no alarms set in your Clock app."

    lines: list[str] = []
    for alarm in sorted(alarms, key=lambda a: (int(a.get("hour", 0)), int(a.get("minute", 0)))):
        t_str = _format_clock_time(int(alarm["hour"]), int(alarm["minute"]))
        name = str(alarm.get("name") or f"{t_str} Alarm")
        active = alarm.get("active", True)
        state = "ON" if active else "OFF"
        day_list = alarm.get("days") or []
        rep = f" [{', '.join(_INT_TO_DAY_SHORT.get(d, str(d)) for d in day_list)}]" if day_list else ""
        lines.append(f"- {t_str} — {name} ({state}){rep}")
    return "\n".join(lines)


def delete_alarm(query: str) -> str:
    """Delete a matching alarm (by time like '2:00 AM', by name, or 'all') from GNOME Clocks."""
    cleaned = query.strip()
    if not cleaned:
        return "Please specify which alarm time or name you want to remove."
    if not shutil.which("gsettings"):
        return "gsettings is not available to modify GNOME Clocks alarms."

    code, raw, err = _run_cmd(["gsettings", "get", "org.gnome.clocks", "alarms"], timeout=3.0)
    if code != 0:
        return f"Could not read GNOME Clocks alarms: {err or 'schema unavailable'}"

    alarms = _parse_gnome_clocks_alarms(raw)
    low = cleaned.lower()

    if low in {"all", "all alarms", "everything", "all of them"}:
        if not alarms:
            return "You have no alarms set in your Clock app."
        count = len(alarms)
        w_code, _, w_err = _run_cmd(["gsettings", "set", "org.gnome.clocks", "alarms", "@aa{sv} []"], timeout=3.0)
        if w_code != 0:
            return f"Could not clear GNOME Clocks alarms: {w_err}"
        _reload_gnome_clocks_service()
        return f"Removed all {count} alarm(s) from your Clock app."

    parsed_time = parse_spoken_time(cleaned)

    kept: list[dict] = []
    removed: list[str] = []
    for alarm in alarms:
        matches_time = (
            parsed_time is not None
            and alarm.get("hour") == parsed_time[0]
            and alarm.get("minute") == parsed_time[1]
        )
        matches_name = low in str(alarm.get("name", "")).lower()
        if matches_time or matches_name:
            t_str = _format_clock_time(int(alarm["hour"]), int(alarm["minute"]))
            removed.append(f"{alarm.get('name', t_str)} ({t_str})")
        else:
            kept.append(alarm)

    if not removed:
        return f"No alarm matching '{cleaned}' was found in your Clock app."

    serialized = _serialize_gnome_clocks_alarms(kept)
    w_code, _, w_err = _run_cmd(["gsettings", "set", "org.gnome.clocks", "alarms", serialized], timeout=3.0)
    if w_code != 0:
        return f"Could not update GNOME Clocks alarms: {w_err}"

    _reload_gnome_clocks_service()
    return f"Removed alarm(s) from your Clock app: {', '.join(removed)}."


def _parse_duration_seconds(duration_str: str) -> int | None:
    """Parse spoken durations like '10 minutes', '1 hour 30 minutes', '3 hours', '45 seconds', '2m 30s'."""
    text = duration_str.strip().lower()
    word_nums = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
        "fifteen": "15", "twenty": "20", "thirty": "30", "forty-five": "45",
    }
    for word, digit in word_nums.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    text = re.sub(r"\b(?:an|a)\s+(hour|minute|second)\b", r"1 \1", text)
    total = 0
    matched_any = False
    for num_s, unit in re.findall(r"(\d+)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", text):
        matched_any = True
        val = int(num_s)
        if unit.startswith("h"):
            total += val * 3600
        elif unit.startswith("m"):
            total += val * 60
        else:
            total += val
    return total if matched_any and total > 0 else None


def set_timer(duration_str: str, *, label: str = "Timer") -> str:
    """Start a persistent OS-level countdown timer via systemd-run with urgent desktop alert and chime."""
    seconds = _parse_duration_seconds(duration_str)
    if seconds is None:
        return f"Could not understand timer duration '{duration_str}'. Try e.g. '10 minutes' or '45 seconds'."
    if seconds > 86400 * 7:
        return "Timer duration cannot exceed 7 days."

    safe_label = re.sub(r"[\r\n`$\"';&|<>]", "", label.strip())[:80] or "Timer"
    sound_path = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"
    player = shutil.which("pw-play") or shutil.which("paplay")
    notify = shutil.which("notify-send")

    cmd_parts: list[str] = []
    if notify:
        cmd_parts.append(f'{notify} -u critical "Jarvis Timer" "{safe_label} is up!"')
    if player and Path(sound_path).is_file():
        cmd_parts.append(f'{player} "{sound_path}"')
    if not cmd_parts:
        return "No desktop notification or audio player available for timers."

    systemd_run = shutil.which("systemd-run")
    if not systemd_run:
        return "systemd-run is not available to schedule background timers."

    unit_name = f"jarvis-timer-{uuid.uuid4().hex[:8]}"
    code, _, err = _run_cmd(
        [
            systemd_run,
            "--user",
            "--unit",
            unit_name,
            f"--on-active={seconds}s",
            "--timer-property=AccuracySec=1s",
            "/bin/sh",
            "-c",
            "; ".join(cmd_parts),
        ],
        timeout=4.0,
    )
    if code != 0:
        return f"Could not start timer: {err or 'systemd-run error'}"

    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    human_parts = []
    if hrs:
        human_parts.append(f"{hrs}h")
    if mins:
        human_parts.append(f"{mins}m")
    if secs:
        human_parts.append(f"{secs}s")
    pretty = " ".join(human_parts)
    return f"Timer '{safe_label}' set for {pretty}."


_SAFE_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str | None:
    """
    Safely evaluate spoken or typed arithmetic expressions (e.g. '15% of 2400', '48 times 12', '(120 + 80) / 4').
    Returns a clean formatted answer or None if not a pure math expression.
    """
    text = expression.strip().lower()
    if not text or len(text) > 120:
        return None

    # Handle "X% of Y" / "X percent of Y"
    pct_m = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)",
        text,
    )
    if pct_m:
        val = (float(pct_m.group(1)) / 100.0) * float(pct_m.group(2))
        formatted = f"{int(val):,}" if val.is_integer() else f"{val:,.4f}".rstrip("0").rstrip(".")
        return f"{pct_m.group(1)}% of {pct_m.group(2)} is {formatted}."

    norm = text.replace(",", "")
    norm = re.sub(r"\b(?:plus)\b", "+", norm)
    norm = re.sub(r"\b(?:minus)\b", "-", norm)
    norm = re.sub(r"\b(?:times|multiplied by)\b", "*", norm)
    norm = re.sub(r"\b(?:divided by|over)\b", "/", norm)
    norm = re.sub(r"\b(?:to the power of)\b", "**", norm)
    norm = norm.replace("×", "*").replace("÷", "/").replace("^", "**")

    if not re.fullmatch(r"[\d\s.+\-*/()%]+", norm) or not re.search(r"[+\-*/]", norm):
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_MATH_OPS:
            return _SAFE_MATH_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_MATH_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _SAFE_MATH_OPS[type(node.op)](left, right)
        raise ValueError("Unsupported math expression")

    try:
        tree = ast.parse(norm, mode="eval")
        ans = _eval(tree)
    except Exception:
        return None

    formatted = f"{int(ans):,}" if ans.is_integer() else f"{ans:,.4f}".rstrip("0").rstrip(".")
    return f"The answer is {formatted}."

