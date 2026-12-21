"""Safe Linux/Wayland/KDE laptop control tools (apps, URLs, volume, media, status, files, clipboard)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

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


def discover_desktop_apps(
    dirs: tuple[Path, ...] = DESKTOP_APP_DIRS,
) -> dict[str, tuple[str, str]]:
    """
    Scan standard .desktop directories.
    Returns mapping of lowercase lookup keys -> (display_name, desktop_id).
    """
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
