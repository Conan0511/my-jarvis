"""Terminal hold-to-talk (walkie-talkie) key listener that works natively on Linux/Wayland."""

from __future__ import annotations

import os
import re
import select
import sys
import termios
import threading
import tty
from collections.abc import Callable

# Kitty keyboard protocol CSI-u release sequence: ESC [ <keycode> ; <mods>:3 u
_KITTY_EVENT_RE = re.compile(r"\x1b\[(\d+)(?:;(\d+)(?::(\d+))?)?u")

_KEY_TO_CHAR_AND_CODE: dict[str, tuple[str, int]] = {
    "space": (" ", 32),
    "v": ("v", ord("v")),
    "t": ("t", ord("t")),
    "enter": ("\r", 13),
}


def resolve_hold_key(key_name: str) -> tuple[str, int]:
    """Map a friendly hold-key name (e.g. 'space', 'v') to (char, unicode_codepoint)."""
    cleaned = key_name.strip().lower()
    if cleaned in _KEY_TO_CHAR_AND_CODE:
        return _KEY_TO_CHAR_AND_CODE[cleaned]
    if len(cleaned) == 1:
        return cleaned, ord(cleaned)
    raise ValueError(
        f"Unsupported hold key '{key_name}'. Use 'space', 'v', 't', or any single character."
    )


def parse_kitty_key_event(chunk: str, target_code: int) -> str | None:
    """
    Inspect a raw terminal read chunk for Kitty keyboard protocol events.

    Returns 'press', 'repeat', 'release', or None if not a matching Kitty CSI-u sequence.
    """
    match = _KITTY_EVENT_RE.search(chunk)
    if not match:
        return None
    code = int(match.group(1))
    if code != target_code:
        return None
    event_type = match.group(3)
    if event_type == "3":
        return "release"
    if event_type == "2":
        return "repeat"
    return "press"


def wait_for_hold_and_release(
    *,
    key: str = "space",
    on_press: Callable[[], threading.Event],
    initial_grace_s: float = 0.65,
    release_gap_s: float = 0.18,
) -> bool:
    """
    Block until the user presses and holds `key`, calling `on_press()` to start recording,
    and automatically set the returned `stop_event` the moment the user releases `key`.

    - Supports exact key-release events in terminals implementing the Kitty Keyboard Protocol.
    - Falls back automatically to OS key-repeat gap detection in standard terminals
      (GNOME Terminal, VS Code terminal, xterm, Wayland terminals) with zero sudo/evdev needed.

    Returns `True` if a recording turn completed, or `False` if the user pressed `q` / `Ctrl+C`.
    """
    target_char, target_code = resolve_hold_key(key)
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setcbreak(fd)
        # Opt into Kitty keyboard protocol press+repeat+release reporting (ignored by other terms)
        sys.stdout.write("\x1b[>3u")
        sys.stdout.flush()

        # 1. Wait for initial key press or quit ('q' / Ctrl+C / ESC)
        while True:
            raw = os.read(fd, 32).decode("utf-8", errors="ignore")
            if not raw:
                return False
            if "\x03" in raw or (target_char != "q" and "q" in raw.lower()):
                return False

            kitty = parse_kitty_key_event(raw, target_code)
            if kitty == "press" or target_char in raw:
                break

        stop_event = on_press()
        has_repeated = False

        # 2. Keep recording while key is held; stop as soon as release event or repeat gap occurs
        try:
            while True:
                timeout = release_gap_s if has_repeated else initial_grace_s
                ready, _, _ = select.select([fd], [], [], timeout)
                if not ready:
                    # Key stopped repeating -> user released the button!
                    break

                chunk = os.read(fd, 64).decode("utf-8", errors="ignore")
                if not chunk:
                    break
                if "\x03" in chunk:
                    stop_event.set()
                    return False

                kitty = parse_kitty_key_event(chunk, target_code)
                if kitty == "release":
                    break
                if kitty in {"press", "repeat"} or target_char in chunk:
                    has_repeated = True
                    continue
        finally:
            stop_event.set()

        # Drain any trailing buffered key-repeat chars so next turn starts clean
        while select.select([fd], [], [], 0.02)[0]:
            if not os.read(fd, 64):
                break

        return True
    finally:
        # Disable Kitty keyboard protocol & restore original terminal mode
        try:
            sys.stdout.write("\x1b[<u")
            sys.stdout.flush()
        except Exception:
            pass
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
