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
    already_pressed: bool = False,
) -> bool:
    """
    Block until the user presses and holds `key`, calling `on_press()` to start recording,
    and automatically set the returned `stop_event` the moment the user releases `key`.

    - Pass `already_pressed=True` after a barge-in interrupt when the user is already holding `key`.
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

        # 1. Wait for initial key press or quit ('q' / Ctrl+C / ESC), unless already held via barge-in
        if not already_pressed:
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


class SpeechInterruptMonitor:
    """
    Non-blocking terminal key watcher active while Jarvis is thinking/speaking in hold-to-talk mode.

    - Press `ESC` or `s` / `x`: immediately cuts Jarvis off mid-sentence.
    - Press & hold the hold key (e.g. `SPACE`): cuts Jarvis off AND sets `barge_in_held=True`
      so the next turn immediately starts recording without needing a second keypress.
    """

    def __init__(
        self,
        *,
        key: str = "space",
        on_interrupt: Callable[[], None],
    ) -> None:
        self.target_char, self.target_code = resolve_hold_key(key)
        self.on_interrupt = on_interrupt
        self.interrupted = False
        self.barge_in_held = False
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._old_settings = None

    def __enter__(self) -> SpeechInterruptMonitor:
        if not sys.stdin.isatty():
            return self
        try:
            fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(fd)
            self._fd = fd
            tty.setcbreak(fd)
        except Exception:
            self._fd = None
            self._old_settings = None
            return self

        self._thread = threading.Thread(target=self._watch, daemon=True, name="jarvis-barge-in")
        self._thread.start()
        return self

    def _watch(self) -> None:
        assert self._fd is not None
        fd = self._fd
        while not self._done.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except Exception:
                return
            if not ready:
                continue
            try:
                chunk = os.read(fd, 32).decode("utf-8", errors="ignore")
            except OSError:
                return
            if not chunk:
                return

            low = chunk.lower()
            is_stop_key = chunk == "\x1b" or (
                self.target_char not in {"s", "x"} and ("s" in low or "x" in low)
            )
            kitty = parse_kitty_key_event(chunk, self.target_code)
            is_hold_key = kitty == "press" or self.target_char in chunk

            if is_hold_key:
                self.interrupted = True
                self.barge_in_held = True
                self.on_interrupt()
                return
            if is_stop_key:
                self.interrupted = True
                self.on_interrupt()
                return

    def __exit__(self, *_exc) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=0.25)
        if self._fd is not None and self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
