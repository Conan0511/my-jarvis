"""Wake-word phrase matching and optional openWakeWord ONNX integration."""

from __future__ import annotations

import re


def _build_wake_patterns(wake_word: str) -> list[re.Pattern[str]]:
    """Build case-insensitive regex patterns for configured wake phrases."""
    phrase = wake_word.replace("_", " ").replace("-", " ").strip().lower()
    variants = [phrase]
    # Common friendly & phonetic Whisper variants when wake_word is "hey jarvis"
    if phrase == "hey jarvis":
        variants.extend(
            [
                "hey jarvas",
                "hey jarvus",
                "hey jervis",
                "hey garvis",
                "hey service",
                "a jarvis",
                "ok jarvis",
                "okay jarvis",
                "hi jarvis",
                "hello jarvis",
                "jarvis",
                "jarvas",
                "jarvus",
                "jervis",
            ]
        )
    # Match longest phrases first so "hey jarvis" strips fully before "jarvis"
    variants = sorted(set(v for v in variants if v), key=len, reverse=True)
    return [
        re.compile(rf"\b{re.escape(v)}\b[\s,.:;!?-]*", flags=re.IGNORECASE)
        for v in variants
    ]


def extract_wake_command(
    transcript: str,
    *,
    wake_word: str = "hey_jarvis",
) -> tuple[bool, str]:
    """
    Check whether a transcribed utterance contains the wake phrase.

    Returns `(triggered, remaining_command)`:
    - "Hey Jarvis, what time is it?" -> (True, "what time is it?")
    - "Hey Jarvis."                  -> (True, "")
    - "hello world"                  -> (False, "")
    """
    cleaned = transcript.strip()
    if not cleaned:
        return False, ""

    for pattern in _build_wake_patterns(wake_word):
        match = pattern.search(cleaned)
        if match:
            after = cleaned[match.end() :].lstrip(" ,.:;!?-\t\n").strip()
            return True, after

    return False, ""


def openwakeword_available() -> bool:
    """Return True if optional `openwakeword` package is importable."""
    try:
        import openwakeword  # noqa: F401

        return True
    except Exception:
        return False
