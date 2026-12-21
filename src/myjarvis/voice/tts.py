"""Offline text-to-speech via piper-tts with OS fallback (spd-say / espeak-ng)."""

from __future__ import annotations

import io
import queue
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Protocol

import httpx

from myjarvis.voice.audio import AudioPlayer

CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
URL_RE = re.compile(r"https?://\S+")


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown formatting and code fences so spoken replies sound natural."""
    cleaned = CODE_BLOCK_RE.sub(" I have displayed a code block on screen. ", text)
    cleaned = MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = URL_RE.sub("", cleaned)
    cleaned = re.sub(r"[`*_#>~]", " ", cleaned)
    cleaned = re.sub(r"^\s*[-+•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class TextToSpeech(Protocol):
    def speak(self, text: str) -> None:
        """Speak text aloud locally."""
        ...


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class SentenceStreamSplitter:
    """Incrementally splits streamed LLM text deltas into speakable sentences."""

    def __init__(self, *, min_chars: int = 18) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        ready: list[str] = []

        while True:
            match = _SENTENCE_BOUNDARY_RE.search(self._buf)
            if not match:
                break
            candidate = self._buf[: match.start()].strip()
            remainder = self._buf[match.end() :]
            if len(candidate) < self.min_chars:
                # Wait for more text so abbreviations like "Dr." or "1." aren't spoken alone
                break
            ready.append(candidate)
            self._buf = remainder

        return ready

    def flush(self) -> str | None:
        leftover = self._buf.strip()
        self._buf = ""
        return leftover or None


class SpeechQueue:
    """Speaks sentences sequentially on a background thread while the LLM keeps streaming."""

    def __init__(self, tts: TextToSpeech) -> None:
        self._tts = tts
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._closed = False
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                self._tts.speak(item)
            except Exception:
                pass
            finally:
                self._q.task_done()

    def enqueue(self, text: str) -> None:
        if not self._closed and text.strip():
            self._q.put(text)

    def finish_and_wait(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
        self._thread.join()


def piper_voice_paths(voices_dir: Path, voice_name: str) -> tuple[Path, Path]:
    """Return expected (model.onnx, model.onnx.json) paths for a Piper voice."""
    root = voices_dir.expanduser().resolve()
    return root / f"{voice_name}.onnx", root / f"{voice_name}.onnx.json"


async def download_piper_voice(voice_name: str, voices_dir: Path) -> Path:
    """
    Download a Piper ONNX voice model + config from HuggingFace rhasspy/piper-voices.

    Example voice_name: 'en_US-lessac-medium' -> en/en_US/lessac/medium/en_US-lessac-medium.onnx
    """
    parts = voice_name.split("-")
    if len(parts) < 3:
        raise ValueError(
            f"Expected Piper voice name like 'en_US-lessac-medium', got '{voice_name}'."
        )
    locale = parts[0]
    lang = locale.split("_")[0]
    speaker = parts[1]
    quality = "-".join(parts[2:])

    base_url = (
        f"https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        f"{lang}/{locale}/{speaker}/{quality}/{voice_name}"
    )
    onnx_path, json_path = piper_voice_paths(voices_dir, voice_name)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(follow_redirects=True, timeout=120.0) as client:
        for suffix, dest in ((".onnx", onnx_path), (".onnx.json", json_path)):
            resp = await client.get(base_url + suffix)
            resp.raise_for_status()
            dest.write_bytes(resp.content)

    return onnx_path


class LocalTTS:
    """Speaks text locally using Piper neural TTS, falling back to OS spd-say/espeak-ng."""

    def __init__(
        self,
        *,
        piper_voice: str = "en_US-lessac-medium",
        voices_dir: Path | None = None,
        player: AudioPlayer | None = None,
    ) -> None:
        self.piper_voice = piper_voice
        self.voices_dir = (voices_dir or (Path.home() / ".myjarvis" / "voices")).expanduser().resolve()
        self.player = player or AudioPlayer()
        self._piper = None

    @property
    def active_backend(self) -> str:
        onnx_path, _ = piper_voice_paths(self.voices_dir, self.piper_voice)
        if onnx_path.is_file():
            try:
                import piper_tts  # noqa: F401

                return f"piper ({self.piper_voice})"
            except ImportError:
                try:
                    import piper  # noqa: F401

                    return f"piper ({self.piper_voice})"
                except ImportError:
                    pass
        if shutil.which("espeak-ng"):
            return "espeak-ng"
        if shutil.which("spd-say"):
            return "spd-say"
        if shutil.which("espeak"):
            return "espeak"
        return "none"

    def _synthesize_piper_wav(self, text: str) -> bytes:
        try:
            from piper_tts.voice import PiperVoice
        except ImportError:
            from piper.voice import PiperVoice

        onnx_path, _ = piper_voice_paths(self.voices_dir, self.piper_voice)
        if self._piper is None:
            self._piper = PiperVoice.load(str(onnx_path))

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self._piper.synthesize_wav(text, wf)
        return buf.getvalue()

    def speak(self, text: str) -> None:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        onnx_path, _ = piper_voice_paths(self.voices_dir, self.piper_voice)
        if onnx_path.is_file():
            try:
                wav_bytes = self._synthesize_piper_wav(spoken)
                self.player.play_wav(wav_bytes)
                return
            except Exception:
                # Fall through to OS TTS if Piper synthesis fails
                pass

        for cmd in (
            ["espeak-ng", spoken],
            ["spd-say", "--wait", spoken],
            ["espeak", spoken],
        ):
            if shutil.which(cmd[0]):
                subprocess.run(
                    cmd,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
