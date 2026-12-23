"""Text-to-speech via natural neural Edge TTS (British accent) with offline Piper & OS fallback."""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import queue
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import httpx

from myjarvis.voice.audio import AudioPlayer

if TYPE_CHECKING:
    from myjarvis.core.config import JarvisConfig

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
    """
    Pipelined sentence-streaming speech queue.

    Pre-synthesizes upcoming sentences in parallel while the current sentence is playing
    through the speakers, eliminating multi-second dead silences between sentences.
    """

    def __init__(self, tts: TextToSpeech) -> None:
        self._tts = tts
        self._q: queue.Queue[str | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[str, bytes | None] | None] = queue.Queue(maxsize=4)
        self._closed = False
        self._cancelled = False
        self._can_prefetch = callable(getattr(tts, "synthesize_wav", None)) and hasattr(tts, "player")
        if self._can_prefetch:
            self._synth_thread = threading.Thread(target=self._synth_worker, daemon=True)
            self._play_thread = threading.Thread(target=self._play_worker, daemon=True)
            self._synth_thread.start()
            self._play_thread.start()
        else:
            self._synth_thread = None
            self._play_thread = threading.Thread(target=self._simple_worker, daemon=True)
            self._play_thread.start()

    def _simple_worker(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                if not self._cancelled:
                    self._tts.speak(item)
            except Exception:
                pass
            finally:
                self._q.task_done()

    def _synth_worker(self) -> None:
        synth_fn = getattr(self._tts, "synthesize_wav")
        while True:
            item = self._q.get()
            try:
                if item is None:
                    self._audio_q.put(None)
                    return
                if self._cancelled:
                    continue
                wav: bytes | None = None
                try:
                    wav = synth_fn(item)
                except Exception:
                    wav = None
                if not self._cancelled:
                    self._audio_q.put((item, wav))
            finally:
                self._q.task_done()

    def _play_worker(self) -> None:
        player = getattr(self._tts, "player")
        while True:
            entry = self._audio_q.get()
            try:
                if entry is None:
                    return
                if self._cancelled:
                    continue
                text, wav = entry
                if wav:
                    player.play_wav(wav)
                else:
                    self._tts.speak(text)
            except Exception:
                pass
            finally:
                self._audio_q.task_done()

    def enqueue(self, text: str) -> None:
        if not self._closed and not self._cancelled and text.strip():
            self._q.put(text)

    def stop(self) -> None:
        """Immediately halt current speech and discard any remaining queued sentences."""
        self._cancelled = True
        for q in (self._q, self._audio_q):
            while True:
                try:
                    item = q.get_nowait()
                    q.task_done()
                    if item is None:
                        q.put(None)
                        break
                except queue.Empty:
                    break
        stop_fn = getattr(self._tts, "stop", None)
        if callable(stop_fn):
            stop_fn()

    def finish_and_wait(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
        if self._synth_thread is not None:
            self._synth_thread.join()
        self._play_thread.join()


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


def _edge_tts_available() -> bool:
    try:
        import edge_tts  # noqa: F401

        return bool(shutil.which("ffmpeg"))
    except Exception:
        return False


def _mp3_bytes_to_wav_bytes(mp3_bytes: bytes) -> bytes:
    """Convert MP3 audio bytes to WAV via ffmpeg so AudioPlayer plays it cleanly on PipeWire."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode Edge TTS MP3 audio.")
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=mp3_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "ffmpeg decode failed")
    return proc.stdout


def _synthesize_edge_tts_wav(text: str, *, voice: str = "en-GB-RyanNeural") -> bytes:
    """Synthesize natural human-sounding neural speech via edge-tts and return WAV bytes."""
    import edge_tts

    async def _collect() -> bytes:
        comm = edge_tts.Communicate(text, voice=voice)
        chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        return b"".join(chunks)

    def _run_sync() -> bytes:
        return asyncio.run(_collect())

    last_err: Exception | None = None
    for _attempt in range(2):
        try:
            try:
                asyncio.get_running_loop()
                loop_running = True
            except RuntimeError:
                loop_running = False

            if loop_running:
                # Safe when called from async fast-path turns without raising RuntimeError
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    mp3_bytes = pool.submit(_run_sync).result(timeout=15.0)
            else:
                mp3_bytes = _run_sync()

            if not mp3_bytes:
                raise RuntimeError("Edge TTS returned empty audio.")
            return _mp3_bytes_to_wav_bytes(mp3_bytes)
        except Exception as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


class LocalTTS:
    """Speaks text using natural neural Edge TTS (British voice) with offline Piper & OS fallback."""

    def __init__(
        self,
        *,
        piper_voice: str = "en_GB-alan-medium",
        voices_dir: Path | None = None,
        player: AudioPlayer | None = None,
        tts_backend: str = "auto",
        edge_voice: str = "en-GB-RyanNeural",
    ) -> None:
        self.piper_voice = piper_voice
        self.voices_dir = (voices_dir or (Path.home() / ".myjarvis" / "voices")).expanduser().resolve()
        self.player = player or AudioPlayer()
        self.tts_backend = (tts_backend or "auto").strip().lower()
        self.edge_voice = edge_voice
        self._piper = None
        self._cancel_event = threading.Event()
        self._fallback_proc: subprocess.Popen | None = None
        self._wav_cache: dict[tuple[str, str], bytes] = {}
        self._cache_lock = threading.Lock()

    def stop(self) -> None:
        """Immediately interrupt any ongoing synthesis or audio playback."""
        self._cancel_event.set()
        stop_fn = getattr(self.player, "stop", None)
        if callable(stop_fn):
            stop_fn()
        proc = self._fallback_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def reset(self) -> None:
        """Re-enable playback before starting a new assistant turn."""
        self._cancel_event.clear()
        reset_fn = getattr(self.player, "reset_stop", None)
        if callable(reset_fn):
            reset_fn()

    def _has_local_piper(self) -> bool:
        onnx_path, _ = piper_voice_paths(self.voices_dir, self.piper_voice)
        if not onnx_path.is_file():
            return False
        try:
            import piper_tts  # noqa: F401

            return True
        except ImportError:
            try:
                import piper  # noqa: F401

                return True
            except ImportError:
                return False

    @property
    def active_backend(self) -> str:
        has_piper = self._has_local_piper()
        if self.tts_backend in {"auto", "edge"} and _edge_tts_available():
            if has_piper:
                return f"edge-tts ({self.edge_voice}) + offline piper ({self.piper_voice})"
            return f"edge-tts ({self.edge_voice})"
        if has_piper:
            return f"piper ({self.piper_voice})"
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

    def synthesize_wav(self, text: str) -> bytes | None:
        """Synthesize `text` to WAV bytes (with LRU cache for instant repeat confirmations)."""
        if self._cancel_event.is_set():
            return None
        spoken = clean_text_for_speech(text)
        if not spoken:
            return None

        cache_key = (f"{self.tts_backend}:{self.edge_voice}:{self.piper_voice}", spoken)
        with self._cache_lock:
            cached = self._wav_cache.get(cache_key)
        if cached is not None:
            return cached

        wav_bytes: bytes | None = None
        if self.tts_backend in {"auto", "edge"} and _edge_tts_available():
            try:
                wav_bytes = _synthesize_edge_tts_wav(spoken, voice=self.edge_voice)
            except Exception:
                if self._cancel_event.is_set():
                    return None
                wav_bytes = None

        if wav_bytes is None and not self._cancel_event.is_set():
            onnx_path, _ = piper_voice_paths(self.voices_dir, self.piper_voice)
            if onnx_path.is_file():
                try:
                    wav_bytes = self._synthesize_piper_wav(spoken)
                except Exception:
                    wav_bytes = None

        if wav_bytes is not None and len(spoken) <= 180:
            with self._cache_lock:
                if len(self._wav_cache) >= 64:
                    self._wav_cache.pop(next(iter(self._wav_cache)))
                self._wav_cache[cache_key] = wav_bytes
        return wav_bytes

    def speak(self, text: str) -> None:
        if self._cancel_event.is_set():
            return
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        wav_bytes = self.synthesize_wav(spoken)
        if wav_bytes is not None:
            if not self._cancel_event.is_set():
                self.player.play_wav(wav_bytes)
            return

        for cmd in (
            ["espeak-ng", spoken],
            ["spd-say", "--wait", spoken],
            ["espeak", spoken],
        ):
            if self._cancel_event.is_set():
                return
            if shutil.which(cmd[0]):
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._fallback_proc = proc
                try:
                    while proc.poll() is None:
                        if self._cancel_event.is_set():
                            proc.terminate()
                            break
                        try:
                            proc.wait(timeout=0.05)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if self._fallback_proc is proc:
                        self._fallback_proc = None
                return


def build_tts(config: JarvisConfig, *, player: AudioPlayer | None = None) -> LocalTTS:
    """Build the configured TTS engine (natural British Edge neural + offline Piper fallback)."""
    return LocalTTS(
        piper_voice=config.voice.piper_voice,
        voices_dir=config.voice.resolved_voices_dir(),
        player=player,
        tts_backend=config.voice.tts_backend,
        edge_voice=config.voice.edge_voice,
    )
