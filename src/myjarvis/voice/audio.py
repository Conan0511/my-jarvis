"""Cross-backend local audio recording/playback (sounddevice or PipeWire/ALSA) and Energy VAD."""

from __future__ import annotations

import array
import fcntl
import io
import math
import shutil
import subprocess
import tempfile
import threading
import wave
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AudioBackends:
    recorder: str | None  # "sounddevice" | "pw-record" | "arecord" | None
    player: str | None  # "sounddevice" | "pw-play" | "paplay" | "aplay" | None


def _sounddevice_available() -> bool:
    try:
        import sounddevice  # noqa: F401

        return True
    except Exception:
        return False


def detect_audio_backends() -> AudioBackends:
    """Detect the best available microphone recorder and speaker player on this OS."""
    sd_ok = _sounddevice_available()

    if sd_ok:
        recorder = "sounddevice"
        player = "sounddevice"
    else:
        if shutil.which("pw-record"):
            recorder = "pw-record"
        elif shutil.which("arecord"):
            recorder = "arecord"
        else:
            recorder = None

        if shutil.which("pw-play"):
            player = "pw-play"
        elif shutil.which("paplay"):
            player = "paplay"
        elif shutil.which("aplay"):
            player = "aplay"
        else:
            player = None

    return AudioBackends(recorder=recorder, player=player)


def pcm16_rms(frame: bytes) -> float:
    """Compute normalized RMS amplitude in [0.0, 1.0] for signed 16-bit little-endian PCM."""
    if len(frame) < 2:
        return 0.0
    usable = frame[: len(frame) - (len(frame) % 2)]
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return min(1.0, math.sqrt(mean_sq) / 32768.0)


def pcm16_peak(frame: bytes) -> float:
    """Compute normalized peak amplitude in [0.0, 1.0] for signed 16-bit little-endian PCM."""
    if len(frame) < 2:
        return 0.0
    usable = frame[: len(frame) - (len(frame) % 2)]
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return 0.0
    return min(1.0, max(abs(s) for s in samples) / 32768.0)


def pcm16_to_wav_bytes(pcm_bytes: bytes, *, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def decode_audio_to_pcm16(audio_bytes: bytes, *, target_sample_rate: int = 16000) -> bytes:
    """
    Decode uploaded WAV/WebM/OGG/MP3 audio bytes into 16kHz mono signed 16-bit PCM.

    Fast-paths native 16kHz mono 16-bit WAV without spawning ffmpeg; uses ffmpeg for
    browser MediaRecorder formats (WebM/Opus, OGG, MP4, etc.) or resampling.
    """
    if not audio_bytes:
        return b""

    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() == 2
                    and wf.getframerate() == target_sample_rate
                ):
                    return wf.readframes(wf.getnframes())
        except wave.Error:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to decode non-16kHz-WAV audio recordings."
        )

    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(target_sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio decode failed: {err}")
    return proc.stdout


def capture_until_event(
    frames: Iterable[bytes],
    stop_event: threading.Event,
    *,
    frame_ms: int = 100,
    max_record_s: float = 30.0,
) -> bytes:
    """Capture PCM frames immediately until `stop_event` is set or `max_record_s` elapses."""
    max_frames = max(1, int(round((max_record_s * 1000.0) / frame_ms)))
    recorded: list[bytes] = []
    for frame in frames:
        if not frame:
            break
        recorded.append(frame)
        if stop_event.is_set() or len(recorded) >= max_frames:
            break
    return b"".join(recorded)


def synthesize_chime_wav(*, freq_hz: float = 660.0, duration_s: float = 0.14, sample_rate: int = 16000) -> bytes:
    """Generate a gentle short sine-wave acknowledgment chime as WAV bytes."""
    total_samples = int(sample_rate * duration_s)
    samples = array.array("h")
    for i in range(total_samples):
        t = i / sample_rate
        # Smooth attack/decay envelope to avoid clicks
        env = math.sin(math.pi * i / max(total_samples - 1, 1))
        val = int(0.22 * 32767 * env * math.sin(2.0 * math.pi * freq_hz * t))
        samples.append(val)
    return pcm16_to_wav_bytes(samples.tobytes(), sample_rate=sample_rate)


def capture_utterance_from_frames(
    frames: Iterable[bytes],
    *,
    frame_ms: int = 100,
    silence_threshold: float = 0.015,
    silence_duration_s: float = 2.0,
    max_record_s: float = 20.0,
    wait_for_speech_s: float | None = 8.0,
    pre_roll_ms: int = 300,
    adaptive: bool = False,
    calibration_frames: int = 0,
) -> bytes:
    """
    Energy-based VAD state machine over fixed-size PCM16 frames.

    When `adaptive=True`, tracks the room's ambient noise floor (optionally calibrating
    on the first `calibration_frames` frames) so fan/background hum above `silence_threshold`
    never traps recording until `max_record_s`. Stops cleanly after `silence_duration_s`
    of quiet following speech.
    """
    pre_roll_frames = max(1, pre_roll_ms // frame_ms)
    silence_frames_needed = max(1, int(round((silence_duration_s * 1000.0) / frame_ms)))
    max_record_frames = max(1, int(round((max_record_s * 1000.0) / frame_ms)))
    max_wait_frames = (
        max(1, int(round((wait_for_speech_s * 1000.0) / frame_ms)))
        if wait_for_speech_s is not None
        else None
    )

    ring: deque[bytes] = deque(maxlen=pre_roll_frames)
    recorded: list[bytes] = []
    speaking = False
    silent_frames = 0
    wait_frames = 0

    cal_samples: list[float] = []
    noise_floor: float | None = None
    speech_peak = 0.0

    for frame in frames:
        if not frame:
            break
        energy = pcm16_rms(frame)

        # Optional short ambient noise-floor calibration (e.g. 300ms on live laptop mics)
        if adaptive and calibration_frames > 0 and len(cal_samples) < calibration_frames:
            cal_samples.append(energy)
            ring.append(frame)
            if len(cal_samples) == calibration_frames:
                sorted_cal = sorted(cal_samples)
                # Use lower-median so an early syllable doesn't inflate the ambient floor
                noise_floor = sorted_cal[max(0, (len(sorted_cal) - 1) // 2)]
            continue

        start_thresh = silence_threshold
        end_thresh = silence_threshold
        if adaptive and noise_floor is not None:
            start_thresh = max(silence_threshold, noise_floor * 1.45 + 0.008)
            end_thresh = max(silence_threshold, noise_floor * 1.22 + 0.005)

        if not speaking:
            if energy >= start_thresh:
                speaking = True
                speech_peak = energy
                recorded.extend(ring)
                recorded.append(frame)
                silent_frames = 0
            else:
                if adaptive:
                    noise_floor = (
                        energy if noise_floor is None else (0.85 * noise_floor + 0.15 * energy)
                    )
                ring.append(frame)
                wait_frames += 1
                if max_wait_frames is not None and wait_frames >= max_wait_frames:
                    return b""
        else:
            recorded.append(frame)
            if energy > speech_peak:
                speech_peak = energy
            effective_end = (
                max(end_thresh, speech_peak * 0.18) if adaptive else end_thresh
            )
            if energy < effective_end:
                silent_frames += 1
            else:
                silent_frames = 0

            if silent_frames >= silence_frames_needed or len(recorded) >= max_record_frames:
                break

    return b"".join(recorded) if speaking else b""


class AudioRecorder:
    """Streams 16kHz mono PCM16 frames from the local microphone and captures VAD utterances."""

    def __init__(self, *, sample_rate: int = 16000, frame_ms: int = 100) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.samples_per_frame = int(sample_rate * frame_ms / 1000)
        self.bytes_per_frame = self.samples_per_frame * 2  # s16le mono
        self.backend = detect_audio_backends().recorder

    def _stream_frames_sounddevice(self) -> Iterator[bytes]:
        import sounddevice as sd

        with sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.samples_per_frame,
        ) as stream:
            while True:
                data, _overflow = stream.read(self.samples_per_frame)
                yield bytes(data)

    def _stream_frames_subprocess(self, cmd: list[str]) -> Iterator[bytes]:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            while True:
                buf = bytearray()
                while len(buf) < self.bytes_per_frame:
                    chunk = proc.stdout.read(self.bytes_per_frame - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) < self.bytes_per_frame:
                    if buf:
                        # Ensure even byte count for int16 alignment
                        even = len(buf) - (len(buf) % 2)
                        if even > 0:
                            yield bytes(buf[:even])
                    break
                yield bytes(buf)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    def iter_frames(self) -> Iterator[bytes]:
        if self.backend == "sounddevice":
            yield from self._stream_frames_sounddevice()
        elif self.backend == "pw-record":
            # IMPORTANT: `--raw` is required! Without it, pw-record writes Sun .au
            # container format with big-endian samples to stdout (`-`), corrupting PCM16.
            cmd = [
                "pw-record",
                "--raw",
                "--format",
                "s16",
                "--rate",
                str(self.sample_rate),
                "--channels",
                "1",
                "-",
            ]
            yield from self._stream_frames_subprocess(cmd)
        elif self.backend == "arecord":
            cmd = [
                "arecord",
                "-q",
                "-f",
                "S16_LE",
                "-r",
                str(self.sample_rate),
                "-c",
                "1",
                "-t",
                "raw",
                "-",
            ]
            yield from self._stream_frames_subprocess(cmd)
        else:
            raise RuntimeError(
                "No microphone recording backend found. Install `libportaudio2` (for sounddevice) "
                "or ensure `pw-record` / `arecord` is available."
            )

    def record_utterance(
        self,
        *,
        silence_threshold: float = 0.015,
        silence_duration_s: float = 2.0,
        max_record_s: float = 20.0,
        wait_for_speech_s: float | None = 8.0,
        pre_roll_ms: int = 500,
        adaptive: bool = True,
        calibration_frames: int = 3,
    ) -> bytes:
        return capture_utterance_from_frames(
            self.iter_frames(),
            frame_ms=self.frame_ms,
            silence_threshold=silence_threshold,
            silence_duration_s=silence_duration_s,
            max_record_s=max_record_s,
            wait_for_speech_s=wait_for_speech_s,
            pre_roll_ms=pre_roll_ms,
            adaptive=adaptive,
            calibration_frames=calibration_frames,
        )

    def record_until_stop(
        self,
        stop_event: threading.Event,
        *,
        max_record_s: float = 30.0,
    ) -> bytes:
        """Record immediately until `stop_event` is set (walkie-talkie / hold-to-talk)."""
        return capture_until_event(
            self.iter_frames(),
            stop_event,
            frame_ms=self.frame_ms,
            max_record_s=max_record_s,
        )


class AudioPlayer:
    """Plays WAV audio bytes via sounddevice or PipeWire/PulseAudio/ALSA CLI tools (serialized & interruptible)."""

    _thread_lock = threading.Lock()
    _audio_lock_path = Path(tempfile.gettempdir()) / "myjarvis-audio.lock"

    def __init__(self) -> None:
        self.backend = detect_audio_backends().player
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Immediately halt any active audio playback (<20ms latency)."""
        self._stop_event.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        if self.backend == "sounddevice":
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                pass

    def reset_stop(self) -> None:
        """Clear any prior stop signal before starting a new playback turn."""
        self._stop_event.clear()

    def play_wav(self, wav_bytes: bytes) -> None:
        if not wav_bytes or self._stop_event.is_set():
            return

        with self._thread_lock:
            if self._stop_event.is_set():
                return
            lock_fh = None
            try:
                lock_fh = self._audio_lock_path.open("a+")
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            except OSError:
                lock_fh = None

            try:
                if self._stop_event.is_set():
                    return
                if self.backend == "sounddevice":
                    import numpy as np
                    import sounddevice as sd

                    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                        sr = wf.getframerate()
                        channels = wf.getnchannels()
                        raw = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(raw, dtype=np.int16)
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels)
                    sd.play(pcm, samplerate=sr, blocking=True)
                    return

                if self.backend in {"pw-play", "paplay", "aplay"}:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp.write(wav_bytes)
                        tmp_path = Path(tmp.name)
                    try:
                        cmd = [self.backend, str(tmp_path)]
                        if self.backend == "aplay":
                            cmd = ["aplay", "-q", str(tmp_path)]
                        proc = subprocess.Popen(
                            cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        with self._proc_lock:
                            self._active_proc = proc
                        try:
                            while proc.poll() is None:
                                if self._stop_event.is_set():
                                    proc.terminate()
                                    break
                                try:
                                    proc.wait(timeout=0.05)
                                except subprocess.TimeoutExpired:
                                    continue
                        finally:
                            with self._proc_lock:
                                if self._active_proc is proc:
                                    self._active_proc = None
                            if proc.poll() is None:
                                try:
                                    proc.kill()
                                except OSError:
                                    pass
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    return

                raise RuntimeError(
                    "No audio playback backend found (sounddevice, pw-play, paplay, or aplay)."
                )
            finally:
                if lock_fh is not None:
                    try:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                        lock_fh.close()
                    except OSError:
                        pass

    def play_chime(self, *, freq_hz: float = 660.0) -> None:
        try:
            self.play_wav(synthesize_chime_wav(freq_hz=freq_hz))
        except Exception:
            pass
