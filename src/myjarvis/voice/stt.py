"""Offline CPU-friendly speech-to-text powered by faster-whisper."""

from __future__ import annotations

import os
from typing import Protocol


class SpeechToText(Protocol):
    def transcribe_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        use_vad: bool = False,
    ) -> str:
        """Transcribe 16-bit mono little-endian PCM bytes to plain text."""
        ...


def normalize_pcm16_to_float32(
    pcm_bytes: bytes,
    *,
    target_peak: float = 0.75,
    min_signal_peak: float = 0.008,
    max_gain: float = 12.0,
):
    """
    Convert little-endian signed 16-bit PCM bytes to normalized float32 waveform.

    Removes DC offset and gently boosts quiet laptop microphones up to `target_peak`
    (capped at `max_gain`), while returning `None` if audio is essentially silent.
    """
    import numpy as np

    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable < 2:
        return None

    audio = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if audio.size == 0:
        return None

    # Remove DC offset
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio)))
    if peak < min_signal_peak:
        return None

    if peak < target_peak:
        gain = min(target_peak / peak, max_gain)
        audio = np.clip(audio * gain, -1.0, 1.0)
    return audio


class LocalWhisperSTT:
    """Lazily loads a local faster-whisper model (base.en / int8 on CPU by default)."""

    DEFAULT_INITIAL_PROMPT = (
        "Jarvis, Python, GitHub, SQLite, terminal, files, folders, code, summary."
    )

    def __init__(
        self,
        *,
        model_name: str = "base.en",
        compute_type: str = "int8",
        device: str = "cpu",
        language: str | None = "en",
        beam_size: int = 1,
        cpu_threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.compute_type = compute_type
        self.device = device
        self.language = language
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads or (os.cpu_count() or 4)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Install with: pip install -e '.[voice]'"
                ) from exc
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        use_vad: bool = False,
    ) -> str:
        if not pcm_bytes:
            return ""
        del sample_rate  # faster-whisper expects 16kHz float32 waveform

        audio_f32 = normalize_pcm16_to_float32(pcm_bytes)
        if audio_f32 is None:
            return ""

        model = self._ensure_model()
        kwargs: dict = {
            "beam_size": self.beam_size,
            "vad_filter": use_vad,
            "condition_on_previous_text": False,
            "initial_prompt": self.DEFAULT_INITIAL_PROMPT,
        }
        if self.language:
            kwargs["language"] = self.language

        segments, _info = model.transcribe(audio_f32, **kwargs)
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()
