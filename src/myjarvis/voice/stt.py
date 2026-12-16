"""Offline CPU-friendly speech-to-text powered by faster-whisper."""

from __future__ import annotations

from typing import Protocol


class SpeechToText(Protocol):
    def transcribe_pcm16(self, pcm_bytes: bytes, *, sample_rate: int = 16000) -> str:
        """Transcribe 16-bit mono PCM bytes to plain text."""
        ...


class LocalWhisperSTT:
    """Lazily loads a local faster-whisper model (int8 on CPU by default)."""

    def __init__(
        self,
        *,
        model_name: str = "tiny.en",
        compute_type: str = "int8",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.compute_type = compute_type
        self.device = device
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
            )
        return self._model

    def transcribe_pcm16(self, pcm_bytes: bytes, *, sample_rate: int = 16000) -> str:
        if not pcm_bytes:
            return ""
        del sample_rate  # faster-whisper expects 16kHz float32 waveform

        import numpy as np

        audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        model = self._ensure_model()
        segments, _info = model.transcribe(
            audio_f32,
            beam_size=1,
            vad_filter=True,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()
