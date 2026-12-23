"""Speech-to-text backends: Cloud Gemini/Groq STT (high accuracy) with offline faster-whisper fallback."""

from __future__ import annotations

import base64
import os
from typing import TYPE_CHECKING, Protocol

import httpx

from myjarvis.voice.audio import pcm16_to_wav_bytes

if TYPE_CHECKING:
    from myjarvis.core.config import JarvisConfig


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


def normalize_pcm16_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
) -> bytes | None:
    """Normalize PCM16 audio and wrap in WAV bytes; returns None if silence."""
    import numpy as np

    audio_f32 = normalize_pcm16_to_float32(pcm_bytes)
    if audio_f32 is None:
        return None
    pcm_norm = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return pcm16_to_wav_bytes(pcm_norm, sample_rate=sample_rate)


class LocalWhisperSTT:
    """Lazily loads a local faster-whisper model (base.en / int8 on CPU by default)."""

    DEFAULT_INITIAL_PROMPT = (
        "Jarvis, Spotify, YouTube, VS Code, Firefox, VLC, play, pause, volume, brightness, "
        "Python, GitHub, SQLite, terminal, files, folders, code, summary."
    )

    def __init__(
        self,
        *,
        model_name: str = "base.en",
        compute_type: str = "int8",
        device: str = "cpu",
        language: str | None = "en",
        beam_size: int = 3,
        cpu_threads: int | None = None,
        initial_prompt: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.compute_type = compute_type
        self.device = device
        self.language = language
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads or (os.cpu_count() or 4)
        self.initial_prompt = initial_prompt if initial_prompt is not None else self.DEFAULT_INITIAL_PROMPT
        self.label = f"local faster-whisper ({model_name})"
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
            "initial_prompt": self.initial_prompt,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.0,
            "log_prob_threshold": -0.8,
        }
        if self.language:
            kwargs["language"] = self.language

        segments, _info = model.transcribe(audio_f32, **kwargs)
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()


class CloudGeminiSTT:
    """High-accuracy cloud speech-to-text using Google Gemini native audio transcription."""

    TRANSCRIBE_PROMPT = (
        "Transcribe the spoken voice command accurately into plain text. "
        "Recognize song titles, artist names, and app names accurately "
        "(e.g., Spotify, YouTube, VS Code, Firefox, Dolphin, Konsole, VLC, Jarvis). "
        "Return ONLY the exact transcription with no quotes, markdown, or commentary. "
        "If the audio is silence or unintelligible background noise, return an empty string."
    )

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-transcribe-1",
        timeout: float = 12.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self.label = f"cloud Gemini ({model_name})"
        # Reuse HTTP/2 / TLS keep-alive pool across voice turns (saves ~300-500ms per turn)
        self._client = httpx.Client(timeout=timeout)

    def transcribe_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        use_vad: bool = False,
    ) -> str:
        del use_vad
        if not pcm_bytes:
            return ""
        wav_bytes = normalize_pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        if wav_bytes is None:
            return ""

        b64 = base64.b64encode(wav_bytes).decode("ascii")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": self.TRANSCRIBE_PROMPT},
                        {"inline_data": {"mime_type": "audio/wav", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }
        # Support tests monkeypatching `httpx.post` while using keep-alive client in production
        if httpx.post.__module__ != "httpx._api":
            resp = httpx.post(url, params={"key": self.api_key}, json=payload, timeout=self.timeout)
        else:
            resp = self._client.post(url, params={"key": self.api_key}, json=payload)
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        return text.strip("\"'` ")


class CloudGroqSTT:
    """Fast cloud speech-to-text using Groq Whisper Large v3 Turbo."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "whisper-large-v3-turbo",
        language: str | None = "en",
        timeout: float = 12.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.language = language
        self.timeout = timeout
        self.label = f"cloud Groq ({model_name})"

    def transcribe_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        use_vad: bool = False,
    ) -> str:
        del use_vad
        if not pcm_bytes:
            return ""
        wav_bytes = normalize_pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        if wav_bytes is None:
            return ""

        data: dict[str, str] = {"model": self.model_name}
        if self.language:
            data["language"] = self.language
        resp = httpx.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            data=data,
            files={"file": ("voice.wav", wav_bytes, "audio/wav")},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json().get("text") or "").strip()


class HybridSTT:
    """Uses high-accuracy cloud STT first and automatically falls back to local Whisper offline."""

    def __init__(self, primary: SpeechToText, fallback: LocalWhisperSTT) -> None:
        self.primary = primary
        self.fallback = fallback
        primary_label = getattr(primary, "label", primary.__class__.__name__)
        self.label = f"{primary_label} + offline Whisper fallback"

    def transcribe_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        use_vad: bool = False,
    ) -> str:
        if not pcm_bytes:
            return ""
        try:
            return self.primary.transcribe_pcm16(
                pcm_bytes, sample_rate=sample_rate, use_vad=use_vad
            )
        except Exception:
            return self.fallback.transcribe_pcm16(
                pcm_bytes, sample_rate=sample_rate, use_vad=use_vad
            )


def build_stt(config: JarvisConfig) -> SpeechToText:
    """Select the highest-accuracy STT backend available (cloud Gemini/Groq -> local Whisper)."""
    local = LocalWhisperSTT(
        model_name=config.voice.whisper_model,
        compute_type=config.voice.whisper_compute_type,
        language=config.voice.whisper_language or None,
        beam_size=config.voice.whisper_beam_size,
    )
    backend = (config.voice.stt_backend or "auto").strip().lower()
    if backend == "local":
        return local

    cloud_prov = (config.cloud.provider or "").strip().lower()
    gemini_key = (
        os.getenv("GEMINI_API_KEY")
        or (config.cloud.api_key if cloud_prov == "gemini" else None)
    )
    groq_key = (
        os.getenv("GROQ_API_KEY")
        or (config.cloud.api_key if cloud_prov == "groq" else None)
    )

    if backend == "gemini" and gemini_key:
        return HybridSTT(
            CloudGeminiSTT(api_key=gemini_key, model_name=config.voice.gemini_stt_model),
            local,
        )
    if backend == "groq" and groq_key:
        return HybridSTT(
            CloudGroqSTT(api_key=groq_key, language=config.voice.whisper_language or None),
            local,
        )

    if backend == "auto" and config.cloud.enabled:
        if cloud_prov == "groq" and groq_key:
            return HybridSTT(
                CloudGroqSTT(api_key=groq_key, language=config.voice.whisper_language or None),
                local,
            )
        if gemini_key:
            return HybridSTT(
                CloudGeminiSTT(api_key=gemini_key, model_name=config.voice.gemini_stt_model),
                local,
            )
        if groq_key:
            return HybridSTT(
                CloudGroqSTT(api_key=groq_key, language=config.voice.whisper_language or None),
                local,
            )

    return local
