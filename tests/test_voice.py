"""Deterministic unit & integration tests for the Phase 6 offline voice pipeline."""

from __future__ import annotations

import array
import io
import threading
import wave
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.memory.store import SessionStore
from myjarvis.server.app import create_app
from myjarvis.traces.logger import TraceLogger
from myjarvis.voice.audio import (
    AudioRecorder,
    capture_until_event,
    capture_utterance_from_frames,
    decode_audio_to_pcm16,
    pcm16_peak,
    pcm16_rms,
    pcm16_to_wav_bytes,
    synthesize_chime_wav,
)
from myjarvis.voice.hold import parse_kitty_key_event, resolve_hold_key
from myjarvis.voice.loop import VoiceAssistantLoop
from myjarvis.voice.stt import normalize_pcm16_to_float32
from myjarvis.voice.tts import SentenceStreamSplitter, SpeechQueue, clean_text_for_speech
from myjarvis.voice.wakeword import extract_wake_command


def _make_pcm_frame(amplitude: int, samples: int = 1600) -> bytes:
    buf = array.array("h", [amplitude if i % 2 == 0 else -amplitude for i in range(samples)])
    return buf.tobytes()


def test_pcm_rms_wav_and_chime() -> None:
    quiet = _make_pcm_frame(0)
    loud = _make_pcm_frame(16384)
    assert pcm16_rms(quiet) == 0.0
    assert 0.45 < pcm16_rms(loud) < 0.55

    wav_bytes = pcm16_to_wav_bytes(loud, sample_rate=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600

    chime = synthesize_chime_wav()
    assert len(chime) > 100


def test_vad_captures_speech_with_preroll_and_stops_on_silence() -> None:
    quiet = _make_pcm_frame(50)
    speech = _make_pcm_frame(6000)

    # 3 quiet frames -> 4 speech frames -> 5 quiet frames (should stop after 3 silent frames)
    stream = [quiet] * 3 + [speech] * 4 + [quiet] * 5
    captured = capture_utterance_from_frames(
        stream,
        frame_ms=100,
        silence_threshold=0.05,
        silence_duration_s=0.3,
        max_record_s=5.0,
        wait_for_speech_s=2.0,
        pre_roll_ms=200,
    )
    frame_len = len(quiet)
    # Expect: 2 pre-roll + 4 speech + 3 trailing silence = 9 frames (first quiet & last 2 quiet excluded)
    assert len(captured) == 9 * frame_len

    # Pure silence times out cleanly
    empty = capture_utterance_from_frames(
        [quiet] * 20,
        frame_ms=100,
        silence_threshold=0.05,
        wait_for_speech_s=0.5,
    )
    assert empty == b""


def test_wake_word_extraction() -> None:
    assert extract_wake_command("Hey Jarvis, what files are here?") == (
        True,
        "what files are here?",
    )
    assert extract_wake_command("Hey Jarvis.") == (True, "")
    assert extract_wake_command("Okay Jarvis! Summarize my notes") == (
        True,
        "Summarize my notes",
    )
    assert extract_wake_command("Just chatting with a friend") == (False, "")
    assert extract_wake_command("Computer, run diagnostics", wake_word="computer") == (
        True,
        "run diagnostics",
    )


def test_clean_text_for_speech_strips_markdown() -> None:
    md = "## Summary\nCheck [the docs](https://example.com) and run:\n```python\nprint(1)\n```\n- **Done**"
    spoken = clean_text_for_speech(md)
    assert "Summary" in spoken
    assert "the docs" in spoken
    assert "https://example.com" not in spoken
    assert "code block" in spoken
    assert "**" not in spoken


class _FakeRecorder:
    def __init__(self, utterances: list[bytes]) -> None:
        self._iter = iter(utterances)

    def record_utterance(self, **_kwargs) -> bytes:
        return next(self._iter, b"")


class _FakePlayer:
    def __init__(self) -> None:
        self.chimes: list[float] = []

    def play_chime(self, *, freq_hz: float = 660.0) -> None:
        self.chimes.append(freq_hz)


class _FakeSTT:
    def __init__(self, transcripts: list[str]) -> None:
        self._iter = iter(transcripts)

    def transcribe_pcm16(
        self, pcm_bytes: bytes, *, sample_rate: int = 16000, use_vad: bool = False
    ) -> str:
        del pcm_bytes, sample_rate, use_vad
        return next(self._iter, "")


class _FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


async def test_voice_loop_wake_word_single_breath_and_two_step(tmp_path: Path) -> None:
    db = Database(tmp_path / "jarvis.db")
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False

    fake_audio = _make_pcm_frame(5000)

    # 1. Single-breath wake command: "Hey Jarvis, say hello"
    tts1 = _FakeTTS()
    player1 = _FakePlayer()
    loop1 = VoiceAssistantLoop(
        cfg,
        db,
        session_id="voice-test",
        injected_model=TestModel(call_tools=[], custom_output_text="Hello Conan!"),
        recorder=_FakeRecorder([fake_audio]),  # type: ignore[arg-type]
        player=player1,  # type: ignore[arg-type]
        stt=_FakeSTT(["Hey Jarvis, say hello"]),
        tts=tts1,
    )
    turn1 = await loop1.listen_once(require_wake_word=True)
    assert turn1 is not None
    assert turn1.transcript == "say hello"
    assert turn1.response == "Hello Conan!"
    assert tts1.spoken == ["Hello Conan!"]
    assert len(player1.chimes) == 1

    # 2. Two-step wake phrase ("Hey Jarvis") then follow-up command ("What is the capital of France?")
    tts2 = _FakeTTS()
    loop2 = VoiceAssistantLoop(
        cfg,
        db,
        session_id="voice-test",
        injected_model=TestModel(call_tools=[], custom_output_text="It is Paris."),
        recorder=_FakeRecorder([fake_audio, fake_audio]),  # type: ignore[arg-type]
        player=_FakePlayer(),  # type: ignore[arg-type]
        stt=_FakeSTT(["Hey Jarvis.", "What is the capital of France?"]),
        tts=tts2,
    )
    turn2 = await loop2.listen_once(require_wake_word=True)
    assert turn2 is not None
    assert turn2.transcript == "What is the capital of France?"
    assert turn2.response == "It is Paris."
    assert tts2.spoken == ["It is Paris."]

    # Verify session persistence & traces recorded across both voice turns
    saved_msgs = SessionStore(db).load_messages("voice-test")
    assert len(saved_msgs) >= 4
    assert TraceLogger(db).stats().total_runs == 2


def test_hold_to_talk_capture_and_key_helpers() -> None:
    assert resolve_hold_key("space") == (" ", 32)
    assert resolve_hold_key("v") == ("v", ord("v"))

    assert parse_kitty_key_event("\x1b[32;1:1u", 32) == "press"
    assert parse_kitty_key_event("\x1b[32;1:2u", 32) == "repeat"
    assert parse_kitty_key_event("\x1b[32;1:3u", 32) == "release"
    assert parse_kitty_key_event("hello", 32) is None

    frame = _make_pcm_frame(4000)
    stop_event = threading.Event()

    def frame_gen():
        for i in range(10):
            if i == 3:
                stop_event.set()
            yield frame

    captured = capture_until_event(frame_gen(), stop_event, frame_ms=100, max_record_s=5.0)
    assert len(captured) == 4 * len(frame)

    wav = pcm16_to_wav_bytes(captured, sample_rate=16000)
    decoded = decode_audio_to_pcm16(wav, target_sample_rate=16000)
    assert decoded == captured


def test_fastapi_hold_to_talk_voice_turn_endpoint(tmp_path: Path) -> None:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    db = Database(tmp_path / "jarvis.db")

    app = create_app(
        cfg,
        db=db,
        model_override=TestModel(call_tools=[], custom_output_text="Roger that, walkie-talkie works."),
        stt_override=_FakeSTT(["Check walkie talkie mode"]),
        start_scheduler=False,
        static_dir=tmp_path / "no-dist",
    )

    wav_bytes = pcm16_to_wav_bytes(_make_pcm_frame(5000), sample_rate=16000)
    with TestClient(app) as client:
        resp = client.post(
            "/api/voice/turn",
            files={"audio": ("hold.wav", wav_bytes, "audio/wav")},
            data={"session_id": "web-voice", "route": "local", "speak": "false"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["transcript"] == "Check walkie talkie mode"
        assert body["response"] == "Roger that, walkie-talkie works."
        assert body["trace_id"] >= 1


def test_audio_normalization_and_pw_record_raw_regression(monkeypatch) -> None:
    # Quiet laptop mic signal (~0.04 peak) should be boosted smoothly toward target_peak
    quiet_speech = _make_pcm_frame(1300)
    assert 0.03 < pcm16_peak(quiet_speech) < 0.05
    norm = normalize_pcm16_to_float32(quiet_speech, target_peak=0.75)
    assert norm is not None
    assert 0.45 < float(max(abs(norm))) <= 0.76

    # Near-silent audio returns None so Whisper doesn't hallucinate on silence
    near_silence = _make_pcm_frame(50)
    assert normalize_pcm16_to_float32(near_silence) is None

    # Regression check: pw-record MUST include `--raw` so stdout isn't big-endian Sun .au
    captured_cmd: list[str] = []
    rec = AudioRecorder(sample_rate=16000)
    rec.backend = "pw-record"
    monkeypatch.setattr(
        rec,
        "_stream_frames_subprocess",
        lambda cmd: (captured_cmd.extend(cmd) or iter([])),
    )
    list(rec.iter_frames())
    assert "--raw" in captured_cmd
    assert "--format" in captured_cmd
    assert "s16" in captured_cmd


def test_sentence_stream_splitter_and_speech_queue() -> None:
    splitter = SentenceStreamSplitter(min_chars=12)
    emitted: list[str] = []
    for chunk in [
        "Hello Conan, ",
        "systems are online. ",
        "How can I help ",
        "you today? ",
        "Ready whenever you are.",
    ]:
        emitted.extend(splitter.push(chunk))
    leftover = splitter.flush()
    if leftover:
        emitted.append(leftover)

    assert emitted == [
        "Hello Conan, systems are online.",
        "How can I help you today?",
        "Ready whenever you are.",
    ]

    tts = _FakeTTS()
    sq = SpeechQueue(tts)
    for sentence in emitted:
        sq.enqueue(sentence)
    sq.finish_and_wait()
    assert tts.spoken == emitted


async def test_resolve_voice_model_prefers_fast_local_model(monkeypatch) -> None:
    from myjarvis.core.router import LocalHealthStatus, ModelRouter

    cfg = JarvisConfig()
    cfg.local.model = "qwen2.5:3b"
    cfg.voice.llm_model = "auto"
    router = ModelRouter(cfg)

    async def fake_health(timeout: float = 2.0) -> LocalHealthStatus:
        del timeout
        return LocalHealthStatus(
            reachable=True,
            base_url=cfg.local.base_url,
            configured_model="qwen2.5:3b",
            available_models=["qwen2.5:3b", "qwen2.5:1.5b", "nomic-embed-text:latest"],
            model_installed=True,
        )

    monkeypatch.setattr(router, "check_local_health", fake_health)
    assert await router.resolve_voice_model_name() == "qwen2.5:1.5b"
    assert await router.resolve_voice_model_name("custom:7b") == "custom:7b"


def test_cloud_gemini_stt_and_hybrid_offline_fallback(monkeypatch) -> None:
    from myjarvis.voice import stt as stt_mod

    # 1. build_stt selects HybridSTT(CloudGeminiSTT) when cloud Gemini is enabled
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.dummy-key")
    cfg = JarvisConfig()
    cfg.cloud.enabled = True
    cfg.cloud.provider = "gemini"
    cfg.cloud.api_key_env = "GEMINI_API_KEY"
    chosen = stt_mod.build_stt(cfg)
    assert isinstance(chosen, stt_mod.HybridSTT)
    assert isinstance(chosen.primary, stt_mod.CloudGeminiSTT)

    # 2. stt_backend="local" forces LocalWhisperSTT even when cloud is enabled
    cfg.voice.stt_backend = "local"
    assert isinstance(stt_mod.build_stt(cfg), stt_mod.LocalWhisperSTT)

    # 3. Silence short-circuits with zero HTTP calls
    calls: list[str] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Play The A Team by Ed Sheeran on Spotify"}]}}
                ]
            }

    monkeypatch.setattr(
        stt_mod.httpx,
        "post",
        lambda url, **_kw: (calls.append(url) or _FakeResp()),
    )

    cloud = stt_mod.CloudGeminiSTT(api_key="AQ.dummy-key", model_name="gemini-transcribe-1")
    assert cloud.transcribe_pcm16(_make_pcm_frame(20)) == ""
    assert calls == []

    # 4. Real speech calls Gemini Transcribe and returns clean transcript
    speech = _make_pcm_frame(6000)
    assert cloud.transcribe_pcm16(speech) == "Play The A Team by Ed Sheeran on Spotify"
    assert len(calls) == 1 and "gemini-transcribe-1:generateContent" in calls[0]

    # 5. HybridSTT automatically falls back to local Whisper if cloud raises an error
    class _BrokenPrimary:
        label = "broken-cloud"

        def transcribe_pcm16(self, *_a, **_kw) -> str:
            raise RuntimeError("network down")

    fallback = stt_mod.LocalWhisperSTT()
    monkeypatch.setattr(fallback, "transcribe_pcm16", lambda *_a, **_kw: "offline transcript")
    hybrid = stt_mod.HybridSTT(_BrokenPrimary(), fallback)
    assert hybrid.transcribe_pcm16(speech) == "offline transcript"


async def test_two_stage_wake_word_uses_local_gate_and_cloud_only_when_triggered(
    tmp_path: Path,
) -> None:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    db = Database(tmp_path / "jarvis.db")

    local_calls: list[int] = []
    cloud_calls: list[int] = []

    class _LocalWakeGate:
        def __init__(self, outputs: list[str]) -> None:
            self._outputs = list(outputs)

        def transcribe_pcm16(self, pcm_bytes: bytes, **_kw) -> str:
            local_calls.append(len(pcm_bytes))
            return self._outputs.pop(0) if self._outputs else ""

    class _CloudCommandSTT:
        def __init__(self, outputs: list[str]) -> None:
            self._outputs = list(outputs)

        def transcribe_pcm16(self, pcm_bytes: bytes, **_kw) -> str:
            cloud_calls.append(len(pcm_bytes))
            return self._outputs.pop(0) if self._outputs else ""

    class _Recorder:
        def record_utterance(self, **_kw) -> bytes:
            return _make_pcm_frame(5000)

    class _Player:
        def play_chime(self, **_kw) -> None:
            pass

    cloud_stt = _CloudCommandSTT(["Hey Jarvis, play Thinking Out Loud on Spotify"])
    loop = VoiceAssistantLoop(
        cfg,
        db,
        session_id="two-stage-wake",
        injected_model=TestModel(call_tools=[], custom_output_text="Right away, sir."),
        speak_replies=False,
        recorder=_Recorder(),
        player=_Player(),
        stt=cloud_stt,
        tts=_FakeTTS(),
    )
    # Inject separate local wake gate simulating HybridSTT mode
    loop.wake_stt = _LocalWakeGate(
        ["just random background chatter", "Hey Jarvas play thinking of loud on spotify"]
    )

    # Turn 1: ambient noise -> ONLY local gate runs, ZERO cloud STT calls!
    res1 = await loop.listen_once(require_wake_word=True)
    assert res1 is None
    assert len(local_calls) == 1
    assert len(cloud_calls) == 0

    # Turn 2: wake phrase detected locally -> cloud STT refines the command ONCE!
    res2 = await loop.listen_once(require_wake_word=True)
    assert res2 is not None
    assert len(local_calls) == 2
    assert len(cloud_calls) == 1
    assert res2.transcript == "play Thinking Out Loud on Spotify"


def test_voice_service_unit_handles_spaces_in_working_directory() -> None:
    from myjarvis.cli import _render_voice_service_unit

    wd = Path("/home/user/Coding Projects/my-jarvis")
    unit = _render_voice_service_unit(wd, wd / ".venv/bin/jarvis", wd / "config.toml")
    assert "WorkingDirectory=/home/user/Coding Projects/my-jarvis\n" in unit
    assert 'WorkingDirectory="' not in unit
    assert 'ExecStart="/home/user/Coding Projects/my-jarvis/.venv/bin/jarvis" voice --mode wake' in unit


def test_adaptive_vad_stops_after_2s_silence_even_with_noisy_room_floor() -> None:
    # Simulate real laptop room ambient hum (~0.036 RMS, well above 0.015 fixed threshold!)
    ambient = _make_pcm_frame(1200)  # RMS ~0.0366
    speech = _make_pcm_frame(6500)   # RMS ~0.198

    # 3 calibration ambient frames + 3 idle ambient + 5 speech (0.5s) + 40 trailing ambient (4.0s)
    stream = [ambient] * 6 + [speech] * 5 + [ambient] * 40
    captured = capture_utterance_from_frames(
        stream,
        frame_ms=100,
        silence_threshold=0.015,
        silence_duration_s=2.0,
        max_record_s=15.0,
        wait_for_speech_s=5.0,
        pre_roll_ms=300,
        adaptive=True,
        calibration_frames=3,
    )
    frame_len = len(ambient)
    # Expect: 3 pre-roll + 5 speech + 20 trailing silence (2.0s) = 28 frames (2.8s), NOT 150 frames (15s)!
    assert len(captured) == 28 * frame_len

    # Pure ambient room hum (no speech) MUST return empty instead of false-triggering
    only_hum = capture_utterance_from_frames(
        [ambient] * 30,
        frame_ms=100,
        silence_threshold=0.015,
        silence_duration_s=2.0,
        wait_for_speech_s=1.0,
        adaptive=True,
        calibration_frames=3,
    )
    assert only_hum == b""


def test_british_tts_edge_primary_with_offline_piper_fallback_and_phonetic_wake(
    tmp_path: Path, monkeypatch
) -> None:
    from myjarvis.voice import tts as tts_mod

    # 1. Expanded phonetic wake-word matching catches common Whisper mishearings
    assert extract_wake_command("Hey Jervis, check battery") == (True, "check battery")
    assert extract_wake_command("Hey Garvis play music") == (True, "play music")
    assert extract_wake_command("Hello Jarvis, what time is it?") == (True, "what time is it?")

    # 2. Edge British TTS primary -> plays WAV via player
    played: list[bytes] = []

    class _FakePlayer:
        def play_wav(self, wav_bytes: bytes) -> None:
            played.append(wav_bytes)

    monkeypatch.setattr(tts_mod, "_edge_tts_available", lambda: True)
    monkeypatch.setattr(tts_mod, "_synthesize_edge_tts_wav", lambda text, voice="": b"RIFF_EDGE_" + voice.encode())
    engine = tts_mod.LocalTTS(
        piper_voice="en_GB-alan-medium",
        voices_dir=tmp_path,
        player=_FakePlayer(),
        tts_backend="auto",
        edge_voice="en-GB-RyanNeural",
    )
    assert "en-GB-RyanNeural" in engine.active_backend
    engine.speak("Good morning, sir.")
    assert played[-1] == b"RIFF_EDGE_en-GB-RyanNeural"

    # 3. When offline (Edge raises), falls back seamlessly to local British Piper
    (tmp_path / "en_GB-alan-medium.onnx").write_bytes(b"fake-onnx")

    def _boom(*_a, **_kw):
        raise RuntimeError("offline")

    monkeypatch.setattr(tts_mod, "_synthesize_edge_tts_wav", _boom)
    monkeypatch.setattr(engine, "_synthesize_piper_wav", lambda _t: b"RIFF_PIPER_GB")
    engine.speak("Right away, sir.")
    assert played[-1] == b"RIFF_PIPER_GB"

    # 4. Repeated wake phrase hallucination loop collapses cleanly to empty command
    assert extract_wake_command("Hey Jarvis. Hey Jarvis. Hey Jarvis. Hey Jarvis.") == (True, "")
    assert extract_wake_command("Hey Jarvis. Hey Jarvis, check battery") == (True, "check battery")


async def test_edge_tts_works_inside_running_asyncio_event_loop(monkeypatch) -> None:
    """Regression: fast-path voice turns call tts.speak() inside an active asyncio loop."""
    import sys
    import types
    from myjarvis.voice import tts as tts_mod

    class _FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            self.text = text
            self.voice = voice

        async def stream(self):
            yield {"type": "audio", "data": b"FAKE_MP3"}

    fake_mod = types.SimpleNamespace(Communicate=_FakeCommunicate)
    monkeypatch.setitem(sys.modules, "edge_tts", fake_mod)
    monkeypatch.setattr(tts_mod, "_mp3_bytes_to_wav_bytes", lambda data: b"WAV:" + data)

    # Must succeed cleanly INSIDE an async def without raising 'asyncio.run() cannot be called...'
    wav = tts_mod._synthesize_edge_tts_wav("Right away, sir.", voice="en-GB-RyanNeural")
    assert wav == b"WAV:FAKE_MP3"


def test_speech_queue_and_tts_stop_immediately_cancels_queued_sentences() -> None:
    import time

    started_first = threading.Event()
    stopped_called = threading.Event()
    spoken: list[str] = []

    class _SlowInterruptibleTTS:
        def speak(self, text: str) -> None:
            spoken.append(text)
            started_first.set()
            # Simulate speaking until interrupted
            stopped_called.wait(timeout=1.5)

        def stop(self) -> None:
            stopped_called.set()

    sq = SpeechQueue(_SlowInterruptibleTTS())
    sq.enqueue("First sentence that gets interrupted.")
    sq.enqueue("Second sentence should never be spoken.")
    sq.enqueue("Third sentence should never be spoken.")

    assert started_first.wait(timeout=1.0)
    t0 = time.perf_counter()
    sq.stop()
    sq.finish_and_wait()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert stopped_called.is_set()
    assert spoken == ["First sentence that gets interrupted."]
    assert elapsed_ms < 500


def test_tts_wav_cache_and_pipelined_speech_queue(tmp_path: Path, monkeypatch) -> None:
    from myjarvis.voice import tts as tts_mod

    synth_calls: list[str] = []
    played: list[bytes] = []

    class _FakePlayer:
        def play_wav(self, wav_bytes: bytes) -> None:
            played.append(wav_bytes)

    monkeypatch.setattr(tts_mod, "_edge_tts_available", lambda: True)
    monkeypatch.setattr(
        tts_mod,
        "_synthesize_edge_tts_wav",
        lambda text, voice="": (synth_calls.append(text) or f"WAV:{text}".encode()),
    )

    engine = tts_mod.LocalTTS(
        piper_voice="en_GB-alan-medium",
        voices_dir=tmp_path,
        player=_FakePlayer(),
        tts_backend="auto",
        edge_voice="en-GB-RyanNeural",
    )
    # First call synthesizes; second identical call hits LRU cache (0 network calls!)
    engine.speak("Right away, sir.")
    engine.speak("Right away, sir.")
    assert synth_calls == ["Right away, sir."]
    assert len(played) == 2

    # Pipelined SpeechQueue pre-synthesizes and plays sentences in order
    sq = SpeechQueue(engine)
    sq.enqueue("First sentence.")
    sq.enqueue("Second sentence.")
    sq.finish_and_wait()
    assert played[-2:] == [b"WAV:First sentence.", b"WAV:Second sentence."]











