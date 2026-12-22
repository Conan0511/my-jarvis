"""Voice-activated assistant loop connecting AudioRecorder, WakeWord, STT, Agent, and TTS."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import Model

from myjarvis.agents.assistant import (
    build_deps,
    build_usage_limits,
    create_assistant,
    select_tool_groups,
    trim_message_history,
)
from myjarvis.core.config import JarvisConfig
from myjarvis.core.router import ModelRouter
from myjarvis.mcp.manager import MCPManager
from myjarvis.memory.db import Database
from myjarvis.memory.store import SessionStore
from myjarvis.skills.catalog import SkillCatalog
from myjarvis.tools.fastpath import polish_fastpath_reply, try_fastpath_command
from myjarvis.traces.logger import TraceLogger, extract_tool_calls
from myjarvis.voice.audio import AudioPlayer, AudioRecorder
from myjarvis.voice.hold import SpeechInterruptMonitor, wait_for_hold_and_release
from myjarvis.voice.stt import HybridSTT, LocalWhisperSTT, SpeechToText, build_stt
from myjarvis.voice.tts import (
    LocalTTS,
    SentenceStreamSplitter,
    SpeechQueue,
    TextToSpeech,
    build_tts,
)
from myjarvis.voice.wakeword import extract_wake_command

VoiceMode = Literal["hold", "wake", "ptt", "once"]


@dataclass(slots=True)
class VoiceTurnResult:
    transcript: str
    response: str
    trace_id: int
    latency_ms: int
    route_target: str
    model_name: str


class VoiceAssistantLoop:
    """Runs local voice turns with wake-word activation, push-to-talk, or single-shot mode."""

    def __init__(
        self,
        config: JarvisConfig,
        db: Database,
        *,
        session_id: str = "voice",
        pinned_skill: str | None = None,
        force_cloud: bool = False,
        force_local: bool = False,
        model_override: str | None = None,
        injected_model: Model | None = None,
        speak_replies: bool | None = None,
        recorder: AudioRecorder | None = None,
        player: AudioPlayer | None = None,
        stt: SpeechToText | None = None,
        tts: TextToSpeech | None = None,
        on_status: Callable[[str], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.session_id = session_id
        self.pinned_skill = pinned_skill
        self.force_cloud = force_cloud
        self.force_local = force_local
        self.model_override = model_override
        self.injected_model = injected_model
        self.speak_replies = (
            config.voice.speak_replies if speak_replies is None else speak_replies
        )
        self.recorder = recorder or AudioRecorder(sample_rate=config.voice.sample_rate)
        self.player = player or AudioPlayer()
        self.stt: SpeechToText = stt or build_stt(config)
        # Dedicated local-only wake gate with concise prompt to avoid Whisper repetition loops
        wake_phrase_hint = config.voice.wake_word.replace("_", " ").title()
        wake_prompt = wake_phrase_hint
        if stt is not None:
            self.wake_stt: SpeechToText = stt
        elif isinstance(self.stt, HybridSTT):
            self.wake_stt = LocalWhisperSTT(
                model_name=config.voice.whisper_model,
                compute_type=config.voice.whisper_compute_type,
                language=config.voice.whisper_language or None,
                beam_size=1,
                initial_prompt=wake_prompt,
            )
        else:
            self.wake_stt = self.stt
        self.tts: TextToSpeech = tts or build_tts(config, player=self.player)
        self.on_status = on_status or (lambda _msg: None)
        self.on_transcript = on_transcript
        self.on_text_delta = on_text_delta
        self._resolved_voice_model: str | None = None
        self._in_followup_window: bool = False
        self._speech_interrupted = threading.Event()
        self._active_speech_q: SpeechQueue | None = None
        self._barge_in_pending: bool = False

    def stop_speaking(self) -> None:
        """Immediately silence ongoing TTS playback and cancel any queued sentences."""
        self._speech_interrupted.set()
        sq = self._active_speech_q
        if sq is not None:
            sq.stop()
        stop_fn = getattr(self.tts, "stop", None)
        if callable(stop_fn):
            stop_fn()
        player_stop = getattr(self.player, "stop", None)
        if callable(player_stop):
            player_stop()

    def _reset_speech_interrupt(self) -> None:
        self._speech_interrupted.clear()
        reset_fn = getattr(self.tts, "reset", None)
        if callable(reset_fn):
            reset_fn()
        player_reset = getattr(self.player, "reset_stop", None)
        if callable(player_reset):
            player_reset()

    async def _get_voice_model_name(self) -> str:
        if self._resolved_voice_model is None:
            self._resolved_voice_model = await ModelRouter(self.config).resolve_voice_model_name(
                self.model_override
            )
        return self._resolved_voice_model

    async def warmup(self, *, mode: VoiceMode = "hold") -> None:
        """Pre-load local STT/LLM when needed; skip heavy CPU preloads when cloud handles them."""
        if not self.config.voice.preload_models:
            return
        if mode == "wake" and isinstance(self.wake_stt, LocalWhisperSTT):
            self.on_status(
                f"Pre-loading local wake-word listener ({self.wake_stt.model_name}, 0 cloud calls while idle)..."
            )
            self.wake_stt._ensure_model()
        if isinstance(self.stt, HybridSTT):
            self.on_status(f"Command STT ready ({self.stt.label})")
        elif isinstance(self.stt, LocalWhisperSTT):
            self.on_status(
                f"Pre-loading Whisper STT ({self.config.voice.whisper_model}, beam={self.config.voice.whisper_beam_size})..."
            )
            self.stt._ensure_model()
        router = ModelRouter(self.config)
        if (
            self.injected_model is None
            and not self.force_local
            and (
                self.force_cloud
                or (router.cloud_ready() and (self.config.cloud.mode or "").lower() == "always")
            )
        ):
            self.on_status(
                f"Cloud brain active ({self.config.cloud.provider}: {self.config.cloud.model}) — instant startup!"
            )
            return
        if self.injected_model is None and not self.force_cloud:
            voice_model = await self._get_voice_model_name()
            self.on_status(f"Warming local voice LLM ({voice_model})...")
            await router.warmup_local_model(voice_model)

    async def process_text_turn(self, transcript: str) -> VoiceTurnResult:
        """Stream a voice turn through MyJarvis with sentence-by-sentence TTS."""
        cleaned = transcript.strip()
        if not cleaned:
            raise ValueError("Empty voice transcript.")

        self._reset_speech_interrupt()

        if self.on_transcript is not None:
            self.on_transcript(cleaned)

        sessions = SessionStore(self.db)
        full_history = sessions.load_messages(self.session_id)

        # Instant (<50ms) deterministic fast-path for direct laptop actions (0 LLM calls)
        if self.pinned_skill is None:
            t_fp = time.perf_counter()
            fp = try_fastpath_command(cleaned, self.config)
            if fp is not None:
                latency_ms = max(1, int((time.perf_counter() - t_fp) * 1000))
                reply_text = polish_fastpath_reply(fp.tool_name, fp.response, self.config)
                if self.on_text_delta is not None:
                    self.on_text_delta(reply_text)
                fp_msgs = [
                    ModelRequest(parts=[UserPromptPart(content=cleaned)]),
                    ModelResponse(parts=[TextPart(content=reply_text)]),
                ]
                sessions.save_messages(self.session_id, [*full_history, *fp_msgs])
                trace_id = TraceLogger(self.db).log_run(
                    session_id=self.session_id,
                    route_target="local",
                    model_name="fastpath",
                    prompt=cleaned,
                    response=reply_text,
                    tool_calls=[{"tool": fp.tool_name, "args": fp.tool_args}],
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                )
                if self.speak_replies:
                    self.tts.speak(reply_text)
                return VoiceTurnResult(
                    transcript=cleaned,
                    response=reply_text,
                    trace_id=trace_id,
                    latency_ms=latency_ms,
                    route_target="local",
                    model_name="fastpath",
                )

        router = ModelRouter(self.config)
        if self.injected_model is not None:
            chosen_model: Model = self.injected_model
            route_target = "local"
            model_name = self.model_override or getattr(
                self.injected_model, "model_name", "test-model"
            )
            tool_groups = select_tool_groups(
                cleaned,
                tool_mode=self.config.agent.tool_mode,
                pinned_skill=self.pinned_skill,
                route_target="local",
                recent_history=full_history,
            )
            effective_max_tokens = (
                max(self.config.voice.max_tokens, self.config.tools.tool_max_tokens)
                if tool_groups
                else self.config.voice.max_tokens
            )
            effective_num_ctx = (
                max(self.config.voice.num_ctx, 2048) if tool_groups else self.config.voice.num_ctx
            )
        else:
            local_groups = select_tool_groups(
                cleaned,
                tool_mode=self.config.agent.tool_mode,
                pinned_skill=self.pinned_skill,
                route_target="local",
                recent_history=full_history,
            )
            effective_max_tokens = (
                max(self.config.voice.max_tokens, self.config.tools.tool_max_tokens)
                if local_groups
                else self.config.voice.max_tokens
            )
            effective_num_ctx = (
                max(self.config.voice.num_ctx, 2048) if local_groups else self.config.voice.num_ctx
            )
            cloud_voice_tokens = max(512, self.config.cloud.max_tokens)

            needs_local_probe = (
                self.force_local
                or not router.cloud_ready()
                or (self.config.cloud.mode or "").lower() != "always"
            )
            voice_local_name = (
                await self._get_voice_model_name()
                if (needs_local_probe and not self.force_cloud)
                else None
            )
            decision = router.decide(
                cleaned,
                force_cloud=self.force_cloud,
                force_local=self.force_local,
                model_override=self.model_override,
                voice_local_model=voice_local_name,
                max_tokens=effective_max_tokens,
                cloud_max_tokens=cloud_voice_tokens,
                num_ctx=effective_num_ctx,
            )
            chosen_model = decision.model
            route_target = decision.target
            model_name = decision.model_name
            tool_groups = select_tool_groups(
                cleaned,
                tool_mode=self.config.agent.tool_mode,
                pinned_skill=self.pinned_skill,
                route_target=route_target,
                recent_history=full_history,
            )

        history_cap = (
            max(self.config.agent.max_history_messages, 8)
            if route_target == "cloud"
            else min(self.config.agent.max_history_messages, 4)
        )
        prompt_history = trim_message_history(full_history, max_messages=history_cap)

        base_dir = self.config.config_path.parent if self.config.config_path else None
        skills_catalog = SkillCatalog(
            self.config.skills.resolved_directories(base_dir=base_dir)
        )
        deps = build_deps(
            self.config,
            working_dir=base_dir,
            confirm_fn=None,  # Avoid blocking voice loop on terminal shell prompt
            db=self.db,
            skills=skills_catalog,
            pinned_skill=self.pinned_skill,
        )
        mcp_toolsets = MCPManager(self.config).build_toolsets() if tool_groups else []

        use_stream_tts = self.speak_replies and self.config.voice.stream_tts

        async def _stream_with_model(active_model: Model, hist: list) -> tuple[str, list, object]:
            agent = create_assistant(
                self.config,
                model=active_model,
                tool_groups=tool_groups,
                voice_mode=True,
            )
            splitter = SentenceStreamSplitter() if use_stream_tts else None
            speech_q = SpeechQueue(self.tts) if use_stream_tts else None
            self._active_speech_q = speech_q
            chunks: list[str] = []
            try:
                async with agent.run_stream(
                    cleaned,
                    deps=deps,
                    message_history=hist,
                    usage_limits=build_usage_limits(self.config),
                    toolsets=mcp_toolsets or None,
                ) as result:
                    async for delta in result.stream_text(delta=True):
                        if self._speech_interrupted.is_set():
                            break
                        chunks.append(delta)
                        if self.on_text_delta is not None:
                            self.on_text_delta(delta)
                        if splitter is not None and speech_q is not None:
                            for sentence in splitter.push(delta):
                                if not self._speech_interrupted.is_set():
                                    speech_q.enqueue(sentence)

                    if (
                        not self._speech_interrupted.is_set()
                        and splitter is not None
                        and speech_q is not None
                    ):
                        leftover = splitter.flush()
                        if leftover:
                            speech_q.enqueue(leftover)

                    return "".join(chunks), list(result.new_messages()), result.usage
            finally:
                if speech_q is not None:
                    speech_q.finish_and_wait()
                if self._active_speech_q is speech_q:
                    self._active_speech_q = None

        started = time.perf_counter()
        try:
            response_text, new_messages, usage = await _stream_with_model(
                chosen_model, prompt_history
            )
        except Exception as cloud_exc:
            if (
                route_target == "cloud"
                and not self.force_cloud
                and self.config.cloud.fallback_to_local
                and self.injected_model is None
            ):
                self.on_status(
                    f"Cloud model unavailable ({cloud_exc}); falling back to local Ollama..."
                )
                fallback_name = await self._get_voice_model_name()
                fallback_model = router.build_local_model(
                    fallback_name,
                    max_tokens=effective_max_tokens,
                    num_ctx=effective_num_ctx,
                )
                route_target = "local"
                model_name = fallback_name
                local_hist = trim_message_history(
                    full_history,
                    max_messages=min(self.config.agent.max_history_messages, 4),
                )
                response_text, new_messages, usage = await _stream_with_model(
                    fallback_model, local_hist
                )
            else:
                raise

        latency_ms = int((time.perf_counter() - started) * 1000)
        all_messages = [*full_history, *new_messages]

        sessions.save_messages(self.session_id, all_messages)
        trace_id = TraceLogger(self.db).log_run(
            session_id=self.session_id,
            route_target=route_target,
            model_name=str(model_name),
            prompt=cleaned,
            response=response_text,
            tool_calls=extract_tool_calls(new_messages),
            latency_ms=latency_ms,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )

        if self.speak_replies and not use_stream_tts:
            self.on_status("Speaking reply...")
            self.tts.speak(response_text)

        return VoiceTurnResult(
            transcript=cleaned,
            response=response_text,
            trace_id=trace_id,
            latency_ms=latency_ms,
            route_target=route_target,
            model_name=str(model_name),
        )

    def _capture_pcm(
        self,
        *,
        wait_for_speech_s: float | None = 8.0,
        silence_duration_s: float | None = None,
        max_record_s: float | None = None,
        calibration_frames: int = 3,
    ) -> bytes:
        kwargs: dict = {
            "silence_threshold": self.config.voice.silence_threshold,
            "silence_duration_s": (
                silence_duration_s
                if silence_duration_s is not None
                else self.config.voice.silence_duration_seconds
            ),
            "max_record_s": (
                max_record_s
                if max_record_s is not None
                else self.config.voice.max_record_seconds
            ),
            "wait_for_speech_s": wait_for_speech_s,
        }
        if isinstance(self.recorder, AudioRecorder):
            kwargs["calibration_frames"] = calibration_frames
        return self.recorder.record_utterance(**kwargs)

    def _capture_and_transcribe(
        self,
        *,
        wait_for_speech_s: float | None = 8.0,
        silence_duration_s: float | None = None,
        max_record_s: float | None = None,
        calibration_frames: int = 3,
        stt_backend: SpeechToText | None = None,
    ) -> str:
        pcm = self._capture_pcm(
            wait_for_speech_s=wait_for_speech_s,
            silence_duration_s=silence_duration_s,
            max_record_s=max_record_s,
            calibration_frames=calibration_frames,
        )
        if not pcm:
            return ""
        engine = stt_backend or self.stt
        return engine.transcribe_pcm16(pcm, sample_rate=self.config.voice.sample_rate)

    async def process_pcm_turn(self, pcm_bytes: bytes) -> VoiceTurnResult | None:
        """Transcribe raw 16kHz mono PCM16 bytes and run one assistant turn."""
        if not pcm_bytes:
            self.on_status("No audio captured.")
            return None
        self.on_status("Transcribing...")
        transcript = self.stt.transcribe_pcm16(
            pcm_bytes, sample_rate=self.config.voice.sample_rate
        )
        if not transcript:
            self.on_status("Could not hear clear speech — try holding the key a bit longer.")
            return None
        return await self.process_text_turn(transcript)

    async def listen_hold_once(self, *, key: str | None = None) -> tuple[bool, VoiceTurnResult | None]:
        """
        Walkie-talkie hold-to-talk turn:
        Hold `key` to record immediately, release `key` to stop with zero trailing silence delay.

        Returns `(keep_running, turn_result)`. `keep_running=False` when user quits (`q` / Ctrl+C).
        """
        hold_key = key or self.config.voice.hold_key
        captured: list[bytes] = []
        rec_thread: list[threading.Thread] = []
        already_held = self._barge_in_pending
        self._barge_in_pending = False
        self._reset_speech_interrupt()

        def _on_press() -> threading.Event:
            stop_event = threading.Event()
            self.player.play_chime(freq_hz=740.0)
            self.on_status(f"Recording (keep holding [{hold_key.upper()}], release when done)...")

            def _worker() -> None:
                pcm = self.recorder.record_until_stop(
                    stop_event,
                    max_record_s=self.config.voice.max_record_seconds,
                )
                captured.append(pcm)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            rec_thread.append(t)
            return stop_event

        if not already_held:
            self.on_status(
                f"Hold [{hold_key.upper()}] to speak • while Jarvis talks: press [ESC]/[S] to silence or hold [{hold_key.upper()}] to interrupt • [q] quit"
            )
        completed = wait_for_hold_and_release(
            key=hold_key, on_press=_on_press, already_pressed=already_held
        )
        if rec_thread:
            rec_thread[0].join(timeout=3.0)

        if not completed:
            return False, None

        self.player.play_chime(freq_hz=520.0)
        pcm_bytes = captured[0] if captured else b""

        def _on_barge_in() -> None:
            self.stop_speaking()
            self.on_status("\n[Interrupted — ready for your next command]")

        with SpeechInterruptMonitor(key=hold_key, on_interrupt=_on_barge_in) as monitor:
            turn = await self.process_pcm_turn(pcm_bytes)

        if monitor.barge_in_held:
            self._barge_in_pending = True
        return True, turn

    async def listen_once(self, *, require_wake_word: bool = False) -> VoiceTurnResult | None:
        """Capture one voice utterance (optionally gated by local-only wake phrase) and respond."""
        if require_wake_word:
            # Brief hands-free conversational follow-up window right after Jarvis replies
            if self._in_followup_window and self.config.voice.follow_up_window_seconds > 0:
                self._in_followup_window = False
                self.on_status(
                    f"Listening for follow-up ({self.config.voice.follow_up_window_seconds:.0f}s)..."
                )
                followup_pcm = self._capture_pcm(
                    wait_for_speech_s=self.config.voice.follow_up_window_seconds,
                    silence_duration_s=self.config.voice.silence_duration_seconds,
                    max_record_s=self.config.voice.max_record_seconds,
                )
                if followup_pcm:
                    followup_text = self.stt.transcribe_pcm16(
                        followup_pcm, sample_rate=self.config.voice.sample_rate
                    )
                    if followup_text:
                        _, stripped = extract_wake_command(
                            followup_text, wake_word=self.config.voice.wake_word
                        )
                        cmd = stripped or followup_text
                        result = await self.process_text_turn(cmd)
                        if self.speak_replies:
                            time.sleep(0.45)
                        self._in_followup_window = result.response.strip().endswith("?")
                        return result

            self.on_status(
                f"Listening hands-free for '{self.config.voice.wake_word.replace('_', ' ')}'..."
            )
            wake_pcm = self._capture_pcm(
                wait_for_speech_s=None,
                silence_duration_s=self.config.voice.wake_silence_duration_seconds,
                max_record_s=self.config.voice.wake_max_record_seconds,
            )
            if not wake_pcm:
                return None

            # Stage 1: Free local Whisper checks only for the wake phrase (0 cloud calls for ambient noise)
            heard_local = self.wake_stt.transcribe_pcm16(
                wake_pcm, sample_rate=self.config.voice.sample_rate
            )
            if not heard_local:
                return None

            triggered, command = extract_wake_command(
                heard_local, wake_word=self.config.voice.wake_word
            )
            if not triggered:
                self.on_status(f"Ignored ambient speech: {heard_local}")
                return None

            self.player.play_chime(freq_hz=740.0)
            if command:
                # Stage 2 (single-breath): Re-transcribe the woken clip once with high-accuracy cloud STT
                if self.stt is not self.wake_stt:
                    self.on_status("Wake word detected! Refining command with cloud STT...")
                    refined = self.stt.transcribe_pcm16(
                        wake_pcm, sample_rate=self.config.voice.sample_rate
                    )
                    if refined:
                        _, refined_cmd = extract_wake_command(
                            refined, wake_word=self.config.voice.wake_word
                        )
                        command = refined_cmd or refined
            else:
                # Stage 2 (two-step): Listen immediately (minimal 100ms cal) and stop cleanly after 2.0s silence
                self.on_status("Wake word detected! Listening for your command...")
                command = self._capture_and_transcribe(
                    wait_for_speech_s=8.0,
                    silence_duration_s=self.config.voice.silence_duration_seconds,
                    max_record_s=self.config.voice.max_record_seconds,
                    calibration_frames=1,
                    stt_backend=self.stt,
                )
                if not command:
                    self.on_status("No command heard after wake word.")
                    return None

            result = await self.process_text_turn(command)
            # Brief echo guard so the mic doesn't immediately re-trigger on trailing speaker audio
            if self.speak_replies:
                time.sleep(0.45)
            # Stay open for a direct follow-up without needing "Hey Jarvis" if she asked a question
            self._in_followup_window = result.response.strip().endswith("?")
            return result

        self.on_status("Listening... speak now.")
        self.player.play_chime(freq_hz=660.0)
        heard = self._capture_and_transcribe(wait_for_speech_s=10.0)
        if not heard:
            self.on_status("No speech detected.")
            return None
        return await self.process_text_turn(heard)
