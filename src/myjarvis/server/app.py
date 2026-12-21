"""FastAPI application exposing REST + SSE streaming chat, memory, RAG, skills, traces, and briefings."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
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
from myjarvis.evals.bench import BenchStore, run_benchmark
from myjarvis.evals.optimizer import OptimizationStore
from myjarvis.mcp.manager import MCPManager
from myjarvis.memory.db import Database
from myjarvis.memory.rag import LocalRAG
from myjarvis.memory.store import MemoryStore, SessionStore
from myjarvis.scheduler.digest import BriefingStore, generate_morning_digest
from myjarvis.scheduler.runner import JarvisScheduler
from myjarvis.skills.catalog import SkillCatalog
from myjarvis.tools.fastpath import polish_fastpath_reply, try_fastpath_command
from myjarvis.traces.logger import TraceLogger, extract_tool_calls
from myjarvis.voice.audio import decode_audio_to_pcm16
from myjarvis.voice.loop import VoiceAssistantLoop
from myjarvis.voice.stt import SpeechToText, build_stt
from myjarvis.voice.tts import LocalTTS, clean_text_for_speech, piper_voice_paths


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    session_id: str = "default"
    skill: str | None = None
    route: Literal["auto", "local", "cloud"] = "auto"


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1)
    category: str = "general"


class RateTraceRequest(BaseModel):
    rating: Literal[-1, 0, 1]


class RAGSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class RAGIndexRequest(BaseModel):
    path: str = "."
    force: bool = False


class GenerateBriefingRequest(BaseModel):
    focus: str | None = None


class RunBenchmarkRequest(BaseModel):
    max_samples: int | None = Field(default=3, ge=1, le=50)
    skill: str | None = None
    route: Literal["local", "cloud"] = "local"


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _serialize_chat_turns(messages: list[ModelMessage]) -> list[dict[str, str]]:
    """Convert PydanticAI message history into simple UI chat bubbles."""
    turns: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    turns.append({"role": "user", "content": part.content})
        elif isinstance(msg, ModelResponse):
            text_chunks = [p.content for p in msg.parts if isinstance(p, TextPart) and p.content]
            if text_chunks:
                turns.append({"role": "assistant", "content": "".join(text_chunks)})
    return turns


def _resolve_default_static_dir(config: JarvisConfig) -> Path:
    base = config.config_path.parent if config.config_path else Path.cwd()
    candidate = base / "web" / "dist"
    if candidate.is_dir():
        return candidate
    # Fallback relative to source tree (editable install)
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "web" / "dist"


def create_app(
    config: JarvisConfig,
    *,
    db: Database | None = None,
    rag: LocalRAG | None = None,
    model_override: Model | None = None,
    stt_override: SpeechToText | None = None,
    start_scheduler: bool = True,
    static_dir: Path | None = None,
) -> FastAPI:
    """Build the FastAPI server for MyJarvis."""
    database = db or Database(config.storage.resolved_db_path())
    base_dir = config.config_path.parent if config.config_path else Path.cwd()
    rag_engine = rag or LocalRAG.from_config(config, database)
    scheduler = JarvisScheduler(config, database, model=model_override)
    dist_dir = (static_dir or _resolve_default_static_dir(config)).resolve()
    shared_stt: SpeechToText = stt_override or build_stt(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_scheduler and config.scheduler.enabled:
            scheduler.start()
        try:
            yield
        finally:
            scheduler.shutdown()

    app = FastAPI(
        title="MyJarvis Local API",
        version="0.4.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            f"http://localhost:{config.server.port}",
            f"http://127.0.0.1:{config.server.port}",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _skills_catalog() -> SkillCatalog:
        return SkillCatalog(config.skills.resolved_directories(base_dir=base_dir))

    @app.get("/api/health")
    async def api_health() -> dict:
        router = ModelRouter(config)
        local_status = await router.check_local_health(timeout=2.0)
        trace_stats = TraceLogger(database).stats()
        rag_stats = rag_engine.stats()
        skills = _skills_catalog().list_skills()
        mcp_mgr = MCPManager(config)

        return {
            "status": "ok",
            "agent_name": config.agent.name,
            "local": asdict(local_status),
            "cloud_enabled": config.cloud.enabled and bool(config.cloud.api_key),
            "cloud_provider": config.cloud.provider,
            "cloud_model": config.cloud.model,
            "cloud_mode": config.cloud.mode,
            "db_path": str(database.db_path),
            "skills_count": len(skills),
            "mcp_enabled_count": len(mcp_mgr.enabled_servers()),
            "rag": asdict(rag_stats),
            "traces": {
                **asdict(trace_stats),
                "local_ratio": trace_stats.local_ratio,
            },
            "scheduler_enabled": config.scheduler.enabled and start_scheduler,
        }

    @app.post("/api/chat/stream")
    async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
        sessions = SessionStore(database)
        history = sessions.load_messages(req.session_id)
        skills_catalog = _skills_catalog()

        if req.skill and skills_catalog.get(req.skill) is None:
            raise HTTPException(status_code=404, detail=f"Skill '{req.skill}' not found")

        # Instant (<50ms) deterministic fast-path for direct desktop commands in Web UI
        if req.skill is None and req.route != "cloud":
            t_fp = time.perf_counter()
            fp = try_fastpath_command(req.prompt, config)
            if fp is not None:
                latency_ms = max(1, int((time.perf_counter() - t_fp) * 1000))
                reply_text = polish_fastpath_reply(fp.tool_name, fp.response, config)
                fp_msgs = [
                    ModelRequest(parts=[UserPromptPart(content=req.prompt)]),
                    ModelResponse(parts=[TextPart(content=reply_text)]),
                ]
                sessions.save_messages(req.session_id, [*history, *fp_msgs])
                trace_id = TraceLogger(database).log_run(
                    session_id=req.session_id,
                    route_target="local",
                    model_name="fastpath",
                    prompt=req.prompt,
                    response=reply_text,
                    tool_calls=[{"tool": fp.tool_name, "args": fp.tool_args}],
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                )

                async def fastpath_stream() -> AsyncIterator[str]:
                    yield _sse_event(
                        "meta",
                        {
                            "session_id": req.session_id,
                            "route_target": "local",
                            "model_name": "fastpath",
                            "reason": f"instant {fp.tool_name}",
                            "skill": None,
                        },
                    )
                    yield _sse_event("delta", {"text": reply_text})
                    yield _sse_event(
                        "done",
                        {
                            "trace_id": trace_id,
                            "latency_ms": latency_ms,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "tool_calls": [fp.tool_name],
                        },
                    )

                return StreamingResponse(
                    fastpath_stream(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

        local_groups = select_tool_groups(
            req.prompt,
            tool_mode=config.agent.tool_mode,
            pinned_skill=req.skill,
            route_target="local",
            recent_history=history,
        )
        effective_max_tokens = (
            max(config.local.max_tokens, config.tools.tool_max_tokens)
            if local_groups
            else config.local.max_tokens
        )

        if model_override is not None:
            chosen_model: Model = model_override
            route_target = "local"
            model_name = getattr(model_override, "model_name", "test-model")
            route_reason = "injected test model"
        else:
            router = ModelRouter(config)
            try:
                decision = router.decide(
                    req.prompt,
                    force_cloud=(req.route == "cloud"),
                    force_local=(req.route == "local"),
                    max_tokens=effective_max_tokens,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            chosen_model = decision.model
            route_target = decision.target
            model_name = decision.model_name
            route_reason = decision.reason

        tool_groups = select_tool_groups(
            req.prompt,
            tool_mode=config.agent.tool_mode,
            pinned_skill=req.skill,
            route_target=route_target,
            recent_history=history,
        )

        deps = build_deps(
            config,
            working_dir=base_dir,
            confirm_fn=None,  # Never block HTTP worker on stdin confirmation
            db=database,
            rag=rag_engine,
            skills=skills_catalog,
            pinned_skill=req.skill,
        )
        agent = create_assistant(config, model=chosen_model, tool_groups=tool_groups)
        limits = build_usage_limits(config)
        mcp_toolsets = MCPManager(config).build_toolsets() if tool_groups else []
        prompt_history = trim_message_history(
            history,
            max_messages=(
                max(config.agent.max_history_messages, 12)
                if route_target == "cloud"
                else config.agent.max_history_messages
            ),
        )

        async def event_generator() -> AsyncIterator[str]:
            yield _sse_event(
                "meta",
                {
                    "session_id": req.session_id,
                    "route_target": route_target,
                    "model_name": model_name,
                    "reason": route_reason,
                    "skill": req.skill,
                },
            )
            started = time.perf_counter()
            try:
                async with agent.run_stream(
                    req.prompt,
                    deps=deps,
                    message_history=prompt_history,
                    usage_limits=limits,
                    toolsets=mcp_toolsets or None,
                ) as result:
                    chunks: list[str] = []
                    async for delta in result.stream_text(delta=True):
                        chunks.append(delta)
                        yield _sse_event("delta", {"text": delta})

                    response_text = "".join(chunks)
                    new_messages = list(result.new_messages())
                    all_messages = [*history, *new_messages]
                    usage = result.usage

                latency_ms = int((time.perf_counter() - started) * 1000)
                input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                tool_calls = extract_tool_calls(new_messages)

                sessions.save_messages(req.session_id, all_messages)
                trace_id = TraceLogger(database).log_run(
                    session_id=req.session_id,
                    route_target=route_target,
                    model_name=str(model_name),
                    prompt=req.prompt,
                    response=response_text,
                    tool_calls=tool_calls,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

                yield _sse_event(
                    "done",
                    {
                        "trace_id": trace_id,
                        "latency_ms": latency_ms,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "tool_calls": [tc["tool"] for tc in tool_calls],
                    },
                )
            except Exception as exc:
                yield _sse_event("error", {"message": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/sessions")
    def api_list_sessions() -> list[dict]:
        return [asdict(s) for s in SessionStore(database).list_sessions()]

    @app.get("/api/sessions/{session_id}")
    def api_get_session(session_id: str) -> dict:
        messages = SessionStore(database).load_messages(session_id)
        return {
            "session_id": session_id,
            "messages": _serialize_chat_turns(messages),
        }

    @app.delete("/api/sessions/{session_id}")
    def api_delete_session(session_id: str) -> dict:
        deleted = SessionStore(database).delete_session(session_id)
        return {"deleted": deleted, "session_id": session_id}

    @app.get("/api/memories")
    def api_list_memories() -> list[dict]:
        return [asdict(m) for m in MemoryStore(database).list_all(limit=100)]

    @app.post("/api/memories")
    def api_add_memory(req: MemoryCreateRequest) -> dict:
        rec = MemoryStore(database).add(req.content, category=req.category)
        return asdict(rec)

    @app.delete("/api/memories/{memory_id}")
    def api_delete_memory(memory_id: int) -> dict:
        deleted = MemoryStore(database).delete(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True, "id": memory_id}

    @app.get("/api/skills")
    def api_list_skills() -> list[dict]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "tags": s.tags,
                "source_path": str(s.source_path),
            }
            for s in _skills_catalog().list_skills()
        ]

    @app.get("/api/skills/{name}")
    def api_get_skill(name: str) -> dict:
        skill = _skills_catalog().get(name)
        if skill is None:
            raise HTTPException(status_code=404, detail="Skill not found")
        return {
            "name": skill.name,
            "description": skill.description,
            "tags": skill.tags,
            "body": skill.body,
            "source_path": str(skill.source_path),
        }

    @app.get("/api/traces")
    def api_traces(limit: int = 30) -> dict:
        logger = TraceLogger(database)
        stats = logger.stats()
        recent = logger.recent(limit=min(max(limit, 1), 100))
        return {
            "stats": {**asdict(stats), "local_ratio": stats.local_ratio},
            "items": [asdict(r) for r in recent],
        }

    @app.post("/api/traces/{trace_id}/rate")
    def api_rate_trace(trace_id: int, req: RateTraceRequest) -> dict:
        updated = TraceLogger(database).rate_trace(trace_id, req.rating)
        if not updated:
            raise HTTPException(status_code=404, detail="Trace not found")
        return {"id": trace_id, "rating": req.rating}

    @app.get("/api/rag/stats")
    def api_rag_stats() -> dict:
        return asdict(rag_engine.stats())

    @app.post("/api/rag/search")
    async def api_rag_search(req: RAGSearchRequest) -> dict:
        try:
            hits = await rag_engine.search(req.query, top_k=req.top_k)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "hits": [
                {
                    "chunk_id": h.chunk_id,
                    "source_path": h.source_path,
                    "chunk_index": h.chunk_index,
                    "content": h.content,
                    "score": h.score,
                }
                for h in hits
            ]
        }

    @app.post("/api/rag/index")
    async def api_rag_index(req: RAGIndexRequest) -> dict:
        target = Path(req.path).expanduser()
        if not target.is_absolute():
            target = (base_dir / target).resolve()
        try:
            report = await rag_engine.index_path(target, force=req.force)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return asdict(report)

    @app.get("/api/briefings")
    def api_list_briefings(limit: int = 20) -> list[dict]:
        return [asdict(b) for b in BriefingStore(database).list_recent(limit=limit)]

    @app.post("/api/briefings/generate")
    async def api_generate_briefing(req: GenerateBriefingRequest) -> dict:
        try:
            briefing = await generate_morning_digest(
                config,
                database,
                model=model_override,
                rag=rag_engine,
                extra_focus=req.focus,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return asdict(briefing)

    @app.get("/api/scheduler/jobs")
    def api_scheduler_jobs() -> list[dict]:
        return [asdict(j) for j in scheduler.list_jobs()]

    @app.get("/api/evals/benchmarks")
    def api_list_benchmarks(limit: int = 20) -> list[dict]:
        return [asdict(r) for r in BenchStore(database).list_recent(limit=limit)]

    @app.post("/api/evals/benchmarks/run")
    async def api_run_benchmark(req: RunBenchmarkRequest) -> dict:
        try:
            rec = await run_benchmark(
                config,
                database,
                max_samples=req.max_samples,
                force_cloud=(req.route == "cloud"),
                injected_model=model_override,
                skill_name=req.skill,
                working_dir=base_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return asdict(rec)

    @app.get("/api/evals/optimizations")
    def api_list_optimizations(limit: int = 20) -> list[dict]:
        return [asdict(r) for r in OptimizationStore(database).list_recent(limit=limit)]

    @app.post("/api/voice/turn")
    async def api_voice_turn(
        audio: UploadFile = File(...),
        session_id: str = Form("default"),
        skill: str | None = Form(None),
        route: Literal["auto", "local", "cloud"] = Form("auto"),
        speak: bool = Form(True),
    ) -> dict:
        """Accept a hold-to-talk audio recording, transcribe locally, and run MyJarvis."""
        import base64

        raw_bytes = await audio.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload.")

        try:
            pcm_bytes = decode_audio_to_pcm16(
                raw_bytes, target_sample_rate=config.voice.sample_rate
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Audio decode failed: {exc}") from exc

        voice_loop = VoiceAssistantLoop(
            config,
            database,
            session_id=session_id,
            pinned_skill=skill or None,
            force_cloud=(route == "cloud"),
            force_local=(route == "local"),
            injected_model=model_override,
            speak_replies=False,
            stt=shared_stt,
        )
        turn = await voice_loop.process_pcm_turn(pcm_bytes)
        if turn is None:
            raise HTTPException(
                status_code=422,
                detail="No intelligible speech detected in recording.",
            )

        audio_wav_b64: str | None = None
        if speak:
            voices_dir = config.voice.resolved_voices_dir()
            onnx_path, _ = piper_voice_paths(voices_dir, config.voice.piper_voice)
            if onnx_path.is_file():
                try:
                    tts = LocalTTS(
                        piper_voice=config.voice.piper_voice,
                        voices_dir=voices_dir,
                    )
                    spoken_clean = clean_text_for_speech(turn.response)
                    if spoken_clean:
                        wav_out = tts._synthesize_piper_wav(spoken_clean)
                        audio_wav_b64 = base64.b64encode(wav_out).decode("ascii")
                except Exception:
                    audio_wav_b64 = None

        return {
            "transcript": turn.transcript,
            "response": turn.response,
            "trace_id": turn.trace_id,
            "latency_ms": turn.latency_ms,
            "route_target": turn.route_target,
            "model_name": turn.model_name,
            "audio_wav_b64": audio_wav_b64,
        }

    # Serve compiled Vite + React SPA if present
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", response_model=None)
    def serve_index() -> FileResponse | HTMLResponse:
        index_file = dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(
            "<html><body style='font-family:sans-serif;padding:2rem;background:#0f172a;color:#e2e8f0'>"
            "<h1>MyJarvis API is running</h1>"
            "<p>Web UI bundle not built yet. Run <code>cd web && npm install && npm run build</code> "
            "then reload, or inspect the API at <a style='color:#38bdf8' href='/docs'>/docs</a>.</p>"
            "</body></html>"
        )

    return app
