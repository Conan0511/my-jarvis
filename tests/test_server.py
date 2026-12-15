"""Tests for FastAPI REST + SSE streaming backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.server.app import create_app


def _make_client(tmp_path: Path, *, static_dir: Path | None = None) -> TestClient:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    cfg.scheduler.enabled = True

    db = Database(tmp_path / "jarvis.db")
    model = TestModel(call_tools=[], custom_output_text="Streamed answer from Jarvis.")
    app = create_app(
        cfg,
        db=db,
        model_override=model,
        start_scheduler=True,
        static_dir=static_dir or (tmp_path / "no-dist"),
    )
    return TestClient(app)


def test_health_memories_skills_and_scheduler_endpoints(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["scheduler_enabled"] is True

        # Memories CRUD
        created = client.post(
            "/api/memories", json={"content": "Uses Fedora/Ubuntu Linux", "category": "system"}
        )
        assert created.status_code == 200
        mem_id = created.json()["id"]

        listed = client.get("/api/memories").json()
        assert any(m["id"] == mem_id for m in listed)

        deleted = client.delete(f"/api/memories/{mem_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        # Scheduler jobs registered via lifespan
        jobs = client.get("/api/scheduler/jobs").json()
        assert any(j["id"] == "morning_digest" for j in jobs)


def test_chat_sse_stream_persists_session_and_trace_rating(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        resp = client.post(
            "/api/chat/stream",
            json={"prompt": "Hello web Jarvis", "session_id": "web-1", "route": "local"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        raw = resp.text
        assert "event: meta" in raw
        assert "event: delta" in raw
        assert "Streamed answer from Jarvis." in raw
        assert "event: done" in raw

        # Session persisted and readable
        sess = client.get("/api/sessions/web-1").json()
        assert sess["session_id"] == "web-1"
        assert len(sess["messages"]) == 2
        assert sess["messages"][0]["role"] == "user"
        assert sess["messages"][1]["content"] == "Streamed answer from Jarvis."

        # Trace logged and ratable
        traces_data = client.get("/api/traces").json()
        assert traces_data["stats"]["total_runs"] == 1
        trace_id = traces_data["items"][0]["id"]

        rate_resp = client.post(f"/api/traces/{trace_id}/rate", json={"rating": 1})
        assert rate_resp.status_code == 200
        assert client.get("/api/traces").json()["stats"]["positive_ratings"] == 1


def test_briefings_endpoint_and_static_ui_serving(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>MyJarvis SPA</body></html>", encoding="utf-8")

    with _make_client(tmp_path, static_dir=dist) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "MyJarvis SPA" in home.text

        gen = client.post("/api/briefings/generate", json={"focus": "Ship v0.4"})
        assert gen.status_code == 200
        assert gen.json()["job_name"] == "morning_digest"

        briefings = client.get("/api/briefings").json()
        assert len(briefings) == 1
