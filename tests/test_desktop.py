"""Tests for Phase 7 safe Linux/Wayland/KDE laptop control tools."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig
from myjarvis.memory.db import Database
from myjarvis.tools import desktop
from myjarvis.tools.fastpath import try_fastpath_command
from myjarvis.voice.loop import VoiceAssistantLoop


def test_get_system_status_returns_all_fields() -> None:
    status = desktop.get_system_status()
    assert "Battery:" in status
    assert "RAM:" in status
    assert "CPU:" in status
    assert "Disk (~):" in status
    assert "Volume:" in status
    assert "Wi-Fi:" in status


def test_open_url_validates_schemes_and_shortcuts(monkeypatch) -> None:
    launched: list[list[str]] = []
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd == "xdg-open" else None)
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **_kw: launched.append(cmd))

    msg = desktop.open_url("youtube")
    assert "https://www.youtube.com" in msg
    assert launched[-1] == ["/usr/bin/xdg-open", "https://www.youtube.com"]

    msg2 = desktop.open_url("docs.python.org")
    assert "https://docs.python.org" in msg2

    blocked = desktop.open_url("file:///etc/passwd")
    assert "Blocked unsafe URL" in blocked


def test_discover_and_open_application(tmp_path: Path, monkeypatch) -> None:
    apps_dir = tmp_path / "apps"
    apps_dir.mkdir()
    (apps_dir / "org.kde.kcalc.desktop").write_text(
        "[Desktop Entry]\nName=KCalc\nExec=kcalc\n", encoding="utf-8"
    )

    catalog = desktop.discover_desktop_apps(dirs=(apps_dir,))
    assert "kcalc" in catalog
    assert catalog["kcalc"] == ("KCalc", "org.kde.kcalc")

    launched: list[list[str]] = []
    monkeypatch.setattr(desktop, "discover_desktop_apps", lambda: catalog)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: "/usr/bin/gtk-launch" if cmd == "gtk-launch" else None)
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **_kw: launched.append(cmd))

    result = desktop.open_application("calculator")
    assert "Launched KCalc" in result
    assert launched == [["gtk-launch", "org.kde.kcalc"]]


def test_find_local_files_scoped_to_home(tmp_path: Path, monkeypatch) -> None:
    fake_home = tmp_path / "home"
    dl = fake_home / "Downloads"
    dl.mkdir(parents=True)
    target = dl / "my_resume_2026.pdf"
    target.write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    found = desktop.find_local_files("resume", folder="Downloads")
    assert "my_resume_2026.pdf" in found

    denied = desktop.find_local_files("passwd", folder="/etc")
    assert "Access denied" in denied

    denied_open = desktop.open_local_path("/etc/hosts")
    assert "Access denied" in denied_open


def test_control_volume_and_media_validation(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: "/usr/bin/wpctl" if cmd == "wpctl" else None)
    monkeypatch.setattr(desktop, "_run_cmd", lambda cmd, **_kw: (calls.append(cmd) or (0, "Volume: 0.65", "")))

    res = desktop.control_volume("set", level=150)  # clamped to 100%
    assert any("100%" in arg for cmd in calls for arg in cmd)
    assert "Volume set to" in res

    bad_media = desktop.control_media("explode")
    assert "Unknown media action" in bad_media


async def test_assistant_invokes_desktop_status_tool(tmp_path: Path) -> None:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_desktop_control = True
    deps = build_deps(cfg, working_dir=tmp_path)

    agent = create_assistant(
        cfg,
        model=TestModel(call_tools=["get_system_status"]),
        tool_groups={"desktop"},
        voice_mode=True,
    )
    result = await agent.run("Check my battery and RAM", deps=deps)
    assert "Battery:" in str(result.all_messages())


def test_fastpath_executes_direct_commands_and_skips_compound_tasks(monkeypatch) -> None:
    cfg = JarvisConfig()
    monkeypatch.setattr(desktop, "control_volume", lambda action, level=None: f"vol:{action}:{level}")
    monkeypatch.setattr(desktop, "open_url", lambda site: f"url:{site}")
    monkeypatch.setattr(desktop, "open_application", lambda app: f"app:{app}")

    r1 = try_fastpath_command("Set volume to 60 percent", cfg)
    assert r1 is not None and r1.tool_name == "control_volume" and r1.response == "vol:set:60"

    r2 = try_fastpath_command("Open YouTube", cfg)
    assert r2 is not None and r2.tool_name == "open_url" and r2.response == "url:YouTube"

    r3 = try_fastpath_command("Open Firefox", cfg)
    assert r3 is not None and r3.tool_name == "open_application" and r3.response == "app:firefox"

    r_spotify1 = try_fastpath_command("Open my spotify app", cfg)
    assert r_spotify1 is not None and r_spotify1.tool_name == "open_application" and r_spotify1.response == "app:spotify"

    r_spotify2 = try_fastpath_command("Can you please open my Spotify app?", cfg)
    assert r_spotify2 is not None and r_spotify2.tool_name == "open_application" and r_spotify2.response == "app:spotify"

    r4 = try_fastpath_command("Check battery", cfg)
    assert r4 is not None and r4.tool_name == "get_system_status" and "Battery:" in r4.response

    # Compound / creative / file-creation tasks MUST fall through to full LLM agent
    assert try_fastpath_command("Create a Python script to organize my Downloads", cfg) is None
    assert try_fastpath_command("Open Firefox and then explain how HTTP works", cfg) is None


async def test_voice_loop_uses_fastpath_with_zero_llm_calls(tmp_path: Path) -> None:
    cfg = JarvisConfig()
    db = Database(tmp_path / "jarvis.db")
    spoken: list[str] = []

    class _TTS:
        def speak(self, text: str) -> None:
            spoken.append(text)

    loop = VoiceAssistantLoop(
        cfg,
        db,
        session_id="fp-test",
        speak_replies=True,
        tts=_TTS(),
    )
    turn = await loop.process_text_turn("Check battery")
    assert turn.model_name == "fastpath"
    assert "Battery:" in turn.response
    assert len(spoken) == 1

