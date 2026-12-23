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

    procs = desktop.get_top_processes(limit=5)
    assert "Top memory-using processes:" in procs
    assert "MB RAM" in procs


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


def test_play_music_open_in_app_brightness_screenshot_and_fastpath(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = JarvisConfig()
    launched: list[list[str]] = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **_kw: launched.append(cmd))

    # 1a. Play song on Spotify app (running MPRIS2) -> resolves track URI and calls OpenUri directly
    mpris_uris: list[str] = []
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/snap/bin/{cmd}" if cmd == "spotify" else f"/usr/bin/{cmd}")
    monkeypatch.setattr(
        desktop,
        "_resolve_spotify_track",
        lambda _q: ("spotify:track:2M9ULmQwTaTGmAdXaXpfz5", "Billionaire — Travie McCoy"),
    )
    monkeypatch.setattr(desktop, "_is_spotify_mpris_active", lambda: True)
    monkeypatch.setattr(desktop, "_open_spotify_uri_via_mpris", lambda uri: (mpris_uris.append(uri) or True))

    r_sp = try_fastpath_command("Play, Bruno Mars - Billionaire on Spotify.", cfg)
    assert r_sp is not None and r_sp.tool_name == "play_music"
    assert r_sp.tool_args == {"query": "Bruno Mars - Billionaire", "source": "spotify"}
    assert mpris_uris[-1] == "spotify:track:2M9ULmQwTaTGmAdXaXpfz5"
    assert "Playing 'Billionaire — Travie McCoy' on Spotify." in r_sp.response

    # 1b. Play on Spotify alternate phrasing ("Play on Spotify ...") & cold-launch fallback
    monkeypatch.setattr(desktop, "_is_spotify_mpris_active", lambda: False)
    monkeypatch.setattr(desktop, "_schedule_mpris_autoplay_after_launch", lambda _uri: None)
    r_sp_cold = try_fastpath_command("Play on Spotify Bruno Mars Billionaire", cfg)
    assert r_sp_cold is not None and r_sp_cold.tool_name == "play_music"
    assert launched[-1] == ["/snap/bin/spotify", "--uri=spotify:track:2M9ULmQwTaTGmAdXaXpfz5"]

    # 1c. Fallback to spotify:search only when track resolution returns None (with fuzzy spelling fix)
    monkeypatch.setattr(desktop, "_resolve_spotify_track", lambda _q: None)
    monkeypatch.setattr(desktop, "_canonicalize_song_query", lambda _q: None)
    r_sp_fb = try_fastpath_command("Play obscure unreleased song on Spotify app", cfg)
    assert r_sp_fb is not None and "spotify:search:obscure+unreleased+song" in launched[-1][1]
    assert "in Spotify search" in r_sp_fb.response
    assert "SPOTIFY_CLIENT_ID" not in r_sp_fb.response

    # 2. Play song (auto when Spotify not active -> YouTube resolved watch URL, clean spoken text)
    monkeypatch.setattr(desktop, "_find_local_media_file", lambda _q: None)
    monkeypatch.setattr(
        desktop,
        "_resolve_youtube_watch_url",
        lambda _q: "https://www.youtube.com/watch?v=8aRor905cCw",
    )
    r_yt = try_fastpath_command("Play Bruno Mars - Billionaire", cfg)
    assert r_yt is not None and r_yt.tool_name == "play_music"
    assert "8aRor905cCw" in launched[-1][-1]
    assert "on YouTube." in r_yt.response

    # 2b. Play song (auto when Spotify IS active -> plays directly in Spotify via MPRIS2)
    monkeypatch.setattr(desktop, "_is_spotify_mpris_active", lambda: True)
    monkeypatch.setattr(
        desktop,
        "_resolve_spotify_track",
        lambda _q: ("spotify:track:2M9ULmQwTaTGmAdXaXpfz5", "Billionaire — Travie McCoy"),
    )
    r_auto_sp = try_fastpath_command("Play the song Bruno Mars Billionaire", cfg)
    assert r_auto_sp is not None and r_auto_sp.tool_name == "play_music"
    assert "Playing 'Billionaire — Travie McCoy' on Spotify." in r_auto_sp.response

    # 3. Generic "Play music" still routes to control_media (not play_music)
    monkeypatch.setattr(desktop, "control_media", lambda act: f"media:{act}")
    r_med = try_fastpath_command("Play music", cfg)
    assert r_med is not None and r_med.tool_name == "control_media" and r_med.response == "media:play"

    # 4. Open folder in specific app ("Open my-jarvis in VS Code", "Open terminal in Downloads")
    fake_home = tmp_path / "home"
    dl = fake_home / "Downloads"
    dl.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    r_open_in = try_fastpath_command("Open Downloads in VS Code", cfg)
    assert r_open_in is not None and r_open_in.tool_name == "open_in_app"
    assert launched[-1] == ["/usr/bin/code", str(dl.resolve())]

    r_term = try_fastpath_command("Open a terminal in Downloads", cfg)
    assert r_term is not None and r_term.tool_name == "open_in_app"
    assert launched[-1] == ["/usr/bin/konsole", "--workdir", str(dl.resolve())]

    # 5. Browser search ("Search GitHub for openjarvis")
    r_search = try_fastpath_command("Search GitHub for openjarvis", cfg)
    assert r_search is not None and r_search.tool_name == "search_in_browser"
    assert "github.com/search?q=openjarvis" in launched[-1][-1]

    # 6. Brightness via KDE PowerDevil qdbus6
    qdbus_calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw):
        qdbus_calls.append(cmd)
        if cmd[-1] == "brightness":
            return 0, "3000", ""
        if cmd[-1] == "brightnessMax":
            return 0, "10000", ""
        return 0, "", ""

    monkeypatch.setattr(desktop, "_run_cmd", fake_run)
    r_bright = try_fastpath_command("Set brightness to 70%", cfg)
    assert r_bright is not None and r_bright.tool_name == "control_brightness"
    assert "70%" in r_bright.response
    assert any(cmd[-2:] == ["setBrightness", "7000"] for cmd in qdbus_calls)

    # 7. Now playing, screenshot, and lock screen fast-path routing
    monkeypatch.setattr(desktop, "get_now_playing", lambda: "Playing on spotify: Billionaire — Bruno Mars")
    r_np = try_fastpath_command("What song is playing?", cfg)
    assert r_np is not None and "Billionaire" in r_np.response

    monkeypatch.setattr(desktop, "take_screenshot", lambda: "Screenshot saved to /tmp/s.png.")
    r_ss = try_fastpath_command("Take a screenshot", cfg)
    assert r_ss is not None and r_ss.tool_name == "take_screenshot"

    monkeypatch.setattr(desktop, "lock_screen", lambda: "Screen locked.")
    r_lk = try_fastpath_command("Lock my laptop", cfg)
    assert r_lk is not None and r_lk.tool_name == "lock_screen"


def test_respectful_persona_and_fastpath_polishing() -> None:
    from myjarvis.agents.assistant import build_persona_instructions
    from myjarvis.tools.fastpath import polish_fastpath_reply

    cfg = JarvisConfig()
    voice_prompt = build_persona_instructions(cfg, voice_mode=True, has_tools=False)
    assert "respect" in voice_prompt.lower()
    assert "sir" in voice_prompt.lower()

    assert polish_fastpath_reply("play_music", "Playing 'Billionaire' on Spotify.", cfg).startswith(
        "Right away, sir."
    )
    assert polish_fastpath_reply("control_volume", "Volume set to 50%.", cfg).startswith(
        "Certainly, sir."
    )
    assert polish_fastpath_reply("open_application", "Could not find app.", cfg).startswith(
        "My apologies, sir."
    )
    assert polish_fastpath_reply("get_system_status", "Battery: 98%", cfg).startswith(
        "Here you are, sir:"
    )

    cfg.agent.user_title = ""
    assert polish_fastpath_reply("control_volume", "Volume set to 50%.", cfg) == (
        "Certainly. Volume set to 50%."
    )
    cfg.agent.persona_tone = "concise"
    assert polish_fastpath_reply("control_volume", "Volume set to 50%.", cfg) == "Volume set to 50%."


def test_gnome_clocks_alarm_and_timer_tools_and_fastpath(monkeypatch) -> None:
    cfg = JarvisConfig()

    # 1. GVariant round-trip parsing & serialization
    sample_raw = (
        "[{'name': <'6:30 AM Alarm'>, 'id': <'abc123'>, 'hour': <6>, 'minute': <30>, "
        "'days': <@ai []>, 'snooze_minutes': <10>, 'ring_minutes': <5>, "
        "'sound_uri': <'resource:///org/gnome/clocks/sounds/alarms/beep-beep.oga'>}]"
    )
    parsed = desktop._parse_gnome_clocks_alarms(sample_raw)
    assert len(parsed) == 1
    assert parsed[0]["hour"] == 6 and parsed[0]["minute"] == 30 and parsed[0]["days"] == []

    # 2. Fake gsettings store so we never touch real user alarms in unit tests
    store = {"alarms": sample_raw}
    reloaded: list[bool] = []
    systemd_cmds: list[list[str]] = []

    monkeypatch.setattr(
        desktop.shutil,
        "which",
        lambda cmd: f"/usr/bin/{cmd}" if cmd in {"gsettings", "systemd-run", "notify-send", "pw-play"} else None,
    )
    monkeypatch.setattr(desktop, "_reload_gnome_clocks_service", lambda: reloaded.append(True))

    def fake_run(cmd: list[str], **_kw):
        if cmd[:3] == ["gsettings", "get", "org.gnome.clocks"]:
            return 0, store["alarms"], ""
        if cmd[:3] == ["gsettings", "set", "org.gnome.clocks"]:
            store["alarms"] = cmd[4]
            return 0, "", ""
        if cmd[0].endswith("systemd-run"):
            systemd_cmds.append(cmd)
            return 0, "", ""
        return 0, "", ""

    monkeypatch.setattr(desktop, "_run_cmd", fake_run)

    # Set alarm via natural spoken phrasing ("Hey, can you set an alarm for 2:00 a.m. tomorrow?")
    r_set = try_fastpath_command("Hey, can you set an alarm for 2:00 a.m. tomorrow?", cfg)
    assert r_set is not None and r_set.tool_name == "set_alarm"
    assert "2:00 AM" in r_set.response
    assert reloaded == [True]

    # List alarms shows both 6:30 AM and newly added 2:00 AM
    r_list = try_fastpath_command("Show my alarms", cfg)
    assert r_list is not None and r_list.tool_name == "list_alarms"
    assert "2:00 AM" in r_list.response and "6:30 AM" in r_list.response

    # Delete the 2:00 AM alarm cleanly while preserving 6:30 AM
    r_del = try_fastpath_command("Delete my 2:00 a.m. alarm", cfg)
    assert r_del is not None and r_del.tool_name == "delete_alarm"
    assert "2:00 AM" in r_del.response
    remaining = desktop._parse_gnome_clocks_alarms(store["alarms"])
    assert len(remaining) == 1 and remaining[0]["hour"] == 6

    # Countdown timer / reminder via systemd-run
    r_timer = try_fastpath_command("Remind me in 5 minutes to stretch", cfg)
    assert r_timer is not None and r_timer.tool_name == "set_timer"
    assert "5m" in r_timer.response and "stretch" in r_timer.response
    assert any("--on-active=300s" in arg for arg in systemd_cmds[-1])

    # Volume regression from trace #44: "Please raise the device volume to 80%."
    monkeypatch.setattr(desktop, "control_volume", lambda act, level=None: f"vol:{act}:{level}")
    r_vol = try_fastpath_command("Please raise the device volume to 80%.", cfg)
    assert r_vol is not None and r_vol.tool_name == "control_volume" and r_vol.response == "vol:set:80"

    # Multi-action regression from trace #50 MUST bypass fast-path so Gemini chains delete + set
    assert try_fastpath_command("Remove those and set an alarm for 1:45 a.m.", cfg) is None
    assert try_fastpath_command("Delete those alarms", cfg) is None

    # delete_alarm("all") clears all alarms cleanly
    r_clear = desktop.delete_alarm("all")
    assert "Removed all 1 alarm(s)" in r_clear
    assert desktop._parse_gnome_clocks_alarms(store["alarms"]) == []

    # Exact current time & relative time fast-path ("What time is it?", "3 hours from now", relative alarm)
    from datetime import datetime, timezone

    r_time = try_fastpath_command("Hey Jarvis, what time is it?", cfg)
    assert r_time is not None and r_time.tool_name == "get_current_time"
    assert "It is currently " in r_time.response and "UTC" in r_time.response

    r_rel_time = try_fastpath_command("What time will it be 3 hours from now?", cfg)
    assert r_rel_time is not None and r_rel_time.tool_name == "get_current_time"
    assert "3 hours from now is " in r_rel_time.response

    fixed_now = datetime(2026, 12, 22, 8, 0, tzinfo=timezone.utc)
    assert desktop.parse_spoken_time("3 hours from now", now=fixed_now) == (11, 0)
    assert desktop.parse_spoken_time("in 45 minutes", now=fixed_now) == (8, 45)

    r_rel_alarm = try_fastpath_command("Set an alarm 3 hours from now", cfg)
    assert r_rel_alarm is not None and r_rel_alarm.tool_name == "set_alarm"
    assert "in your Clock app." in r_rel_alarm.response

    # Instant safe math & top-processes fast-path
    r_pct = try_fastpath_command("What is 15% of 2400?", cfg)
    assert r_pct is not None and r_pct.tool_name == "calculate" and "360" in r_pct.response

    r_mul = try_fastpath_command("What's 48 times 12?", cfg)
    assert r_mul is not None and r_mul.tool_name == "calculate" and "576" in r_mul.response

    monkeypatch.setattr(desktop, "get_top_processes", lambda limit=5: f"Top memory-using processes (limit={limit})")
    r_procs = try_fastpath_command("What's slowing down my laptop?", cfg)
    assert r_procs is not None and r_procs.tool_name == "get_top_processes"
    assert "Top memory-using processes" in r_procs.response





