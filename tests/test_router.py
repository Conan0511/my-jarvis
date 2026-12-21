"""Tests for local-first model routing and cloud escalation."""

from __future__ import annotations

from pathlib import Path

import pytest

from myjarvis.core.config import (
    CloudModelConfig,
    JarvisConfig,
    load_config,
    load_secrets_env,
    save_secret_env,
    update_cloud_config_toml,
)
from myjarvis.core.router import ModelRouter


def test_router_defaults_to_local() -> None:
    cfg = JarvisConfig()
    router = ModelRouter(cfg)
    decision = router.decide("What files are in my folder?")

    assert decision.target == "local"
    assert decision.model_name == cfg.local.model
    assert decision.reason == "local-first default"


def test_router_escalates_long_prompt_when_cloud_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYJARVIS_CLOUD_API_KEY", "sk-dummy-key")
    cfg = JarvisConfig(
        cloud=CloudModelConfig(enabled=True, model="gpt-4o-mini"),
    )
    cfg.agent.cloud_escalation_chars = 100
    router = ModelRouter(cfg)

    decision = router.decide("x" * 150)
    assert decision.target == "cloud"
    assert decision.model_name == "gpt-4o-mini"

    forced_local = router.decide("x" * 150, force_local=True)
    assert forced_local.target == "local"


def test_router_force_cloud_without_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MYJARVIS_CLOUD_API_KEY", raising=False)
    cfg = JarvisConfig()
    router = ModelRouter(cfg)

    with pytest.raises(RuntimeError, match="Cloud"):
        router.decide("hello", force_cloud=True)


def test_router_cloud_modes_and_voice_local_model_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-dummy-test-key")
    cfg = JarvisConfig(
        cloud=CloudModelConfig(
            enabled=True,
            provider="gemini",
            mode="smart",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            model="gemini-2.5-flash",
            api_key_env="GEMINI_API_KEY",
        )
    )
    router = ModelRouter(cfg)

    # Smart mode keeps simple casual chat local (using voice_local_model)
    simple = router.decide("hello there", voice_local_model="qwen2.5:1.5b")
    assert simple.target == "local"
    assert simple.model_name == "qwen2.5:1.5b"

    # Smart mode escalates coding/reasoning tasks to cloud WITHOUT leaking voice_local_model!
    complex_turn = router.decide(
        "Write a Python script to organize my Downloads folder",
        voice_local_model="qwen2.5:1.5b",
    )
    assert complex_turn.target == "cloud"
    assert complex_turn.model_name == "gemini-2.5-flash"

    # Always mode routes all non-fastpath turns to cloud (unless force_local=True)
    cfg.cloud.mode = "always"
    always_turn = router.decide("hello there", voice_local_model="qwen2.5:1.5b")
    assert always_turn.target == "cloud"
    assert always_turn.model_name == "gemini-2.5-flash"

    local_override = router.decide(
        "hello there", force_local=True, voice_local_model="qwen2.5:1.5b"
    )
    assert local_override.target == "local"
    assert local_override.model_name == "qwen2.5:1.5b"


def test_secrets_env_and_update_cloud_config_toml_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    secrets_file = tmp_path / "secrets.env"
    save_secret_env("GROQ_API_KEY", "gsk_test_1234567890", secrets_path=secrets_file)
    assert secrets_file.is_file()
    assert (secrets_file.stat().st_mode & 0o777) == 0o600

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    loaded = load_secrets_env(secrets_path=secrets_file)
    assert loaded["GROQ_API_KEY"] == "gsk_test_1234567890"

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[local]\nmodel = "qwen2.5:3b"\n\n[cloud]\nenabled = false\n\n[voice]\nhold_key = "space"\n',
        encoding="utf-8",
    )
    update_cloud_config_toml(
        cfg_file,
        enabled=True,
        provider="groq",
        mode="always",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
    )
    parsed = load_config(cfg_file)
    assert parsed.local.model == "qwen2.5:3b"
    assert parsed.voice.hold_key == "space"
    assert parsed.cloud.enabled is True
    assert parsed.cloud.provider == "groq"
    assert parsed.cloud.mode == "always"
    assert parsed.cloud.model == "llama-3.3-70b-versatile"
    assert parsed.cloud.api_key == "gsk_test_1234567890"
