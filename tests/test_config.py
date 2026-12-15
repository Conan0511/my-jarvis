"""Tests for configuration loading and environment overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from myjarvis.core.config import load_config


def test_load_config_from_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """
[local]
base_url = "http://127.0.0.1:11434/v1"
model = "llama3.2:3b"

[cloud]
enabled = true
model = "gpt-4o"
api_key_env = "TEST_JARVIS_CLOUD_KEY"

[tools]
allowed_paths = [".", "notes"]
confirm_shell = false
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_JARVIS_CLOUD_KEY", "sk-test-123")

    cfg = load_config(cfg_file)
    assert cfg.local.model == "llama3.2:3b"
    assert cfg.local.base_url == "http://127.0.0.1:11434/v1"
    assert cfg.cloud.enabled is True
    assert cfg.cloud.api_key == "sk-test-123"
    assert cfg.tools.confirm_shell is False

    allowed = cfg.resolved_allowed_paths()
    assert tmp_path.resolve() in allowed
    assert (tmp_path / "notes").resolve() in allowed


def test_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[local]\nmodel = "qwen2.5:3b"\n', encoding="utf-8")

    monkeypatch.setenv("MYJARVIS_LOCAL_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("MYJARVIS_CLOUD_ENABLED", "true")

    cfg = load_config(cfg_file)
    assert cfg.local.model == "qwen2.5:7b"
    assert cfg.cloud.enabled is True


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.toml")
