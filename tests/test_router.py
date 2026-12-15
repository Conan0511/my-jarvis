"""Tests for local-first model routing and cloud escalation."""

from __future__ import annotations

import pytest

from myjarvis.core.config import CloudModelConfig, JarvisConfig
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
