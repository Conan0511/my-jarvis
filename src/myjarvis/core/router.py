"""Local-first model router with optional cloud fallback and Ollama health check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from myjarvis.core.config import JarvisConfig

RouteTarget = Literal["local", "cloud"]


@dataclass(slots=True)
class RouteDecision:
    target: RouteTarget
    model_name: str
    base_url: str
    reason: str
    model: OpenAIChatModel


@dataclass(slots=True)
class LocalHealthStatus:
    reachable: bool
    base_url: str
    configured_model: str
    available_models: list[str]
    model_installed: bool
    error: str | None = None


class ModelRouter:
    """Routes prompts locally by default, escalating to cloud only when requested or configured."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config

    def build_local_model(
        self,
        model_override: str | None = None,
        *,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
    ) -> OpenAIChatModel:
        model_name = model_override or self.config.local.model
        provider = OpenAIProvider(
            base_url=self.config.local.base_url,
            api_key=self.config.local.api_key or "ollama",
        )
        token_cap = max_tokens if max_tokens is not None else self.config.local.max_tokens
        settings_kwargs: dict = {"max_tokens": token_cap}
        if num_ctx is not None:
            settings_kwargs["extra_body"] = {"options": {"num_ctx": num_ctx}}
        settings = OpenAIChatModelSettings(**settings_kwargs)
        return OpenAIChatModel(model_name, provider=provider, settings=settings)

    def build_cloud_model(
        self,
        model_override: str | None = None,
        *,
        max_tokens: int | None = None,
    ) -> OpenAIChatModel:
        api_key = self.config.cloud.api_key
        if not api_key:
            raise RuntimeError(
                f"Cloud API key is missing. Export {self.config.cloud.api_key_env} "
                "or run locally without --cloud."
            )
        model_name = model_override or self.config.cloud.model
        provider = OpenAIProvider(
            base_url=self.config.cloud.base_url,
            api_key=api_key,
        )
        settings = OpenAIChatModelSettings(max_tokens=max_tokens) if max_tokens else None
        return OpenAIChatModel(model_name, provider=provider, settings=settings)

    def decide(
        self,
        prompt: str,
        *,
        force_cloud: bool = False,
        force_local: bool = False,
        model_override: str | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
    ) -> RouteDecision:
        if force_cloud and force_local:
            raise ValueError("Cannot specify both force_cloud and force_local.")

        if force_cloud:
            if not self.config.cloud.enabled and not self.config.cloud.api_key:
                raise RuntimeError(
                    "Cloud fallback is disabled and no API key is set. "
                    f"Set [cloud] enabled = true in config.toml and export "
                    f"{self.config.cloud.api_key_env}."
                )
            model = self.build_cloud_model(model_override, max_tokens=max_tokens)
            return RouteDecision(
                target="cloud",
                model_name=model_override or self.config.cloud.model,
                base_url=self.config.cloud.base_url,
                reason="explicit --cloud flag",
                model=model,
            )

        if (
            not force_local
            and self.config.cloud.enabled
            and self.config.cloud.api_key
            and len(prompt) >= self.config.agent.cloud_escalation_chars
        ):
            model = self.build_cloud_model(model_override, max_tokens=max_tokens)
            return RouteDecision(
                target="cloud",
                model_name=model_override or self.config.cloud.model,
                base_url=self.config.cloud.base_url,
                reason=(
                    f"auto-escalated (prompt length {len(prompt)} >= "
                    f"{self.config.agent.cloud_escalation_chars})"
                ),
                model=model,
            )

        model = self.build_local_model(
            model_override, max_tokens=max_tokens, num_ctx=num_ctx
        )
        return RouteDecision(
            target="local",
            model_name=model_override or self.config.local.model,
            base_url=self.config.local.base_url,
            reason="local-first default",
            model=model,
        )

    FAST_VOICE_MODEL_CANDIDATES: tuple[str, ...] = (
        "qwen2.5:1.5b",
        "llama3.2:1b",
        "qwen3:1.7b",
        "gemma3:1b",
        "qwen2.5:0.5b",
        "gemma2:2b",
    )

    async def resolve_voice_model_name(self, explicit_override: str | None = None) -> str:
        """Pick the fastest available local LLM for voice turns when voice.llm_model='auto'."""
        if explicit_override:
            return explicit_override
        configured = self.config.voice.llm_model.strip()
        if configured and configured.lower() != "auto":
            return configured

        status = await self.check_local_health(timeout=2.0)
        if status.reachable and status.available_models:
            installed_set = set(status.available_models)
            for candidate in self.FAST_VOICE_MODEL_CANDIDATES:
                if candidate in installed_set:
                    return candidate
        return self.config.local.model

    async def warmup_local_model(
        self,
        model_override: str | None = None,
        timeout: float = 60.0,
    ) -> bool:
        """Load the local Ollama model into RAM and keep it warm to prevent cold reloads."""
        base = self.config.local.base_url.rstrip("/")
        ollama_root = base[:-3] if base.endswith("/v1") else base
        model_name = model_override or self.config.local.model
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    f"{ollama_root}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": "",
                        "keep_alive": self.config.local.keep_alive,
                        "stream": False,
                    },
                )
                return resp.status_code == 200
        except Exception:
            return False

    async def check_local_health(self, timeout: float = 3.0) -> LocalHealthStatus:
        """Check whether the local OpenAI-compatible/Ollama server is reachable."""
        base = self.config.local.base_url.rstrip("/")
        models_url = f"{base}/models"
        configured = self.config.local.model

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(models_url)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            return LocalHealthStatus(
                reachable=False,
                base_url=self.config.local.base_url,
                configured_model=configured,
                available_models=[],
                model_installed=False,
                error=str(exc),
            )

        raw_models = payload.get("data", []) if isinstance(payload, dict) else []
        available = [m["id"] for m in raw_models if isinstance(m, dict) and "id" in m]

        # Ollama may list "qwen2.5:3b" or "llama3.2:latest"
        installed = any(
            m == configured or m.split(":")[0] == configured.split(":")[0] and ":" not in configured
            for m in available
        )
        return LocalHealthStatus(
            reachable=True,
            base_url=self.config.local.base_url,
            configured_model=configured,
            available_models=available,
            model_installed=installed,
        )
