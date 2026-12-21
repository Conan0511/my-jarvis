"""Configuration loading for MyJarvis (TOML + environment overrides)."""

from __future__ import annotations

import os
import re
import stat
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

SECRETS_ENV_PATH = Path.home() / ".myjarvis" / "secrets.env"

CLOUD_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
        "signup_url": "https://console.groq.com/keys",
        "note": "Free tier, ultra-fast (~0.4s replies), strong tool calling",
    },
    "gemini": {
        "name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.5-flash-lite",
        "api_key_env": "GEMINI_API_KEY",
        "signup_url": "https://aistudio.google.com/apikey",
        "note": "Free tier, very smart reasoning, coding & voice typo recovery",
    },
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "api_key_env": "OPENROUTER_API_KEY",
        "signup_url": "https://openrouter.ai/keys",
        "note": "Gateway to many free and frontier models",
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "signup_url": "https://platform.openai.com/api-keys",
        "note": "Paid API, reliable general-purpose assistant",
    },
}


class LocalModelConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:3b"
    api_key: str = "ollama"
    keep_alive: str = "30m"
    max_tokens: int = Field(default=384, ge=32, le=8192)


class CloudModelConfig(BaseModel):
    enabled: bool = False
    provider: str = "custom"  # "groq" | "gemini" | "openrouter" | "openai" | "custom"
    mode: str = "smart"  # "always" | "smart" | "long-only"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key_env: str = "MYJARVIS_CLOUD_API_KEY"
    max_tokens: int = Field(default=1024, ge=64, le=16384)
    fallback_to_local: bool = True

    @property
    def api_key(self) -> str | None:
        for env_name in (self.api_key_env, "MYJARVIS_CLOUD_API_KEY"):
            value = os.getenv(env_name)
            if value and value.strip():
                return value.strip()
        return None


class AgentConfig(BaseModel):
    name: str = "Jarvis"
    persona_tone: str = "respectful"  # "respectful" | "warm" | "concise"
    user_title: str = "sir"
    max_tool_steps: int = Field(default=8, ge=1, le=50)
    cloud_escalation_chars: int = Field(default=6000, ge=100)
    tool_mode: str = "auto"  # "auto" | "all" | "none"
    max_history_messages: int = Field(default=6, ge=0, le=100)


class ToolsConfig(BaseModel):
    allowed_paths: list[str] = Field(
        default_factory=lambda: [".", "~/Documents", "~/Downloads", "~/Desktop"]
    )
    confirm_shell: bool = True
    shell_timeout_seconds: int = Field(default=20, ge=1, le=300)
    allow_web_fetch: bool = True
    allow_desktop_control: bool = True
    fastpath_enabled: bool = True
    tool_max_tokens: int = Field(default=512, ge=128, le=4096)


class StorageConfig(BaseModel):
    db_path: str = "~/.myjarvis/jarvis.db"

    def resolved_db_path(self, base_dir: Path | None = None) -> Path:
        p = Path(self.db_path).expanduser()
        if not p.is_absolute():
            p = (base_dir or Path.cwd()) / p
        return p.resolve()


class RAGConfig(BaseModel):
    embedding_model: str = "nomic-embed-text"
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    top_k: int = Field(default=5, ge=1, le=50)


class SkillsConfig(BaseModel):
    directories: list[str] = Field(default_factory=lambda: ["skills", "~/.myjarvis/skills"])

    def resolved_directories(self, base_dir: Path | None = None) -> list[Path]:
        root = base_dir or Path.cwd()
        resolved: list[Path] = []
        for raw in self.directories:
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = root / p
            resolved.append(p.resolve())
        return resolved


class MCPServerConfig(BaseModel):
    name: str
    transport: str = "stdio"  # "stdio" | "streamable-http" | "sse"
    enabled: bool = True
    # stdio fields
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    # http/sse fields
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    tool_prefix: str | None = None
    timeout: float = Field(default=15.0, ge=1.0, le=300.0)


class MCPConfig(BaseModel):
    servers: list[MCPServerConfig] = Field(default_factory=list)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)


class ScheduledJobConfig(BaseModel):
    name: str
    cron: str
    prompt: str
    skill: str | None = None
    enabled: bool = True


class SchedulerConfig(BaseModel):
    enabled: bool = True
    morning_digest_cron: str = "0 8 * * *"
    digest_topics: list[str] = Field(default_factory=lambda: ["priorities", "todo", "goals"])
    jobs: list[ScheduledJobConfig] = Field(default_factory=list)


class EvalsConfig(BaseModel):
    estimated_watts: float = Field(default=15.0, gt=0.0, le=1000.0)
    cloud_input_cost_per_1m: float = Field(default=0.15, ge=0.0)
    cloud_output_cost_per_1m: float = Field(default=0.60, ge=0.0)
    learned_instructions_path: str = "~/.myjarvis/learned_instructions.md"

    def resolved_learned_instructions_path(self, base_dir: Path | None = None) -> Path:
        p = Path(self.learned_instructions_path).expanduser()
        if not p.is_absolute():
            p = (base_dir or Path.cwd()) / p
        return p.resolve()


class VoiceConfig(BaseModel):
    default_mode: str = "hold"  # "wake" (hands-free Hey Jarvis) | "hold" (walkie-talkie) | "ptt"
    hold_key: str = "space"
    wake_word: str = "hey_jarvis"
    wake_threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    # "auto" prefers fast 1B-1.5B local models (e.g. qwen2.5:1.5b) if installed in Ollama
    llm_model: str = "auto"
    # "auto" uses Gemini/Groq cloud STT when configured (with offline Whisper fallback), or "local"
    stt_backend: str = "auto"
    gemini_stt_model: str = "gemini-transcribe-1"
    whisper_model: str = "base.en"
    whisper_compute_type: str = "int8"
    whisper_language: str = "en"
    whisper_beam_size: int = Field(default=3, ge=1, le=5)
    tts_backend: str = "auto"  # "auto" (natural Edge neural + offline Piper fallback) | "edge" | "piper"
    edge_voice: str = "en-GB-RyanNeural"
    piper_voice: str = "en_GB-alan-medium"
    voices_dir: str = "~/.myjarvis/voices"
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    silence_threshold: float = Field(default=0.015, ge=0.001, le=0.5)
    silence_duration_seconds: float = Field(default=2.0, ge=0.3, le=10.0)
    wake_silence_duration_seconds: float = Field(default=1.0, ge=0.3, le=10.0)
    wake_max_record_seconds: float = Field(default=8.0, ge=2.0, le=30.0)
    follow_up_window_seconds: float = Field(default=6.0, ge=0.0, le=30.0)
    max_record_seconds: float = Field(default=15.0, ge=2.0, le=120.0)
    max_tokens: int = Field(default=96, ge=32, le=2048)
    num_ctx: int = Field(default=1024, ge=512, le=8192)
    stream_tts: bool = True
    preload_models: bool = True
    speak_replies: bool = True

    def resolved_voices_dir(self) -> Path:
        return Path(self.voices_dir).expanduser().resolve()


class JarvisConfig(BaseModel):
    local: LocalModelConfig = Field(default_factory=LocalModelConfig)
    cloud: CloudModelConfig = Field(default_factory=CloudModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    evals: EvalsConfig = Field(default_factory=EvalsConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    config_path: Path | None = Field(default=None, exclude=True)

    def resolved_allowed_paths(self, base_dir: Path | None = None) -> list[Path]:
        """Resolve allowed filesystem roots relative to the config file or cwd."""
        root = base_dir or (self.config_path.parent if self.config_path else Path.cwd())
        resolved: list[Path] = []
        for raw in self.tools.allowed_paths:
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = root / p
            resolved.append(p.resolve())
        return resolved


def discover_config_path(explicit_path: Path | None = None) -> Path | None:
    """Locate config.toml from an explicit path, cwd, or ~/.myjarvis/config.toml."""
    if explicit_path is not None:
        return explicit_path.expanduser().resolve()

    env_path = os.getenv("MYJARVIS_CONFIG")
    if env_path:
        return Path(env_path).expanduser().resolve()

    candidates = [
        Path.cwd() / "config.toml",
        Path.home() / ".myjarvis" / "config.toml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_secrets_env(secrets_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from ~/.myjarvis/secrets.env into os.environ (without overwriting)."""
    if secrets_path is None and os.getenv("PYTEST_CURRENT_TEST"):
        return {}
    path = (secrets_path or SECRETS_ENV_PATH).expanduser()
    if not path.is_file():
        return {}

    loaded: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("\"'")
            if key and val:
                loaded[key] = val
                os.environ.setdefault(key, val)
    except OSError:
        return {}
    return loaded


def save_secret_env(key: str, value: str, secrets_path: Path | None = None) -> Path:
    """Persist an API key safely to ~/.myjarvis/secrets.env with chmod 600."""
    path = (secrets_path or SECRETS_ENV_PATH).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    entries: dict[str, str] = {}
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip():
                entries[k.strip()] = v.strip().strip("\"'")

    entries[key.strip()] = value.strip()
    lines = ["# MyJarvis local secrets (chmod 600 — never commit to git)"]
    for k, v in sorted(entries.items()):
        safe_v = v.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'{k}="{safe_v}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.environ[key.strip()] = value.strip()
    return path


def update_cloud_config_toml(
    config_path: Path,
    *,
    enabled: bool,
    provider: str,
    mode: str,
    base_url: str,
    model: str,
    api_key_env: str,
    max_tokens: int = 1024,
    fallback_to_local: bool = True,
) -> Path:
    """Safely update (or append) the [cloud] section in config.toml."""
    def _q(val: str) -> str:
        return '"' + val.replace("\\", "\\\\").replace('"', '\\"') + '"'

    block = (
        "[cloud]\n"
        f"enabled = {'true' if enabled else 'false'}\n"
        f"provider = {_q(provider)}\n"
        f"mode = {_q(mode)}\n"
        f"base_url = {_q(base_url)}\n"
        f"model = {_q(model)}\n"
        f"api_key_env = {_q(api_key_env)}\n"
        f"max_tokens = {int(max_tokens)}\n"
        f"fallback_to_local = {'true' if fallback_to_local else 'false'}\n"
    )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.is_file():
        config_path.write_text(block, encoding="utf-8")
        return config_path

    content = config_path.read_text(encoding="utf-8")
    pattern = re.compile(r"(?ms)^\[cloud\]\s*\n.*?(?=^\[|\Z)")
    if pattern.search(content):
        updated = pattern.sub(block + "\n", content, count=1)
    else:
        sep = "\n\n" if content and not content.endswith("\n\n") else ""
        updated = content.rstrip() + sep + block
    config_path.write_text(updated, encoding="utf-8")
    return config_path


def load_config(config_path: Path | None = None) -> JarvisConfig:
    """Load JarvisConfig from TOML (if found) and apply environment overrides."""
    load_secrets_env()
    found = discover_config_path(config_path)
    data: dict = {}

    if found is not None and found.is_file():
        with found.open("rb") as fh:
            data = tomllib.load(fh)
    elif config_path is not None:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = JarvisConfig.model_validate(data)
    cfg.config_path = found

    # Environment variable overrides
    if model := os.getenv("MYJARVIS_LOCAL_MODEL"):
        cfg.local.model = model
    if base_url := os.getenv("MYJARVIS_LOCAL_BASE_URL"):
        cfg.local.base_url = base_url
    if cloud_enabled := os.getenv("MYJARVIS_CLOUD_ENABLED"):
        cfg.cloud.enabled = cloud_enabled.lower() in {"1", "true", "yes", "on"}
    if cloud_provider := os.getenv("MYJARVIS_CLOUD_PROVIDER"):
        cfg.cloud.provider = cloud_provider
    if cloud_mode := os.getenv("MYJARVIS_CLOUD_MODE"):
        cfg.cloud.mode = cloud_mode
    if cloud_model := os.getenv("MYJARVIS_CLOUD_MODEL"):
        cfg.cloud.model = cloud_model
    if cloud_url := os.getenv("MYJARVIS_CLOUD_BASE_URL"):
        cfg.cloud.base_url = cloud_url
    if db_path := os.getenv("MYJARVIS_DB_PATH"):
        cfg.storage.db_path = db_path
    if embed_model := os.getenv("MYJARVIS_EMBEDDING_MODEL"):
        cfg.rag.embedding_model = embed_model

    return cfg
