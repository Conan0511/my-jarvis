# MyJarvis

A **local-first personal AI agent** built with **Python 3.12+** and **PydanticAI**—inspired by OpenJarvis.

## Features (Phase 1)

- **Local-First Model Router:** Defaults to Ollama (via its OpenAI-compatible API) with optional cloud escalation (`--cloud` or auto-escalation on very long prompts).
- **PydanticAI Agent Loop:** Typed dependency injection, structured tool calling, and multi-turn streaming chat.
- **Safe Local Tools:**
  - Scoped filesystem operations (`list_directory`, `read_file`, `write_file`) restricted to configured `allowed_paths`.
  - Guarded shell runner (`run_shell`) with destructive-command blocking, timeout enforcement, and interactive confirmation.
  - Web search (DuckDuckGo HTML, no API key needed) and safe public webpage fetching.
- **CLI Interface:** `jarvis chat`, `jarvis ask`, `jarvis doctor`, and `jarvis show-config`.

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Install Ollama & pull a local model

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b
```

*(Note: `qwen2.5:3b` is chosen as a fast CPU-friendly default that supports tool calling and fits comfortably in 15 GB RAM. If you add a GPU later, you can switch `model` in `config.toml` to a larger model like `qwen2.5:7b` or `qwen3:8b`.)*

### 3. Check your environment

```bash
jarvis doctor
```

## Usage

```bash
# Single-shot question
jarvis ask "List the files in this project and summarize pyproject.toml"

# Interactive multi-turn chat
jarvis chat

# Force cloud fallback (requires cloud.enabled = true & MYJARVIS_CLOUD_API_KEY)
jarvis ask --cloud "Design a detailed SQLite vector schema for personal notes"

# Inspect active configuration
jarvis show-config
```

## Roadmap

- [x] **Phase 1:** Core local agent, hybrid router, safe tools, CLI (`chat`, `ask`, `doctor`)
- [ ] **Phase 2:** SQLite session persistence, trace logging, and `sqlite-vec` local RAG
- [ ] **Phase 3:** Markdown skills catalog (`skills/*.md`) and MCP connectors
- [ ] **Phase 4:** FastAPI server, Vite + React web UI, and scheduled briefings (`morning_digest`)
- [ ] **Phase 5:** Efficiency benchmarking and DSPy self-optimization from local traces
