# MyJarvis

A **local-first personal AI agent** built with **Python 3.12+**, **PydanticAI**, **FastAPI**, **React**, and **DSPy**—inspired by OpenJarvis.

## Features

### Phase 1 — Core Local Agent & Safe Tools
- **Local-First Model Router:** Defaults to Ollama (via its OpenAI-compatible API) with optional cloud escalation (`--cloud` or auto-escalation on very long prompts).
- **PydanticAI Agent Loop:** Typed dependency injection, structured tool calling, and multi-turn streaming chat.
- **Safe Local Tools:** Scoped filesystem tools, guarded shell execution with confirmation, keyless DuckDuckGo web search, and SSRF-guarded webpage fetching.

### Phase 2 — Persistent Memory, Local RAG & Execution Traces
- **Single-File SQLite Storage (`~/.myjarvis/jarvis.db`):** Stores chat sessions, long-term personal memories, execution traces, briefings, benchmarks, optimizations, and `sqlite-vec` vector embeddings.
- **Persistent Sessions & Long-Term Memory:** `jarvis chat --session work`, `jarvis memory add`, and automatic memory injection into every prompt.
- **Local Document RAG (`sqlite-vec`):** Incremental indexing (`jarvis index ./notes`) using local Ollama embeddings (`nomic-embed-text`) and citation-backed semantic search.
- **Execution Trace Logging:** Automatically records route target, model, tool calls, latency, tokens, and ratings (`jarvis traces`, `/rate +1|-1`).

### Phase 3 — Markdown Skills Catalog & MCP Connectors
- **Markdown Skills (`agentskills.io` style):** Discovers `<name>.md` and `<name>/SKILL.md` across `skills/` and `~/.myjarvis/skills/`, loads them on demand (`load_skill`), or pins them via `--skill <name>`. Ships with `code-reviewer`, `deep-research`, and `daily-planner`.
- **MCP Connectors (`MCPToolset`):** Plug-and-play `stdio`, `streamable-http`, and `sse` MCP servers via `[[mcp.servers]]` in `config.toml` (`jarvis mcp list`, `jarvis mcp check`).

### Phase 4 — FastAPI Server, Web GUI & Scheduled Morning Digest
- **FastAPI Backend (`jarvis serve`):** REST + Server-Sent Events (SSE) streaming chat, sessions, memory, RAG search/indexing, skills, traces, briefings, and evals APIs.
- **Bundled Vite + React + TypeScript Web UI (`jarvis gui`):** Local dark-mode dashboard served directly by FastAPI (zero Node runtime required after build).
- **Scheduled Briefings (`APScheduler` + `jarvis digest`):** Daily `morning_digest` cron job plus custom scheduled prompt jobs stored in SQLite.

### Phase 5 — Efficiency Benchmarking & Trace Self-Optimization
- **Intelligence-Per-Watt Benchmarking (`jarvis bench`):** Evaluates accuracy, latency, throughput (`tok/s`), energy in Joules (Intel RAPL → battery power → configurable TDP estimate), dollar cost, and **Score/Joule** against `benchmarks/core_tasks.json` (or any custom suite).
- **Local Self-Optimization (`jarvis optimize`):** Improves your learned system guidelines (`~/.myjarvis/learned_instructions.md`) or any Markdown skill (`--skill <name>`) from your rated local SQLite traces—supporting both the lightweight `builtin` trace-reflection policy and `dspy` (`BootstrapFewShot`), with unified diffs and automatic `.bak` backups.

## Setup

### 1. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,optimize]"
```

### 2. Build the Web UI (one-time)

```bash
cd web
npm install
npm run build
cd ..
```

### 3. Install Ollama & pull local models

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 4. Verify your environment

```bash
jarvis doctor
```

## Usage

```bash
# Launch the graphical Web UI + background scheduler
jarvis gui

# Run efficiency benchmarks & view history
jarvis bench --max-samples 4
jarvis bench --history

# Optimize system guidelines or a Markdown skill from local traces
jarvis optimize --target system --policy builtin        # dry-run diff preview
jarvis optimize --target system --policy builtin --apply
jarvis optimize --skill code-reviewer --policy dspy --apply

# Morning briefing, CLI chat, skills, RAG & traces
jarvis digest --fresh
jarvis chat --session default
jarvis ask --skill code-reviewer "Review src/myjarvis/core/router.py"
jarvis index ./README.md
jarvis traces
```

## Roadmap

- [x] **Phase 1:** Core local agent, hybrid router, safe tools, CLI (`chat`, `ask`, `doctor`)
- [x] **Phase 2:** SQLite session persistence, long-term memory, trace logging, and `sqlite-vec` local RAG
- [x] **Phase 3:** Markdown skills catalog (`skills/*.md`) and MCP connectors
- [x] **Phase 4:** FastAPI server, Vite + React web UI (`jarvis gui`), and scheduled briefings (`morning_digest`)
- [x] **Phase 5:** Efficiency benchmarking (`jarvis bench`) and local trace / DSPy self-optimization (`jarvis optimize`)
