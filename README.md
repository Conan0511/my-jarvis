# MyJarvis

A **local-first personal AI agent** built with **Python 3.12+** and **PydanticAI**—inspired by OpenJarvis.

## Features

### Phase 1 — Core Local Agent & Safe Tools
- **Local-First Model Router:** Defaults to Ollama (via its OpenAI-compatible API) with optional cloud escalation (`--cloud` or auto-escalation on very long prompts).
- **PydanticAI Agent Loop:** Typed dependency injection, structured tool calling, and multi-turn streaming chat.
- **Safe Local Tools:** Scoped filesystem tools, guarded shell execution with confirmation, keyless DuckDuckGo web search, and SSRF-guarded webpage fetching.

### Phase 2 — Persistent Memory, Local RAG & Execution Traces
- **Single-File SQLite Storage (`~/.myjarvis/jarvis.db`):** Stores chat sessions, long-term personal memories, execution traces, and `sqlite-vec` vector embeddings in one portable database.
- **Persistent Sessions:** `jarvis chat --session work` restores and saves full multi-turn PydanticAI history across runs.
- **Long-Term Memory:** Save durable preferences/facts (`jarvis memory add`, `/remember`, or via the agent's `remember_fact` tool) and inject them automatically into every prompt.
- **Local Document RAG (`sqlite-vec`):** Incrementally index local notes/code (`jarvis index ./notes`) using local Ollama embeddings (`nomic-embed-text`) and query with citations via `jarvis search` or the agent's `search_knowledge_base` tool.
- **Execution Trace Logging:** Automatically records route target, model, tool calls, latency, tokens, and user ratings (`jarvis traces`, `/rate +1|-1`) to power future benchmarking and DSPy optimization.

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Install Ollama & pull local models

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 3. Check your environment

```bash
jarvis doctor
```

## Usage

```bash
# Single-shot question (optionally tied to a session)
jarvis ask "List the files in this project and summarize pyproject.toml"
jarvis ask --session project "What did we just discuss?"

# Interactive persistent chat
jarvis chat --session default

# Long-term memory
jarvis memory add "I prefer concise Python code with type hints" --category coding
jarvis memory list

# Local document RAG
jarvis index ./README.md
jarvis search "How does local RAG work?"

# Telemetry & traces
jarvis traces
jarvis sessions list
```

## Roadmap

- [x] **Phase 1:** Core local agent, hybrid router, safe tools, CLI (`chat`, `ask`, `doctor`)
- [x] **Phase 2:** SQLite session persistence, long-term memory, trace logging, and `sqlite-vec` local RAG
- [ ] **Phase 3:** Markdown skills catalog (`skills/*.md`) and MCP connectors
- [ ] **Phase 4:** FastAPI server, Vite + React web UI, and scheduled briefings (`morning_digest`)
- [ ] **Phase 5:** Efficiency benchmarking and DSPy self-optimization from local traces
