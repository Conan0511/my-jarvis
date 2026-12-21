# MyJarvis

A **local-first personal AI agent** built with **Python 3.12+**, **PydanticAI**, **FastAPI**, **React**, **DSPy**, and **offline local voice**—inspired by OpenJarvis.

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
- **Scheduled Briefings (`APScheduler` + `jarvis digest`):** Daily `morning_digest` cron job plus custom scheduled prompt jobs stored in SQLite (with optional `--speak` TTS readout).

### Phase 5 — Efficiency Benchmarking & Trace Self-Optimization
- **Intelligence-Per-Watt Benchmarking (`jarvis bench`):** Evaluates accuracy, latency, throughput (`tok/s`), energy in Joules (Intel RAPL → battery power → configurable TDP estimate), dollar cost, and **Score/Joule**.
- **Local Self-Optimization (`jarvis optimize`):** Improves your learned system guidelines (`~/.myjarvis/learned_instructions.md`) or any Markdown skill (`--skill <name>`) from your rated local traces (`--policy builtin` or `--policy dspy`).

### Phase 6 — Local Voice Activation (`jarvis voice`)
- **Walkie-Talkie Hold-to-Talk (Default):** Press & hold **`Space`** in the terminal (`jarvis voice`)—or press & hold **`Hold to Talk` / `F4`** in the Web UI (`jarvis gui`)—and release when done to stop recording immediately with zero trailing silence delay and zero idle CPU overhead.
- **Hands-Free Wake Phrase (`--mode wake`):** Optional `"Hey Jarvis"` listener using Energy VAD + offline `faster-whisper` (`tiny.en`, `int8`).
- **Cross-Backend Local Audio:** Uses `sounddevice` when PortAudio is present and automatically falls back to Linux PipeWire (`pw-record`/`pw-play`) or ALSA (`arecord`/`aplay`).
- **Offline Neural TTS:** Uses `piper-tts` (`jarvis voice-setup`) with automatic fallback to OS `espeak-ng` / `spd-say` (and browser speech in Web UI).
- **Four Voice Modes:** `--mode hold` (default walkie-talkie), `--mode ptt`, `--mode wake`, and `--mode once`, plus `jarvis speak "..."` and `jarvis digest --fresh --speak`.

### Phase 7 — Safe Linux / Wayland / KDE Laptop Control Tools
- **Music & Media (`play_music`, `get_now_playing`, `control_media`):** Say *"Play Bruno Mars - Billionaire"* (local VLC or instant YouTube auto-play), *"Play Bruno Mars - Billionaire on Spotify"* (native Spotify app), *"What song is playing?"*, *"Pause music"*, or *"Next track"*.
- **Apps, App Targets & Browser Search (`open_application`, `open_in_app`, `open_url`, `search_in_browser`):** Say *"Open my Spotify app"*, *"Open Downloads in VS Code"*, *"Open a terminal in Downloads"*, *"Open YouTube"*, or *"Search GitHub for openjarvis"*.
- **System, Volume, Brightness, Screenshots & Lock:** Say *"Check battery"*, *"Set volume to 60%"*, *"Set brightness to 70%"*, *"Take a screenshot"* (KDE `spectacle`), *"Lock my laptop"*, *"Read clipboard"*, or *"Notify me ..."*.
- **Sub-50ms Fast-Path & Micro Tool Groups:** Direct laptop commands execute deterministically with `0` LLM tokens; multi-step or creative tasks route to the LLM with only 1–3 relevant tool schemas and an adaptive `512`-token tool budget.

## Setup

### 1. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,optimize,voice]"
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

### 4. Optional: download a natural Piper neural voice

```bash
jarvis voice-setup
```

### 5. Verify your environment

```bash
jarvis doctor
```

## Usage

```bash
# Hands-free voice activation ("Hey Jarvis, ...")
jarvis voice

# Push-to-talk voice mode
jarvis voice --mode ptt

# Spoken Morning Briefing & TTS test
jarvis speak "Hello, Jarvis is online locally."
jarvis digest --fresh --speak

# Web dashboard + background scheduler
jarvis gui

# Efficiency benchmarks & trace self-optimization
jarvis bench --max-samples 4
jarvis optimize --target system --policy builtin --apply
```

## Roadmap

- [x] **Phase 1:** Core local agent, hybrid router, safe tools, CLI (`chat`, `ask`, `doctor`)
- [x] **Phase 2:** SQLite session persistence, long-term memory, trace logging, and `sqlite-vec` local RAG
- [x] **Phase 3:** Markdown skills catalog (`skills/*.md`) and MCP connectors
- [x] **Phase 4:** FastAPI server, Vite + React web UI (`jarvis gui`), and scheduled briefings (`morning_digest`)
- [x] **Phase 5:** Efficiency benchmarking (`jarvis bench`) and local trace / DSPy self-optimization (`jarvis optimize`)
- [x] **Phase 6:** Local offline voice activation (`jarvis voice`, `"Hey Jarvis"`, `faster-whisper`, `piper-tts`)
- [x] **Phase 7:** Safe Linux / Wayland / KDE laptop control tools (apps, URLs, volume, media, battery/RAM, file finder, clipboard, notifications)
