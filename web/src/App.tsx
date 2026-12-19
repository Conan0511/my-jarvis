import { useEffect, useRef, useState } from "react";
import {
  api,
  BenchmarkRunItem,
  BriefingItem,
  ChatTurn,
  HealthData,
  MemoryItem,
  OptimizationRunItem,
  RAGHit,
  ScheduledJobItem,
  SessionSummary,
  SkillItem,
  streamChat,
  TraceItem,
} from "./api";

type Tab = "chat" | "digest" | "memory" | "skills" | "evals";

export function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [health, setHealth] = useState<HealthData | null>(null);

  // Chat state
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionId, setSessionId] = useState("default");
  const [messages, setMessages] = useState<ChatTurn[]>([]);
  const [prompt, setPrompt] = useState("");
  const [route, setRoute] = useState<"auto" | "local" | "cloud">("auto");
  const [pinnedSkill, setPinnedSkill] = useState<string>("");
  const [streaming, setStreaming] = useState(false);
  const [recording, setRecording] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [speakVoice, setSpeakVoice] = useState(true);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  // Skills & traces
  const [skills, setSkills] = useState<SkillItem[]>([]);
  const [selectedSkill, setSelectedSkill] = useState<SkillItem | null>(null);
  const [traces, setTraces] = useState<TraceItem[]>([]);
  const [traceStats, setTraceStats] = useState<HealthData["traces"] | null>(null);

  // Memories & RAG
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [newMemory, setNewMemory] = useState("");
  const [newCategory, setNewCategory] = useState("general");
  const [ragQuery, setRagQuery] = useState("");
  const [ragHits, setRagHits] = useState<RAGHit[]>([]);
  const [indexPath, setIndexPath] = useState("./README.md");
  const [ragStatus, setRagStatus] = useState("");

  // Briefings & Scheduler
  const [briefings, setBriefings] = useState<BriefingItem[]>([]);
  const [jobs, setJobs] = useState<ScheduledJobItem[]>([]);
  const [digestFocus, setDigestFocus] = useState("");
  const [generatingDigest, setGeneratingDigest] = useState(false);

  // Benchmarks & Optimizations
  const [benchmarks, setBenchmarks] = useState<BenchmarkRunItem[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationRunItem[]>([]);
  const [benchSamples, setBenchSamples] = useState(3);
  const [runningBench, setRunningBench] = useState(false);

  async function refreshOverview() {
    try {
      const [h, s, sk] = await Promise.all([api.health(), api.sessions(), api.skills()]);
      setHealth(h);
      setSessions(s);
      setSkills(sk);
    } catch {
      // ignore initial race
    }
  }

  async function loadSession(id: string) {
    setSessionId(id);
    try {
      const data = await api.sessionHistory(id);
      setMessages(data.messages);
    } catch {
      setMessages([]);
    }
  }

  useEffect(() => {
    refreshOverview();
    loadSession("default");
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (tab !== "chat") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "F4" && !e.repeat) {
        e.preventDefault();
        startHoldRecording();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "F4") {
        e.preventDefault();
        stopHoldRecording();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [tab, recording, voiceBusy, streaming, sessionId, pinnedSkill, route, speakVoice]);

  useEffect(() => {
    if (tab === "memory") {
      api.memories().then(setMemories).catch(() => {});
    } else if (tab === "skills") {
      api.skills().then(setSkills).catch(() => {});
      api
        .traces()
        .then((d) => {
          setTraces(d.items);
          setTraceStats(d.stats);
        })
        .catch(() => {});
    } else if (tab === "digest") {
      api.briefings().then(setBriefings).catch(() => {});
      api.schedulerJobs().then(setJobs).catch(() => {});
    } else if (tab === "evals") {
      api.benchmarks().then(setBenchmarks).catch(() => {});
      api.optimizations().then(setOptimizations).catch(() => {});
    }
  }, [tab]);

  async function handleSend() {
    const text = prompt.trim();
    if (!text || streaming) return;
    setPrompt("");
    setStreaming(true);

    setMessages((prev) => [
      ...prev,
      { role: "user", content: text },
      { role: "assistant", content: "" },
    ]);

    let routeSummary = "";

    await streamChat(
      {
        prompt: text,
        session_id: sessionId,
        skill: pinnedSkill || null,
        route,
      },
      {
        onMeta: (m) => {
          routeSummary = `${m.route_target} • ${m.model_name}`;
        },
        onDelta: (delta) => {
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              copy[copy.length - 1] = { ...last, content: last.content + delta };
            }
            return copy;
          });
        },
        onDone: (info) => {
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              const tools = info.tool_calls.length ? ` • tools: ${info.tool_calls.join(", ")}` : "";
              copy[copy.length - 1] = {
                ...last,
                trace_id: info.trace_id,
                meta: `${routeSummary} • ${info.latency_ms}ms • ${info.input_tokens}in/${info.output_tokens}out${tools}`,
              };
            }
            return copy;
          });
          setStreaming(false);
          refreshOverview();
        },
        onError: (msg) => {
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              copy[copy.length - 1] = { ...last, content: `Error: ${msg}` };
            }
            return copy;
          });
          setStreaming(false);
        },
      }
    );
  }

  async function handleRate(idx: number, traceId: number, rating: -1 | 1) {
    await api.rateTrace(traceId, rating);
    setMessages((prev) =>
      prev.map((m, i) => (i === idx ? { ...m, rating } : m))
    );
  }

  async function handleAddMemory() {
    if (!newMemory.trim()) return;
    await api.addMemory(newMemory.trim(), newCategory.trim() || "general");
    setNewMemory("");
    setMemories(await api.memories());
  }

  async function handleRagSearch() {
    if (!ragQuery.trim()) return;
    setRagStatus("Searching...");
    try {
      const res = await api.ragSearch(ragQuery.trim());
      setRagHits(res.hits);
      setRagStatus(`Found ${res.hits.length} matching chunk(s).`);
    } catch (e) {
      setRagStatus(`Search failed: ${String(e)}`);
    }
  }

  async function handleRagIndex() {
    if (!indexPath.trim()) return;
    setRagStatus("Indexing...");
    try {
      const rep = await api.ragIndex(indexPath.trim());
      setRagStatus(
        `Scanned ${rep.files_scanned} files, indexed ${rep.files_indexed} (${rep.chunks_indexed} chunks).`
      );
      refreshOverview();
    } catch (e) {
      setRagStatus(`Index failed: ${String(e)}`);
    }
  }

  async function handleGenerateDigest() {
    setGeneratingDigest(true);
    try {
      await api.generateBriefing(digestFocus.trim() || undefined);
      setDigestFocus("");
      setBriefings(await api.briefings());
      refreshOverview();
    } finally {
      setGeneratingDigest(false);
    }
  }

  async function handleRunBenchmark() {
    setRunningBench(true);
    try {
      await api.runBenchmark(benchSamples, pinnedSkill || null);
      setBenchmarks(await api.benchmarks());
    } finally {
      setRunningBench(false);
    }
  }

  async function startHoldRecording() {
    if (recording || voiceBusy || streaming) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      audioChunksRef.current = [];
      const mr = new MediaRecorder(stream);
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        const blob = new Blob(audioChunksRef.current, { type: mr.mimeType || "audio/webm" });
        if (blob.size < 400) return;

        setVoiceBusy(true);
        try {
          const res = await api.voiceTurn(blob, {
            session_id: sessionId,
            skill: pinnedSkill || null,
            route,
            speak: speakVoice,
          });
          setMessages((prev) => [
            ...prev,
            { role: "user", content: res.transcript },
            {
              role: "assistant",
              content: res.response,
              trace_id: res.trace_id,
              meta: `voice • ${res.route_target} • ${res.model_name} • ${res.latency_ms}ms`,
            },
          ]);
          refreshOverview();

          if (speakVoice) {
            if (res.audio_wav_b64) {
              const audio = new Audio(`data:audio/wav;base64,${res.audio_wav_b64}`);
              audio.play().catch(() => {});
            } else if ("speechSynthesis" in window) {
              window.speechSynthesis.cancel();
              window.speechSynthesis.speak(new SpeechSynthesisUtterance(res.response));
            }
          }
        } catch (err) {
          setMessages((prev) => [
            ...prev,
            { role: "assistant", content: `Voice error: ${String(err)}` },
          ]);
        } finally {
          setVoiceBusy(false);
        }
      };
      recorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Microphone unavailable: ${String(err)}` },
      ]);
    }
  }

  function stopHoldRecording() {
    if (!recording) return;
    setRecording(false);
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>{health?.agent_name || "MyJarvis"}</h1>
          <span className={`badge ${health?.local.reachable ? "ok" : "err"}`}>
            {health?.local.reachable ? "Local Online" : "Offline"}
          </span>
        </div>

        <nav className="nav">
          <button className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>
            Chat
          </button>
          <button className={tab === "digest" ? "active" : ""} onClick={() => setTab("digest")}>
            Morning Digest
          </button>
          <button className={tab === "memory" ? "active" : ""} onClick={() => setTab("memory")}>
            Memory &amp; RAG
          </button>
          <button className={tab === "skills" ? "active" : ""} onClick={() => setTab("skills")}>
            Skills &amp; Traces
          </button>
          <button className={tab === "evals" ? "active" : ""} onClick={() => setTab("evals")}>
            Evals &amp; Bench
          </button>
        </nav>

        <div className="status-card">
          <div>
            Model: <strong>{health?.local.configured_model || "loading..."}</strong>
          </div>
          <div>
            Skills: <strong>{health?.skills_count ?? 0}</strong> • MCP:{" "}
            <strong>{health?.mcp_enabled_count ?? 0}</strong>
          </div>
          <div>
            RAG: <strong>{health?.rag.indexed_files ?? 0}</strong> files /{" "}
            <strong>{health?.rag.indexed_chunks ?? 0}</strong> chunks
          </div>
          <div>
            Traces: <strong>{health?.traces.total_runs ?? 0}</strong> (
            {Math.round((health?.traces.local_ratio ?? 0) * 100)}% local)
          </div>
        </div>
      </aside>

      <main className="main">
        {tab === "chat" && (
          <>
            <div className="topbar">
              <div className="controls">
                <label className="muted">Session:</label>
                <select value={sessionId} onChange={(e) => loadSession(e.target.value)}>
                  <option value="default">default</option>
                  {sessions
                    .filter((s) => s.session_id !== "default")
                    .map((s) => (
                      <option key={s.session_id} value={s.session_id}>
                        {s.session_id} ({s.message_count})
                      </option>
                    ))}
                </select>
                <button
                  className="ghost"
                  onClick={() => {
                    const name = window.prompt("New session name:");
                    if (name && name.trim()) loadSession(name.trim());
                  }}
                >
                  + New
                </button>
                <button
                  className="danger"
                  onClick={async () => {
                    await api.deleteSession(sessionId);
                    setMessages([]);
                    refreshOverview();
                  }}
                >
                  Clear
                </button>
              </div>

              <div className="controls">
                <select value={pinnedSkill} onChange={(e) => setPinnedSkill(e.target.value)}>
                  <option value="">Auto skills</option>
                  {skills.map((sk) => (
                    <option key={sk.name} value={sk.name}>
                      Skill: {sk.name}
                    </option>
                  ))}
                </select>
                <select
                  value={route}
                  onChange={(e) => setRoute(e.target.value as "auto" | "local" | "cloud")}
                >
                  <option value="auto">Route: Auto (Local-first)</option>
                  <option value="local">Route: Local only</option>
                  <option value="cloud">Route: Cloud fallback</option>
                </select>
              </div>
            </div>

            <div className="chat-messages">
              {messages.length === 0 && (
                <div className="muted" style={{ margin: "auto", textAlign: "center" }}>
                  Ask your local-first personal AI anything. History, memories, and traces stay on
                  your machine.
                </div>
              )}
              {messages.map((m, idx) => (
                <div key={idx} className={`bubble ${m.role}`}>
                  <div>{m.content || (streaming && idx === messages.length - 1 ? "..." : "")}</div>
                  {m.meta && (
                    <div className="meta-line">
                      <span>{m.meta}</span>
                      {m.trace_id && (
                        <>
                          <button
                            className={`rate-btn ${m.rating === 1 ? "active" : ""}`}
                            onClick={() => handleRate(idx, m.trace_id!, 1)}
                          >
                            +1
                          </button>
                          <button
                            className={`rate-btn ${m.rating === -1 ? "active" : ""}`}
                            onClick={() => handleRate(idx, m.trace_id!, -1)}
                          >
                            -1
                          </button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              ))}
              <div ref={bottomRef} />
            </div>

            <div className="composer">
              <button
                className={`hold-talk ${recording ? "recording" : ""}`}
                disabled={streaming || voiceBusy}
                onPointerDown={startHoldRecording}
                onPointerUp={stopHoldRecording}
                onPointerLeave={stopHoldRecording}
                onPointerCancel={stopHoldRecording}
                title="Press and hold (or hold F4) while speaking, release to send"
              >
                {recording
                  ? "Recording... Release"
                  : voiceBusy
                    ? "Transcribing..."
                    : "Hold to Talk (F4)"}
              </button>
              <textarea
                placeholder="Ask MyJarvis... (or press & hold 'Hold to Talk')"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
              />
              <button
                className="ghost"
                onClick={() => setSpeakVoice((v) => !v)}
                title="Toggle spoken voice replies"
              >
                {speakVoice ? "TTS: On" : "TTS: Off"}
              </button>
              <button
                className="primary"
                disabled={streaming || voiceBusy || !prompt.trim()}
                onClick={handleSend}
              >
                {streaming ? "Thinking..." : "Send"}
              </button>
            </div>
          </>
        )}

        {tab === "digest" && (
          <div className="panel-scroll">
            <div className="card">
              <h2>Morning Digest &amp; Scheduled Jobs</h2>
              <div className="controls" style={{ marginBottom: 12 }}>
                <input
                  style={{ flex: 1, minWidth: 220 }}
                  placeholder="Optional focus for today (e.g., finish Phase 4 tests)..."
                  value={digestFocus}
                  onChange={(e) => setDigestFocus(e.target.value)}
                />
                <button
                  className="primary"
                  disabled={generatingDigest}
                  onClick={handleGenerateDigest}
                >
                  {generatingDigest ? "Generating..." : "Generate Fresh Briefing"}
                </button>
              </div>
              <div className="list">
                {jobs.map((j) => (
                  <div key={j.id} className="list-item">
                    <div>
                      <strong>{j.name}</strong> <span className="muted">({j.cron})</span>
                    </div>
                    <span className="muted">Next: {j.next_run_time || "scheduler paused"}</span>
                  </div>
                ))}
              </div>
            </div>

            {briefings.length === 0 ? (
              <div className="card muted">
                No briefings saved yet. Click &ldquo;Generate Fresh Briefing&rdquo; above or run{" "}
                <code>jarvis digest --fresh</code>.
              </div>
            ) : (
              briefings.map((b) => (
                <div key={b.id} className="card">
                  <h3>{b.title}</h3>
                  <div className="muted">
                    {b.job_name} • {b.model_name} • {b.created_at}
                  </div>
                  <pre className="pre-body">{b.content}</pre>
                </div>
              ))
            )}
          </div>
        )}

        {tab === "memory" && (
          <div className="panel-scroll">
            <div className="grid-2">
              <div className="card">
                <h2>Long-Term Memories</h2>
                <div className="controls" style={{ marginBottom: 12 }}>
                  <input
                    style={{ flex: 1 }}
                    placeholder="Add a personal preference or fact..."
                    value={newMemory}
                    onChange={(e) => setNewMemory(e.target.value)}
                  />
                  <input
                    style={{ width: 110 }}
                    placeholder="category"
                    value={newCategory}
                    onChange={(e) => setNewCategory(e.target.value)}
                  />
                  <button className="primary" onClick={handleAddMemory}>
                    Save
                  </button>
                </div>
                <div className="list">
                  {memories.length === 0 && <div className="muted">No memories stored yet.</div>}
                  {memories.map((m) => (
                    <div key={m.id} className="list-item">
                      <div>
                        <span className="badge ok" style={{ marginRight: 8 }}>
                          {m.category}
                        </span>
                        {m.content}
                      </div>
                      <button
                        className="danger"
                        onClick={async () => {
                          await api.deleteMemory(m.id);
                          setMemories(await api.memories());
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card">
                <h2>Local Knowledge Base (sqlite-vec RAG)</h2>
                <div className="controls" style={{ marginBottom: 10 }}>
                  <input
                    style={{ flex: 1 }}
                    placeholder="Path to file or folder to index..."
                    value={indexPath}
                    onChange={(e) => setIndexPath(e.target.value)}
                  />
                  <button className="ghost" onClick={handleRagIndex}>
                    Index Path
                  </button>
                </div>
                <div className="controls" style={{ marginBottom: 10 }}>
                  <input
                    style={{ flex: 1 }}
                    placeholder="Semantic search query..."
                    value={ragQuery}
                    onChange={(e) => setRagQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") handleRagSearch();
                    }}
                  />
                  <button className="primary" onClick={handleRagSearch}>
                    Search
                  </button>
                </div>
                {ragStatus && <div className="muted" style={{ marginBottom: 10 }}>{ragStatus}</div>}
                <div className="list">
                  {ragHits.map((hit) => (
                    <div key={hit.chunk_id} className="list-item" style={{ flexDirection: "column" }}>
                      <div className="muted">
                        <strong>{hit.source_path}</strong> • chunk #{hit.chunk_index} • score{" "}
                        {hit.score.toFixed(2)}
                      </div>
                      <pre className="pre-body">{hit.content}</pre>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "skills" && (
          <div className="panel-scroll">
            {traceStats && (
              <div className="stats-row">
                <div className="stat-box">
                  <div className="label">Total Runs</div>
                  <div className="value">{traceStats.total_runs}</div>
                </div>
                <div className="stat-box">
                  <div className="label">Local Share</div>
                  <div className="value">{Math.round(traceStats.local_ratio * 100)}%</div>
                </div>
                <div className="stat-box">
                  <div className="label">Avg Latency</div>
                  <div className="value">{Math.round(traceStats.avg_latency_ms)}ms</div>
                </div>
                <div className="stat-box">
                  <div className="label">Feedback</div>
                  <div className="value">
                    +{traceStats.positive_ratings} / -{traceStats.negative_ratings}
                  </div>
                </div>
              </div>
            )}

            <div className="grid-2">
              <div className="card">
                <h2>Markdown Skills ({skills.length})</h2>
                <div className="list">
                  {skills.map((sk) => (
                    <div key={sk.name} className="list-item">
                      <div>
                        <strong>{sk.name}</strong>
                        <div className="muted">{sk.description}</div>
                      </div>
                      <button
                        className="ghost"
                        onClick={async () => setSelectedSkill(await api.skillDetail(sk.name))}
                      >
                        View
                      </button>
                    </div>
                  ))}
                </div>
                {selectedSkill && (
                  <div style={{ marginTop: 14 }}>
                    <h3>{selectedSkill.name}</h3>
                    <pre className="pre-body">{selectedSkill.body}</pre>
                  </div>
                )}
              </div>

              <div className="card">
                <h2>Recent Execution Traces</h2>
                <div className="list">
                  {traces.length === 0 && <div className="muted">No traces logged yet.</div>}
                  {traces.map((t) => (
                    <div key={t.id} className="list-item" style={{ flexDirection: "column" }}>
                      <div>
                        <strong>#{t.id}</strong> • {t.route_target} ({t.model_name}) •{" "}
                        {t.latency_ms}ms
                      </div>
                      <div className="muted">{t.prompt}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "evals" && (
          <div className="panel-scroll">
            <div className="card">
              <h2>Efficiency Benchmark (Intelligence-Per-Watt)</h2>
              <div className="controls">
                <label className="muted">Samples:</label>
                <select
                  value={benchSamples}
                  onChange={(e) => setBenchSamples(Number(e.target.value))}
                >
                  <option value={2}>2 tasks (quick)</option>
                  <option value={4}>4 tasks</option>
                  <option value={8}>8 tasks (full suite)</option>
                </select>
                <button
                  className="primary"
                  disabled={runningBench}
                  onClick={handleRunBenchmark}
                >
                  {runningBench ? "Running Benchmark..." : "Run Local Benchmark"}
                </button>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h2>Benchmark Runs ({benchmarks.length})</h2>
                <div className="list">
                  {benchmarks.length === 0 && (
                    <div className="muted">
                      No benchmarks yet. Click &ldquo;Run Local Benchmark&rdquo; or run{" "}
                      <code>jarvis bench</code>.
                    </div>
                  )}
                  {benchmarks.map((b) => (
                    <div key={b.id} className="list-item" style={{ flexDirection: "column" }}>
                      <div>
                        <strong>#{b.id}</strong> • {b.model_name} ({b.route_target}) —{" "}
                        <strong>{Math.round(b.accuracy * 100)}%</strong> ({b.passed}/{b.samples})
                      </div>
                      <div className="muted">
                        {Math.round(b.avg_latency_ms)}ms avg • {b.tokens_per_sec.toFixed(1)} tok/s •{" "}
                        {b.energy_joules.toFixed(1)}J ({b.energy_source}) • Score/J:{" "}
                        {b.score_per_joule.toFixed(2)} • ${b.estimated_cost_usd.toFixed(4)}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card">
                <h2>Optimization History ({optimizations.length})</h2>
                <div className="list">
                  {optimizations.length === 0 && (
                    <div className="muted">
                      No optimization runs yet. Rate traces and run{" "}
                      <code>jarvis optimize --apply</code>.
                    </div>
                  )}
                  {optimizations.map((o) => (
                    <div key={o.id} className="list-item" style={{ flexDirection: "column" }}>
                      <div>
                        <strong>#{o.id}</strong> • {o.policy} → <code>{o.target}</code>{" "}
                        <span className={`badge ${o.applied ? "ok" : "err"}`}>
                          {o.applied ? "applied" : "dry-run"}
                        </span>
                      </div>
                      <div className="muted">{o.summary}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
