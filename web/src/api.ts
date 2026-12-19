export interface HealthData {
  status: string;
  agent_name: string;
  local: {
    reachable: boolean;
    base_url: string;
    configured_model: string;
    model_installed: boolean;
  };
  cloud_enabled: boolean;
  skills_count: number;
  mcp_enabled_count: number;
  rag: {
    indexed_files: number;
    indexed_chunks: number;
    embedding_dim: number | null;
  };
  traces: {
    total_runs: number;
    local_runs: number;
    cloud_runs: number;
    local_ratio: number;
    avg_latency_ms: number;
    total_input_tokens: number;
    total_output_tokens: number;
    positive_ratings: number;
    negative_ratings: number;
  };
  scheduler_enabled: boolean;
}

export interface SessionSummary {
  session_id: string;
  message_count: number;
  updated_at: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
  trace_id?: number;
  meta?: string;
  rating?: number;
}

export interface MemoryItem {
  id: number;
  category: string;
  content: string;
  updated_at: string;
}

export interface SkillItem {
  name: string;
  description: string;
  tags: string[];
  body?: string;
}

export interface TraceItem {
  id: number;
  route_target: string;
  model_name: string;
  prompt: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  rating: number;
  tool_calls: Array<{ tool: string }>;
  created_at: string;
}

export interface BriefingItem {
  id: number;
  job_name: string;
  title: string;
  content: string;
  model_name: string;
  created_at: string;
}

export interface ScheduledJobItem {
  id: string;
  name: string;
  cron: string;
  next_run_time: string | null;
}

export interface RAGHit {
  chunk_id: number;
  source_path: string;
  chunk_index: number;
  content: string;
  score: number;
}

export interface BenchmarkRunItem {
  id: number;
  suite_name: string;
  route_target: string;
  model_name: string;
  skill_name: string | null;
  samples: number;
  passed: number;
  accuracy: number;
  avg_latency_ms: number;
  tokens_per_sec: number;
  energy_joules: number;
  energy_source: string;
  estimated_cost_usd: number;
  score_per_joule: number;
  created_at: string;
}

export interface OptimizationRunItem {
  id: number;
  policy: string;
  target: string;
  model_name: string;
  traces_used: number;
  applied: boolean;
  summary: string;
  created_at: string;
}

export interface VoiceTurnResponse {
  transcript: string;
  response: string;
  trace_id: number;
  latency_ms: number;
  route_target: string;
  model_name: string;
  audio_wav_b64: string | null;
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(detail || `HTTP ${resp.status}`);
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => jsonFetch<HealthData>("/api/health"),
  sessions: () => jsonFetch<SessionSummary[]>("/api/sessions"),
  sessionHistory: (id: string) =>
    jsonFetch<{ session_id: string; messages: ChatTurn[] }>(`/api/sessions/${encodeURIComponent(id)}`),
  deleteSession: (id: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  memories: () => jsonFetch<MemoryItem[]>("/api/memories"),
  addMemory: (content: string, category: string) =>
    jsonFetch<MemoryItem>("/api/memories", {
      method: "POST",
      body: JSON.stringify({ content, category }),
    }),
  deleteMemory: (id: number) => jsonFetch(`/api/memories/${id}`, { method: "DELETE" }),
  skills: () => jsonFetch<SkillItem[]>("/api/skills"),
  skillDetail: (name: string) => jsonFetch<SkillItem>(`/api/skills/${encodeURIComponent(name)}`),
  traces: () => jsonFetch<{ stats: HealthData["traces"]; items: TraceItem[] }>("/api/traces"),
  rateTrace: (id: number, rating: -1 | 0 | 1) =>
    jsonFetch(`/api/traces/${id}/rate`, {
      method: "POST",
      body: JSON.stringify({ rating }),
    }),
  ragSearch: (query: string, top_k = 5) =>
    jsonFetch<{ hits: RAGHit[] }>("/api/rag/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k }),
    }),
  ragIndex: (path: string, force = false) =>
    jsonFetch<{ files_scanned: number; files_indexed: number; chunks_indexed: number }>(
      "/api/rag/index",
      { method: "POST", body: JSON.stringify({ path, force }) }
    ),
  briefings: () => jsonFetch<BriefingItem[]>("/api/briefings"),
  generateBriefing: (focus?: string) =>
    jsonFetch<BriefingItem>("/api/briefings/generate", {
      method: "POST",
      body: JSON.stringify({ focus: focus || null }),
    }),
  schedulerJobs: () => jsonFetch<ScheduledJobItem[]>("/api/scheduler/jobs"),
  benchmarks: () => jsonFetch<BenchmarkRunItem[]>("/api/evals/benchmarks"),
  runBenchmark: (max_samples = 3, skill?: string | null) =>
    jsonFetch<BenchmarkRunItem>("/api/evals/benchmarks/run", {
      method: "POST",
      body: JSON.stringify({ max_samples, skill: skill || null, route: "local" }),
    }),
  optimizations: () => jsonFetch<OptimizationRunItem[]>("/api/evals/optimizations"),
  voiceTurn: async (
    blob: Blob,
    opts: { session_id: string; skill: string | null; route: "auto" | "local" | "cloud"; speak: boolean }
  ): Promise<VoiceTurnResponse> => {
    const form = new FormData();
    form.append("audio", blob, "recording.webm");
    form.append("session_id", opts.session_id);
    if (opts.skill) form.append("skill", opts.skill);
    form.append("route", opts.route);
    form.append("speak", String(opts.speak));
    const resp = await fetch("/api/voice/turn", { method: "POST", body: form });
    if (!resp.ok) {
      throw new Error((await resp.text()) || `HTTP ${resp.status}`);
    }
    return (await resp.json()) as VoiceTurnResponse;
  },
};

export interface StreamCallbacks {
  onMeta?: (meta: { route_target: string; model_name: string; reason: string }) => void;
  onDelta: (text: string) => void;
  onDone: (info: {
    trace_id: number;
    latency_ms: number;
    input_tokens: number;
    output_tokens: number;
    tool_calls: string[];
  }) => void;
  onError: (msg: string) => void;
}

export async function streamChat(
  payload: { prompt: string; session_id: string; skill: string | null; route: "auto" | "local" | "cloud" },
  cb: StreamCallbacks
): Promise<void> {
  const resp = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok || !resp.body) {
    cb.onError(await resp.text());
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      let eventName = "message";
      let dataLine = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;
      const parsed = JSON.parse(dataLine);
      if (eventName === "meta") cb.onMeta?.(parsed);
      else if (eventName === "delta") cb.onDelta(parsed.text || "");
      else if (eventName === "done") cb.onDone(parsed);
      else if (eventName === "error") cb.onError(parsed.message || "Unknown stream error");
    }
  }
}
