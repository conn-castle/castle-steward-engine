import { SSE_TYPES } from "./format";
import type {
  AddDeviceRequest,
  CodingWorkflowStats,
  DeviceRecord,
  DiscoveredPeer,
  EvaluationStats,
  HealthResponse,
  JobStats,
  JobStatus,
  JobSummary,
  OpenReviewRequest,
  OpenWait,
  ReplyRequest,
  RunEvent,
  WorkflowDescription,
} from "./types";

export interface ApiError extends Error {
  status?: number;
}

export interface DeviceEventHandlers {
  onOpen: () => void;
  onError: (closed: boolean) => void;
  onReady: () => void;
  onReset: () => void;
  onEvent: (event: RunEvent) => void;
  onParseError: () => void;
}

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function expectObj(raw: unknown, label: string): Record<string, unknown> {
  if (!isObj(raw)) throw new Error(`Malformed ${label} response`);
  return raw;
}

function readArrayField<T>(raw: unknown, key: string, label: string): T[] {
  const obj = expectObj(raw, label);
  const val = obj[key];
  if (val === undefined) return [];
  if (!Array.isArray(val)) throw new Error(`Malformed ${label} response`);
  return val as T[];
}

function parseLaunchUrl(raw: unknown, invalidMsg: string): string {
  const href = isObj(raw) ? safeHref(raw.url) : null;
  if (!href) throw new Error(invalidMsg);
  return href;
}

async function requestJson(
  method: string,
  path: string,
  body?: unknown,
  baseUrl = "",
  signal?: AbortSignal,
): Promise<unknown> {
  const headers: Record<string, string> = {};
  const opts: RequestInit = { method, headers, ...(signal ? { signal } : {}) };
  if (method !== "GET" && method !== "HEAD") {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body === undefined ? {} : body);
  }
  const res = await fetch(`${baseUrl}${path}`, opts);
  const text = await res.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { message: text };
    }
  }
  if (!res.ok) {
    const msg =
      (isObj(data) && typeof data.message === "string" && data.message) ||
      `${res.status} ${res.statusText}`;
    const err: ApiError = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

export function safeHref(raw: unknown): string | null {
  try {
    const u = new URL(String(raw));
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
  } catch {
    return null;
  }
}

export async function copyToClipboard(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.cssText = "position:fixed;opacity:0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard copy failed");
}

export async function fetchDevices(): Promise<{ selfName: string; devices: DeviceRecord[] }> {
  const raw = expectObj(await requestJson("GET", "/api/devices"), "/api/devices");
  const selfName =
    isObj(raw.self) && typeof raw.self.name === "string" && raw.self.name
      ? raw.self.name
      : "This device";
  const devices = readArrayField<DeviceRecord>(raw, "devices", "/api/devices");
  return { selfName, devices };
}

export async function addDevice(payload: AddDeviceRequest): Promise<DeviceRecord> {
  const raw = expectObj(await requestJson("POST", "/api/devices", payload), "/api/devices");
  return raw as unknown as DeviceRecord;
}

export async function removeDevice(deviceId: string): Promise<void> {
  await requestJson("DELETE", `/api/devices/${encodeURIComponent(deviceId)}`);
}

export async function fetchDiscoverPeers(): Promise<DiscoveredPeer[]> {
  return readArrayField<DiscoveredPeer>(
    await requestJson("GET", "/api/devices/discover"),
    "peers",
    "/api/devices/discover",
  );
}

export async function fetchAllJobs(
  baseUrl: string,
): Promise<{ jobs: JobSummary[]; truncated: boolean }> {
  const byId = new Map<string, JobSummary>();
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = readArrayField<JobSummary>(
      await requestJson("GET", `/api/jobs?limit=500&offset=${page * 500}`, undefined, baseUrl),
      "jobs",
      "/api/jobs",
    );
    for (const job of batch) byId.set(job.job_id, job);
    if (batch.length < 500) return { jobs: [...byId.values()], truncated: false };
    truncated = true;
  }
  return { jobs: [...byId.values()], truncated };
}

export async function fetchDeviceHealth(baseUrl: string): Promise<HealthResponse | null> {
  try {
    const raw = await requestJson("GET", "/api/health", undefined, baseUrl);
    return isObj(raw) ? (raw as unknown as HealthResponse) : null;
  } catch {
    return null;
  }
}

export async function fetchOpenWaits(baseUrl: string): Promise<OpenWait[]> {
  return readArrayField<OpenWait>(
    await requestJson("GET", "/api/waits", undefined, baseUrl),
    "waits",
    "/api/waits",
  );
}

export async function fetchDeviceWorkflows(
  baseUrl: string,
): Promise<Map<string, WorkflowDescription>> {
  const workflows = readArrayField<WorkflowDescription>(
    await requestJson("GET", "/api/workflows", undefined, baseUrl),
    "workflows",
    "/api/workflows",
  );
  return new Map(workflows.map((wf) => [wf.name, wf]));
}

export async function fetchJobEvents(
  baseUrl: string,
  jobId: string,
  initialAfterSeq = 0,
): Promise<{ events: RunEvent[]; truncated: boolean }> {
  const all: RunEvent[] = [];
  let afterSeq = initialAfterSeq;
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = readArrayField<RunEvent>(
      await requestJson(
        "GET",
        `/api/jobs/${jobId}/events?after_seq=${afterSeq}&limit=2000`,
        undefined,
        baseUrl,
      ),
      "events",
      "/api/jobs/events",
    );
    all.push(...batch);
    if (batch.length < 2000) return { events: all, truncated: false };
    afterSeq = batch[batch.length - 1].seq;
    truncated = true;
  }
  return { events: all, truncated };
}

export async function fetchJobDetail(
  baseUrl: string,
  jobId: string,
  signal?: AbortSignal,
): Promise<JobStatus> {
  const raw = expectObj(
    await requestJson("GET", `/api/jobs/${jobId}`, undefined, baseUrl, signal),
    "/api/jobs",
  );
  return raw as unknown as JobStatus;
}

export async function fetchJobArtifact(
  baseUrl: string,
  jobId: string,
  name: string,
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch(
    `${baseUrl}/api/jobs/${jobId}/artifacts/${encodeURIComponent(name)}`,
    signal ? { signal } : undefined,
  );
  const text = await res.text();
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const parsed: unknown = JSON.parse(text);
      if (isObj(parsed) && typeof parsed.message === "string" && parsed.message) {
        msg = parsed.message;
      }
    } catch {
      /* ignore non-JSON error body */
    }
    const err: ApiError = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return text;
}

export async function controlJob(
  baseUrl: string,
  jobId: string,
  action: "pause" | "resume" | "abandon",
): Promise<JobStatus> {
  const raw = expectObj(
    await requestJson("POST", `/api/jobs/${jobId}/${action}`, undefined, baseUrl),
    `/api/jobs/${action}`,
  );
  return raw as unknown as JobStatus;
}

export async function replyToWait(
  baseUrl: string,
  jobId: string,
  waitId: string,
  payload: ReplyRequest,
): Promise<JobStatus> {
  const raw = expectObj(
    await requestJson(
      "POST",
      `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/reply`,
      payload,
      baseUrl,
    ),
    "/api/jobs/waits/reply",
  );
  return raw as unknown as JobStatus;
}

export async function openJobDiff(baseUrl: string, jobId: string): Promise<string> {
  const raw = await requestJson("POST", `/api/jobs/${jobId}/open-diff`, undefined, baseUrl);
  return parseLaunchUrl(raw, "Diff launcher returned an invalid URL");
}

export async function openWaitReview(
  baseUrl: string,
  jobId: string,
  waitId: string,
  alternate: boolean,
): Promise<string> {
  const raw = await requestJson(
    "POST",
    `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`,
    { alternate } satisfies OpenReviewRequest,
    baseUrl,
  );
  return parseLaunchUrl(raw, "Review launcher returned an invalid URL");
}

export async function fetchStats(
  baseUrl: string,
  filters: { group: string | null; since: string | null },
  signal?: AbortSignal,
): Promise<JobStats[]> {
  const params = new URLSearchParams();
  if (filters.group) params.set("group", filters.group);
  if (filters.since) params.set("since", filters.since);
  const query = params.toString();
  const res = await requestJson(
    "GET",
    `/api/stats${query ? `?${query}` : ""}`,
    undefined,
    baseUrl,
    signal,
  );
  if (!isObj(res) || !Array.isArray(res.stats)) throw new Error("Malformed /api/stats response");
  return res.stats.map((job) => {
    if (!isObj(job)) throw new Error("Malformed /api/stats row");
    // Older peers omit evaluations. Explicit null or invalid ratings are peer errors.
    const { evaluations = [] } = job;
    if (!Array.isArray(evaluations) || !evaluations.every(isEvaluation)) {
      throw new Error("Malformed /api/stats evaluations");
    }
    return { ...(job as unknown as JobStats), evaluations };
  });
}

export function subscribeDeviceEvents(
  baseUrl: string,
  handlers: DeviceEventHandlers,
): () => void {
  const es = new EventSource(`${baseUrl}/api/events`);
  let disposed = false;

  es.onopen = () => {
    if (!disposed) handlers.onOpen();
  };
  es.onerror = () => {
    if (!disposed) handlers.onError(es.readyState === EventSource.CLOSED);
  };
  es.addEventListener("ready", () => {
    if (!disposed) handlers.onReady();
  });
  es.addEventListener("reset", () => {
    if (!disposed) handlers.onReset();
  });

  for (const type of SSE_TYPES) {
    es.addEventListener(type, (msg) => {
      if (disposed) return;
      try {
        const parsed: unknown = JSON.parse((msg as MessageEvent).data);
        if (
          !isObj(parsed) ||
          typeof parsed.job_id !== "string" ||
          typeof parsed.seq !== "number"
        ) {
          handlers.onParseError();
          return;
        }
        handlers.onEvent(parsed as unknown as RunEvent);
      } catch {
        handlers.onParseError();
      }
    });
  }

  return () => {
    disposed = true;
    es.close();
  };
}

const isNonNegInt = (v: unknown) => typeof v === "number" && Number.isInteger(v) && v >= 0;
const hasInts = (keys: readonly string[]) => (v: unknown) =>
  isObj(v) && keys.every((k) => isNonNegInt(v[k]));
const isDiffOrNull = (v: unknown) => v === null || hasInts(["files", "added", "deleted"])(v);
const isOptStr = (v: unknown) => v === null || typeof v === "string";
const isOptInt = (v: unknown) => v === null || isNonNegInt(v);

const nonBlank = (v: unknown) => typeof v === "string" && v.trim().length > 0;
const EVALUATION_SHAPE: Record<keyof EvaluationStats, (v: unknown) => boolean> = {
  kind: nonBlank,
  rubric_version: (v) => isNonNegInt(v) && v !== 0,
  rater: nonBlank,
  agent: nonBlank,
  model: nonBlank,
  reasoning_effort: isOptStr,
  scores: (v) =>
    isObj(v) &&
    Object.keys(v).length > 0 &&
    Object.entries(v).every(([axis, score]) => nonBlank(axis) && Number.isFinite(score)),
  summary: nonBlank,
  created_at: nonBlank,
};

function isEvaluation(raw: unknown): raw is EvaluationStats {
  return isObj(raw) && Object.entries(EVALUATION_SHAPE).every(([k, check]) => check(raw[k]));
}

const CODING_STATS_SHAPE: Record<keyof CodingWorkflowStats, (v: unknown) => boolean> = {
  difficulty: (v) => v === null || v === "low" || v === "medium" || v === "high",
  coder_model: isOptStr,
  simplifier_model: isOptStr,
  stage1_review_rounds: isNonNegInt,
  stage1_findings: hasInts(["blocking", "non_blocking", "fixed", "deferred", "disagreed"]),
  stage3_fix_rounds: isNonNegInt,
  pr_number: isOptInt,
  pr_url: isOptStr,
  pr_merged: (v) => typeof v === "boolean",
  pr_comments: hasInts(["total", "fixed", "deferred", "disagreed", "open"]),
  commit_count: isOptInt,
  pre_simplify_diff: isDiffOrNull,
  post_simplify_diff: isDiffOrNull,
  final_diff: isDiffOrNull,
};

/** Narrows a job's `workflow_stats` to coding statistics; `null` means it is not that shape. */
export function parseCodingStats(raw: unknown): CodingWorkflowStats | null {
  if (!isObj(raw)) return null;
  return Object.entries(CODING_STATS_SHAPE).every(([k, check]) => check(raw[k]))
    ? (raw as unknown as CodingWorkflowStats)
    : null;
}

export function mergeEvents(existing: RunEvent[], incoming: RunEvent[], jobId: string): RunEvent[] {
  const bySeq = new Map<number, RunEvent>();
  for (const ev of incoming) {
    if (ev.job_id === jobId) bySeq.set(ev.seq, ev);
  }
  for (const ev of existing) {
    if (ev.job_id === jobId && !bySeq.has(ev.seq)) bySeq.set(ev.seq, ev);
  }
  return [...bySeq.values()].sort((a, b) => a.seq - b.seq);
}
