import type {
  DiscoveredPeer,
  JobDetail,
  JobSummary,
  OpenWaitSummary,
  RunEvent,
  WorkflowDescription,
} from "./types";

export interface ApiError extends Error {
  status?: number;
}

export async function api<T = unknown>(
  method: string,
  path: string,
  body?: unknown,
  baseUrl = "",
  signal?: AbortSignal,
): Promise<T> {
  const headers: Record<string, string> = {};
  const opts: RequestInit = { method, headers, ...(signal ? { signal } : {}) };
  if (method !== "GET" && method !== "HEAD") {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body === undefined ? {} : body);
  }
  const res = await fetch(`${baseUrl}${path}`, opts);
  const text = await res.text();
  let data: Record<string, unknown> | null = null;
  if (text) {
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      data = { message: text };
    }
  }
  if (!res.ok) {
    const msg =
      (typeof data?.message === "string" && data.message) ||
      (typeof data?.detail === "string" && data.detail) ||
      `${res.status} ${res.statusText}`;
    const err: ApiError = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data as T;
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

export async function fetchAllJobs(
  baseUrl: string,
): Promise<{ jobs: JobSummary[]; truncated: boolean }> {
  const byId = new Map<string, JobSummary>();
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const res = await api<{ jobs?: JobSummary[] }>(
      "GET",
      `/api/jobs?limit=500&offset=${page * 500}`,
      undefined,
      baseUrl,
    );
    const batch = res.jobs || [];
    for (const job of batch) byId.set(job.job_id, job);
    if (batch.length < 500) return { jobs: [...byId.values()], truncated: false };
    truncated = true;
  }
  return { jobs: [...byId.values()], truncated };
}

export async function fetchOpenWaits(baseUrl: string): Promise<OpenWaitSummary[]> {
  const res = await api<{ waits?: OpenWaitSummary[] }>("GET", "/api/waits", undefined, baseUrl);
  return res.waits || [];
}

export async function fetchDeviceWorkflows(
  baseUrl: string,
): Promise<Map<string, WorkflowDescription>> {
  const res = await api<{ workflows?: WorkflowDescription[] }>(
    "GET",
    "/api/workflows",
    undefined,
    baseUrl,
  );
  return new Map((res.workflows || []).map((wf) => [wf.name, wf]));
}

export async function fetchAllJobEvents(
  baseUrl: string,
  jobId: string,
): Promise<{ events: RunEvent[]; truncated: boolean }> {
  const all: RunEvent[] = [];
  let afterSeq = 0;
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const res = await api<{ events?: RunEvent[] }>(
      "GET",
      `/api/jobs/${jobId}/events?after_seq=${afterSeq}&limit=2000`,
      undefined,
      baseUrl,
    );
    const batch = res.events || [];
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
): Promise<JobDetail> {
  return api<JobDetail>("GET", `/api/jobs/${jobId}`, undefined, baseUrl, signal);
}

export async function fetchDiscoverPeers(): Promise<DiscoveredPeer[]> {
  const res = await api<{ peers?: DiscoveredPeer[] }>("GET", "/api/devices/discover");
  return res.peers || [];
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
