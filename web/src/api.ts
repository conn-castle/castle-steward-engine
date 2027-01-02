import type { HistoryQuery, RunEvent, StatsOrder } from "./view-types";
import { SSE_TYPES, TERMINAL } from "./format";
import type {
  AddDeviceRequest,
  DeviceSummary,
  DevicesResponse,
  DiscoverResponse,
  DiscoveredPeer,
  ErrorResponse,
  EvaluationStats,
  GroupsResponse,
  GroupSummary,
  HealthResponse,
  JobEventsResponse,
  JobStats,
  JobStatus,
  JobSummary,
  JobsResponse,
  LauncherResponse,
  OpenReviewRequest,
  OpenWait,
  ReplyRequest,
  StatsResponse,
  StatsSummary,
  UnfinishedStats,
  UnfinishedStatsResponse,
  WaitsResponse,
  WorkflowDescription,
  WorkflowsResponse,
} from "./types";

export interface ApiError extends Error {
  status?: number;
}

async function api<T = unknown>(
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
      (typeof data?.message === "string" && data.message) || `${res.status} ${res.statusText}`;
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

/** Rows in one page of history or statistics. */
export const PAGE_SIZE = 50;

export interface PageRequest {
  offset: number;
  limit: number;
  /** The time to show the list as of, or `null` for now. */
  asOf: string | null;
  signal: AbortSignal;
}

export interface ServerPage<T> {
  rows: T[];
  /** Every matching row on the server. */
  total: number;
  /** The server time these rows describe. Later pages send it, so changes do not shift them. */
  asOf: string;
}

type Query = Record<string, string | number | boolean | null>;

function withQuery(path: string, params: Query): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null) query.set(key, String(value));
  }
  return `${path}?${query}`;
}

async function fetchJobs(baseUrl: string, query: Query, signal?: AbortSignal): Promise<ServerPage<JobSummary>> {
  const res = await api<JobsResponse>("GET", withQuery("/api/jobs", query), undefined, baseUrl, signal);
  if (res.total == null) throw new Error("Missing /api/jobs total");
  return { rows: res.jobs, total: res.total, asOf: res.as_of };
}

/** Load open or related jobs as of the first page, whose total lets the rest load together. */
export async function fetchAllJobs(baseUrl: string, filter: { ended: false } | { related_to: string }) {
  const limit = 500;
  const first = await fetchJobs(baseUrl, { ...filter, limit, offset: 0 });
  const rest = [];
  for (let offset = limit; offset < first.total; offset += limit) {
    rest.push(fetchJobs(baseUrl, { ...filter, limit, offset, as_of: first.asOf }));
  }
  const jobs = [first, ...await Promise.all(rest)].flatMap((page) => page.rows);
  // Later pages still list the jobs that have ended since the first one.
  return "ended" in filter ? jobs.filter((job) => !TERMINAL.has(job.phase)) : jobs;
}

export function fetchEndedJobs(
  baseUrl: string,
  query: HistoryQuery,
  { offset, limit, asOf, signal }: PageRequest,
) {
  // A sleeping peer can look live while never answering. Do not let it hold up the others.
  const limited = AbortSignal.any([signal, AbortSignal.timeout(5000)]);
  return fetchJobs(baseUrl, { ended: true, ...query, offset, limit, as_of: asOf }, limited);
}

export async function fetchGroups(baseUrl: string): Promise<GroupSummary[]> {
  return (await api<GroupsResponse>("GET", "/api/groups", undefined, baseUrl)).groups;
}

export async function fetchDeviceHealth(baseUrl: string): Promise<HealthResponse | null> {
  try {
    return await api<HealthResponse>("GET", "/api/health", undefined, baseUrl);
  } catch {
    return null;
  }
}

export async function fetchOpenWaits(baseUrl: string): Promise<OpenWait[]> {
  const res = await api<WaitsResponse>("GET", "/api/waits", undefined, baseUrl);
  return res.waits;
}

export async function fetchDeviceWorkflows(
  baseUrl: string,
): Promise<Map<string, WorkflowDescription>> {
  const res = await api<WorkflowsResponse>(
    "GET",
    "/api/workflows",
    undefined,
    baseUrl,
  );
  return new Map(res.workflows.map((wf) => [wf.name, wf]));
}

function replayEvent(raw: JobEventsResponse["events"][number]): RunEvent {
  const { type, seq, ts, job_id } = raw;
  if (!isNonNegInt(seq) || typeof ts !== "string" || typeof job_id !== "string" ||
      typeof type !== "string") {
    throw new Error("Malformed job event header");
  }
  // Preserve unfamiliar variants as timeline notes without reading their payloads.
  if (!SSE_TYPES.some((known) => known === type) ||
      ((type === "turn_started" || type === "turn_completed" || type === "agent_wait_opened") &&
        !isObj(raw.agent)) ||
      ((type === "wait_opened" || type === "agent_wait_opened") && !isObj(raw.wait)) ||
      (type === "reply_recorded" && !isObj(raw.reply))) {
    return { type: "unknown", originalType: type, seq, ts, job_id };
  }
  return raw as RunEvent;
}

export async function fetchAllJobEvents(
  baseUrl: string,
  jobId: string,
): Promise<{ events: RunEvent[]; truncated: boolean }> {
  const all: RunEvent[] = [];
  let afterSeq = 0;
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const res = await api<JobEventsResponse>(
      "GET",
      `/api/jobs/${jobId}/events?after_seq=${afterSeq}&limit=2000`,
      undefined,
      baseUrl,
    );
    const batch = res.events.map(replayEvent);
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
  return api<JobStatus>("GET", `/api/jobs/${jobId}`, undefined, baseUrl, signal);
}

export async function fetchJobArtifact(
  baseUrl: string,
  jobId: string,
  name: string,
): Promise<string> {
  const res = await fetch(`${baseUrl}/api/jobs/${jobId}/artifacts/${encodeURIComponent(name)}`);
  const text = await res.text();
  if (res.ok) return text;
  let msg = `${res.status} ${res.statusText}`;
  try {
    msg = (JSON.parse(text) as ErrorResponse).message || msg;
  } catch {
    /* ignore */
  }
  throw new Error(msg);
}

export function controlJob(
  baseUrl: string,
  jobId: string,
  action: "pause" | "resume" | "abandon",
): Promise<JobStatus> {
  return api<JobStatus>("POST", `/api/jobs/${jobId}/${action}`, undefined, baseUrl);
}

export function replyToWait(
  baseUrl: string,
  jobId: string,
  waitId: string,
  payload: ReplyRequest,
): Promise<JobStatus> {
  return api<JobStatus>(
    "POST",
    `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/reply`,
    payload,
    baseUrl,
  );
}

async function openLauncher(label: string, path: string, body: unknown, baseUrl: string) {
  const res = await api<LauncherResponse>("POST", path, body, baseUrl);
  const href = safeHref(res.url);
  if (!href) throw new Error(`${label} launcher returned an invalid URL`);
  return href;
}

export function openJobDiff(baseUrl: string, jobId: string): Promise<string> {
  return openLauncher("Diff", `/api/jobs/${jobId}/open-diff`, undefined, baseUrl);
}

export function openWaitReview(
  baseUrl: string,
  jobId: string,
  waitId: string,
  alternate: boolean,
): Promise<string> {
  return openLauncher(
    "Review",
    `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`,
    { alternate } satisfies OpenReviewRequest,
    baseUrl,
  );
}

/** The evaluation kind that Statistics shows and sorts by. */
export const RETROSPECTIVE = "pr_retrospective";

type StatsScope = { group: string | null; since: string | null; search: string | null };

/** Totals for the jobs that had ended by `asOf`. */
export function fetchStatsSummary(
  baseUrl: string,
  scope: StatsScope,
  asOf: string,
  signal: AbortSignal,
): Promise<StatsSummary> {
  const path = withQuery("/api/stats/summary", { ...scope, as_of: asOf });
  return api("GET", path, undefined, baseUrl, signal);
}

export async function fetchStats(
  baseUrl: string,
  query: Partial<StatsScope & StatsOrder> & ({ ended: true } | { job_ids: string }),
  { signal, asOf, offset, limit }: PageRequest,
): Promise<ServerPage<JobStats>> {
  const path = withQuery("/api/stats", {
    ...query,
    rating_kind: query.sort === "rating" ? RETROSPECTIVE : null,
    as_of: asOf,
    offset,
    limit,
  });
  const res = await api<StatsResponse>("GET", path, undefined, baseUrl, signal);
  if (!Array.isArray(res?.stats)) throw new Error("Malformed /api/stats response");
  for (const job of res.stats) {
    if (!isObj(job)) throw new Error("Malformed /api/stats row");
    if (!Array.isArray(job.evaluations) || !job.evaluations.every(isEvaluation)) {
      throw new Error("Malformed /api/stats evaluations");
    }
    if (
      !Array.isArray(job.triage_follow_up_ids) ||
      !job.triage_follow_up_ids.every((id) => typeof id === "string") ||
      typeof job.is_triage_follow_up !== "boolean" ||
      (job.is_triage_follow_up && typeof job.parent_job_id !== "string")
    ) {
      throw new Error("Malformed /api/stats triage links");
    }
  }
  return { rows: res.stats, total: res.total, asOf: res.as_of };
}

/** What to search, sort and total for every unfinished job. `fetchUnfinishedDetails` has the rest. */
export function fetchUnfinishedStats(
  baseUrl: string,
  scope: Omit<StatsScope, "search">,
  signal: AbortSignal,
): Promise<UnfinishedStatsResponse> {
  const path = withQuery("/api/stats/unfinished", { ...scope, rating_kind: RETROSPECTIVE });
  return api("GET", path, undefined, baseUrl, signal);
}

/** The full rows of `listed`, keeping its order and the values it had at `asOf`. */
export async function fetchUnfinishedDetails(
  baseUrl: string,
  listed: UnfinishedStats[],
  asOf: string,
  signal: AbortSignal,
): Promise<(JobStats & UnfinishedStats)[]> {
  if (listed.length === 0) return [];
  const query = { job_ids: listed.map((job) => job.job_id).join() };
  const page = { offset: 0, limit: listed.length, asOf, signal };
  const { rows } = await fetchStats(baseUrl, query, page);
  const details = new Map(rows.map((job) => [job.job_id, job]));
  return listed.map((job) => {
    const detail = details.get(job.job_id);
    if (!detail) throw new Error(`No statistics for job ${job.job_id}`);
    return { ...detail, ...job };
  });
}

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const isNonNegInt = (v: unknown): v is number =>
  typeof v === "number" && Number.isInteger(v) && v >= 0;
const hasInts = <K extends string>(keys: readonly K[]) => (v: unknown): v is Record<K, number> =>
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
  scores: (v) => isObj(v) && Object.keys(v).length > 0 &&
    Object.entries(v).every(([axis, score]) => nonBlank(axis) && Number.isFinite(score)),
  summary: nonBlank,
  created_at: nonBlank,
};

function isEvaluation(raw: unknown): raw is EvaluationStats {
  return isObj(raw) && Object.entries(EVALUATION_SHAPE).every(([k, check]) => check(raw[k]));
}

const CODING_STATS_SHAPE = {
  difficulty: (v: unknown) => v === null || v === "low" || v === "medium" || v === "high",
  coder_model: isOptStr,
  simplifier_model: isOptStr,
  stage1_review_rounds: isNonNegInt,
  stage1_findings: hasInts(["blocking", "non_blocking", "fixed", "deferred", "disagreed"]),
  stage3_fix_rounds: isNonNegInt,
  pr_number: isOptInt,
  pr_url: isOptStr,
  pr_merged: (v: unknown) => typeof v === "boolean",
  pr_comments: hasInts(["total", "fixed", "deferred", "disagreed", "open"]),
  commit_count: isOptInt,
  pre_simplify_diff: isDiffOrNull,
  post_simplify_diff: isDiffOrNull,
  final_diff: isDiffOrNull,
};

/** The backend does not type `workflow_stats`, so this type is whatever the checks above accept. */
export type CodingWorkflowStats = {
  [K in keyof typeof CODING_STATS_SHAPE]: (typeof CODING_STATS_SHAPE)[K] extends (
    v: unknown,
  ) => v is infer T
    ? T
    : never;
};

export function parseCodingStats(raw: unknown): CodingWorkflowStats | null {
  if (!isObj(raw)) return null;
  return Object.entries(CODING_STATS_SHAPE).every(([k, check]) => check(raw[k]))
    ? (raw as unknown as CodingWorkflowStats)
    : null;
}

export async function fetchDiscoverPeers(): Promise<DiscoveredPeer[]> {
  const res = await api<DiscoverResponse>("GET", "/api/devices/discover");
  return res.peers;
}

export async function fetchDevices(): Promise<{ selfName: string; devices: DeviceSummary[] }> {
  const res = await api<DevicesResponse>(
    "GET",
    "/api/devices",
  );
  return { selfName: res.self.name || "This device", devices: res.devices };
}

export function addDevice(payload: AddDeviceRequest): Promise<DeviceSummary> {
  return api<DeviceSummary>("POST", "/api/devices", payload);
}

export async function removeDevice(deviceId: string): Promise<void> {
  await api("DELETE", `/api/devices/${encodeURIComponent(deviceId)}`);
}

export interface DeviceEventHandlers {
  onOpen: () => void;
  onError: (closed: boolean) => void;
  onReady: () => void;
  onReset: () => void;
  onEvent: (event: RunEvent) => void;
  onParseError: () => void;
}

export function subscribeDeviceEvents(baseUrl: string, handlers: DeviceEventHandlers): () => void {
  const es = new EventSource(`${baseUrl}/api/events`);
  es.onopen = handlers.onOpen;
  es.onerror = () => handlers.onError(es.readyState === EventSource.CLOSED);
  es.addEventListener("ready", handlers.onReady);
  es.addEventListener("reset", handlers.onReset);
  for (const type of SSE_TYPES) {
    es.addEventListener(type, (msg) => {
      let event: RunEvent;
      try {
        event = JSON.parse((msg as MessageEvent).data) as RunEvent;
      } catch {
        handlers.onParseError();
        return;
      }
      handlers.onEvent(event);
    });
  }
  return () => es.close();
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
