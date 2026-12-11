import type { AgentSpec, DiffStats, JobStatus, JobSummary, PendingWait, Phase, RunEvent } from "./types";
import type { SortBy } from "./view-types";

export const TERMINAL = new Set(["completed", "abandoned"]);
export const PAUSABLE = new Set(["queued", "running", "waiting"]);
export const RESUMABLE = new Set(["paused", "failed"]);
export const NON_ABANDONABLE = new Set(["completed", "abandoned", "abandoning"]);

export function canReplyToWaits(job: Pick<JobSummary, "ended_at" | "desired_state" | "last_error">): boolean {
  return job.ended_at === null && job.desired_state !== "abandoned" && job.last_error === null;
}

export function getReplyableWaits(job: JobStatus | null): PendingWait[] {
  return job && canReplyToWaits(job)
    ? (job.pending_waits || []).filter((wait) => !wait.answered)
    : [];
}

export const SSE_TYPES = [
  "job_created",
  "job_started",
  "job_queued",
  "job_waiting",
  "job_pausing",
  "job_paused",
  "job_resumed",
  "job_abandon_requested",
  "job_abandoned",
  "job_completed",
  "job_failed",
  "job_warning",
  "step_started",
  "step_completed",
  "turn_started",
  "turn_completed",
  "wait_opened",
  "agent_wait_opened",
  "wait_withdrawn",
  "reply_recorded",
] as const satisfies readonly RunEvent["type"][];

export const SORT_LABELS: Record<SortBy, string> = {
  updated: "Recently updated",
  created: "Newest first",
  wait_age: "Longest waiting",
};

const ACRONYMS: Record<string, string> = {
  pr: "PR",
  html: "HTML",
  ci: "CI",
  mcp: "MCP",
  api: "API",
};

export function humanizeNode(name: string | null | undefined): string {
  if (!name) return "";
  return String(name)
    .split("_")
    .filter(Boolean)
    .map((word, idx) => {
      const lower = word.toLowerCase();
      if (ACRONYMS[lower]) return ACRONYMS[lower];
      return idx === 0 ? lower[0].toUpperCase() + lower.slice(1) : lower;
    })
    .join(" ");
}

export function waitStepLabel(node: string | null | undefined): string {
  let raw = String(node || "");
  if (raw.startsWith("escalate_")) raw = raw.slice("escalate_".length);
  else if (raw.startsWith("ask_")) raw = raw.slice("ask_".length);
  return humanizeNode(raw);
}

export function shortId(id: string | null | undefined): string {
  return String(id || "").slice(0, 8);
}

export function jobTitle(job: Pick<JobSummary, "title" | "workflow" | "job_id">): string {
  return job.title || `${job.workflow} · ${shortId(job.job_id)}`;
}

export function formatAge(iso: string | null | undefined, nowMs = Date.now()): string {
  const ts = Date.parse(iso || "");
  if (Number.isNaN(ts)) return "";
  const secs = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (secs < 45) return "just now";
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  return hrs < 24 ? `${hrs}h ago` : `${Math.floor(hrs / 24)}d ago`;
}

export function formatClock(iso: string | null | undefined): string {
  const d = new Date(iso || "");
  return Number.isNaN(d.getTime())
    ? ""
    : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDuration(
  startIso: string | null | undefined,
  endIso: string | null | undefined,
): string {
  const a = Date.parse(startIso || "");
  const b = Date.parse(endIso || "");
  if (Number.isNaN(a) || Number.isNaN(b) || b < a) return "";
  const secs = Math.round((b - a) / 1000);
  return secs < 1 ? "<1s" : formatSeconds(secs);
}

export function formatSeconds(totalSeconds: number): string {
  const secs = Math.round(totalSeconds);
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  if (mins < 60) return rem ? `${mins}m ${rem}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remM = mins % 60;
  return remM ? `${hrs}h ${remM}m` : `${hrs}h`;
}

export function formatCost(usd: number | null): string {
  return usd === null ? "\u2014" : `$${usd.toFixed(2)}`;
}

export function formatDiffStats(diff: DiffStats | null): string {
  return diff ? `${diff.files}f +${diff.added}/-${diff.deleted}` : "\u2014";
}

export type StatsStatus = "completed" | "merged_with_issue" | "failed" | "abandoned" | "ongoing";

export const STATS_STATUS_LABELS: Record<StatsStatus, string> = {
  completed: "Completed",
  merged_with_issue: "Merged with issue",
  failed: "Failed",
  abandoned: "Abandoned",
  ongoing: "Ongoing",
};

export function statsStatus(phase: Phase, prMerged: boolean): StatsStatus {
  if (phase === "completed") return "completed";
  if (phase === "failed" || phase === "abandoned" || phase === "abandoning") {
    return prMerged ? "merged_with_issue" : phase === "failed" ? "failed" : "abandoned";
  }
  return "ongoing";
}

export function formatSessionLabel(sessionName: string | null | undefined): string {
  if (!sessionName) return "";
  const parts = String(sessionName).split(":").filter(Boolean);
  if (parts.length <= 1) return parts[0] || "";
  if (parts[0] === "orchestrator" && parts[1]) {
    return `orchestrator · ${parts[1].replaceAll("_", " ")}`;
  }
  return parts.join(" · ").replaceAll("_", " ");
}

export function formatAgentModel(agent: AgentSpec | null | undefined): string {
  if (!agent) return "agent";
  const model = agent.model || agent.agent;
  return agent.reasoning_effort ? `${model} · ${agent.reasoning_effort}` : model;
}

export function formatOutcomeLabel(
  status: string,
  outcome: string | null | undefined,
  errorKind: string | null | undefined,
): string {
  if (status === "running") return "running";
  if (status === "failed") {
    return errorKind && errorKind !== "turn_failed"
      ? `failed · ${errorKind.replaceAll("_", " ")}`
      : "failed";
  }
  if (status === "cancelled") return "cancelled";
  const labels: Record<string, string> = {
    submission: "submitted",
    question: "asked human",
    missing: "nudge needed",
    invalid: "invalid output",
    failed: "failed",
    cancelled: "cancelled",
  };
  return (outcome && labels[outcome]) || outcome || status;
}

export function relativeDisplayPath(rawPath: string | null | undefined, checkout: string): string {
  const path = String(rawPath || "");
  const root = String(checkout || "").replace(/\/+$/, "");
  if (root && path.startsWith(`${root}/`)) return path.slice(root.length + 1);
  const marker = "/.agent-layer/";
  const idx = path.lastIndexOf(marker);
  if (idx !== -1) return path.slice(idx + 1);
  const parts = path.split("/").filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : path;
}

export function eventNode(ev: RunEvent): string | null {
  return "node" in ev ? (ev.node ?? null) : null;
}

export function computeNodeRounds(events: RunEvent[]): {
  counts: Map<string, number>;
  roundBySeq: Map<number, number>;
} {
  const counts = new Map<string, number>();
  const roundBySeq = new Map<number, number>();
  let activeTurnNode: string | null = null;
  let waveSessions = new Set<string>();

  for (const ev of events || []) {
    const node = eventNode(ev);
    if (!node) continue;

    if (ev.type === "turn_started") {
      // Only a task's initial turn (`turn_index === 0`, attempt 1) starts a new round;
      // follow-ups (nudges/agent questions) and retries stay in the same visit.
      const isInitialTaskTurn = ev.attempt === 1 && ev.turn_index === 0;
      if (isInitialTaskTurn) {
        const key = ev.session_name;
        if (activeTurnNode !== node || waveSessions.has(key)) {
          counts.set(node, (counts.get(node) || 0) + 1);
          activeTurnNode = node;
          waveSessions = new Set([key]);
        } else {
          waveSessions.add(key);
        }
      }
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (ev.type === "turn_completed" || ev.type === "agent_wait_opened") {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (ev.type === "reply_recorded" && activeTurnNode === node) {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (activeTurnNode !== null && node !== activeTurnNode) {
      activeTurnNode = null;
      waveSessions = new Set();
    }

    if (ev.type === "step_started" || ev.type === "wait_opened") {
      const next = (counts.get(node) || 0) + 1;
      counts.set(node, next);
      roundBySeq.set(ev.seq, next);
    } else {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
    }
  }
  return { counts, roundBySeq };
}

export interface TimelineStepItem {
  kind: "step";
  key: string;
  node: string;
  round: number;
  nodeTotal: number;
  startedAt: string;
  endedAt: string | null;
  status: "running" | "completed" | "failed" | "interrupted";
}

export interface TimelineTurnItem {
  kind: "turn";
  key: string;
  node: string;
  round: number;
  nodeTotal: number;
  attempt: number;
  isFollowUp: boolean;
  sessionName?: string;
  agent?: AgentSpec | null;
  startedAt: string;
  endedAt: string | null;
  status: string;
  outcome: string | null;
  error: string | null;
  errorKind: string | null;
}

export interface TimelineStepGroupItem {
  kind: "step-group";
  key: string;
  node: string;
  steps: TimelineStepItem[];
  startedAt: string;
  endedAt: string | null;
}

export interface TimelineRawItem {
  kind: "raw";
  key: string;
  node: string | null;
  round: number;
  nodeTotal: number;
  ev: RunEvent;
}

export type TimelineItem =
  | TimelineStepItem
  | TimelineStepGroupItem
  | TimelineTurnItem
  | TimelineRawItem;

export function buildTimelineItems(events: RunEvent[]): TimelineItem[] {
  const { counts: totalRounds, roundBySeq } = computeNodeRounds(events);
  const items: TimelineItem[] = [];
  const openSteps = new Map<string, TimelineStepItem>();
  const openTurns = new Map<string, TimelineTurnItem>();

  for (const ev of events || []) {
    const node = eventNode(ev);
    const round = roundBySeq.get(ev.seq) || 1;
    const nodeTotal = node ? totalRounds.get(node) || 1 : 1;

    if (ev.type === "step_started") {
      const prev = openSteps.get(ev.node);
      if (prev) {
        prev.status = "interrupted";
        prev.endedAt = ev.ts;
      }
      const item: TimelineStepItem = {
        kind: "step",
        key: `step-${ev.seq}`,
        node: ev.node,
        round,
        nodeTotal,
        startedAt: ev.ts,
        endedAt: null,
        status: "running",
      };
      items.push(item);
      openSteps.set(ev.node, item);
      continue;
    }
    if (ev.type === "step_completed") {
      const open = openSteps.get(ev.node);
      if (open) {
        open.endedAt = ev.ts;
        open.status = "completed";
        openSteps.delete(ev.node);
      } else {
        items.push({
          kind: "step",
          key: `step-${ev.seq}`,
          node: ev.node,
          round,
          nodeTotal,
          startedAt: ev.ts,
          endedAt: ev.ts,
          status: "completed",
        });
      }
      continue;
    }
    if (ev.type === "job_failed" || ev.type === "job_paused" || ev.type === "job_abandoned") {
      const nextStatus = ev.type === "job_failed" ? "failed" : "interrupted";
      for (const open of openSteps.values()) {
        open.status = nextStatus;
        open.endedAt = ev.ts;
      }
      openSteps.clear();
    }
    if (ev.type === "turn_started") {
      const key = `${ev.turn_key}:${ev.attempt}`;
      const item: TimelineTurnItem = {
        kind: "turn",
        key: `turn-${ev.seq}`,
        node: ev.node,
        round,
        nodeTotal,
        attempt: ev.attempt,
        isFollowUp: ev.turn_index > 0,
        sessionName: ev.session_name,
        agent: ev.agent,
        startedAt: ev.ts,
        endedAt: null,
        status: "running",
        outcome: null,
        error: null,
        errorKind: null,
      };
      items.push(item);
      openTurns.set(key, item);
      continue;
    }
    if (ev.type === "turn_completed") {
      const key = `${ev.turn_key}:${ev.attempt}`;
      const open = openTurns.get(key);
      if (open) {
        open.endedAt = ev.ts;
        open.status = ev.status;
        open.outcome = ev.outcome;
        open.error = ev.error ?? null;
        open.errorKind = ev.error_kind ?? null;
        openTurns.delete(key);
      } else {
        items.push({
          kind: "turn",
          key: `turn-${ev.seq}`,
          node: ev.node,
          round,
          nodeTotal,
          attempt: ev.attempt,
          isFollowUp: ev.turn_index > 0,
          sessionName: ev.session_name,
          agent: ev.agent,
          startedAt: ev.ts,
          endedAt: ev.ts,
          status: ev.status,
          outcome: ev.outcome,
          error: ev.error ?? null,
          errorKind: ev.error_kind ?? null,
        });
      }
      continue;
    }
    items.push({ kind: "raw", key: `raw-${ev.seq}`, node, round, nodeTotal, ev });
  }
  const grouped: TimelineItem[] = [];
  let i = 0;
  while (i < items.length) {
    const first = items[i];
    if (first.kind === "step" && first.status === "completed") {
      let j = i + 1;
      while (
        j < items.length &&
        items[j].kind === "step" &&
        (items[j] as TimelineStepItem).status === "completed" &&
        items[j].node === first.node
      ) {
        j += 1;
      }
      if (j - i >= 2) {
        const run = items.slice(i, j) as TimelineStepItem[];
        grouped.push({
          kind: "step-group",
          key: `step-group-${run[0].key}`,
          node: first.node,
          steps: run,
          startedAt: run[0].startedAt,
          endedAt: run[run.length - 1].endedAt,
        });
        i = j;
        continue;
      }
    }
    grouped.push(first);
    i += 1;
  }
  return grouped;
}

export function findWaitAgentLabel(events: RunEvent[], waitId: string): string | null {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const ev = events[i];
    if (ev.type === "agent_wait_opened" && ev.wait_id === waitId && ev.agent) {
      return formatAgentModel(ev.agent);
    }
  }
  return null;
}
