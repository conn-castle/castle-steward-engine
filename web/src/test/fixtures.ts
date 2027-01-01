import type { JobStatus, JobSummary, QuestionsWait } from "../types";
import type { DeviceInfo } from "../view-types";

export const jobSummaryDefaults = {
  desired_state: "active",
  title: null,
  parent_job_id: null,
  last_error: null,
  ended_at: null,
  cost_usd: null,
} satisfies Partial<JobSummary>;

export function makeJob(job_id: string, title: string | null, fields: Partial<JobStatus> = {}): JobStatus {
  return {
    ...jobSummaryDefaults, job_id, title, workflow: "code", group: "repo", phase: "running",
    created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z", warning_count: 0,
    input: {}, workflow_stats: null, target_path: null, diff: null,
    next_nodes: [], pending_waits: [], active_turns: [],
    ...fields,
  };
}

export const makeWaitJob = () => makeJob("11111111-1111-4111-8111-111111111111", null, {
  workflow: "ship", phase: "waiting",
});

export const workflowDefaults = () => ({ branches: [], fan_outs: [], input_schema: {} });

export function textWait(prompt: string): QuestionsWait {
  return { type: "questions", questions: [{ prompt }] };
}

export const makeLocalDevice = (): DeviceInfo => ({
  id: "local",
  isLocal: true,
  name: "host",
  baseUrl: "",
  status: "live",
  loaded: true,
  jobs: [],
  groups: [],
  history: {},
  openWaits: [],
  workflowMap: new Map(),
  drainingFor: null,
});
