export type ThemeFamily = "swiss" | "classic";
export type ColorMode = "light" | "dark";
export type SortBy = "updated" | "created" | "wait_age";
export type GroupTab = "active" | "history";
export type DeviceStatus = "connecting" | "live" | "reconnecting" | "offline";

export interface AgentInfo {
  agent: string;
  model?: string | null;
  reasoning_effort?: string | null;
}

export interface LinkRef {
  type: "link";
  url: string;
  label?: string | null;
}

export interface ArtifactRef {
  type: "artifact";
  name: string;
  label?: string | null;
}

export interface FileOrPatchRef {
  type: "file" | "patch";
  path: string;
  label?: string | null;
}

export interface CommitDiffRef {
  type: "commit_diff";
  repo: string;
  base: string;
  head: string;
  merge_base?: boolean;
  label?: string | null;
}

export interface WorkingTreeDiffRef {
  type: "working_tree_diff";
  repo: string;
  base: string;
  label?: string | null;
}

export type WaitRef =
  | LinkRef
  | ArtifactRef
  | FileOrPatchRef
  | CommitDiffRef
  | WorkingTreeDiffRef;

export interface ChoiceOption {
  id: string;
  label: string;
  note?: "none" | "optional" | "required";
}

export interface BaseWaitPayload {
  type: "text" | "choice" | "code_review" | "html_review";
  question: string;
  context?: string | null;
  links?: WaitRef[];
  is_escalation?: boolean;
  version?: string | null;
}

export interface TextWaitPayload extends BaseWaitPayload {
  type: "text";
}

export interface ChoiceWaitPayload extends BaseWaitPayload {
  type: "choice";
  options: ChoiceOption[];
}

export interface CodeReviewWaitPayload extends BaseWaitPayload {
  type: "code_review";
  diff: WaitRef;
}

export interface HtmlReviewWaitPayload extends BaseWaitPayload {
  type: "html_review";
  page: WaitRef;
}

export type WaitPayload =
  | TextWaitPayload
  | ChoiceWaitPayload
  | CodeReviewWaitPayload
  | HtmlReviewWaitPayload;

export interface PendingWait {
  wait_id: string;
  node: string;
  session_name?: string | null;
  opened_at: string;
  answered?: boolean;
  wait: WaitPayload;
}

export interface OpenWaitSummary {
  job_id: string;
  wait_id: string;
  node: string;
  session_name?: string | null;
  opened_at: string;
}

export interface TextWaitReply {
  type: "text";
  text: string;
}

export interface ChoiceWaitReply {
  type: "choice";
  choice: string;
  note?: string | null;
}

export interface CodeReviewWaitReply {
  type: "code_review";
  approved: boolean;
  comments?: unknown[];
  summary?: string | null;
}

export interface HtmlReviewWaitReply {
  type: "html_review";
  approved: boolean;
  comments?: unknown[];
  summary?: string | null;
}

export type WaitReply =
  | TextWaitReply
  | ChoiceWaitReply
  | CodeReviewWaitReply
  | HtmlReviewWaitReply;

export interface ActiveTurn {
  node: string;
  session_name?: string;
}

export type CostKind = "provider_reported" | "estimated_api_equivalent";

export interface TurnUsage {
  model: string;
  input_tokens: number;
  output_tokens: number;
  cached_input_tokens?: number | null;
  cache_creation_tokens?: number | null;
  cost_usd?: number | null;
  cost_kind?: CostKind | null;
}

export interface JobSummary {
  job_id: string;
  workflow: string;
  group: string;
  title?: string | null;
  phase: string;
  created_at: string;
  updated_at: string;
  warning_count: number;
  cost_usd?: number | null;
}

export interface JobDetail extends JobSummary {
  target_path?: string | null;
  diff?: WaitRef | null;
  pending_waits?: PendingWait[];
  next_nodes?: string[];
  active_turns?: ActiveTurn[];
  last_error?: string | null;
}

export interface EventBase {
  seq: number;
  job_id: string;
  ts: string;
}

export interface JobCreatedEvent extends EventBase {
  type: "job_created";
  workflow: string;
  group: string;
  title?: string | null;
}

export type JobLifecycleEventType =
  | "job_started"
  | "job_waiting"
  | "job_pausing"
  | "job_paused"
  | "job_resumed"
  | "job_abandon_requested"
  | "job_abandoned"
  | "job_completed";

export interface JobLifecycleEvent extends EventBase {
  type: JobLifecycleEventType;
}

export interface JobFailedEvent extends EventBase {
  type: "job_failed";
  error: string;
  error_kind?: string | null;
  provider?: string | null;
  al_invocation_id?: string | null;
}

export interface JobWarningEvent extends EventBase {
  type: "job_warning";
  code: string;
  message: string;
  node?: string | null;
  provider?: string | null;
  details?: Record<string, unknown>;
}

export interface StepEvent extends EventBase {
  type: "step_started" | "step_completed";
  node: string;
}

export interface TurnStartedEvent extends EventBase {
  type: "turn_started";
  node: string;
  session_name: string;
  turn_key: string;
  turn_index: number;
  attempt: number;
  agent: AgentInfo;
}

export interface TurnCompletedEvent extends EventBase {
  type: "turn_completed";
  node: string;
  session_name: string;
  turn_key: string;
  turn_index: number;
  attempt: number;
  agent: AgentInfo;
  status: string;
  outcome: string;
  error?: string | null;
  error_kind?: string | null;
  al_invocation_id?: string | null;
  usage?: TurnUsage | null;
}

export interface WaitOpenedEvent extends EventBase {
  type: "wait_opened";
  wait_id: string;
  node: string;
  wait: WaitPayload;
}

export interface AgentWaitOpenedEvent extends EventBase {
  type: "agent_wait_opened";
  wait_id: string;
  node: string;
  session_name: string;
  agent: AgentInfo;
  wait: WaitPayload;
}

export interface WaitWithdrawnEvent extends EventBase {
  type: "wait_withdrawn";
  wait_id: string;
  node: string;
}

export interface ReplyRecordedEvent extends EventBase {
  type: "reply_recorded";
  wait_id: string;
  node: string;
  reply: WaitReply;
}

export type RunEvent =
  | JobCreatedEvent
  | JobLifecycleEvent
  | JobFailedEvent
  | JobWarningEvent
  | StepEvent
  | TurnStartedEvent
  | TurnCompletedEvent
  | WaitOpenedEvent
  | AgentWaitOpenedEvent
  | WaitWithdrawnEvent
  | ReplyRecordedEvent;

export interface WorkflowNode {
  name: string;
  kind: string;
  role?: string | null;
}

export interface WorkflowFanOut {
  src: string;
  dst: string;
}

export interface WorkflowBranch {
  src: string;
  targets?: Record<string, string>;
}

export interface WorkflowDescription {
  name: string;
  entry_node?: string | null;
  nodes: WorkflowNode[];
  edges?: [string, string][];
  fan_outs?: WorkflowFanOut[];
  branches?: WorkflowBranch[];
}

export interface DeviceInfo {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
  status: DeviceStatus;
  loaded: boolean;
  jobs: JobSummary[];
  openWaits: OpenWaitSummary[];
  workflowMap: Map<string, WorkflowDescription>;
  jobsTruncated: boolean;
}

export interface JobWithDevice extends JobSummary {
  _device: DeviceInfo;
}

export interface WaitDraft {
  text: string;
  choice: string;
  note: string;
  summary: string;
}

export interface DiscoveredPeer {
  name: string;
  url: string;
  online: boolean;
}

export type ModalState =
  | { kind: "manage_devices" }
  | { kind: "abandon"; deviceId: string; job: JobDetail }
  | { kind: "view_artifact"; name: string; label: string; content: string; loading: boolean };
