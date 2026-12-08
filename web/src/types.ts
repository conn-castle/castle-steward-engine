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
  opened_at: string;
  answered?: boolean;
  wait: WaitPayload;
}

export interface OpenWaitSummary {
  job_id: string;
  wait_id: string;
  node: string;
  opened_at: string;
}

export interface ActiveTurn {
  node: string;
  session_name?: string;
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
}

export interface JobDetail extends JobSummary {
  target_path?: string | null;
  diff?: WaitRef | null;
  pending_waits?: PendingWait[];
  next_nodes?: string[];
  active_turns?: ActiveTurn[];
  last_error?: string | null;
  state?: {
    input?: {
      checkout?: string;
    };
  };
}

export interface RunEvent {
  seq: number;
  job_id: string;
  ts: string;
  type: string;
  node?: string | null;
  workflow?: string;
  group?: string;
  attempt?: number;
  turn_key?: string;
  session_name?: string;
  agent?: AgentInfo | null;
  status?: string;
  outcome?: string | null;
  error?: string | null;
  error_kind?: string | null;
  message?: string;
  provider?: string | null;
  code?: string;
  wait_id?: string;
  wait?: WaitPayload;
  reply?: {
    type?: string;
    text?: string;
    choice?: string;
    note?: string;
    approved?: boolean;
    comments?: unknown[];
    summary?: string;
  };
}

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
