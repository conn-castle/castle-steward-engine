import type { JobStatus, JobSummary, OpenWait, WorkflowDescription } from "./types";

export type ThemeFamily = "swiss" | "classic";
export type ColorMode = "light" | "dark";
export type SortBy = "updated" | "created" | "wait_age";
export type GroupTab = "active" | "history";
export type DeviceStatus = "connecting" | "live" | "reconnecting" | "offline";

export interface DeviceInfo {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
  status: DeviceStatus;
  loaded: boolean;
  jobs: JobSummary[];
  openWaits: OpenWait[];
  workflowMap: Map<string, WorkflowDescription>;
  jobsTruncated: boolean;
  drainingFor: string | null;
}

export interface JobWithDevice extends JobSummary {
  _device: DeviceInfo;
}

export interface QuestionDraft {
  mode: "option" | "other" | null;
  choice: string;
  text: string;
}

export interface WaitDraft {
  answers: QuestionDraft[];
  summary: string;
}

export type ModalState =
  | { kind: "manage_devices"; name: string; url: string }
  | { kind: "abandon"; deviceId: string; job: JobStatus }
  | { kind: "fresh_retry"; deviceId: string; job: JobStatus }
  | { kind: "view_artifact"; name: string; label: string; content: string; loading: boolean };
