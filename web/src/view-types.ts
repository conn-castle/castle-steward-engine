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

export interface NotFoundState {
  jobId: string;
  deviceId: string | null;
  heading: string;
  detail: string;
  retryable: boolean;
}

export interface ViewFilterState {
  scope: string;
  groupTab: GroupTab;
  sortBy: SortBy;
  deviceFilter: string | null;
}

export type ModalState =
  | { kind: "manage_devices"; name: string; url: string }
  | { kind: "abandon"; deviceId: string; job: JobStatus }
  | { kind: "view_artifact"; name: string; label: string; content: string; loading: boolean };

export const EMPTY_DRAFT: WaitDraft = { answers: [], summary: "" };

export function hasWaitDraft(draft: WaitDraft | undefined): boolean {
  return (
    draft !== undefined &&
    (draft.summary !== "" ||
      draft.answers.some((answer) => answer.mode !== null || answer.text !== ""))
  );
}

export function readPreference(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function savePreference(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Keep preferences in memory when browser storage is unavailable.
  }
}
