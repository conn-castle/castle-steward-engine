import type { ChoiceOption, GroupSummary, JobStatus, JobSummary, OpenWait, WaitBadge, RunEvent as CurrentEvent, WorkflowDescription } from "./types";

// Replayed turns can predate the turn index. An absent index does not establish a new round.
type StoredEvent<T> = T extends { turn_index: number }
  ? Omit<T, "turn_index"> & { turn_index?: number }
  : T;
type UnknownEvent = Pick<CurrentEvent, "seq" | "ts" | "job_id"> & {
  type: "unknown";
  originalType: string;
};
export type RunEvent = StoredEvent<CurrentEvent> | UnknownEvent;

export type ThemeFamily = "swiss" | "classic";
export type ColorMode = "light" | "dark";
export type SortBy = "updated" | "created" | "oldest" | "cost" | "wait_age";
export type GroupTab = "active" | "history";
export type DeviceStatus = "connecting" | "live" | "reconnecting" | "offline";

export type OldestWaitMap = Map<string, { timestamp: number; badge: WaitBadge | null }>;

export interface HistoryQuery {
  group: string | null;
  search: string | null;
  sort: "created" | "updated" | "cost";
  descending: boolean;
}

export interface StatsOrder {
  sort: "created" | "cost" | "engine_time" | "human_wait" | "rating";
  descending: boolean;
}

export interface DeviceInfo {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
  status: DeviceStatus;
  loaded: boolean;
  /** Every open job, and the ended jobs that this page has watched or opened. */
  jobs: JobSummary[];
  groups: GroupSummary[];
  openWaits: OpenWait[];
  workflowMap: Map<string, WorkflowDescription>;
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
  search: string;
  deviceFilter: string | null;
}

export type ModalState =
  | { kind: "manage_devices"; name: string; url: string }
  | { kind: "confirm_reply"; options: ChoiceOption[]; submit: () => void; waitKey: string }
  | { kind: "abandon"; deviceId: string; job: JobStatus }
  | { kind: "view_artifact"; name: string; label: string; content: string; loading: boolean };

export const EMPTY_DRAFT: WaitDraft = { answers: [], summary: "" };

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
