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
export type SortBy = "updated" | "created" | "wait_age";
export type GroupTab = "active" | "history";
export type DeviceStatus = "connecting" | "live" | "reconnecting" | "offline";

export type OldestWaitMap = Map<string, { timestamp: number; badge: WaitBadge | null }>;

/** One server-paged list of ended jobs. */
export interface HistoryQuery {
  group: string | null;
  sort: "created" | "updated";
}

export interface HistoryPage {
  /** Jobs loaded so far, which is the offset of the next page. */
  loaded: number;
  /** Sort time of the oldest loaded job: Infinity before the first page, -Infinity after the last. */
  oldest: number;
  loading: boolean;
  error: string | null;
}

export interface DeviceInfo {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
  status: DeviceStatus;
  loaded: boolean;
  /** Every open job, and only the ended jobs loaded so far. */
  jobs: JobSummary[];
  groups: GroupSummary[];
  /** Loaded extent of each history list, by `historyKey`. */
  history: Record<string, HistoryPage>;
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
