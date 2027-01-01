import { useEffect, useRef, useState } from "react";
import {
  addDevice as apiAddDevice,
  type ApiError,
  fetchDeviceHealth,
  fetchDevices,
  fetchDeviceWorkflows,
  fetchEndedJobs,
  fetchGroups,
  fetchJobDetail,
  fetchOpenJobs,
  fetchOpenWaits,
  fetchRelatedJobs,
  MAX_PAGE_SIZE,
  PAGE_SIZE,
  removeDevice as apiRemoveDevice,
  subscribeDeviceEvents,
} from "../api";
import { errorText, getReplyableWaits, NEEDS_ATTENTION, NON_REPLYABLE, TERMINAL, waitBadge } from "../format";
import type { DeviceSummary, JobStatus, JobSummary } from "../types";
import type { RunEvent, DeviceInfo, DeviceStatus, HistoryPage, HistoryQuery, JobWithDevice, OldestWaitMap, ViewFilterState } from "../view-types";

export interface DeviceSyncListener {
  onEvent(deviceId: string, ev: RunEvent): void;
  onJob(deviceId: string, job: JobStatus): void;
  onRefreshed(
    deviceId: string,
    result: {
      full: boolean;
      reloadEvents: boolean;
      error?: string;
      failedJobs?: ReadonlyMap<string, { message: string; notFound: boolean }>;
      settled?: boolean;
    },
  ): Promise<void>;
}

interface DeviceRuntime {
  closeStream: (() => void) | null;
  hasOpenedStream: boolean;
  healthRequestId: number;
  appliedHealthRequestId: number;
  workflowsLoaded: boolean;
  workflowsInFlight: boolean;
  refreshTimer: number | null;
  reconnectTimer: number | null;
  // Work for the next debounced refresh. A failed full refresh stays pending.
  fullPending: boolean;
  groupsPending: boolean;
  dirtyJobIds: Set<string>;
  // Each job's latest transition, and the request number current when it arrived.
  transitions: Map<string, { event: RunEvent; requestSeq: number }>;
  eventsReloadPending: boolean;
  // Request numbers of the last applied responses, so stale ones cannot overwrite newer data.
  fullSeq: number;
  jobSeq: Map<string, number>;
}

export function createDeviceInfo(opts: {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
}): DeviceInfo {
  return {
    ...opts,
    status: "connecting",
    loaded: false,
    jobs: [],
    groups: [],
    history: {},
    openWaits: [],
    workflowMap: new Map(),
    drainingFor: null,
  };
}

function upsertJob(dev: DeviceInfo, job: JobStatus, insert: boolean): DeviceInfo {
  const { job_id, workflow, group, title } = job;
  const exists = dev.jobs.some((j) => j.job_id === job_id);
  if (!exists && !insert) return dev;
  // Mirror /api/waits: unanswered waits on jobs that can still accept replies.
  const waits = job.last_error == null ? getReplyableWaits(job) : [];
  return {
    ...dev,
    jobs: exists ? dev.jobs.map((j) => (j.job_id === job_id ? job : j)) : [job, ...dev.jobs],
    openWaits: [
      ...dev.openWaits.filter((w) => w.job_id !== job_id),
      ...waits.map((w) => ({ ...w, job_id, workflow, group, title })),
    ],
  };
}

const sortTime = (job: JobSummary, sort: HistoryQuery["sort"]) =>
  Date.parse(sort === "created" ? job.created_at : job.updated_at);

export const historyKey = ({ group, sort }: HistoryQuery) => `${sort}:${group ?? ""}`;

/** The history list this view shows, if any. */
export function historyQuery({ scope, groupTab, sortBy }: ViewFilterState): HistoryQuery | null {
  const sort = sortBy === "created" ? "created" : "updated";
  if (scope === "history") return { group: null, sort };
  return scope.startsWith("group:") && groupTab === "history" ? { group: scope.slice(6), sort } : null;
}

/** The shown history's loaded extent on each device that can still load more. */
export function historyPages(devices: DeviceInfo[], view: ViewFilterState): HistoryPage[] {
  const query = historyQuery(view);
  if (!query) return [];
  return getActiveDevices(devices, view.deviceFilter)
    .filter((d) => d.status !== "offline")
    .flatMap((d) => d.history[historyKey(query)] ?? []);
}

/**
 * Where to stop showing rows merged from several devices. A device can still have unloaded rows
 * older than its oldest loaded one, so anything older than that would leave gaps.
 */
export const pageCutoff = (oldest: number[]) =>
  Math.max(-Infinity, ...oldest.filter((time) => time !== Infinity));

export function getActiveDevices(devices: DeviceInfo[], deviceFilter: string | null): DeviceInfo[] {
  return deviceFilter ? devices.filter((d) => d.id === deviceFilter) : devices;
}

export function buildVisiblePool(
  devices: DeviceInfo[],
  deviceFilter: string | null,
): JobWithDevice[] {
  const out: JobWithDevice[] = [];
  for (const dev of getActiveDevices(devices, deviceFilter)) {
    for (const job of dev.jobs) out.push({ ...job, _device: dev });
  }
  return out;
}

export function buildOldestWaitMap(
  devices: DeviceInfo[],
  deviceFilter: string | null,
): OldestWaitMap {
  const map: OldestWaitMap = new Map();
  for (const dev of getActiveDevices(devices, deviceFilter)) {
    // Filter against current job phase so SSE phase transitions and older remote
    // devices cannot briefly display waits from stopped jobs before /api/waits refreshes.
    const replyable = new Set(
      dev.jobs.filter((j) => !NON_REPLYABLE.has(j.phase)).map((j) => j.job_id),
    );
    for (const w of dev.openWaits) {
      if (!replyable.has(w.job_id)) continue;
      const key = `${dev.id}:${w.job_id}`;
      const ts = Date.parse(w.opened_at);
      if (!Number.isNaN(ts) && (map.get(key)?.timestamp ?? Infinity) > ts) {
        map.set(key, { timestamp: ts, badge: waitBadge(w.wait, Boolean(w.session_name)) });
      }
    }
  }
  return map;
}

export function isInView(job: JobSummary, { scope, groupTab }: ViewFilterState): boolean {
  const ended = TERMINAL.has(job.phase);
  if (scope === "attention") return NEEDS_ATTENTION.has(job.phase);
  if (scope === "active") return !ended;
  if (scope === "history") return ended;
  return job.group === scope.slice(6) && ended === (groupTab === "history");
}

export function filterAndSortJobs(
  devices: DeviceInfo[],
  waitMap: OldestWaitMap,
  view: ViewFilterState,
): JobWithDevice[] {
  const { sortBy } = view;
  const query = historyQuery(view);
  const cutoff = pageCutoff(historyPages(devices, view).map((page) => page.oldest));
  const list = buildVisiblePool(devices, view.deviceFilter).filter((j) => {
    if (!isInView(j, view)) return false;
    if (!query) return true;
    const oldest = j._device.history[historyKey(query)]?.oldest ?? Infinity;
    return sortTime(j, query.sort) >= Math.max(cutoff, oldest);
  });
  return list.sort((a, b) => {
    if (sortBy === "created") return sortTime(b, "created") - sortTime(a, "created");
    if (sortBy === "wait_age") {
      const wa = waitMap.get(`${a._device.id}:${a.job_id}`)?.timestamp ?? Infinity;
      const wb = waitMap.get(`${b._device.id}:${b.job_id}`)?.timestamp ?? Infinity;
      if (wa !== wb) return wa - wb;
    }
    return sortTime(b, "updated") - sortTime(a, "updated");
  });
}

export function computeLivePill(
  devices: DeviceInfo[],
  bootError: string | null,
): { className: string; prefix: string; status: string } {
  if (bootError) return { className: "offline", prefix: "", status: "Error" };
  if (devices.length <= 1) {
    const status: DeviceStatus = devices[0]?.status || "connecting";
    return { className: status === "connecting" ? "" : status, prefix: "Devices · ", status };
  }
  const liveCount = devices.filter((d) => d.status === "live").length;
  const className =
    liveCount === devices.length ? "live" : liveCount > 0 ? "reconnecting" : "offline";
  return { className, prefix: "Devices · ", status: `${liveCount}/${devices.length} live` };
}

interface Notify {
  /** Unset while notifications are off. */
  show?: (device: DeviceInfo, event: RunEvent, job: JobSummary | undefined, isCurrent: () => boolean) => void;
  dismiss(deviceId: string, matches: (jobId: string) => boolean): void;
}

// Older events are replays after a reconnect or sleep, not live transitions.
export const FRESH_ALERT_MS = 60_000;

// A replay after a long sleep can touch thousands of jobs. Past this many, one full refresh is cheaper.
const MAX_JOB_REFRESHES = 20;
const GROUP_EVENTS = new Set<string>(["job_created", "job_completed", "job_abandoned"]);

// The job lock can still be held just after the job starts waiting or fails.
const needsAttention = (job: JobSummary, hasWait: boolean) =>
  NEEDS_ATTENTION.has(job.phase) ||
  ((job.phase === "running" || job.phase === "pausing") && (job.last_error != null || hasWait));

function createDeviceController(
  listener: { current: DeviceSyncListener | null },
  notify: { current: Notify | null },
  setDevices: (next: DeviceInfo[]) => void,
  setBootError: (err: string | null) => void,
  setLocalHealth: (next: { version: string; seq: number } | null) => void,
) {
  let devices: DeviceInfo[] = [];
  let disposed = false;
  let nextSeq = 0;
  let shownHistory: HistoryQuery | null = null;
  const runtimes = new Map<string, DeviceRuntime>();

  const commit = (next: DeviceInfo[]) => {
    devices = next;
    setDevices(next);
  };

  const updateDevice = (deviceId: string, updater: (dev: DeviceInfo) => DeviceInfo) => {
    commit(devices.map((d) => (d.id === deviceId ? updater(d) : d)));
  };

  const getRuntime = (deviceId: string): DeviceRuntime => {
    let rt = runtimes.get(deviceId);
    if (!rt) {
      rt = {
        closeStream: null,
        hasOpenedStream: false,
        healthRequestId: 0,
        appliedHealthRequestId: 0,
        workflowsLoaded: false,
        workflowsInFlight: false,
        refreshTimer: null,
        reconnectTimer: null,
        fullPending: false,
        groupsPending: false,
        dirtyJobIds: new Set(),
        transitions: new Map(),
        eventsReloadPending: false,
        fullSeq: 0,
        jobSeq: new Map(),
      };
      runtimes.set(deviceId, rt);
    }
    return rt;
  };

  const disconnect = (deviceId: string) => {
    const rt = runtimes.get(deviceId);
    if (!rt) return;
    rt.closeStream?.();
    rt.closeStream = null;
    if (rt.refreshTimer !== null) window.clearTimeout(rt.refreshTimer);
    if (rt.reconnectTimer !== null) window.clearTimeout(rt.reconnectTimer);
    runtimes.delete(deviceId);
  };

  const reserveSeq = () => ++nextSeq;

  const removeJob = (deviceId: string, jobId: string) => {
    runtimes.get(deviceId)?.transitions.delete(jobId);
    notify.current?.dismiss(deviceId, (id) => id === jobId);
    updateDevice(deviceId, (d) =>
      d.jobs.some((j) => j.job_id === jobId) || d.openWaits.some((w) => w.job_id === jobId)
        ? {
            ...d,
            jobs: d.jobs.filter((j) => j.job_id !== jobId),
            openWaits: d.openWaits.filter((w) => w.job_id !== jobId),
          }
        : d,
    );
  };

  const applyJob = (
    deviceId: string,
    job: JobStatus,
    { seq = ++nextSeq, insert = false }: { seq?: number; insert?: boolean } = {},
  ): boolean => {
    const rt = runtimes.get(deviceId);
    if (!rt || seq < Math.max(rt.fullSeq, rt.jobSeq.get(job.job_id) ?? 0)) return false;
    rt.jobSeq.set(job.job_id, seq);
    updateDevice(deviceId, (d) => upsertJob(d, job, insert));
    listener.current?.onJob(deviceId, job);
    return true;
  };

  const refreshJob = async (deviceId: string, jobId: string, { insert = false } = {}) => {
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev) return;
    const seq = ++nextSeq;
    const job = await fetchJobDetail(dev.baseUrl, jobId);
    if (!disposed) applyJob(deviceId, job, { seq, insert });
  };

  /** Add fetched rows, except where a job response requested after them is newer. */
  const mergeJobs = (deviceId: string, jobs: JobSummary[], seq: number) => {
    const { jobSeq } = getRuntime(deviceId);
    updateDevice(deviceId, (d) => {
      const byId = new Map(d.jobs.map((j) => [j.job_id, j]));
      for (const job of jobs) {
        if (!byId.has(job.job_id) || (jobSeq.get(job.job_id) ?? 0) <= seq) byId.set(job.job_id, job);
      }
      return { ...d, jobs: [...byId.values()] };
    });
  };

  /** Load the next page of the shown history, or reload what is already loaded of it. */
  const loadHistory = async (deviceId: string, { reload = false } = {}) => {
    const dev = devices.find((d) => d.id === deviceId);
    const query = shownHistory;
    if (!dev || !query) return;
    const rt = getRuntime(deviceId);
    const key = historyKey(query);
    const page = dev.history[key] ?? { loaded: 0, oldest: Infinity, loading: false, error: null };
    if (!reload && (page.loading || page.oldest === -Infinity)) return;
    const setPage = (next: HistoryPage) =>
      updateDevice(deviceId, (d) => ({ ...d, history: { ...d.history, [key]: next } }));
    setPage({ ...page, loading: true, error: null });
    const offset = reload ? 0 : page.loaded;
    const limit = reload ? Math.min(MAX_PAGE_SIZE, Math.max(PAGE_SIZE, page.loaded)) : PAGE_SIZE;
    const seq = ++nextSeq;
    try {
      const jobs = await fetchEndedJobs(dev.baseUrl, query, limit, offset);
      if (disposed || runtimes.get(deviceId) !== rt) return;
      const oldest = jobs.length < limit ? -Infinity : sortTime(jobs[jobs.length - 1], query.sort);
      mergeJobs(deviceId, jobs, seq);
      setPage({ loaded: offset + jobs.length, oldest, loading: false, error: null });
    } catch (err) {
      if (disposed || runtimes.get(deviceId) !== rt) return;
      const error = `Could not load history from ${dev.name}: ${errorText(err)}`;
      setPage({ ...page, loading: false, error });
    }
    await listener.current?.onRefreshed(deviceId, { full: false, reloadEvents: false, settled: true });
  };

  const ensureWorkflows = async (dev: DeviceInfo) => {
    const rt = getRuntime(dev.id);
    if (rt.workflowsLoaded || rt.workflowsInFlight) return;
    rt.workflowsInFlight = true;
    try {
      const workflowMap = await fetchDeviceWorkflows(dev.baseUrl);
      if (disposed || runtimes.get(dev.id) !== rt) return;
      rt.workflowsLoaded = true;
      updateDevice(dev.id, (d) => ({ ...d, workflowMap }));
    } catch {
      /* best effort: keep workflowsLoaded false so a later refresh retries */
    } finally {
      rt.workflowsInFlight = false;
    }
  };

  const refreshHealth = async (dev: DeviceInfo) => {
    const rt = getRuntime(dev.id);
    const requestId = ++rt.healthRequestId;
    const health = await fetchDeviceHealth(dev.baseUrl);
    if (!health || disposed || runtimes.get(dev.id) !== rt || requestId < rt.appliedHealthRequestId) {
      return;
    }
    rt.appliedHealthRequestId = requestId;
    const drainingFor = health.draining_for ?? null;
    if (devices.find((d) => d.id === dev.id)?.drainingFor !== drainingFor) {
      updateDevice(dev.id, (d) => ({ ...d, drainingFor }));
    }
    if (dev.isLocal && health.version) setLocalHealth({ version: health.version, seq: requestId });
  };

  const refreshDevice = async (deviceId: string) => {
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev) return;
    const rt = getRuntime(deviceId);
    const seq = ++nextSeq;
    const [jobs, openWaits, groups] = await Promise.all([
      fetchOpenJobs(dev.baseUrl),
      fetchOpenWaits(dev.baseUrl),
      fetchGroups(dev.baseUrl),
      refreshHealth(dev),
      ensureWorkflows(dev),
    ]);
    if (disposed || runtimes.get(deviceId) !== rt || seq < rt.fullSeq) return;
    rt.fullSeq = seq;
    // Rows from job responses requested after this snapshot are newer than it.
    const newer = (jobId: string) => (rt.jobSeq.get(jobId) ?? 0) > seq;
    const open = new Set(jobs.map((j) => j.job_id));
    const key = shownHistory && historyKey(shownHistory);
    updateDevice(deviceId, (d) => ({
      ...d,
      jobs: [
        // Ended jobs never reopen, so the loaded ones stay valid.
        ...d.jobs.filter((j) => newer(j.job_id) || (TERMINAL.has(j.phase) && !open.has(j.job_id))),
        ...jobs.filter((j) => !newer(j.job_id)),
      ],
      groups,
      // Jobs can have ended unseen, so reload the history on screen and forget the rest.
      history: key && d.history[key] ? { [key]: d.history[key] } : {},
      openWaits: [
        ...openWaits.filter((w) => !newer(w.job_id)),
        ...d.openWaits.filter((w) => newer(w.job_id)),
      ],
      loaded: true,
    }));
    void loadHistory(deviceId, { reload: true });
    // A new or reset stream can skip the event that resolved a job. This snapshot settles only
    // transitions that arrived before it was requested. A job it omits has ended.
    const waiting = new Set(openWaits.map((w) => w.job_id));
    const byId = new Map(jobs.map((j) => [j.job_id, j]));
    notify.current?.dismiss(deviceId, (jobId) => {
      if ((rt.transitions.get(jobId)?.requestSeq ?? 0) >= seq) return false;
      const job = byId.get(jobId);
      return !job || !needsAttention(job, waiting.has(jobId));
    });
  };

  // Job status can still read "running" here because events precede the job lock's release,
  // so only a newer event marks an alert as stale.
  const sendAlert = async (deviceId: string, rt: DeviceRuntime, ev: RunEvent) => {
    const isCurrent = () =>
      runtimes.get(deviceId) === rt &&
      rt.transitions.get(ev.job_id)?.event === ev &&
      Date.now() - Date.parse(ev.ts) < FRESH_ALERT_MS;
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev || !notify.current?.show || !isCurrent()) return;
    const job =
      dev.jobs.find((j) => j.job_id === ev.job_id) ??
      (await fetchJobDetail(dev.baseUrl, ev.job_id, AbortSignal.timeout(5000)).catch(() => undefined));
    notify.current?.show?.(dev, ev, job, isCurrent);
  };

  const syncDevice = async (deviceId: string, reloadEvents: boolean, label = "Refresh") => {
    const rt = getRuntime(deviceId);
    rt.fullPending = false;
    rt.groupsPending = false;
    rt.dirtyJobIds.clear();
    let error: string | undefined;
    try {
      await refreshDevice(deviceId);
    } catch (err) {
      rt.fullPending = true;
      if (reloadEvents) rt.eventsReloadPending = true;
      error = `${label} failed: ${errorText(err)}`;
      updateDevice(deviceId, (d) =>
        d.loaded ? d : { ...d, loaded: true, status: d.isLocal ? d.status : "offline" },
      );
    }
    if (!disposed) await listener.current?.onRefreshed(deviceId, { full: true, reloadEvents, error });
  };

  const scheduleRefresh = (
    deviceId: string,
    { jobId, reloadEvents = false }: { jobId?: string; reloadEvents?: boolean },
  ) => {
    const rt = getRuntime(deviceId);
    if (jobId) rt.dirtyJobIds.add(jobId);
    else rt.fullPending = true;
    if (reloadEvents) rt.eventsReloadPending = true;
    if (rt.refreshTimer !== null) return;
    const delayMs = devices.find((d) => d.id === deviceId)?.loaded ? 120 : 0;
    rt.refreshTimer = window.setTimeout(async () => {
      rt.refreshTimer = null;
      const dev = devices.find((d) => d.id === deviceId);
      if (disposed || !dev) return;
      const reload = rt.eventsReloadPending;
      rt.eventsReloadPending = false;
      if (rt.fullPending || rt.dirtyJobIds.size > MAX_JOB_REFRESHES) {
        await syncDevice(deviceId, reload);
        return;
      }
      const jobIds = [...rt.dirtyJobIds];
      rt.dirtyJobIds.clear();
      if (!rt.workflowsLoaded) void ensureWorkflows(dev);
      const refreshGroups = async () => {
        if (!rt.groupsPending) return;
        rt.groupsPending = false;
        const groups = await fetchGroups(dev.baseUrl);
        if (!disposed) updateDevice(deviceId, (d) => ({ ...d, groups }));
      };
      const [groupsResult, ...results] = await Promise.allSettled([
        refreshGroups(),
        ...jobIds.map((id) => refreshJob(deviceId, id, { insert: true })),
      ]);
      if (disposed) return;
      if (groupsResult.status === "rejected") rt.groupsPending = true;
      const failedJobs = new Map<string, { message: string; notFound: boolean }>();
      for (let i = 0; i < jobIds.length; i++) {
        const res = results[i];
        if (res.status !== "rejected") continue;
        const id = jobIds[i];
        const notFound = (res.reason as ApiError | undefined)?.status === 404;
        if (notFound) removeJob(deviceId, id);
        else rt.dirtyJobIds.add(id);
        failedJobs.set(id, { message: `Refresh failed: ${errorText(res.reason)}`, notFound });
      }
      await listener.current?.onRefreshed(deviceId, {
        full: false,
        reloadEvents: reload,
        error: groupsResult.status === "rejected"
          ? `Refresh failed: ${errorText(groupsResult.reason)}`
          : undefined,
        failedJobs: failedJobs.size > 0 ? failedJobs : undefined,
      });
    }, delayMs);
  };

  const connect = (deviceId: string) => {
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev || disposed) return;
    const rt = getRuntime(deviceId);
    rt.closeStream?.();
    if (rt.reconnectTimer !== null) {
      window.clearTimeout(rt.reconnectTimer);
      rt.reconnectTimer = null;
    }
    updateDevice(deviceId, (d) => ({ ...d, status: "connecting" }));

    const isCurrent = () => !disposed && rt.closeStream === closeStream;
    const setStatus = (status: DeviceStatus) =>
      updateDevice(deviceId, (d) => (d.status === status ? d : { ...d, status }));

    const closeStream = subscribeDeviceEvents(dev.baseUrl, {
      onOpen: () => {
        if (!isCurrent()) return;
        setStatus("live");
        // A resumed stream can continue from its last event ID without sending "ready".
        if (rt.hasOpenedStream && dev.isLocal) void refreshHealth(dev);
        rt.hasOpenedStream = true;
      },
      onError: (closed) => {
        if (!isCurrent()) return;
        const current = devices.find((d) => d.id === deviceId);
        const status: DeviceStatus = !closed && current?.isLocal ? "reconnecting" : "offline";
        updateDevice(deviceId, (d) => ({ ...d, loaded: true, status }));
        if (!(current?.loaded ?? true)) {
          void listener.current?.onRefreshed(deviceId, {
            full: false,
            reloadEvents: false,
            settled: true,
          });
        }
        if (closed) {
          rt.closeStream = null;
          if (rt.reconnectTimer === null && current) {
            rt.reconnectTimer = window.setTimeout(() => {
              rt.reconnectTimer = null;
              connect(deviceId);
            }, 5000);
          }
        }
      },
      onReady: () => {
        if (!isCurrent()) return;
        setStatus("live");
        scheduleRefresh(deviceId, { reloadEvents: true });
      },
      onReset: () => {
        if (!isCurrent()) return;
        setStatus("live");
        if (rt.refreshTimer !== null) {
          window.clearTimeout(rt.refreshTimer);
          rt.refreshTimer = null;
        }
        rt.eventsReloadPending = false;
        // Sequence numbers can restart, and any alert still pending is from the old stream.
        rt.transitions.clear();
        void syncDevice(deviceId, true, "Stream resync");
      },
      onEvent: (ev) => {
        if (!isCurrent()) return;
        listener.current?.onEvent(deviceId, ev);
        const { type, job_id, seq } = ev;
        const isTransition =
          type === "reply_recorded" || (type.startsWith("job_") && type !== "job_warning");
        if (isTransition && seq > (rt.transitions.get(job_id)?.event.seq ?? 0)) {
          rt.transitions.set(job_id, { event: ev, requestSeq: nextSeq });
          // Wait briefly so only the last transition in a replayed burst produces an alert.
          if (type === "job_waiting" || type === "job_failed") {
            window.setTimeout(() => void sendAlert(deviceId, rt, ev), 120);
          } else {
            notify.current?.dismiss(deviceId, (id) => id === job_id);
          }
        }
        if (GROUP_EVENTS.has(type)) rt.groupsPending = true;
        scheduleRefresh(deviceId, { jobId: job_id });
      },
      onParseError: () => {
        if (isCurrent()) scheduleRefresh(deviceId, { reloadEvents: true });
      },
    });
    rt.closeStream = closeStream;
  };

  const remoteDevice = (d: DeviceSummary) =>
    createDeviceInfo({ id: d.device_id, isLocal: false, name: d.name, baseUrl: d.url });

  return {
    getDevices: () => devices,
    reserveSeq,
    applyJob,
    refreshJob,
    /** List the job's parent and children, which can be ended and so not loaded yet. */
    loadRelatedJobs: async (deviceId: string, jobId: string) => {
      const dev = devices.find((d) => d.id === deviceId);
      if (!dev) return;
      const seq = ++nextSeq;
      const jobs = await fetchRelatedJobs(dev.baseUrl, jobId);
      if (!disposed && jobs.length > 0) mergeJobs(deviceId, jobs, seq);
    },
    showHistory: (query: HistoryQuery | null) => {
      shownHistory = query;
      if (!query) return;
      for (const dev of devices) {
        // An offline device loads its history when it reconnects.
        const idle = !dev.loaded || dev.status === "offline";
        if (!idle && !dev.history[historyKey(query)]) void loadHistory(dev.id);
      }
    },
    loadMoreHistory: (deviceFilter: string | null) => {
      for (const dev of getActiveDevices(devices, deviceFilter)) {
        if (dev.status !== "offline") void loadHistory(dev.id);
      }
    },
    checkLocalHealth: () => {
      const local = devices.find((d) => d.isLocal);
      if (local) void refreshHealth(local);
    },
    start: () => {
      disposed = false;
      let cancelled = false;
      void fetchDevices()
        .then(({ selfName, devices: remotes }) => {
          if (cancelled) return;
          commit([
            createDeviceInfo({ id: "local", isLocal: true, name: selfName, baseUrl: "" }),
            ...remotes.map(remoteDevice),
          ]);
          for (const dev of devices) connect(dev.id);
        })
        .catch((err: unknown) => {
          if (!cancelled) setBootError(errorText(err));
        });
      return () => {
        cancelled = true;
        disposed = true;
        for (const id of [...runtimes.keys()]) disconnect(id);
      };
    },
    addDevice: async (name: string, url: string) => {
      const dev = remoteDevice(await apiAddDevice({ name, url }));
      commit([...devices, dev]);
      connect(dev.id);
    },
    removeDevice: async (deviceId: string) => {
      await apiRemoveDevice(deviceId);
      disconnect(deviceId);
      commit(devices.filter((d) => d.id !== deviceId));
    },
  };
}

export function useDevices() {
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [localHealth, setLocalHealth] = useState<{ version: string; seq: number } | null>(null);
  const listenerRef = useRef<DeviceSyncListener | null>(null);
  const notifyRef = useRef<Notify | null>(null);
  const ctrlRef = useRef<ReturnType<typeof createDeviceController> | null>(null);
  ctrlRef.current ??= createDeviceController(
    listenerRef, notifyRef, setDevices, setBootError, setLocalHealth,
  );
  const { start, ...actions } = ctrlRef.current;

  useEffect(start, [start]);

  return { devices, bootError, localHealth, listenerRef, notifyRef, ...actions };
}
