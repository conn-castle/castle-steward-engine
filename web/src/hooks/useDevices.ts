import { useEffect, useRef, useState } from "react";
import {
  addDevice as apiAddDevice,
  type ApiError,
  fetchAllJobs,
  fetchDeviceHealth,
  fetchDevices,
  fetchDeviceWorkflows,
  fetchJobDetail,
  fetchOpenWaits,
  removeDevice as apiRemoveDevice,
  subscribeDeviceEvents,
} from "../api";
import { errorText, getReplyableWaits, NEEDS_ATTENTION, NON_REPLYABLE, TERMINAL, waitBadge } from "../format";
import type { DeviceSummary, JobStatus, JobSummary } from "../types";
import type { RunEvent, DeviceInfo, DeviceStatus, GroupTab, JobWithDevice, OldestWaitMap, SortBy } from "../view-types";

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
  dirtyJobIds: Set<string>;
  transitionSeq: Map<string, number>;
  pendingAlerts: Map<string, RunEvent>;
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
    openWaits: [],
    workflowMap: new Map(),
    jobsTruncated: false,
    drainingFor: null,
  };
}

function upsertJob(dev: DeviceInfo, job: JobStatus, insert: boolean): DeviceInfo {
  const { job_id, workflow, group, title } = job;
  const exists = dev.jobs.some((j) => j.job_id === job_id);
  if (!exists && (!insert || dev.jobsTruncated)) return dev;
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

export function filterAndSortJobs(
  pool: JobWithDevice[],
  waitMap: OldestWaitMap,
  scope: string,
  groupTab: GroupTab,
  sortBy: SortBy,
): JobWithDevice[] {
  const list = pool.filter((j) => {
    if (scope === "attention") return NEEDS_ATTENTION.has(j.phase);
    if (scope === "active") return !TERMINAL.has(j.phase);
    if (scope === "history") return TERMINAL.has(j.phase);
    if (scope.startsWith("group:")) {
      return (
        j.group === scope.slice(6) &&
        (groupTab === "history" ? TERMINAL.has(j.phase) : !TERMINAL.has(j.phase))
      );
    }
    return true;
  });
  return list.sort((a, b) => {
    if (sortBy === "created") return Date.parse(b.created_at) - Date.parse(a.created_at);
    if (sortBy === "wait_age") {
      const wa = waitMap.get(`${a._device.id}:${a.job_id}`)?.timestamp ?? Infinity;
      const wb = waitMap.get(`${b._device.id}:${b.job_id}`)?.timestamp ?? Infinity;
      if (wa !== wb) return wa - wb;
    }
    return Date.parse(b.updated_at) - Date.parse(a.updated_at);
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
  show?: (device: DeviceInfo, event: RunEvent, job: JobSummary | undefined, isCurrent: () => boolean) => void;
  dismiss(deviceId: string, jobId: string): void;
}

export const FRESH_ALERT_MS = 60_000;
const isFresh = (ev: RunEvent) => Date.now() - Date.parse(ev.ts) < FRESH_ALERT_MS;

// The job lock can still be held when the wait or failure is published.
const needsAttention = (job: JobSummary, hasWait: boolean) =>
  NEEDS_ATTENTION.has(job.phase) || (job.phase === "running" && (job.last_error != null || hasWait));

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
        dirtyJobIds: new Set(),
        transitionSeq: new Map(),
        pendingAlerts: new Map(),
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
    notify.current?.dismiss(deviceId, jobId);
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
    const rt = runtimes.get(deviceId);
    if (!dev || !rt) return;
    const seq = ++nextSeq;
    const alert = insert && rt.pendingAlerts.get(jobId);
    const show = (job?: JobStatus) => {
      if (!alert) return;
      const isCurrent = () => {
        if (!isFresh(alert) || runtimes.get(deviceId) !== rt || rt.transitionSeq.get(jobId) !== alert.seq) return false;
        // A later refresh may have resolved the job while we waited for the request or tab lock.
        if (Math.max(rt.fullSeq, rt.jobSeq.get(jobId) ?? 0) > seq) {
          const latest = devices.find((d) => d.id === deviceId)!;
          const row = latest.jobs.find((j) => j.job_id === jobId);
          return !!row && needsAttention(row, latest.openWaits.some((w) => w.job_id === jobId));
        }
        return !job || needsAttention(job, getReplyableWaits(job).length > 0);
      };
      notify.current?.show?.(dev, alert, job ?? dev.jobs.find((j) => j.job_id === jobId), isCurrent);
    };
    let job;
    try {
      job = await fetchJobDetail(dev.baseUrl, jobId, alert ? AbortSignal.timeout(5000) : undefined);
    } catch (err) {
      // A transient error leaves the live event as the latest evidence.
      if ((err as ApiError).status !== 404) show();
      throw err;
    }
    if (!disposed) applyJob(deviceId, job, { seq, insert });
    show(job);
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
    const [{ jobs, truncated }, openWaits] = await Promise.all([
      fetchAllJobs(dev.baseUrl),
      fetchOpenWaits(dev.baseUrl),
      refreshHealth(dev),
      ensureWorkflows(dev),
    ]);
    if (disposed || runtimes.get(deviceId) !== rt || seq < rt.fullSeq) return;
    rt.fullSeq = seq;
    // Rows from job responses requested after this snapshot are newer than it.
    const listed = new Set(devices.find((d) => d.id === deviceId)?.jobs.map((j) => j.job_id));
    const newer = (jobId: string) => listed.has(jobId) && (rt.jobSeq.get(jobId) ?? 0) > seq;
    updateDevice(deviceId, (d) => ({
      ...d,
      jobs: [
        ...d.jobs.filter((j) => newer(j.job_id)),
        ...jobs.filter((j) => !newer(j.job_id)),
      ],
      jobsTruncated: truncated,
      openWaits: [
        ...openWaits.filter((w) => !newer(w.job_id)),
        ...d.openWaits.filter((w) => newer(w.job_id)),
      ],
      loaded: true,
    }));
    // A reset may have skipped the transition that resolved a notification.
    const waiting = new Set(openWaits.map((w) => w.job_id));
    for (const job of jobs) {
      if (!newer(job.job_id) && !needsAttention(job, waiting.has(job.job_id))) {
        notify.current?.dismiss(deviceId, job.job_id);
      }
    }
  };

  const syncDevice = async (deviceId: string, reloadEvents: boolean, label = "Refresh") => {
    const rt = getRuntime(deviceId);
    rt.fullPending = false;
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
      // Alerts need job detail even when a full (possibly truncated) refresh is pending.
      const jobIds = [...(rt.fullPending ? rt.pendingAlerts.keys() : rt.dirtyJobIds)];
      const loads = Promise.allSettled(
        jobIds.map((id) => refreshJob(deviceId, id, { insert: true })),
      );
      rt.pendingAlerts.clear();
      if (rt.fullPending) {
        await syncDevice(deviceId, reload);
        return;
      }
      rt.dirtyJobIds.clear();
      if (!rt.workflowsLoaded) void ensureWorkflows(dev);
      const results = await loads;
      if (disposed) return;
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
        rt.transitionSeq.clear();
        rt.pendingAlerts.clear();
        void syncDevice(deviceId, true, "Stream resync");
      },
      onEvent: (ev) => {
        if (!isCurrent()) return;
        listener.current?.onEvent(deviceId, ev);
        const { type, job_id, seq } = ev;
        const isTransition =
          type === "reply_recorded" || (type.startsWith("job_") && type !== "job_warning");
        if (isTransition && seq > (rt.transitionSeq.get(job_id) ?? 0)) {
          rt.transitionSeq.set(job_id, seq);
          if (type === "job_waiting" || type === "job_failed") {
            if (notify.current?.show && isFresh(ev)) rt.pendingAlerts.set(job_id, ev);
          } else {
            rt.pendingAlerts.delete(job_id);
            notify.current?.dismiss(deviceId, job_id);
          }
        }
        const current = devices.find((d) => d.id === deviceId);
        const known = current?.jobs.some((j) => j.job_id === ev.job_id) ?? false;
        if (!known && current?.jobsTruncated) scheduleRefresh(deviceId, {});
        else scheduleRefresh(deviceId, { jobId: ev.job_id });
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
