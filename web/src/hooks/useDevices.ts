import { type RefObject, useEffect, useRef, useState } from "react";
import {
  addDevice as apiAddDevice,
  fetchAllJobs,
  fetchDeviceHealth,
  fetchDevices,
  fetchDeviceWorkflows,
  fetchJobDetail,
  fetchOpenWaits,
  removeDevice as apiRemoveDevice,
  subscribeDeviceEvents,
} from "../api";
import { NEEDS_ATTENTION, NON_REPLYABLE, TERMINAL } from "../format";
import type { JobStatus, JobSummary, OpenWait, RunEvent } from "../types";
import type { DeviceInfo, DeviceStatus, GroupTab, JobWithDevice, SortBy } from "../view-types";

export type EventsReloadMode = "none" | "incremental" | "full";

export interface DeviceSyncListener {
  getSelected(): { deviceId: string | null; jobId: string | null };
  onSseEvent(deviceId: string, ev: RunEvent): void;
  onJobStatus(deviceId: string, status: JobStatus): void;
  onDeviceReady(deviceId: string): void;
  onDeviceSynced(
    deviceId: string,
    opts: { refreshSelected: boolean; reloadEvents: EventsReloadMode },
  ): Promise<void>;
  onDeviceLoadSettled(): Promise<void>;
  onError(deviceId: string, message: string | null): void;
  onDeviceRemoved(deviceId: string): void;
}

interface DeviceRuntime {
  closeStream: (() => void) | null;
  hasOpenedStream: boolean;
  healthRequestId: number;
  appliedHealthRequestId: number;
  refreshTimer: number | null;
  reconnectTimer: number | null;
  fullRefreshPending: boolean;
  fullSyncFailed: boolean;
  dirtyJobIds: Set<string>;
  selectedJobRefreshPending: boolean;
  eventsReloadMode: EventsReloadMode;
}

const FULL_REFRESH_JOB_THRESHOLD = 5;

const NON_SELECTED_SILENT_EVENTS: ReadonlySet<RunEvent["type"]> = new Set([
  "step_started",
  "step_completed",
  "turn_started",
  "turn_completed",
]);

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

export function toJobSummary(status: JobStatus): JobSummary {
  const {
    workflow_stats: _ws,
    target_path: _tp,
    diff: _df,
    next_nodes: _nn,
    pending_waits: _pw,
    active_turns: _at,
    ...summary
  } = status;
  return summary;
}

export function toOpenWaits(status: JobStatus): OpenWait[] {
  if (NON_REPLYABLE.has(status.phase) || status.last_error != null) return [];
  return (status.pending_waits ?? [])
    .filter((w) => !w.answered)
    .map((w) => ({
      job_id: status.job_id,
      workflow: status.workflow,
      group: status.group,
      title: status.title,
      wait_id: w.wait_id,
      node: w.node,
      session_name: w.session_name,
      opened_at: w.opened_at,
      wait: w.wait,
    }));
}

export function upsertJobInDevice(dev: DeviceInfo, status: JobStatus): DeviceInfo {
  const summary = toJobSummary(status);
  const idx = dev.jobs.findIndex((j) => j.job_id === status.job_id);
  const jobs =
    idx === -1 ? [summary, ...dev.jobs] : dev.jobs.map((j, i) => (i === idx ? summary : j));
  const nextWaits = toOpenWaits(status);
  const otherWaits = dev.openWaits.filter((w) => w.job_id !== status.job_id);
  return {
    ...dev,
    jobs,
    openWaits: nextWaits.length > 0 ? [...otherWaits, ...nextWaits] : otherWaits,
  };
}

export function needsJobRefreshForEvent(
  ev: RunEvent,
  isSelected: boolean,
  jobKnown: boolean,
): boolean {
  if (!jobKnown) return true;
  if (ev.type === "step_started") return false;
  return isSelected || !NON_SELECTED_SILENT_EVENTS.has(ev.type);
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
): Map<string, number> {
  const map = new Map<string, number>();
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
      if (!Number.isNaN(ts) && (map.get(key) ?? Infinity) > ts) map.set(key, ts);
    }
  }
  return map;
}

export function filterAndSortJobs(
  pool: JobWithDevice[],
  waitMap: Map<string, number>,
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
      const wa = waitMap.get(`${a._device.id}:${a.job_id}`) ?? Infinity;
      const wb = waitMap.get(`${b._device.id}:${b.job_id}`) ?? Infinity;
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

function mergeReloadMode(a: EventsReloadMode, b: EventsReloadMode): EventsReloadMode {
  if (a === "full" || b === "full") return "full";
  return a === "incremental" || b === "incremental" ? "incremental" : "none";
}

function createDeviceController(
  syncRef: RefObject<DeviceSyncListener | null>,
  setDevices: (next: DeviceInfo[]) => void,
  setBootError: (err: string | null) => void,
  setLocalHealth: (next: { version: string; seq: number } | null) => void,
) {
  let devices: DeviceInfo[] = [];
  let disposed = false;
  let nextSeq = 0;
  const deviceAppliedSeq = new Map<string, number>();
  const jobAppliedSeq = new Map<string, number>();
  const runtimes = new Map<string, DeviceRuntime>();

  const reserveJobSeq = () => ++nextSeq;

  const commit = (next: DeviceInfo[]) => {
    devices = next;
    setDevices(next);
  };

  const updateDevice = (deviceId: string, updater: (dev: DeviceInfo) => DeviceInfo) => {
    let changed = false;
    const next = devices.map((d) => {
      if (d.id !== deviceId) return d;
      const updated = updater(d);
      if (updated !== d) changed = true;
      return updated;
    });
    if (changed) commit(next);
  };

  const getRuntime = (deviceId: string): DeviceRuntime => {
    let rt = runtimes.get(deviceId);
    if (!rt) {
      rt = {
        closeStream: null,
        hasOpenedStream: false,
        healthRequestId: 0,
        appliedHealthRequestId: 0,
        refreshTimer: null,
        reconnectTimer: null,
        fullRefreshPending: false,
        fullSyncFailed: false,
        dirtyJobIds: new Set(),
        selectedJobRefreshPending: false,
        eventsReloadMode: "none",
      };
      runtimes.set(deviceId, rt);
    }
    return rt;
  };

  const clearPendingRefresh = (rt: DeviceRuntime) => {
    if (rt.refreshTimer !== null) {
      window.clearTimeout(rt.refreshTimer);
      rt.refreshTimer = null;
    }
    rt.fullRefreshPending = false;
    rt.dirtyJobIds.clear();
    rt.selectedJobRefreshPending = false;
    rt.eventsReloadMode = "none";
  };

  const disconnect = (deviceId: string) => {
    const rt = runtimes.get(deviceId);
    if (!rt) return;
    rt.closeStream?.();
    rt.closeStream = null;
    clearPendingRefresh(rt);
    if (rt.reconnectTimer !== null) {
      window.clearTimeout(rt.reconnectTimer);
      rt.reconnectTimer = null;
    }
    runtimes.delete(deviceId);
    deviceAppliedSeq.delete(deviceId);
    const prefix = `${deviceId}:`;
    for (const key of [...jobAppliedSeq.keys()]) {
      if (key.startsWith(prefix)) jobAppliedSeq.delete(key);
    }
  };

  const applyJobStatus = (deviceId: string, status: JobStatus, reqSeq?: number): boolean => {
    const key = `${deviceId}:${status.job_id}`;
    const jobFloor = jobAppliedSeq.get(key) ?? 0;
    const deviceFloor = deviceAppliedSeq.get(deviceId) ?? 0;
    const seq = reqSeq ?? ++nextSeq;
    const sel = syncRef.current?.getSelected();
    const isSelected = sel?.deviceId === deviceId && sel?.jobId === status.job_id;
    // Full refreshes only update device list/openWaits, never selected JobStatus detail.
    const applyDevice = seq >= Math.max(jobFloor, deviceFloor);
    const applyDetail = isSelected && seq >= jobFloor;
    if (!applyDevice && !applyDetail) return false;
    if (seq > jobFloor) jobAppliedSeq.set(key, seq);
    if (applyDevice) updateDevice(deviceId, (d) => upsertJobInDevice(d, status));
    if (applyDetail) syncRef.current?.onJobStatus(deviceId, status);
    return true;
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
    updateDevice(dev.id, (d) => (d.drainingFor === drainingFor ? d : { ...d, drainingFor }));
    if (dev.isLocal && health.version) {
      setLocalHealth({ version: health.version, seq: requestId });
    }
  };

  const refreshDevice = async (deviceId: string) => {
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev) return;
    const rt = getRuntime(deviceId);
    const reqSeq = ++nextSeq;
    const [{ jobs, truncated }, openWaits] = await Promise.all([
      fetchAllJobs(dev.baseUrl),
      fetchOpenWaits(dev.baseUrl),
      refreshHealth(dev),
    ]);
    if (disposed) return;
    let workflowMap = dev.workflowMap;
    if (workflowMap.size === 0) {
      try {
        workflowMap = await fetchDeviceWorkflows(dev.baseUrl);
      } catch {
        /* best effort */
      }
    }
    if (disposed || runtimes.get(deviceId) !== rt) return;
    if (reqSeq < (deviceAppliedSeq.get(deviceId) ?? 0)) return;
    deviceAppliedSeq.set(deviceId, reqSeq);
    rt.fullSyncFailed = false;

    const prefix = `${deviceId}:`;
    const newerJobIds = new Set<string>();
    for (const [key, seq] of jobAppliedSeq) {
      if (seq > reqSeq && key.startsWith(prefix)) {
        newerJobIds.add(key.slice(prefix.length));
      }
    }

    updateDevice(deviceId, (d) => {
      if (newerJobIds.size === 0) {
        return { ...d, jobs, jobsTruncated: truncated, openWaits, workflowMap, loaded: true };
      }
      const preservedJobs = new Map(
        d.jobs.filter((j) => newerJobIds.has(j.job_id)).map((j) => [j.job_id, j]),
      );
      const seen = new Set<string>();
      const mergedJobs = jobs.map((j) => {
        seen.add(j.job_id);
        return preservedJobs.get(j.job_id) ?? j;
      });
      for (const [id, preserved] of preservedJobs) {
        if (!seen.has(id)) mergedJobs.unshift(preserved);
      }
      const mergedWaits = [
        ...openWaits.filter((w) => !newerJobIds.has(w.job_id)),
        ...d.openWaits.filter((w) => newerJobIds.has(w.job_id)),
      ];
      return {
        ...d,
        jobs: mergedJobs,
        jobsTruncated: truncated,
        openWaits: mergedWaits,
        workflowMap,
        loaded: true,
      };
    });
  };

  const scheduleRefresh = (
    deviceId: string,
    opts: {
      full?: boolean;
      jobId?: string;
      refreshSelected?: boolean;
      reloadEvents?: EventsReloadMode;
    },
  ) => {
    const rt = getRuntime(deviceId);
    if (opts.full) {
      rt.fullRefreshPending = true;
      rt.dirtyJobIds.clear();
    } else if (opts.jobId && !rt.fullRefreshPending) {
      rt.dirtyJobIds.add(opts.jobId);
    }
    if (opts.refreshSelected) rt.selectedJobRefreshPending = true;
    if (opts.reloadEvents) rt.eventsReloadMode = mergeReloadMode(rt.eventsReloadMode, opts.reloadEvents);
    if (rt.refreshTimer !== null) return;
    const delayMs = devices.find((d) => d.id === deviceId)?.loaded ? 120 : 0;
    rt.refreshTimer = window.setTimeout(async () => {
      const full = rt.fullRefreshPending;
      const dirtyIds = [...rt.dirtyJobIds];
      const refreshSelected = rt.selectedJobRefreshPending;
      const reloadEvents = rt.eventsReloadMode;
      rt.refreshTimer = null;
      clearPendingRefresh(rt);
      if (disposed) return;

      const dev = devices.find((d) => d.id === deviceId);
      if (!dev) return;

      if (full || rt.fullSyncFailed || dirtyIds.length > FULL_REFRESH_JOB_THRESHOLD) {
        try {
          await refreshDevice(deviceId);
          if (!disposed) {
            await syncRef.current?.onDeviceSynced(deviceId, { refreshSelected, reloadEvents });
          }
        } catch (err) {
          if (disposed) return;
          rt.fullSyncFailed = true;
          if (!dev.loaded) {
            updateDevice(deviceId, (d) => ({
              ...d,
              loaded: true,
              status: d.isLocal ? d.status : "offline",
            }));
            await syncRef.current?.onDeviceLoadSettled();
          }
          if (dev.isLocal || syncRef.current?.getSelected().deviceId === deviceId) {
            syncRef.current?.onError(
              deviceId,
              `Refresh failed: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
        return;
      }

      if (dirtyIds.length === 0) return;

      const results = await Promise.allSettled(
        dirtyIds.map(async (jobId) => {
          const reqSeq = ++nextSeq;
          return { status: await fetchJobDetail(dev.baseUrl, jobId), reqSeq };
        }),
      );
      if (disposed) return;
      let firstError: unknown = null;
      for (const res of results) {
        if (res.status === "fulfilled") applyJobStatus(deviceId, res.value.status, res.value.reqSeq);
        else if (firstError === null) firstError = res.reason;
      }
      if (firstError !== null) {
        if (dev.isLocal || syncRef.current?.getSelected().deviceId === deviceId) {
          syncRef.current?.onError(
            deviceId,
            `Refresh failed: ${firstError instanceof Error ? firstError.message : String(firstError)}`,
          );
        }
      } else {
        syncRef.current?.onError(deviceId, null);
      }
      await syncRef.current?.onDeviceLoadSettled();
    }, delayMs);
  };

  const connect = (deviceId: string) => {
    const dev = devices.find((d) => d.id === deviceId);
    if (!dev || disposed) return;
    const rt = getRuntime(deviceId);
    rt.closeStream?.();
    rt.closeStream = null;
    if (rt.reconnectTimer !== null) {
      window.clearTimeout(rt.reconnectTimer);
      rt.reconnectTimer = null;
    }
    updateDevice(deviceId, (d) => (d.status === "connecting" ? d : { ...d, status: "connecting" }));

    const isCurrent = () => !disposed && rt.closeStream === closeStream;
    const setStatus = (status: DeviceStatus, markLoaded = false) =>
      updateDevice(deviceId, (d) => {
        const loaded = markLoaded ? true : d.loaded;
        return d.status === status && d.loaded === loaded ? d : { ...d, status, loaded };
      });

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
        const nextStatus: DeviceStatus = closed
          ? "offline"
          : (current?.isLocal ?? false)
            ? "reconnecting"
            : "offline";
        const wasLoaded = current?.loaded ?? true;
        setStatus(nextStatus, true);
        if (!wasLoaded) void syncRef.current?.onDeviceLoadSettled();
        if (closed) {
          rt.closeStream = null;
          if (rt.reconnectTimer === null && devices.some((d) => d.id === deviceId)) {
            rt.reconnectTimer = window.setTimeout(() => {
              rt.reconnectTimer = null;
              if (!disposed && devices.some((d) => d.id === deviceId)) connect(deviceId);
            }, 5000);
          }
        }
      },
      onReady: () => {
        if (!isCurrent()) return;
        setStatus("live");
        syncRef.current?.onDeviceReady(deviceId);
        scheduleRefresh(deviceId, {
          full: true,
          refreshSelected: syncRef.current?.getSelected().deviceId === deviceId,
          reloadEvents: "incremental",
        });
      },
      onReset: () => {
        if (!isCurrent()) return;
        setStatus("live");
        clearPendingRefresh(rt);
        const refreshSelected = syncRef.current?.getSelected().deviceId === deviceId;
        void refreshDevice(deviceId)
          .then(() =>
            disposed
              ? undefined
              : syncRef.current?.onDeviceSynced(deviceId, {
                  refreshSelected,
                  reloadEvents: "full",
                }),
          )
          .catch((err: unknown) => {
            if (disposed) return;
            rt.fullSyncFailed = true;
            if (syncRef.current?.getSelected().deviceId === deviceId) {
              syncRef.current?.onError(
                deviceId,
                `Stream resync failed: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
          });
      },
      onEvent: (ev) => {
        if (!isCurrent()) return;
        const sel = syncRef.current?.getSelected();
        const isSelected = sel?.deviceId === deviceId && ev.job_id === sel?.jobId;
        if (isSelected) syncRef.current?.onSseEvent(deviceId, ev);
        if (rt.fullSyncFailed) {
          scheduleRefresh(deviceId, {
            full: true,
            refreshSelected: sel?.deviceId === deviceId,
            reloadEvents: "incremental",
          });
          return;
        }
        const jobKnown =
          devices.find((d) => d.id === deviceId)?.jobs.some((j) => j.job_id === ev.job_id) ?? false;
        if (needsJobRefreshForEvent(ev, isSelected, jobKnown)) {
          scheduleRefresh(deviceId, { jobId: ev.job_id, refreshSelected: isSelected });
        }
      },
      onParseError: () => {
        if (!isCurrent()) return;
        scheduleRefresh(deviceId, {
          full: true,
          refreshSelected: syncRef.current?.getSelected().deviceId === deviceId,
          reloadEvents: "full",
        });
      },
    });
    rt.closeStream = closeStream;
  };

  return {
    getDevices: () => devices,
    reserveJobSeq,
    applyJobStatus,
    checkLocalHealth: () => {
      const local = devices.find((d) => d.isLocal);
      if (local) void refreshHealth(local);
    },
    start: () => {
      disposed = false;
      let cancelled = false;
      void fetchDevices()
        .then(({ selfName, devices: remoteDevices }) => {
          if (cancelled) return;
          const initial: DeviceInfo[] = [
            createDeviceInfo({ id: "local", isLocal: true, name: selfName, baseUrl: "" }),
            ...remoteDevices.map((d) =>
              createDeviceInfo({ id: d.device_id, isLocal: false, name: d.name, baseUrl: d.url }),
            ),
          ];
          commit(initial);
          for (const dev of initial) connect(dev.id);
        })
        .catch((err: unknown) => {
          if (!cancelled) setBootError(err instanceof Error ? err.message : String(err));
        });
      return () => {
        cancelled = true;
        disposed = true;
        for (const id of [...runtimes.keys()]) disconnect(id);
      };
    },
    addDevice: async (name: string, url: string) => {
      const created = await apiAddDevice({ name, url });
      const dev = createDeviceInfo({
        id: created.device_id,
        isLocal: false,
        name: created.name,
        baseUrl: created.url,
      });
      commit([...devices, dev]);
      connect(dev.id);
    },
    removeDevice: async (deviceId: string) => {
      const dev = devices.find((d) => d.id === deviceId);
      if (!dev || dev.isLocal) return;
      await apiRemoveDevice(deviceId);
      disconnect(deviceId);
      commit(devices.filter((d) => d.id !== deviceId));
      syncRef.current?.onDeviceRemoved(deviceId);
    },
  };
}

export function useDevices(syncRef: RefObject<DeviceSyncListener | null>) {
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [localHealth, setLocalHealth] = useState<{ version: string; seq: number } | null>(null);

  const ctrlRef = useRef<ReturnType<typeof createDeviceController> | null>(null);
  ctrlRef.current ??= createDeviceController(syncRef, setDevices, setBootError, setLocalHealth);
  const ctrl = ctrlRef.current;

  useEffect(() => ctrl.start(), [ctrl]);

  return {
    devices,
    bootError,
    localHealth,
    getDevices: ctrl.getDevices,
    reserveJobSeq: ctrl.reserveJobSeq,
    applyJobStatus: ctrl.applyJobStatus,
    checkLocalHealth: ctrl.checkLocalHealth,
    addDevice: ctrl.addDevice,
    removeDevice: ctrl.removeDevice,
  };
}
