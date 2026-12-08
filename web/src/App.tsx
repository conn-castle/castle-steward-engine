import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type ApiError,
  copyToClipboard,
  fetchAllJobEvents,
  fetchAllJobs,
  fetchDeviceWorkflows,
  fetchJobDetail,
  fetchOpenWaits,
  mergeEvents,
  safeHref,
} from "./api";
import { DagSvg } from "./components/DagSvg";
import { JobList } from "./components/JobList";
import { ModalHost } from "./components/Modals";
import { Rail } from "./components/Rail";
import { CopyIcon, PhasePill } from "./components/Shared";
import { TimelineThread, WarningsPanel } from "./components/Timeline";
import { WaitDock } from "./components/WaitDock";
import {
  formatAge,
  humanizeNode,
  jobTitle,
  NON_ABANDONABLE,
  PAUSABLE,
  RESUMABLE,
  shortId,
  SSE_TYPES,
  TERMINAL,
} from "./format";
import type {
  ColorMode,
  DeviceInfo,
  DeviceStatus,
  GroupTab,
  JobDetail,
  JobWithDevice,
  ModalState,
  RunEvent,
  SortBy,
  ThemeFamily,
  WaitDraft,
} from "./types";

interface DeviceRuntime {
  es: EventSource | null;
  refreshTimer: number | null;
  reconnectTimer: number | null;
  jobRefreshPending: boolean;
  eventsReloadPending: boolean;
}

const EMPTY_DRAFT: WaitDraft = { text: "", choice: "", note: "", summary: "" };

function createDeviceInfo(opts: {
  id: string;
  isLocal: boolean;
  name: string;
  baseUrl: string;
}): DeviceInfo {
  return {
    id: opts.id,
    isLocal: opts.isLocal,
    name: opts.name,
    baseUrl: opts.baseUrl,
    status: "connecting",
    loaded: false,
    jobs: [],
    openWaits: [],
    workflowMap: new Map(),
    jobsTruncated: false,
  };
}

interface NotFoundState {
  jobId: string;
  deviceId: string | null;
  heading: string;
  detail: string;
  retryable: boolean;
}

interface HashSelection {
  jobId: string | null;
  invalidJobId: string | null;
  deviceId: string | null;
}

function parseHashSelection(): HashSelection {
  const raw = window.location.hash.replace(/^#/, "");
  const params = new URLSearchParams(raw);
  const rawJob = params.get("job");
  const deviceId = params.get("device");
  if (!rawJob) return { jobId: null, invalidJobId: null, deviceId: deviceId || null };
  if (/^[0-9a-f-]{36}$/i.test(rawJob)) {
    return { jobId: rawJob, invalidJobId: null, deviceId: deviceId || null };
  }
  return { jobId: null, invalidJobId: rawJob, deviceId: deviceId || null };
}

function formatCheckoutName(location: string): string {
  const trimmed = location.trim();
  if (!trimmed) return "";
  const parts = trimmed.split(trimmed.startsWith("/") ? "/" : /[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || trimmed;
}

function getActiveDevices(devices: DeviceInfo[], deviceFilter: string | null): DeviceInfo[] {
  return deviceFilter ? devices.filter((d) => d.id === deviceFilter) : devices;
}

function buildVisiblePool(devices: DeviceInfo[], deviceFilter: string | null): JobWithDevice[] {
  const out: JobWithDevice[] = [];
  for (const dev of getActiveDevices(devices, deviceFilter)) {
    for (const job of dev.jobs) out.push({ ...job, _device: dev });
  }
  return out;
}

function buildOldestWaitMap(devices: DeviceInfo[], deviceFilter: string | null): Map<string, number> {
  const map = new Map<string, number>();
  for (const dev of getActiveDevices(devices, deviceFilter)) {
    for (const w of dev.openWaits) {
      const key = `${dev.id}:${w.job_id}`;
      const ts = Date.parse(w.opened_at);
      if (!Number.isNaN(ts) && (map.get(key) ?? Infinity) > ts) map.set(key, ts);
    }
  }
  return map;
}

function filterAndSortJobs(
  pool: JobWithDevice[],
  waitMap: Map<string, number>,
  scope: string,
  groupTab: GroupTab,
  sortBy: SortBy,
): JobWithDevice[] {
  const list = pool.filter((j) => {
    if (scope === "waiting") return j.phase === "waiting";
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

function clearTransientRefreshError(prev: string | null): string | null {
  if (prev?.startsWith("Refresh failed:") || prev?.startsWith("Stream resync failed:")) {
    return null;
  }
  return prev;
}

export function App() {
  const [family, setFamily] = useState<ThemeFamily>(() =>
    localStorage.getItem("stew.family") === "classic" ? "classic" : "swiss",
  );
  const [mode, setMode] = useState<ColorMode>(() =>
    localStorage.getItem("stew.mode") === "dark" ? "dark" : "light",
  );
  const [scope, setScope] = useState("waiting");
  const [groupTab, setGroupTab] = useState<GroupTab>("active");
  const [sortBy, setSortBy] = useState<SortBy>("updated");
  const [sortOpen, setSortOpen] = useState(false);

  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [deviceFilter, setDeviceFilter] = useState<string | null>(null);

  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedJob, setSelectedJob] = useState<JobDetail | null>(null);
  const [selectedEvents, setSelectedEvents] = useState<RunEvent[]>([]);
  const [selectedWaitId, setSelectedWaitId] = useState<string | null>(null);
  const [eventsTruncated, setEventsTruncated] = useState(false);
  const [scrollForceSeq, setScrollForceSeq] = useState(0);

  const [dagOpen, setDagOpen] = useState(() => window.innerWidth > 860);
  const [warningsOpen, setWarningsOpen] = useState(false);
  const [nodeFilter, setNodeFilter] = useState<string | null>(null);
  const [railOpen, setRailOpen] = useState(false);
  const [showMobileDetail, setShowMobileDetail] = useState(false);

  const [drafts, setDrafts] = useState<Record<string, WaitDraft>>({});
  const [busyAction, setBusyAction] = useState(false);
  const [openingDiffJobId, setOpeningDiffJobId] = useState<string | null>(null);
  const [submittingWait, setSubmittingWait] = useState(false);
  const [submittingModal, setSubmittingModal] = useState(false);
  const [dockError, setDockError] = useState("");
  const [modalError, setModalError] = useState("");
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [notFound, setNotFound] = useState<NotFoundState | null>(null);
  const [modal, setModal] = useState<ModalState | null>(null);
  const [copyFeedback, setCopyFeedback] = useState<{ jobId: string; message: string } | null>(null);

  const runtimesRef = useRef<Map<string, DeviceRuntime>>(new Map());
  const disposedRef = useRef(false);
  const detailLoadSeqRef = useRef(0);
  const unlistedSeqRef = useRef(0);
  const unlistedInFlightRef = useRef<{ key: string; controller: AbortController } | null>(null);
  const artifactReqRef = useRef<symbol | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const notFoundRef = useRef<NotFoundState | null>(null);
  notFoundRef.current = notFound;

  const devicesRef = useRef<DeviceInfo[]>([]);
  const selectedDeviceIdRef = useRef<string | null>(selectedDeviceId);
  selectedDeviceIdRef.current = selectedDeviceId;
  const selectedJobIdRef = useRef<string | null>(selectedJobId);
  selectedJobIdRef.current = selectedJobId;
  const selectedWaitIdRef = useRef<string | null>(selectedWaitId);
  selectedWaitIdRef.current = selectedWaitId;
  const scopeRef = useRef(scope);
  scopeRef.current = scope;
  const groupTabRef = useRef<GroupTab>(groupTab);
  groupTabRef.current = groupTab;
  const sortByRef = useRef<SortBy>(sortBy);
  sortByRef.current = sortBy;
  const deviceFilterRef = useRef<string | null>(deviceFilter);
  deviceFilterRef.current = deviceFilter;

  const commitDevices = useCallback((next: DeviceInfo[]) => {
    devicesRef.current = next;
    setDevices(next);
  }, []);

  const openModalState = useCallback((next: ModalState) => {
    artifactReqRef.current = null;
    setModalError("");
    setModal(next);
  }, []);

  useLayoutEffect(() => {
    document.documentElement.dataset.family = family;
    document.documentElement.dataset.mode = mode;
    localStorage.setItem("stew.family", family);
    localStorage.setItem("stew.mode", mode);
  }, [family, mode]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSortOpen(false);
        setModal(null);
        setModalError("");
        artifactReqRef.current = null;
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  const updateDeviceState = useCallback(
    (deviceId: string, updater: (dev: DeviceInfo) => DeviceInfo) => {
      commitDevices(devicesRef.current.map((d) => (d.id === deviceId ? updater(d) : d)));
    },
    [commitDevices],
  );

  const getRuntime = useCallback((deviceId: string): DeviceRuntime => {
    let rt = runtimesRef.current.get(deviceId);
    if (!rt) {
      rt = {
        es: null,
        refreshTimer: null,
        reconnectTimer: null,
        jobRefreshPending: false,
        eventsReloadPending: false,
      };
      runtimesRef.current.set(deviceId, rt);
    }
    return rt;
  }, []);

  const disconnectDevice = useCallback((deviceId: string) => {
    const rt = runtimesRef.current.get(deviceId);
    if (!rt) return;
    if (rt.es) {
      rt.es.close();
      rt.es = null;
    }
    if (rt.refreshTimer !== null) {
      window.clearTimeout(rt.refreshTimer);
      rt.refreshTimer = null;
    }
    if (rt.reconnectTimer !== null) {
      window.clearTimeout(rt.reconnectTimer);
      rt.reconnectTimer = null;
    }
    runtimesRef.current.delete(deviceId);
  }, []);

  const refreshSelectedJob = useCallback(async (reloadEvents = false) => {
    const devId = selectedDeviceIdRef.current;
    const jobId = selectedJobIdRef.current;
    const dev = devicesRef.current.find((d) => d.id === devId) || null;
    const loadId = ++detailLoadSeqRef.current;
    if (!dev || !jobId) {
      setSelectedJob(null);
      setSelectedEvents([]);
      setEventsTruncated(false);
      return;
    }
    try {
      const [job, evRes] = await Promise.all([
        fetchJobDetail(dev.baseUrl, jobId),
        reloadEvents ? fetchAllJobEvents(dev.baseUrl, jobId) : Promise.resolve(null),
      ]);
      if (disposedRef.current) return;
      if (selectedDeviceIdRef.current !== dev.id || selectedJobIdRef.current !== jobId) return;
      if (evRes !== null) {
        setSelectedEvents((prev) => mergeEvents(prev, evRes.events, jobId));
        setEventsTruncated(evRes.truncated);
      }
      if (detailLoadSeqRef.current !== loadId) return;
      setSelectedJob(job);
      setErrorBanner(clearTransientRefreshError);
      const waits = (job.pending_waits || []).filter((w) => !w.answered);
      const nextWaitId = waits.some((w) => w.wait_id === selectedWaitIdRef.current)
        ? selectedWaitIdRef.current
        : (waits[0]?.wait_id ?? null);
      if (nextWaitId !== selectedWaitIdRef.current) {
        setDockError("");
      }
      selectedWaitIdRef.current = nextWaitId;
      setSelectedWaitId(nextWaitId);
      if (reloadEvents) setScrollForceSeq((n) => n + 1);
    } catch (err) {
      if (
        !disposedRef.current &&
        selectedDeviceIdRef.current === dev.id &&
        selectedJobIdRef.current === jobId &&
        detailLoadSeqRef.current === loadId
      ) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    }
  }, []);

  const cancelUnlistedLookup = useCallback(() => {
    unlistedSeqRef.current += 1;
    if (unlistedInFlightRef.current) {
      unlistedInFlightRef.current.controller.abort();
      unlistedInFlightRef.current = null;
    }
  }, []);

  const selectJob = useCallback(
    async (
      deviceId: string,
      jobId: string,
      {
        openMobileDetail = true,
        historyMode = "replace",
      }: { openMobileDetail?: boolean; historyMode?: "push" | "replace" | "none" } = {},
    ) => {
      cancelUnlistedLookup();
      notFoundRef.current = null;
      setNotFound(null);
      if (selectedDeviceIdRef.current !== deviceId || selectedJobIdRef.current !== jobId) {
        selectedDeviceIdRef.current = deviceId;
        selectedJobIdRef.current = jobId;
        selectedWaitIdRef.current = null;
        setSelectedDeviceId(deviceId);
        setSelectedJobId(jobId);
        setSelectedJob(null);
        setSelectedEvents([]);
        setEventsTruncated(false);
        setNodeFilter(null);
        setSelectedWaitId(null);
        setErrorBanner(null);
        setDockError("");
        setCopyFeedback(null);
      }
      if (historyMode !== "none") {
        const hash = !jobId
          ? ""
          : deviceId === "local"
            ? `#job=${jobId}`
            : `#device=${encodeURIComponent(deviceId)}&job=${jobId}`;
        const target = hash || window.location.pathname + window.location.search;
        if (window.location.hash !== hash) {
          if (historyMode === "push") history.pushState(null, "", target);
          else history.replaceState(null, "", target);
        }
      }
      if (openMobileDetail && window.innerWidth <= 860) setShowMobileDetail(true);
      setRailOpen(false);
      await refreshSelectedJob(true);
    },
    [cancelUnlistedLookup, refreshSelectedJob],
  );

  const resolveUnlistedJob = useCallback(
    async (
      hash: { deviceId: string | null; jobId: string },
      { openMobileDetail = false } = {},
    ): Promise<boolean> => {
      const lookupKey = `${hash.deviceId || ""}:${hash.jobId}`;
      if (unlistedInFlightRef.current?.key === lookupKey) return false;
      cancelUnlistedLookup();
      const seq = unlistedSeqRef.current;
      const controller = new AbortController();
      unlistedInFlightRef.current = { key: lookupKey, controller };
      const allDevices = devicesRef.current;
      const preferred = hash.deviceId ? allDevices.find((d) => d.id === hash.deviceId) : null;
      const candidates = preferred
        ? [preferred, ...allDevices.filter((d) => d.id !== preferred.id)]
        : allDevices;
      const results = await Promise.all(
        candidates.map(async (dev) => {
          const timeoutId = window.setTimeout(() => controller.abort(), 5000);
          try {
            await fetchJobDetail(dev.baseUrl, hash.jobId, controller.signal);
            return { dev, found: true as const, status: 200 };
          } catch (err) {
            return { dev, found: false as const, status: (err as ApiError).status ?? 0 };
          } finally {
            window.clearTimeout(timeoutId);
          }
        }),
      );
      if (unlistedInFlightRef.current?.controller === controller) {
        unlistedInFlightRef.current = null;
      }
      if (disposedRef.current || unlistedSeqRef.current !== seq) return false;
      const hit = results.find((r) => r.found);
      if (hit) {
        await selectJob(hit.dev.id, hash.jobId, { openMobileDetail, historyMode: "none" });
        return true;
      }
      const failed = results.filter((r) => r.status !== 404).map((r) => r.dev.name);
      const any404 = results.some((r) => r.status === 404);
      const nextNotFound: NotFoundState = any404
        ? {
            jobId: hash.jobId,
            deviceId: hash.deviceId,
            heading: "Job not found",
            detail:
              failed.length > 0
                ? `No responding device has this job. Devices that did not respond cleanly: ${failed.join(", ")}.`
                : "No connected device has a job with this ID.",
            retryable: failed.length > 0,
          }
        : {
            jobId: hash.jobId,
            deviceId: hash.deviceId,
            heading: "Could not load job",
            detail:
              failed.length > 0
                ? `Could not check ${failed.join(", ")} for this job.`
                : "Could not reach any device to check for this job.",
            retryable: true,
          };
      selectedDeviceIdRef.current = null;
      selectedJobIdRef.current = null;
      setSelectedDeviceId(null);
      setSelectedJobId(null);
      setSelectedJob(null);
      setSelectedEvents([]);
      setErrorBanner(null);
      notFoundRef.current = nextNotFound;
      setNotFound(nextNotFound);
      if (window.innerWidth <= 860) setShowMobileDetail(true);
      return false;
    },
    [cancelUnlistedLookup, selectJob],
  );

  const maybeAutoSelect = useCallback(async (): Promise<boolean> => {
    if (selectedJobIdRef.current || notFoundRef.current) return false;
    const currentDevices = devicesRef.current;
    const hash = parseHashSelection();
    if (hash.invalidJobId) {
      cancelUnlistedLookup();
      const nextNotFound: NotFoundState = {
        jobId: hash.invalidJobId,
        deviceId: hash.deviceId,
        heading: "Job not found",
        detail: "The job ID in the URL is not a valid UUID.",
        retryable: false,
      };
      setErrorBanner(null);
      notFoundRef.current = nextNotFound;
      setNotFound(nextNotFound);
      if (window.innerWidth <= 860) setShowMobileDetail(true);
      return false;
    }
    if (hash.jobId) {
      let match: { device: DeviceInfo; jobId: string } | null = null;
      if (hash.deviceId) {
        const dev = currentDevices.find((d) => d.id === hash.deviceId);
        if (dev?.jobs.some((j) => j.job_id === hash.jobId)) {
          match = { device: dev, jobId: hash.jobId };
        }
      }
      if (!match) {
        for (const dev of currentDevices) {
          if (dev.jobs.some((j) => j.job_id === hash.jobId)) {
            match = { device: dev, jobId: hash.jobId };
            break;
          }
        }
      }
      if (match) {
        await selectJob(match.device.id, match.jobId, {
          openMobileDetail: window.innerWidth <= 860,
          historyMode: "none",
        });
        return true;
      }
      if (currentDevices.some((d) => !d.loaded)) return false;
      return resolveUnlistedJob(
        { deviceId: hash.deviceId, jobId: hash.jobId },
        { openMobileDetail: window.innerWidth <= 860 },
      );
    }

    const allLoaded = currentDevices.every((d) => d.loaded);
    const pool = buildVisiblePool(currentDevices, deviceFilterRef.current);
    const waitMap = buildOldestWaitMap(currentDevices, deviceFilterRef.current);
    let currentScope = scopeRef.current;
    let visible = filterAndSortJobs(
      pool,
      waitMap,
      currentScope,
      groupTabRef.current,
      sortByRef.current,
    );
    if (visible.length === 0 && currentScope === "waiting" && allLoaded && pool.length > 0) {
      currentScope = pool.some((j) => !TERMINAL.has(j.phase)) ? "active" : "history";
      scopeRef.current = currentScope;
      setScope(currentScope);
      visible = filterAndSortJobs(
        pool,
        waitMap,
        currentScope,
        groupTabRef.current,
        sortByRef.current,
      );
    }
    if (visible.length > 0 && (allLoaded || currentScope === "waiting")) {
      await selectJob(visible[0]._device.id, visible[0].job_id, {
        openMobileDetail: false,
        historyMode: window.innerWidth <= 860 ? "none" : "replace",
      });
      return true;
    }
    return false;
  }, [cancelUnlistedLookup, resolveUnlistedJob, selectJob]);

  const handleBackToDashboard = useCallback(() => {
    cancelUnlistedLookup();
    notFoundRef.current = null;
    setNotFound(null);
    selectedDeviceIdRef.current = null;
    selectedJobIdRef.current = null;
    setSelectedDeviceId(null);
    setSelectedJobId(null);
    setSelectedJob(null);
    setSelectedEvents([]);
    setShowMobileDetail(false);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
    void maybeAutoSelect();
  }, [cancelUnlistedLookup, maybeAutoSelect]);

  const handleRetryUnlisted = useCallback(() => {
    const curr = notFoundRef.current;
    if (!curr || !curr.retryable) return;
    notFoundRef.current = null;
    setNotFound(null);
    void resolveUnlistedJob(
      { deviceId: curr.deviceId, jobId: curr.jobId },
      { openMobileDetail: window.innerWidth <= 860 },
    );
  }, [resolveUnlistedJob]);

  useEffect(() => {
    const onHashChange = () => {
      cancelUnlistedLookup();
      const hash = parseHashSelection();
      if (hash.invalidJobId) {
        selectedDeviceIdRef.current = null;
        selectedJobIdRef.current = null;
        setSelectedDeviceId(null);
        setSelectedJobId(null);
        setSelectedJob(null);
        setSelectedEvents([]);
        setErrorBanner(null);
        const nextNotFound: NotFoundState = {
          jobId: hash.invalidJobId,
          deviceId: hash.deviceId,
          heading: "Job not found",
          detail: "The job ID in the URL is not a valid UUID.",
          retryable: false,
        };
        notFoundRef.current = nextNotFound;
        setNotFound(nextNotFound);
        if (window.innerWidth <= 860) setShowMobileDetail(true);
        return;
      }
      if (!hash.jobId) {
        notFoundRef.current = null;
        setNotFound(null);
        setShowMobileDetail(false);
        return;
      }
      if (devicesRef.current.length === 0) return;
      const targetDeviceId = hash.deviceId || "local";
      if (
        selectedJobIdRef.current === hash.jobId &&
        (!hash.deviceId || selectedDeviceIdRef.current === targetDeviceId)
      ) {
        if (window.innerWidth <= 860) setShowMobileDetail(true);
        return;
      }
      const currentDevices = devicesRef.current;
      let match: { device: DeviceInfo; jobId: string } | null = null;
      if (hash.deviceId) {
        const dev = currentDevices.find((d) => d.id === hash.deviceId);
        if (dev?.jobs.some((j) => j.job_id === hash.jobId)) {
          match = { device: dev, jobId: hash.jobId };
        }
      }
      if (!match) {
        for (const dev of currentDevices) {
          if (dev.jobs.some((j) => j.job_id === hash.jobId)) {
            match = { device: dev, jobId: hash.jobId };
            break;
          }
        }
      }
      if (match) {
        void selectJob(match.device.id, match.jobId, {
          openMobileDetail: window.innerWidth <= 860,
          historyMode: "none",
        });
      } else {
        void resolveUnlistedJob(
          { deviceId: hash.deviceId, jobId: hash.jobId },
          { openMobileDetail: window.innerWidth <= 860 },
        );
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [cancelUnlistedLookup, resolveUnlistedJob, selectJob]);

  const refreshDevice = useCallback(
    async (deviceId: string, { autoSelect = false } = {}) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev) return;
      const [{ jobs, truncated }, openWaits] = await Promise.all([
        fetchAllJobs(dev.baseUrl),
        fetchOpenWaits(dev.baseUrl),
      ]);
      if (disposedRef.current) return;
      let workflowMap = dev.workflowMap;
      if (workflowMap.size === 0) {
        try {
          workflowMap = await fetchDeviceWorkflows(dev.baseUrl);
        } catch {
          /* best effort */
        }
      }
      if (disposedRef.current) return;
      updateDeviceState(deviceId, (d) => ({
        ...d,
        jobs,
        jobsTruncated: truncated,
        openWaits,
        workflowMap,
        loaded: true,
      }));
      if (autoSelect) await maybeAutoSelect();
    },
    [maybeAutoSelect, updateDeviceState],
  );

  const scheduleDeviceRefresh = useCallback(
    (deviceId: string, includeSelectedJob: boolean, reloadEvents = false) => {
      const rt = getRuntime(deviceId);
      if (includeSelectedJob) rt.jobRefreshPending = true;
      if (reloadEvents) rt.eventsReloadPending = true;
      if (rt.refreshTimer !== null) return;
      rt.refreshTimer = window.setTimeout(async () => {
        rt.refreshTimer = null;
        if (disposedRef.current) return;
        const refreshJob = rt.jobRefreshPending;
        const reloadEv = rt.eventsReloadPending;
        rt.jobRefreshPending = false;
        rt.eventsReloadPending = false;
        const dev = devicesRef.current.find((d) => d.id === deviceId);
        if (!dev) return;
        try {
          await refreshDevice(deviceId, { autoSelect: true });
          if (refreshJob && selectedDeviceIdRef.current === deviceId && selectedJobIdRef.current) {
            await refreshSelectedJob(reloadEv);
          } else if (selectedDeviceIdRef.current === deviceId) {
            setErrorBanner(clearTransientRefreshError);
          }
        } catch (err) {
          if (dev.isLocal || selectedDeviceIdRef.current === deviceId) {
            setErrorBanner(`Refresh failed: ${err instanceof Error ? err.message : String(err)}`);
          }
        }
      }, 120);
    },
    [getRuntime, refreshDevice, refreshSelectedJob],
  );

  const connectDeviceSse = useCallback(
    (deviceId: string) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev || disposedRef.current) return;
      const rt = getRuntime(deviceId);
      if (rt.es) rt.es.close();
      if (rt.reconnectTimer !== null) {
        window.clearTimeout(rt.reconnectTimer);
        rt.reconnectTimer = null;
      }
      updateDeviceState(deviceId, (d) => ({ ...d, status: "connecting" }));

      const es = new EventSource(`${dev.baseUrl}/api/events`);
      rt.es = es;
      const setStatus = (next: DeviceStatus) => {
        if (rt.es !== es || disposedRef.current) return;
        updateDeviceState(deviceId, (d) => (d.status === next ? d : { ...d, status: next }));
      };

      es.onopen = () => setStatus("live");
      es.onerror = () => {
        if (rt.es !== es || disposedRef.current) return;
        const closed = es.readyState === EventSource.CLOSED;
        const isLocal = devicesRef.current.find((d) => d.id === deviceId)?.isLocal ?? false;
        setStatus(closed ? "offline" : isLocal ? "reconnecting" : "offline");
        if (closed) {
          rt.es = null;
          if (rt.reconnectTimer === null && devicesRef.current.some((d) => d.id === deviceId)) {
            rt.reconnectTimer = window.setTimeout(() => {
              rt.reconnectTimer = null;
              if (!disposedRef.current && devicesRef.current.some((d) => d.id === deviceId)) {
                connectDeviceSse(deviceId);
              }
            }, 5000);
          }
        }
      };

      es.addEventListener("ready", () => {
        setStatus("live");
        if (notFoundRef.current?.retryable) {
          notFoundRef.current = null;
          setNotFound(null);
        }
        scheduleDeviceRefresh(deviceId, selectedDeviceIdRef.current === deviceId, true);
      });

      es.addEventListener("reset", async () => {
        setStatus("live");
        try {
          await refreshDevice(deviceId, { autoSelect: true });
          if (selectedDeviceIdRef.current === deviceId && selectedJobIdRef.current) {
            await refreshSelectedJob(true);
          }
        } catch (err) {
          if (selectedDeviceIdRef.current === deviceId) {
            setErrorBanner(
              `Stream resync failed: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
      });

      for (const type of SSE_TYPES) {
        es.addEventListener(type, (msg) => {
          try {
            const ev = JSON.parse((msg as MessageEvent).data) as RunEvent;
            const isSelected =
              selectedDeviceIdRef.current === deviceId && ev.job_id === selectedJobIdRef.current;
            if (isSelected) {
              setSelectedEvents((prev) => {
                if (prev.some((x) => x.seq === ev.seq)) return prev;
                return [...prev, ev].sort((a, b) => a.seq - b.seq);
              });
            }
            scheduleDeviceRefresh(deviceId, isSelected);
          } catch {
            scheduleDeviceRefresh(deviceId, selectedDeviceIdRef.current === deviceId, true);
          }
        });
      }
    },
    [getRuntime, refreshDevice, refreshSelectedJob, scheduleDeviceRefresh, updateDeviceState],
  );

  const startDevice = useCallback(
    async (deviceId: string) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev || disposedRef.current) return;
      try {
        connectDeviceSse(deviceId);
        const workflowMap = await fetchDeviceWorkflows(dev.baseUrl);
        if (disposedRef.current) return;
        updateDeviceState(deviceId, (d) => ({ ...d, workflowMap }));
        await refreshDevice(deviceId, { autoSelect: true });
      } catch {
        if (disposedRef.current) return;
        updateDeviceState(deviceId, (d) => ({
          ...d,
          loaded: true,
          status: d.status === "connecting" ? "offline" : d.status,
        }));
        await maybeAutoSelect();
      }
    },
    [connectDeviceSse, maybeAutoSelect, refreshDevice, updateDeviceState],
  );

  useEffect(() => {
    disposedRef.current = false;
    let cancelled = false;
    const runtimes = runtimesRef.current;

    async function boot() {
      try {
        const devRes = await api<{
          self?: { name?: string };
          devices?: { device_id: string; name: string; url: string }[];
        }>("GET", "/api/devices");
        if (cancelled) return;
        const localName = devRes.self?.name || "This device";
        const initial: DeviceInfo[] = [
          createDeviceInfo({ id: "local", isLocal: true, name: localName, baseUrl: "" }),
          ...(devRes.devices || []).map((d) =>
            createDeviceInfo({ id: d.device_id, isLocal: false, name: d.name, baseUrl: d.url }),
          ),
        ];
        commitDevices(initial);
        await Promise.all(initial.map((dev) => startDevice(dev.id)));
      } catch (err) {
        if (!cancelled) {
          setBootError(err instanceof Error ? err.message : String(err));
        }
      }
    }

    void boot();

    return () => {
      cancelled = true;
      disposedRef.current = true;
      cancelUnlistedLookup();
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      for (const id of [...runtimes.keys()]) {
        disconnectDevice(id);
      }
    };
  }, [cancelUnlistedLookup, commitDevices, disconnectDevice, startDevice]);

  // Derived data
  const activeDevices = useMemo(
    () => getActiveDevices(devices, deviceFilter),
    [devices, deviceFilter],
  );
  const pool = useMemo(() => buildVisiblePool(devices, deviceFilter), [devices, deviceFilter]);
  const waitMap = useMemo(() => buildOldestWaitMap(devices, deviceFilter), [devices, deviceFilter]);
  const jobs = useMemo(
    () => filterAndSortJobs(pool, waitMap, scope, groupTab, sortBy),
    [pool, waitMap, scope, groupTab, sortBy],
  );
  const selectedDevice = useMemo(
    () => devices.find((d) => d.id === selectedDeviceId) || null,
    [devices, selectedDeviceId],
  );
  const filteredDevice = useMemo(
    () => (deviceFilter ? devices.find((d) => d.id === deviceFilter) || null : null),
    [devices, deviceFilter],
  );
  const unansweredWaits = useMemo(
    () => (selectedJob?.pending_waits || []).filter((w) => !w.answered),
    [selectedJob],
  );
  const warnings = useMemo(
    () => selectedEvents.filter((ev) => ev.type === "job_warning"),
    [selectedEvents],
  );

  // Live pill calculation
  let livePillClass = "";
  let livePillText = "Devices · connecting";
  if (bootError) {
    livePillClass = "offline";
    livePillText = "Error";
  } else if (devices.length <= 1) {
    const status = devices[0]?.status || "connecting";
    const labels: Record<DeviceStatus, string> = {
      live: "Devices · live",
      reconnecting: "Devices · reconnecting",
      offline: "Devices · offline",
      connecting: "Devices · connecting",
    };
    if (status !== "connecting") livePillClass = status;
    livePillText = labels[status] || "Devices · connecting";
  } else {
    const liveCount = devices.filter((d) => d.status === "live").length;
    if (liveCount === devices.length) livePillClass = "live";
    else if (liveCount > 0) livePillClass = "reconnecting";
    else livePillClass = "offline";
    livePillText = `Devices · ${liveCount}/${devices.length} live`;
  }

  // Action handlers
  const handleViewArtifact = useCallback(async (name: string, label: string) => {
    const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
    const jobId = selectedJobIdRef.current;
    if (!dev || !jobId) return;
    const reqId = Symbol("artifact");
    artifactReqRef.current = reqId;
    setModal({ kind: "view_artifact", name, label: label || name, content: "", loading: true });
    try {
      const res = await fetch(
        `${dev.baseUrl}/api/jobs/${jobId}/artifacts/${encodeURIComponent(name)}`,
      );
      const text = await res.text();
      if (artifactReqRef.current !== reqId) return;
      if (!res.ok) {
        let msg = `${res.status} ${res.statusText}`;
        try {
          msg = (JSON.parse(text) as { message?: string }).message || msg;
        } catch {
          /* ignore */
        }
        setModal({
          kind: "view_artifact",
          name,
          label: label || name,
          content: `Could not load artifact: ${msg}`,
          loading: false,
        });
        return;
      }
      setModal({
        kind: "view_artifact",
        name,
        label: label || name,
        content: text,
        loading: false,
      });
    } catch (err) {
      if (artifactReqRef.current !== reqId) return;
      setModal({
        kind: "view_artifact",
        name,
        label: label || name,
        content: `Could not load artifact: ${err instanceof Error ? err.message : String(err)}`,
        loading: false,
      });
    }
  }, []);

  const handleCloseModal = useCallback(() => {
    artifactReqRef.current = null;
    setModal(null);
    setModalError("");
  }, []);

  const handleAddDevice = useCallback(
    async (name: string, url: string): Promise<boolean> => {
      if (submittingModal) return false;
      if (url.replace(/\/+$/, "") === window.location.origin) {
        setModalError("This host is already connected locally.");
        return false;
      }
      setSubmittingModal(true);
      setModalError("");
      try {
        const created = await api<{ device_id: string; name: string; url: string }>(
          "POST",
          "/api/devices",
          { name, url },
        );
        const dev = createDeviceInfo({
          id: created.device_id,
          isLocal: false,
          name: created.name,
          baseUrl: created.url,
        });
        commitDevices([...devicesRef.current, dev]);
        void startDevice(dev.id);
        return true;
      } catch (err) {
        setModalError(err instanceof Error ? err.message : String(err));
        return false;
      } finally {
        setSubmittingModal(false);
      }
    },
    [commitDevices, startDevice, submittingModal],
  );

  const handleRemoveDevice = useCallback(
    async (deviceId: string) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev || dev.isLocal) return;
      setModalError("");
      try {
        await api("DELETE", `/api/devices/${encodeURIComponent(deviceId)}`);
        disconnectDevice(deviceId);
        commitDevices(devicesRef.current.filter((d) => d.id !== deviceId));
        if (deviceFilterRef.current === deviceId) {
          deviceFilterRef.current = null;
          setDeviceFilter(null);
        }
        if (selectedDeviceIdRef.current === deviceId) {
          selectedDeviceIdRef.current = null;
          selectedJobIdRef.current = null;
          setSelectedDeviceId(null);
          setSelectedJobId(null);
          setSelectedJob(null);
          setSelectedEvents([]);
          const cleanUrl = window.location.pathname + window.location.search;
          if (window.location.hash) history.replaceState(null, "", cleanUrl);
        }
      } catch (err) {
        const msg = `Failed to remove device: ${err instanceof Error ? err.message : String(err)}`;
        setModalError(msg);
      }
    },
    [commitDevices, disconnectDevice],
  );

  const handleControlAction = useCallback(
    async (action: "pause" | "resume" | "abandon") => {
      const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
      if (!dev || !selectedJob || busyAction) return;
      if (action === "abandon") {
        openModalState({ kind: "abandon", deviceId: dev.id, job: selectedJob });
        return;
      }
      const jobId = selectedJob.job_id;
      setBusyAction(true);
      setErrorBanner(null);
      try {
        const updated = await api<JobDetail>(
          "POST",
          `/api/jobs/${jobId}/${action}`,
          undefined,
          dev.baseUrl,
        );
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          setSelectedJob(updated);
        }
        await refreshDevice(dev.id);
      } catch (err) {
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      } finally {
        setBusyAction(false);
      }
    },
    [busyAction, openModalState, refreshDevice, selectedJob],
  );

  const handleConfirmAbandon = useCallback(
    async (deviceId: string, jobId: string) => {
      if (submittingModal) return;
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev) return;
      setSubmittingModal(true);
      setModalError("");
      try {
        const updated = await api<JobDetail>(
          "POST",
          `/api/jobs/${jobId}/abandon`,
          undefined,
          dev.baseUrl,
        );
        setModal(null);
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          setSelectedJob(updated);
        }
        await refreshDevice(dev.id);
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          await refreshSelectedJob(true);
        }
      } catch (err) {
        setModalError(err instanceof Error ? err.message : String(err));
      } finally {
        setSubmittingModal(false);
      }
    },
    [refreshDevice, refreshSelectedJob, submittingModal],
  );

  const handleSubmitWaitReply = useCallback(
    async (waitId: string, value: Record<string, unknown>) => {
      const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
      const pending = selectedJob?.pending_waits?.find((w) => w.wait_id === waitId);
      if (!dev || !selectedJob || !pending || submittingWait) return;
      const jobId = selectedJob.job_id;
      setSubmittingWait(true);
      setDockError("");
      try {
        const payload = pending.wait.version ? { value, version: pending.wait.version } : { value };
        const updated = await api<JobDetail>(
          "POST",
          `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/reply`,
          payload,
          dev.baseUrl,
        );
        const draftKey = `${dev.id}:${jobId}:${waitId}`;
        setDrafts((prev) => {
          const next = { ...prev };
          delete next[draftKey];
          return next;
        });
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          setSelectedJob(updated);
        }
        await refreshDevice(dev.id);
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          await refreshSelectedJob(true);
        }
      } catch (err) {
        if (selectedDeviceIdRef.current === dev.id && selectedJobIdRef.current === jobId) {
          setDockError(err instanceof Error ? err.message : String(err));
          if ((err as ApiError).status === 409) await refreshSelectedJob(true);
        }
      } finally {
        setSubmittingWait(false);
      }
    },
    [refreshDevice, refreshSelectedJob, selectedJob, submittingWait],
  );

  const handleOpenDiff = useCallback(() => {
    const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
    const jobId = selectedJobIdRef.current;
    if (!dev || !jobId || openingDiffJobId === jobId) return;
    setOpeningDiffJobId(jobId);
    setErrorBanner(null);
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    api<{ url?: string }>("POST", `/api/jobs/${jobId}/open-diff`, undefined, dev.baseUrl)
      .then((res) => {
        const href = safeHref(res.url);
        if (!href) throw new Error("Diff launcher returned an invalid URL");
        if (popup && !popup.closed) popup.location.href = href;
        else if (selectedJobIdRef.current === jobId) {
          setErrorBanner(`Popup blocked — open diff manually: ${href}`);
        }
      })
      .catch((err: unknown) => {
        if (popup && !popup.closed) popup.close();
        if (selectedJobIdRef.current === jobId) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        setOpeningDiffJobId((curr) => (curr === jobId ? null : curr));
      });
  }, [openingDiffJobId]);

  const activeWait =
    unansweredWaits.find((w) => w.wait_id === selectedWaitId) || unansweredWaits[0] || null;
  const activeDraftKey =
    selectedDevice && selectedJob && activeWait
      ? `${selectedDevice.id}:${selectedJob.job_id}:${activeWait.wait_id}`
      : null;
  const activeDraft = activeDraftKey ? drafts[activeDraftKey] || EMPTY_DRAFT : EMPTY_DRAFT;

  const wf = selectedDevice && selectedJob ? selectedDevice.workflowMap.get(selectedJob.workflow) : undefined;
  const warnCount = selectedJob ? Math.max(warnings.length, selectedJob.warning_count || 0) : 0;
  const errText = errorBanner || selectedJob?.last_error || null;
  const devDotClass =
    selectedDevice?.status === "live"
      ? "live"
      : selectedDevice?.status === "offline"
        ? "offline"
        : "reconnecting";

  return (
    <>
      <header className="top-bar">
        <div className="top-left">
          <button
            type="button"
            className="mobile-menu-btn"
            id="mobileMenuBtn"
            aria-label="Toggle navigation"
            onClick={() => setRailOpen((v) => !v)}
          >
            Menu
          </button>
          <span className="top-brand">Steward Engine</span>
        </div>
        <div className="top-right">
          <button
            type="button"
            className={`live-pill ${livePillClass}`.trim()}
            id="livePill"
            title="Manage devices"
            onClick={() => openModalState({ kind: "manage_devices" })}
          >
            <span className="live-dot" id="liveDot" />
            <span id="liveText">{livePillText}</span>
            <span className="live-caret" aria-hidden="true">
              {"\u25BE"}
            </span>
          </button>
          <div className="theme-controls">
            <div className="seg" role="group" aria-label="Theme family">
              <button
                type="button"
                id="famSwiss"
                className={family === "swiss" ? "active" : ""}
                onClick={() => setFamily("swiss")}
              >
                Swiss
              </button>
              <button
                type="button"
                id="famClassic"
                className={family === "classic" ? "active" : ""}
                onClick={() => setFamily("classic")}
              >
                Classic
              </button>
            </div>
            <div className="seg" role="group" aria-label="Color mode">
              <button
                type="button"
                id="modeLight"
                className={mode === "light" ? "active" : ""}
                onClick={() => setMode("light")}
              >
                Light
              </button>
              <button
                type="button"
                id="modeDark"
                className={mode === "dark" ? "active" : ""}
                onClick={() => setMode("dark")}
              >
                Dark
              </button>
            </div>
          </div>
        </div>
      </header>

      <div
        className={`shell ${railOpen ? "rail-open" : ""} ${showMobileDetail ? "show-detail" : ""}`.trim()}
        id="shell"
      >
        <Rail
          devices={devices}
          pool={pool}
          scope={scope}
          deviceFilter={deviceFilter}
          onSelectScope={(nextScope) => {
            scopeRef.current = nextScope;
            setScope(nextScope);
            setRailOpen(false);
            setShowMobileDetail(false);
          }}
          onToggleDeviceFilter={(devId) => {
            const next = deviceFilterRef.current === devId ? null : devId;
            deviceFilterRef.current = next;
            setDeviceFilter(next);
            setRailOpen(false);
            setShowMobileDetail(false);
          }}
        />

        <JobList
          jobs={jobs}
          waitMap={waitMap}
          scope={scope}
          groupTab={groupTab}
          sortBy={sortBy}
          sortOpen={sortOpen}
          filteredDevice={filteredDevice}
          anyTruncated={activeDevices.some((d) => d.jobsTruncated)}
          selectedDeviceId={selectedDeviceId}
          selectedJobId={selectedJobId}
          onSelectGroupTab={setGroupTab}
          onToggleSortOpen={() => setSortOpen((v) => !v)}
          onCloseSort={() => setSortOpen(false)}
          onSelectSort={setSortBy}
          onSelectJob={(devId, jobId) =>
            void selectJob(devId, jobId, { openMobileDetail: true, historyMode: "push" })
          }
        />

        <section className="detail-pane" id="detailPane" aria-label="Job detail">
          {bootError ? (
            <div className="error-banner">Failed to connect to Steward Engine: {bootError}</div>
          ) : notFound ? (
            <>
              {errorBanner && (
                <div className="error-banner" role="alert">
                  {errorBanner}
                </div>
              )}
              <div className="not-found-panel">
                <h3>{notFound.heading}</h3>
                <p>{notFound.detail}</p>
                <div className="not-found-id">
                  <code>{notFound.jobId}</code>
                </div>
                <div className="not-found-actions">
                  {notFound.retryable && (
                    <button
                      type="button"
                      className="primary"
                      id="retryNotFoundBtn"
                      onClick={handleRetryUnlisted}
                    >
                      Retry
                    </button>
                  )}
                  <button
                    type="button"
                    className="secondary"
                    id="backToDashboardBtn"
                    onClick={handleBackToDashboard}
                  >
                    Back to dashboard
                  </button>
                </div>
              </div>
            </>
          ) : !selectedDevice || !selectedJob ? (
            <>
              {errorBanner && (
                <div className="error-banner" role="alert">
                  {errorBanner}
                </div>
              )}
              <div className="empty-detail">
                Select a job to inspect its graph, live event thread, and open waits.
              </div>
            </>
          ) : (
            (() => {
              const titleText = jobTitle(selectedJob);
              const checkoutPath =
                typeof selectedJob.target_path === "string" ? selectedJob.target_path.trim() : "";
              const checkoutName = formatCheckoutName(checkoutPath);
              const copyLabel = `Copy job ID: ${selectedJob.job_id}`;
              const statusMsg =
                copyFeedback && copyFeedback.jobId === selectedJob.job_id
                  ? copyFeedback.message
                  : "";
              return (
                <>
                  <div id="detailHeader" className="detail-header">
                    <div className="detail-header-main">
                      <div className="detail-heading">
                        <button
                          type="button"
                          className="text-btn mobile-back"
                          id="mobileBackBtn"
                          onClick={() => {
                            setShowMobileDetail(false);
                            const cleanUrl = window.location.pathname + window.location.search;
                            if (window.location.hash) history.replaceState(null, "", cleanUrl);
                          }}
                        >
                          {"\u2190"} Jobs
                        </button>
                        <h2 className="detail-title" title={titleText}>
                          {titleText}
                        </h2>
                        <div className="detail-meta">
                          <PhasePill phase={selectedJob.phase} />
                          <span>{selectedJob.group}</span>
                          <span
                            className="device-tag"
                            title={`Running on ${selectedDevice.name} (${selectedDevice.status})`}
                          >
                            <span className={`dev-dot ${devDotClass}`} />
                            {selectedDevice.name}
                          </span>
                          <span>{selectedJob.workflow}</span>
                          {checkoutName && (
                            <span className="detail-checkout" title={checkoutPath}>
                              {checkoutName}
                            </span>
                          )}
                          <span className="detail-id">{shortId(selectedJob.job_id)}</span>
                          {warnCount > 0 && (
                            <button
                              type="button"
                              className="warn-chip"
                              data-toggle-warnings=""
                              title="Toggle non-fatal warnings"
                              onClick={() => setWarningsOpen((v) => !v)}
                            >
                              {"\u26A0"} {warnCount} warning{warnCount === 1 ? "" : "s"}
                            </button>
                          )}
                          <span>updated {formatAge(selectedJob.updated_at)}</span>
                        </div>
                      </div>
                      <div className="detail-actions">
                        {wf && (
                          <button
                            type="button"
                            className={`text-btn ${dagOpen ? "active" : ""}`}
                            id="toggleDagBtn"
                            onClick={() => setDagOpen((v) => !v)}
                          >
                            DAG
                          </button>
                        )}
                        {selectedJob.diff && (
                          <button
                            type="button"
                            className="text-btn"
                            id="openDiffBtn"
                            title={selectedJob.diff.label || "Open view-only diff in a new tab"}
                            disabled={openingDiffJobId === selectedJob.job_id}
                            onClick={handleOpenDiff}
                          >
                            {openingDiffJobId === selectedJob.job_id ? "Opening\u2026" : "Diff"}
                          </button>
                        )}
                        {PAUSABLE.has(selectedJob.phase) && (
                          <button
                            type="button"
                            className="text-btn"
                            data-control="pause"
                            disabled={busyAction}
                            onClick={() => void handleControlAction("pause")}
                          >
                            Pause
                          </button>
                        )}
                        {RESUMABLE.has(selectedJob.phase) && (
                          <button
                            type="button"
                            className="text-btn"
                            data-control="resume"
                            disabled={busyAction}
                            onClick={() => void handleControlAction("resume")}
                          >
                            Resume
                          </button>
                        )}
                        {!NON_ABANDONABLE.has(selectedJob.phase) && (
                          <button
                            type="button"
                            className="text-btn danger"
                            data-control="abandon"
                            disabled={busyAction}
                            onClick={() => void handleControlAction("abandon")}
                          >
                            Abandon
                          </button>
                        )}
                        <button
                          type="button"
                          className="text-btn copy-id-btn"
                          data-copy-id={selectedJob.job_id}
                          aria-label={copyLabel}
                          title={copyLabel}
                          onClick={() => {
                            const id = selectedJob.job_id;
                            const showFeedback = (message: string) => {
                              setCopyFeedback({ jobId: id, message });
                              if (copyTimerRef.current !== null) {
                                window.clearTimeout(copyTimerRef.current);
                              }
                              copyTimerRef.current = window.setTimeout(() => {
                                setCopyFeedback((curr) => (curr?.jobId === id ? null : curr));
                              }, 1400);
                            };
                            void copyToClipboard(id)
                              .then(() => showFeedback("Copied job ID"))
                              .catch(() => showFeedback("Copy failed"));
                          }}
                        >
                          <CopyIcon />
                        </button>
                      </div>
                    </div>
                    <div id="copyIdStatus" className="copy-id-status" role="status">
                      {statusMsg}
                    </div>
                  </div>

              <div id="detailDag">
                {wf && dagOpen && (
                  <div className="dag-panel">
                    <div className="dag-bar">
                      <span>Workflow graph · click a node to filter events</span>
                      <div className="dag-legend">
                        <span>
                          <span className="phase-dot" style={{ background: "var(--ok)" }} />
                          Done
                        </span>
                        <span>
                          <span className="phase-dot" style={{ background: "var(--accent)" }} />
                          Active
                        </span>
                        <span>
                          <span className="phase-dot" style={{ background: "var(--wait)" }} />
                          Waiting
                        </span>
                      </div>
                    </div>
                    <div className="dag-scroll">
                      <DagSvg
                        workflow={wf}
                        job={selectedJob}
                        events={selectedEvents}
                        selectedNode={nodeFilter}
                        onToggleNode={(nodeName) =>
                          setNodeFilter((prev) => (prev === nodeName ? null : nodeName))
                        }
                      />
                    </div>
                  </div>
                )}
              </div>

              <div id="detailFilter">
                {nodeFilter && (
                  <div className="filter-banner">
                    <span>
                      Filtered to step: <strong>{humanizeNode(nodeFilter)}</strong>{" "}
                      <code>{nodeFilter}</code>
                    </span>
                    <button
                      type="button"
                      className="text-btn"
                      id="clearNodeFilterBtn"
                      onClick={() => setNodeFilter(null)}
                    >
                      Show All
                    </button>
                  </div>
                )}
              </div>

              <div id="detailError">
                {errText && (
                  <div className="error-banner" role="alert">
                    {errText}
                  </div>
                )}
              </div>

              <div id="detailWarnings">
                <WarningsPanel
                  warnings={warnings}
                  open={warningsOpen}
                  onToggle={() => setWarningsOpen((v) => !v)}
                />
              </div>

              <TimelineThread
                events={selectedEvents}
                job={selectedJob}
                nodeFilter={nodeFilter}
                eventsTruncated={eventsTruncated}
                scrollForceSeq={scrollForceSeq}
                onViewArtifact={(name, label) => void handleViewArtifact(name, label)}
              />

              <div id="detailDock">
                <WaitDock
                  device={selectedDevice}
                  job={selectedJob}
                  events={selectedEvents}
                  waits={unansweredWaits}
                  selectedWaitId={selectedWaitId}
                  draft={activeDraft}
                  submittingWait={submittingWait}
                  dockError={dockError}
                  onSelectWait={(waitId) => {
                    selectedWaitIdRef.current = waitId;
                    setSelectedWaitId(waitId);
                    setDockError("");
                  }}
                  onUpdateDraft={(waitId, patch) => {
                    const key = `${selectedDevice.id}:${selectedJob.job_id}:${waitId}`;
                    setDrafts((prev) => ({
                      ...prev,
                      [key]: { ...(prev[key] || EMPTY_DRAFT), ...patch },
                    }));
                  }}
                  onSetDockError={setDockError}
                  onSubmitReply={handleSubmitWaitReply}
                  onViewArtifact={(name, label) => void handleViewArtifact(name, label)}
                />
              </div>
                </>
              );
            })()
          )}
        </section>
      </div>

      <ModalHost
        modal={modal}
        devices={devices}
        modalError={modalError}
        submittingModal={submittingModal}
        onClose={handleCloseModal}
        onAddDevice={handleAddDevice}
        onRemoveDevice={handleRemoveDevice}
        onConfirmAbandon={handleConfirmAbandon}
      />
    </>
  );
}
