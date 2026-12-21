import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type ApiError,
  copyToClipboard,
  fetchAllJobEvents,
  fetchAllJobs,
  fetchDeviceHealth,
  fetchDeviceWorkflows,
  fetchJobDetail,
  fetchOpenWaits,
  mergeEvents,
  safeHref,
} from "./api";
import { JobDetailPane, type NotFoundState } from "./components/JobDetailPane";
import { JobList } from "./components/JobList";
import { ModalHost } from "./components/Modals";
import { Rail } from "./components/Rail";
import { MenuIcon, SidebarToggleIcon } from "./components/Shared";
import { StatsPane } from "./components/StatsPane";
import { getReplyableWaits, jobHash, NEEDS_ATTENTION, NON_REPLYABLE, SSE_TYPES, TERMINAL } from "./format";
import type {
  AddDeviceRequest,
  DeviceRecord,
  JobStatus,
  JobWarningEvent,
  ReplyRequest,
  RunEvent,
} from "./types";
import type {
  ColorMode,
  DeviceInfo,
  DeviceStatus,
  GroupTab,
  JobWithDevice,
  ModalState,
  SortBy,
  ThemeFamily,
  WaitDraft,
} from "./view-types";

interface DeviceRuntime {
  es: EventSource | null;
  hasOpenedStream: boolean;
  healthRequestId: number;
  appliedHealthRequestId: number;
  refreshTimer: number | null;
  reconnectTimer: number | null;
  jobRefreshPending: boolean;
  eventsReloadPending: boolean;
}

const EMPTY_DRAFT: WaitDraft = { answers: [], summary: "" };

function hasWaitDraft(draft: WaitDraft | undefined): boolean {
  return draft !== undefined &&
    (draft.summary !== "" || draft.answers.some((answer) => answer.mode !== null || answer.text !== ""));
}

function reloadAttemptKey(version: string): string {
  return `stew.reloadAttempt:${version}`;
}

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
    drainingFor: null,
  };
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

function filterAndSortJobs(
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

function clearTransientRefreshError(prev: string | null): string | null {
  if (prev?.startsWith("Refresh failed:") || prev?.startsWith("Stream resync failed:")) {
    return null;
  }
  return prev;
}

function queryNarrowViewport(): boolean {
  return typeof window.matchMedia === "function"
    ? window.matchMedia("(max-width: 1180px)").matches
    : window.innerWidth <= 1180;
}

function readPreference(key: string) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function savePreference(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Keep preferences in memory when browser storage is unavailable.
  }
}

export function App() {
  const [family, setFamily] = useState<ThemeFamily>(() =>
    readPreference("stew.family") === "classic" ? "classic" : "swiss",
  );
  const [mode, setMode] = useState<ColorMode>(() =>
    readPreference("stew.mode") === "dark" ? "dark" : "light",
  );
  const [scope, setScope] = useState("attention");
  const [groupTab, setGroupTab] = useState<GroupTab>("active");
  const [sortBy, setSortBy] = useState<SortBy>("updated");
  const [sortOpen, setSortOpen] = useState(false);

  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [deviceFilter, setDeviceFilter] = useState<string | null>(null);

  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedJob, setSelectedJob] = useState<JobStatus | null>(null);
  const [selectedEvents, setSelectedEvents] = useState<RunEvent[]>([]);
  const [selectedWaitId, setSelectedWaitId] = useState<string | null>(null);
  const [eventsTruncated, setEventsTruncated] = useState(false);

  const [dagOpen, setDagOpen] = useState(() => readPreference("stew.dagOpen") === "1");
  const [warningsOpen, setWarningsOpen] = useState(false);
  const [nodeFilter, setNodeFilter] = useState<string | null>(null);
  const [railOpen, setRailOpen] = useState(false);
  const [isNarrowViewport, setIsNarrowViewport] = useState<boolean>(queryNarrowViewport);
  const [railPinned, setRailPinned] = useState(() => readPreference("stew.railPinned") !== "0");
  const [showMobileDetail, setShowMobileDetail] = useState(false);
  const [statsOpen, setStatsOpen] = useState(false);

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
  const [updateVersion, setUpdateVersion] = useState<string | null>(null);
  const [copyFeedback, setCopyFeedback] = useState<{ jobId: string; message: string } | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const loadedVersion = useRef<string | null>(null);
  const runtimesRef = useRef<Map<string, DeviceRuntime>>(new Map());
  const disposedRef = useRef(false);
  const detailLoadSeqRef = useRef(0);
  const unlistedSeqRef = useRef(0);
  const unlistedInFlightRef = useRef<{ key: string; controller: AbortController } | null>(null);
  const artifactReqRef = useRef<symbol | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const notFoundRef = useRef<NotFoundState | null>(null);
  notFoundRef.current = notFound;
  const menuBtnRef = useRef<HTMLButtonElement>(null);
  const shellRef = useRef<HTMLDivElement>(null);
  const railOpenRef = useRef(railOpen);
  railOpenRef.current = railOpen;
  const wasRailOpenRef = useRef(false);
  // Only fall back from default empty "attention" scope once during initial boot.
  const bootFallbackDoneRef = useRef(false);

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
    savePreference("stew.family", family);
    savePreference("stew.mode", mode);
  }, [family, mode]);

  useEffect(() => {
    savePreference("stew.railPinned", railPinned ? "1" : "0");
  }, [railPinned]);
  useEffect(() => {
    savePreference("stew.dagOpen", dagOpen ? "1" : "0");
  }, [dagOpen]);

  useEffect(() => {
    if (typeof window.matchMedia === "function") {
      const mq = window.matchMedia("(max-width: 1180px)");
      const onChange = (e: MediaQueryListEvent) => {
        setIsNarrowViewport(e.matches);
        if (!e.matches) setRailOpen(false);
      };
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    const onResize = () => {
      const narrow = window.innerWidth <= 1180;
      setIsNarrowViewport(narrow);
      if (!narrow) setRailOpen(false);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useEffect(() => {
    const shell = shellRef.current;
    if (!shell) return;
    const backgroundPanes = shell.querySelectorAll<HTMLElement>("section.list-pane, section.detail-pane");
    const activeDrawer = railOpen && isNarrowViewport;
    for (const pane of backgroundPanes) {
      pane.inert = activeDrawer;
    }
    if (activeDrawer) {
      const rail = shell.querySelector<HTMLElement>("#nav-rail");
      const firstFocusable = rail?.querySelector<HTMLElement>(
        'button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
      );
      firstFocusable?.focus();
    } else if (wasRailOpenRef.current) {
      const rail = shell.querySelector<HTMLElement>("#nav-rail");
      if (
        !document.activeElement ||
        document.activeElement === document.body ||
        rail?.contains(document.activeElement)
      ) {
        menuBtnRef.current?.focus();
      }
    }
    wasRailOpenRef.current = activeDrawer;
    return () => {
      for (const pane of backgroundPanes) {
        pane.inert = false;
      }
    };
  }, [railOpen, isNarrowViewport, statsOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSortOpen(false);
        if (railOpenRef.current) {
          setRailOpen(false);
        }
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
        hasOpenedStream: false,
        healthRequestId: 0,
        appliedHealthRequestId: 0,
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
      const waits = getReplyableWaits(job);
      const nextWaitId = waits.some((w) => w.wait_id === selectedWaitIdRef.current)
        ? selectedWaitIdRef.current
        : (waits[0]?.wait_id ?? null);
      if (nextWaitId !== selectedWaitIdRef.current) {
        setDockError("");
      }
      selectedWaitIdRef.current = nextWaitId;
      setSelectedWaitId(nextWaitId);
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
        const hash = jobHash(deviceId, jobId);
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
    if (allLoaded && !bootFallbackDoneRef.current) {
      bootFallbackDoneRef.current = true;
      if (visible.length === 0 && currentScope === "attention" && pool.length > 0) {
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
    }
    // While devices are still loading, only a job awaiting a reply may claim the detail pane early,
    // so a fast device's failure cannot preempt a slower device's open wait.
    const target = allLoaded
      ? visible[0]
      : currentScope === "attention"
        ? visible.find((j) => j.phase === "waiting")
        : undefined;
    if (target) {
      await selectJob(target._device.id, target.job_id, {
        openMobileDetail: false,
        historyMode: window.innerWidth <= 860 ? "none" : "replace",
      });
      return true;
    }
    return false;
  }, [cancelUnlistedLookup, resolveUnlistedJob, selectJob]);

  const clearSelection = useCallback(() => {
    detailLoadSeqRef.current += 1;
    cancelUnlistedLookup();
    notFoundRef.current = null;
    setNotFound(null);
    selectedDeviceIdRef.current = null;
    selectedJobIdRef.current = null;
    setSelectedDeviceId(null);
    setSelectedJobId(null);
    setSelectedJob(null);
    setSelectedEvents([]);
    setSelectedWaitId(null);
    setNodeFilter(null);
    setErrorBanner(null);
    setDockError("");
    setEventsTruncated(false);
    setCopyFeedback(null);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
  }, [cancelUnlistedLookup]);

  const handleBackToDashboard = useCallback(() => {
    clearSelection();
    setShowMobileDetail(false);
    void maybeAutoSelect();
  }, [clearSelection, maybeAutoSelect]);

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
      setStatsOpen(false);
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

  const refreshDeviceHealth = useCallback(async (dev: DeviceInfo) => {
    const rt = getRuntime(dev.id);
    const requestId = ++rt.healthRequestId;
    const health = await fetchDeviceHealth(dev.baseUrl);
    if (
      !health || disposedRef.current || runtimesRef.current.get(dev.id) !== rt ||
      requestId < rt.appliedHealthRequestId
    ) return;
    rt.appliedHealthRequestId = requestId;
    const drainingFor = health.draining_for ?? null;
    if (devicesRef.current.find((d) => d.id === dev.id)?.drainingFor !== drainingFor) {
      updateDeviceState(dev.id, (d) => ({ ...d, drainingFor }));
    }
    const version = health.version;
    if (!dev.isLocal || !version) return;

    const firstVersion = loadedVersion.current === null;
    loadedVersion.current ??= version;
    let pendingVersion = version === loadedVersion.current ? null : version;
    try {
      const key = reloadAttemptKey(version);
      if (firstVersion) sessionStorage.removeItem(key);
      else if (pendingVersion && sessionStorage.getItem(key) !== null) pendingVersion = null;
    } catch {
      // Keep health refreshes working and offer manual reload when storage is blocked.
    }
    setUpdateVersion(pendingVersion);
  }, [getRuntime, updateDeviceState]);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      const local = devicesRef.current.find((dev) => dev.isLocal);
      if (local) void refreshDeviceHealth(local);
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
  }, [refreshDeviceHealth]);

  useEffect(() => {
    let timerId: number | null = null;
    const syncClock = (refresh: boolean) => {
      if (timerId !== null) {
        window.clearInterval(timerId);
        timerId = null;
      }
      if (document.visibilityState === "hidden") return;
      if (refresh) setNowMs(Date.now());
      timerId = window.setInterval(() => setNowMs(Date.now()), 30_000);
    };
    const onWake = () => syncClock(true);
    syncClock(false);
    document.addEventListener("visibilitychange", onWake);
    window.addEventListener("focus", onWake);
    window.addEventListener("pageshow", onWake);
    return () => {
      if (timerId !== null) window.clearInterval(timerId);
      document.removeEventListener("visibilitychange", onWake);
      window.removeEventListener("focus", onWake);
      window.removeEventListener("pageshow", onWake);
    };
  }, []);

  const refreshDevice = useCallback(
    async (deviceId: string, { autoSelect = false } = {}) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev) return;
      const [{ jobs, truncated }, openWaits] = await Promise.all([
        fetchAllJobs(dev.baseUrl),
        fetchOpenWaits(dev.baseUrl),
        refreshDeviceHealth(dev),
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
    [maybeAutoSelect, refreshDeviceHealth, updateDeviceState],
  );

  const scheduleDeviceRefresh = useCallback(
    (deviceId: string, includeSelectedJob: boolean, reloadEvents = false) => {
      const rt = getRuntime(deviceId);
      if (includeSelectedJob) rt.jobRefreshPending = true;
      if (reloadEvents) rt.eventsReloadPending = true;
      if (rt.refreshTimer !== null) return;
      const delayMs = devicesRef.current.find((d) => d.id === deviceId)?.loaded ? 120 : 0;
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
          if (!dev.loaded) {
            updateDeviceState(deviceId, (d) => ({
              ...d,
              loaded: true,
              status: d.isLocal ? d.status : "offline",
            }));
            await maybeAutoSelect();
          }
          if (dev.isLocal || selectedDeviceIdRef.current === deviceId) {
            setErrorBanner(`Refresh failed: ${err instanceof Error ? err.message : String(err)}`);
          }
        }
      }, delayMs);
    },
    [getRuntime, maybeAutoSelect, refreshDevice, refreshSelectedJob, updateDeviceState],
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

      es.onopen = () => {
        if (rt.es !== es || disposedRef.current) return;
        setStatus("live");
        // A resumed stream can continue from its last event ID without sending "ready".
        if (rt.hasOpenedStream && dev.isLocal) void refreshDeviceHealth(dev);
        rt.hasOpenedStream = true;
      };
      es.onerror = () => {
        if (rt.es !== es || disposedRef.current) return;
        const closed = es.readyState === EventSource.CLOSED;
        const current = devicesRef.current.find((d) => d.id === deviceId);
        const isLocal = current?.isLocal ?? false;
        const nextStatus: DeviceStatus = closed ? "offline" : isLocal ? "reconnecting" : "offline";
        const wasLoaded = current?.loaded ?? true;
        updateDeviceState(deviceId, (d) => ({ ...d, loaded: true, status: nextStatus }));
        if (!wasLoaded) void maybeAutoSelect();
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
    [
      getRuntime,
      maybeAutoSelect,
      refreshDevice,
      refreshDeviceHealth,
      refreshSelectedJob,
      scheduleDeviceRefresh,
      updateDeviceState,
    ],
  );

  useEffect(() => {
    disposedRef.current = false;
    let cancelled = false;
    const runtimes = runtimesRef.current;

    async function boot() {
      try {
        const devRes = await api<{
          self?: { name?: string };
          devices?: DeviceRecord[];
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
        for (const dev of initial) connectDeviceSse(dev.id);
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
  }, [cancelUnlistedLookup, commitDevices, connectDeviceSse, disconnectDevice]);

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
  const replyableWaits = useMemo(() => getReplyableWaits(selectedJob), [selectedJob]);
  const hasUnsavedInput =
    (modal?.kind === "manage_devices" && (modal.name !== "" || modal.url !== "")) ||
    (selectedDevice && selectedJob &&
      replyableWaits.some(({ wait_id }) =>
        hasWaitDraft(drafts[`${selectedDevice.id}:${selectedJob.job_id}:${wait_id}`]),
      )) ||
    devices.some((dev) =>
      dev.openWaits.some(({ job_id, wait_id }) =>
        (dev.id !== selectedDeviceId || job_id !== selectedJob?.job_id) &&
        hasWaitDraft(drafts[`${dev.id}:${job_id}:${wait_id}`]),
      ),
    );
  const reloadBlocked = submittingWait || submittingModal || busyAction || openingDiffJobId !== null;
  const deferAutoReload = hasUnsavedInput || modal?.kind === "abandon" || modal?.kind === "view_artifact";

  const reloadForUpdate = useCallback((automatic: boolean) => {
    if (!updateVersion || reloadBlocked) return;
    try {
      const key = reloadAttemptKey(updateVersion);
      if (sessionStorage.getItem(key) !== null) return;
      sessionStorage.setItem(key, "1");
    } catch {
      // Automatic reload needs a persistent loop guard.
      if (automatic) return;
    }
    setUpdateVersion(null);
    window.location.reload();
  }, [reloadBlocked, updateVersion]);

  useEffect(() => {
    if (!deferAutoReload) reloadForUpdate(true);
  }, [deferAutoReload, reloadForUpdate]);

  const warnings = useMemo(
    () => selectedEvents.filter((ev): ev is JobWarningEvent => ev.type === "job_warning"),
    [selectedEvents],
  );

  // Live pill calculation
  let livePillClass = "";
  let livePillPrefix = "Devices · ";
  let livePillStatus = "connecting";
  if (bootError) {
    livePillClass = "offline";
    livePillPrefix = "";
    livePillStatus = "Error";
  } else if (devices.length <= 1) {
    const status: DeviceStatus = devices[0]?.status || "connecting";
    if (status !== "connecting") livePillClass = status;
    livePillStatus = status;
  } else {
    const liveCount = devices.filter((d) => d.status === "live").length;
    if (liveCount === devices.length) livePillClass = "live";
    else if (liveCount > 0) livePillClass = "reconnecting";
    else livePillClass = "offline";
    livePillStatus = `${liveCount}/${devices.length} live`;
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
    async (name: string, url: string) => {
      if (submittingModal) return;
      if (url.replace(/\/+$/, "") === window.location.origin) {
        setModalError("This host is already connected locally.");
        return;
      }
      setSubmittingModal(true);
      setModalError("");
      try {
        const created = await api<DeviceRecord>(
          "POST",
          "/api/devices",
          { name, url } satisfies AddDeviceRequest,
        );
        const dev = createDeviceInfo({
          id: created.device_id,
          isLocal: false,
          name: created.name,
          baseUrl: created.url,
        });
        commitDevices([...devicesRef.current, dev]);
        connectDeviceSse(dev.id);
        setModal((m) =>
          m?.kind === "manage_devices" && m.name.trim() === name && m.url.trim() === url
            ? { ...m, name: "", url: "" }
            : m,
        );
      } catch (err) {
        setModalError(err instanceof Error ? err.message : String(err));
      } finally {
        setSubmittingModal(false);
      }
    },
    [commitDevices, connectDeviceSse, submittingModal],
  );

  const handleRemoveDevice = useCallback(
    async (deviceId: string) => {
      const dev = devicesRef.current.find((d) => d.id === deviceId);
      if (!dev || dev.isLocal || submittingModal) return;
      setSubmittingModal(true);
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
      } finally {
        setSubmittingModal(false);
      }
    },
    [commitDevices, disconnectDevice, submittingModal],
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
        const updated = await api<JobStatus>(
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
        const updated = await api<JobStatus>(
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
    async (waitId: string, value: ReplyRequest["value"]) => {
      const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
      const pending = replyableWaits.find((w) => w.wait_id === waitId);
      if (!dev || !selectedJob || !pending || submittingWait) return;
      const jobId = selectedJob.job_id;
      setSubmittingWait(true);
      setDockError("");
      try {
        const payload: ReplyRequest = pending.wait.version
          ? { value, version: pending.wait.version }
          : { value };
        const updated = await api<JobStatus>(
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
    [refreshDevice, refreshSelectedJob, replyableWaits, selectedJob, submittingWait],
  );

  const handleOpenDiff = useCallback(() => {
    const dev = devicesRef.current.find((d) => d.id === selectedDeviceIdRef.current);
    const jobId = selectedJobIdRef.current;
    if (!dev || !jobId || openingDiffJobId !== null) return;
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

  const handleToggleNode = useCallback((nodeName: string) => {
    setNodeFilter((prev) => (prev === nodeName ? null : nodeName));
  }, []);

  const handleCopyJobId = useCallback((id: string) => {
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
  }, []);

  const handleMobileBack = useCallback(() => {
    setShowMobileDetail(false);
    if (window.innerWidth <= 860) window.scrollTo(0, 0);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
  }, []);

  const reconcileSelectionForView = useCallback(
    (nextScope: string, nextGroupTab: GroupTab, nextDeviceFilter: string | null) => {
      const nextPool = buildVisiblePool(devicesRef.current, nextDeviceFilter);
      const nextWaitMap = buildOldestWaitMap(devicesRef.current, nextDeviceFilter);
      const nextVisible = filterAndSortJobs(
        nextPool,
        nextWaitMap,
        nextScope,
        nextGroupTab,
        sortByRef.current,
      );
      const currDev = selectedDeviceIdRef.current;
      const currJob = selectedJobIdRef.current;
      const stillVisible =
        currDev !== null &&
        currJob !== null &&
        nextVisible.some((j) => j._device.id === currDev && j.job_id === currJob);
      if (stillVisible) return;
      clearSelection();
      if (nextVisible.length > 0 && window.innerWidth > 860) {
        void selectJob(nextVisible[0]._device.id, nextVisible[0].job_id, {
          openMobileDetail: false,
          historyMode: "replace",
        });
      }
    },
    [clearSelection, selectJob],
  );

  const setStatsView = (open: boolean) => {
    if (open && bootError) return;
    setStatsOpen(open);
    if (!open) setShowMobileDetail(false);
    if (window.innerWidth <= 860) window.scrollTo(0, 0);
  };

  const handleSelectJob = (deviceId: string, jobId: string) => {
    setStatsOpen(false);
    void selectJob(deviceId, jobId, { openMobileDetail: true, historyMode: "push" });
  };

  const activeWait =
    replyableWaits.find((w) => w.wait_id === selectedWaitId) || replyableWaits[0] || null;
  const activeDraftKey =
    selectedDevice && selectedJob && activeWait
      ? `${selectedDevice.id}:${selectedJob.job_id}:${activeWait.wait_id}`
      : null;
  const activeDraft = activeDraftKey ? drafts[activeDraftKey] || EMPTY_DRAFT : EMPTY_DRAFT;

  const wf =
    selectedDevice && selectedJob ? selectedDevice.workflowMap.get(selectedJob.workflow) : undefined;
  const copyStatus =
    copyFeedback && selectedJob && copyFeedback.jobId === selectedJob.job_id
      ? copyFeedback.message
      : "";
  const drainingDevices = activeDevices.filter((d) => d.drainingFor);
  const updateBanner = updateVersion && (
    <div className="drain-banner" role="status">
      <div className="drain-banner-row">
        <span className="drain-dot" aria-hidden="true" />
        <span>Updated to v{updateVersion}</span>
        <button
          type="button"
          className="text-btn"
          disabled={reloadBlocked}
          onClick={() => reloadForUpdate(false)}
        >
          Reload
        </button>
      </div>
    </div>
  );

  const navToggleLabel = isNarrowViewport
    ? railOpen
      ? "Close navigation"
      : "Open navigation"
    : railPinned
      ? "Hide sidebar"
      : "Show sidebar";

  return (
    <>
      <header className="top-bar">
        <div className="top-left">
          <button
            ref={menuBtnRef}
            type="button"
            className="nav-toggle-btn"
            title={navToggleLabel}
            aria-label={navToggleLabel}
            aria-expanded={isNarrowViewport ? railOpen : railPinned}
            aria-controls="nav-rail"
            onClick={() => {
              if (isNarrowViewport) {
                setRailOpen((v) => !v);
              } else {
                setRailPinned((v) => !v);
                setRailOpen(false);
              }
            }}
          >
            {isNarrowViewport ? <MenuIcon open={railOpen} /> : <SidebarToggleIcon open={railPinned} />}
          </button>
          <span className="top-brand">Steward Engine</span>
        </div>
        <div className="top-right">
          <button
            type="button"
            className={`live-pill ${livePillClass}`.trim()}
            title="Manage devices"
            onClick={() => openModalState({ kind: "manage_devices", name: "", url: "" })}
          >
            <span className="live-dot" />
            <span>
              {livePillPrefix && <span className="live-pill-prefix">{livePillPrefix}</span>}
              {livePillStatus}
            </span>
            <span className="live-caret" aria-hidden="true">
              {"\u25BE"}
            </span>
          </button>
          <div className="theme-controls">
            <div className="seg" role="group" aria-label="Theme family">
              <button
                type="button"
                className={family === "swiss" ? "active" : ""}
                aria-pressed={family === "swiss"}
                onClick={() => setFamily("swiss")}
              >
                Swiss
              </button>
              <button
                type="button"
                className={family === "classic" ? "active" : ""}
                aria-pressed={family === "classic"}
                onClick={() => setFamily("classic")}
              >
                Classic
              </button>
            </div>
            <div className="seg" role="group" aria-label="Color mode">
              <button
                type="button"
                className={mode === "light" ? "active" : ""}
                aria-pressed={mode === "light"}
                onClick={() => setMode("light")}
              >
                Light
              </button>
              <button
                type="button"
                className={mode === "dark" ? "active" : ""}
                aria-pressed={mode === "dark"}
                onClick={() => setMode("dark")}
              >
                Dark
              </button>
            </div>
          </div>
        </div>
      </header>

      {!modal && updateBanner}
      {drainingDevices.length > 0 && (
        <div className="drain-banner" role="status">
          {drainingDevices.map((dev) => {
            const openCount = dev.jobs.filter((j) => !TERMINAL.has(j.phase)).length;
            const detail =
              openCount > 0
                ? `${openCount} open job${openCount === 1 ? "" : "s"} blocking cutover`
                : "waiting to restart";
            const prefix = activeDevices.length > 1 ? `${dev.name}: ` : "";
            return (
              <div key={dev.id} className="drain-banner-row">
                <span className="drain-dot" aria-hidden="true" />
                <span>
                  {prefix}Draining for v{dev.drainingFor} — {detail}
                </span>
              </div>
            );
          })}
        </div>
      )}

      <div
        ref={shellRef}
        className={`shell ${railOpen ? "rail-open" : ""} ${railPinned ? "" : "rail-collapsed"} ${showMobileDetail || (statsOpen && !bootError) ? "show-detail" : ""} ${showMobileDetail && !(statsOpen && !bootError) ? "mobile-detail-scroll" : ""}`.trim()}
      >
        {railOpen && (
          <div
            className="rail-scrim"
            aria-hidden="true"
            onClick={() => setRailOpen(false)}
          />
        )}
        <Rail
          devices={devices}
          pool={pool}
          scope={scope}
          deviceFilter={deviceFilter}
          family={family}
          mode={mode}
          onSetFamily={setFamily}
          onSetMode={setMode}
          onSelectScope={(nextScope) => {
            bootFallbackDoneRef.current = true;
            scopeRef.current = nextScope;
            setScope(nextScope);
            setRailOpen(false);
            if (!statsOpen) setShowMobileDetail(false);
            reconcileSelectionForView(nextScope, groupTabRef.current, deviceFilterRef.current);
          }}
          onToggleDeviceFilter={(devId) => {
            bootFallbackDoneRef.current = true;
            const next = deviceFilterRef.current === devId ? null : devId;
            deviceFilterRef.current = next;
            setDeviceFilter(next);
            setRailOpen(false);
            if (!statsOpen) setShowMobileDetail(false);
            reconcileSelectionForView(scopeRef.current, groupTabRef.current, next);
          }}
        />

        <JobList
          jobs={jobs}
          waitMap={waitMap}
          nowMs={nowMs}
          scope={scope}
          groupTab={groupTab}
          sortBy={sortBy}
          sortOpen={sortOpen}
          filteredDevice={filteredDevice}
          anyTruncated={activeDevices.some((d) => d.jobsTruncated)}
          selectedDeviceId={selectedDeviceId}
          selectedJobId={selectedJobId}
          statsOpen={statsOpen && !bootError}
          onToggleStats={() => setStatsView(!statsOpen)}
          onSelectGroupTab={(nextTab) => {
            groupTabRef.current = nextTab;
            setGroupTab(nextTab);
            reconcileSelectionForView(scopeRef.current, nextTab, deviceFilterRef.current);
          }}
          onToggleSortOpen={() => setSortOpen((v) => !v)}
          onCloseSort={() => setSortOpen(false)}
          onSelectSort={setSortBy}
          onSelectJob={handleSelectJob}
        />

        {statsOpen && !bootError ? (
          <StatsPane
            devices={filteredDevice ? [filteredDevice] : devices.filter((d) => d.status !== "offline")}
            group={scope.startsWith("group:") ? scope.slice(6) : null}
            onSelectJob={handleSelectJob}
            onMobileBack={() => setStatsView(false)}
          />
        ) : (
          <JobDetailPane
            bootError={bootError}
            notFound={notFound}
            errorBanner={errorBanner}
            device={selectedDevice}
            job={selectedJob}
            workflow={wf}
            events={selectedEvents}
            eventsTruncated={eventsTruncated}
            warnings={warnings}
            warningsOpen={warningsOpen}
            dagOpen={dagOpen}
            nodeFilter={nodeFilter}
            replyableWaits={replyableWaits}
            selectedWaitId={selectedWaitId}
            activeDraft={activeDraft}
            nowMs={nowMs}
            mobileDetailOpen={showMobileDetail}
            busyAction={busyAction}
            openingDiff={openingDiffJobId !== null}
            submittingWait={submittingWait}
            dockError={dockError}
            copyStatus={copyStatus}
            onRetryUnlisted={handleRetryUnlisted}
            onBackToDashboard={handleBackToDashboard}
            onMobileBack={handleMobileBack}
            onToggleWarnings={() => setWarningsOpen((v) => !v)}
            onToggleDag={() => setDagOpen((v) => !v)}
            onToggleNode={handleToggleNode}
            onClearNodeFilter={() => setNodeFilter(null)}
            onOpenDiff={handleOpenDiff}
            onControlAction={(action) => void handleControlAction(action)}
            onCopyJobId={handleCopyJobId}
            onViewArtifact={(name, label) => void handleViewArtifact(name, label)}
            onSelectWait={(waitId) => {
              selectedWaitIdRef.current = waitId;
              setSelectedWaitId(waitId);
              setDockError("");
            }}
            onUpdateDraft={(waitId, patch) => {
              if (!selectedDevice || !selectedJob) return;
              const key = `${selectedDevice.id}:${selectedJob.job_id}:${waitId}`;
              setDrafts((prev) => ({
                ...prev,
                [key]: { ...(prev[key] || EMPTY_DRAFT), ...patch },
              }));
            }}
            onSetDockError={setDockError}
            onSubmitReply={handleSubmitWaitReply}
          />
        )}
      </div>

      <ModalHost
        modal={modal}
        devices={devices}
        modalError={modalError}
        submittingModal={submittingModal}
        updateBanner={updateBanner}
        onClose={handleCloseModal}
        onEditDevice={(name, url) =>
          setModal((m) => (m?.kind === "manage_devices" ? { ...m, name, url } : m))
        }
        onAddDevice={handleAddDevice}
        onRemoveDevice={handleRemoveDevice}
        onConfirmAbandon={handleConfirmAbandon}
      />
    </>
  );
}
