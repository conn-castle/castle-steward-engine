import { type RefObject, useEffect, useRef, useState } from "react";
import {
  type ApiError,
  controlJob,
  fetchJobDetail,
  fetchJobEvents,
  mergeEvents,
  openJobDiff,
  replyToWait,
} from "../api";
import { getReplyableWaits, jobHash, TERMINAL } from "../format";
import type { JobStatus, ReplyRequest, RunEvent } from "../types";
import {
  type DeviceInfo,
  EMPTY_DRAFT,
  type GroupTab,
  type NotFoundState,
  type ViewFilterState,
  type WaitDraft,
} from "../view-types";
import {
  buildOldestWaitMap,
  buildVisiblePool,
  type DeviceSyncListener,
  type EventsReloadMode,
  filterAndSortJobs,
} from "./useDevices";

export interface SelectionState {
  deviceId: string | null;
  jobId: string | null;
  job: JobStatus | null;
  events: RunEvent[];
  eventsTruncated: boolean;
  /** Highest seq loaded contiguously from seq 1, or null until an HTTP load from 0 succeeds. */
  contiguousEventSeq: number | null;
  selectedWaitId: string | null;
  notFound: NotFoundState | null;
  errorBanner: string | null;
  dockError: string;
}

const INITIAL_SELECTION: SelectionState = {
  deviceId: null,
  jobId: null,
  job: null,
  events: [],
  eventsTruncated: false,
  contiguousEventSeq: null,
  selectedWaitId: null,
  notFound: null,
  errorBanner: null,
  dockError: "",
};

function advanceContiguousSeq(base: number, sortedEvents: RunEvent[]): number {
  let seq = base;
  for (const ev of sortedEvents) {
    if (ev.seq === seq + 1) seq = ev.seq;
    else if (ev.seq > seq + 1) break;
  }
  return seq;
}

function parseHashSelection(): {
  jobId: string | null;
  invalidJobId: string | null;
  deviceId: string | null;
} {
  const params = new URLSearchParams(window.location.hash.replace(/^#/, ""));
  const rawJob = params.get("job");
  const deviceId = params.get("device") || null;
  if (!rawJob) return { jobId: null, invalidJobId: null, deviceId };
  return /^[0-9a-f-]{36}$/i.test(rawJob)
    ? { jobId: rawJob, invalidJobId: null, deviceId }
    : { jobId: null, invalidJobId: rawJob, deviceId };
}

function clearTransientRefreshError(prev: string | null): string | null {
  return prev?.startsWith("Refresh failed:") || prev?.startsWith("Stream resync failed:")
    ? null
    : prev;
}

function findJobInDevices(
  devices: DeviceInfo[],
  jobId: string,
  preferredDeviceId: string | null,
): { device: DeviceInfo; jobId: string } | null {
  if (preferredDeviceId) {
    const dev = devices.find((d) => d.id === preferredDeviceId);
    if (dev?.jobs.some((j) => j.job_id === jobId)) return { device: dev, jobId };
  }
  for (const dev of devices) {
    if (dev.jobs.some((j) => j.job_id === jobId)) return { device: dev, jobId };
  }
  return null;
}

function invalidUuidNotFound(jobId: string, deviceId: string | null): NotFoundState {
  return {
    jobId,
    deviceId,
    heading: "Job not found",
    detail: "The job ID in the URL is not a valid UUID.",
    retryable: false,
  };
}

export function useJobSelection(opts: {
  getDevices: () => DeviceInfo[];
  reserveJobSeq: () => number;
  applyJobStatus: (deviceId: string, status: JobStatus, reqSeq?: number) => boolean;
  syncRef: RefObject<DeviceSyncListener | null>;
  viewRef: RefObject<ViewFilterState>;
  onFallbackScope: (nextScope: string) => void;
  onDeviceRemoved: (deviceId: string) => void;
  onRequestAbandonModal: (deviceId: string, job: JobStatus) => void;
  onCloseAbandonModal: () => void;
  onOpenMobileDetail: () => void;
  onCloseMobileDetail: () => void;
  onCloseRail: () => void;
  onCloseStats: () => void;
}) {
  const [selection, setSelection] = useState<SelectionState>(INITIAL_SELECTION);
  const [drafts, setDrafts] = useState<Record<string, WaitDraft>>({});
  const [busyAction, setBusyAction] = useState(false);
  const [openingDiffJobId, setOpeningDiffJobId] = useState<string | null>(null);
  const [submittingWait, setSubmittingWait] = useState(false);

  const selectionRef = useRef<SelectionState>(INITIAL_SELECTION);
  const asyncRef = useRef({
    disposed: false,
    detailLoadSeq: 0,
    unlistedSeq: 0,
    unlistedInFlight: null as { key: string; controller: AbortController } | null,
    // Only fall back from default empty "attention" scope once during initial boot.
    bootFallbackDone: false,
  });
  const optsRef = useRef(opts);
  optsRef.current = opts;

  const commitSelection = (next: SelectionState) => {
    if (next === selectionRef.current) return;
    selectionRef.current = next;
    setSelection(next);
  };

  const patchSelection = (updater: (curr: SelectionState) => SelectionState) => {
    commitSelection(updater(selectionRef.current));
  };

  const cancelUnlistedLookup = () => {
    asyncRef.current.unlistedSeq += 1;
    if (asyncRef.current.unlistedInFlight) {
      asyncRef.current.unlistedInFlight.controller.abort();
      asyncRef.current.unlistedInFlight = null;
    }
  };

  const reloadSelectedEvents = async (
    dev: DeviceInfo,
    jobId: string,
    mode: "incremental" | "full",
  ) => {
    const curr = selectionRef.current;
    const canIncremental =
      mode === "incremental" &&
      curr.deviceId === dev.id &&
      curr.jobId === jobId &&
      !curr.eventsTruncated &&
      curr.contiguousEventSeq !== null;
    const afterSeq = canIncremental ? curr.contiguousEventSeq! : 0;
    const evRes = await fetchJobEvents(dev.baseUrl, jobId, afterSeq);
    if (asyncRef.current.disposed) return;
    if (selectionRef.current.deviceId !== dev.id || selectionRef.current.jobId !== jobId) return;
    let httpMaxSeq = afterSeq;
    for (const ev of evRes.events) {
      if (ev.seq > httpMaxSeq) httpMaxSeq = ev.seq;
    }
    patchSelection((prev) => {
      const merged = mergeEvents(prev.events, evRes.events, jobId);
      const baseSeq =
        prev.contiguousEventSeq !== null
          ? Math.max(prev.contiguousEventSeq, httpMaxSeq)
          : httpMaxSeq;
      return {
        ...prev,
        events: merged,
        eventsTruncated: canIncremental ? evRes.truncated || prev.eventsTruncated : evRes.truncated,
        contiguousEventSeq: advanceContiguousSeq(baseSeq, merged),
      };
    });
  };

  const reloadSelectedEventsSafe = async (dev: DeviceInfo, jobId: string) => {
    if (selectionRef.current.deviceId !== dev.id || selectionRef.current.jobId !== jobId) return;
    try {
      await reloadSelectedEvents(dev, jobId, "incremental");
    } catch (err) {
      if (selectionRef.current.deviceId === dev.id && selectionRef.current.jobId === jobId) {
        patchSelection((s) => ({
          ...s,
          errorBanner: err instanceof Error ? err.message : String(err),
        }));
      }
    }
  };

  const refreshSelectedJob = async (reloadEvents: EventsReloadMode = "none") => {
    const { deviceId, jobId } = selectionRef.current;
    const dev = optsRef.current.getDevices().find((d) => d.id === deviceId) || null;
    const loadId = ++asyncRef.current.detailLoadSeq;
    if (!dev || !jobId) {
      commitSelection(INITIAL_SELECTION);
      return;
    }
    const reqSeq = optsRef.current.reserveJobSeq();
    const detailTask = fetchJobDetail(dev.baseUrl, jobId).then((job) => {
      if (asyncRef.current.disposed) return;
      if (selectionRef.current.deviceId !== dev.id || selectionRef.current.jobId !== jobId) return;
      optsRef.current.applyJobStatus(dev.id, job, reqSeq);
    });
    const eventsTask =
      reloadEvents !== "none" ? reloadSelectedEvents(dev, jobId, reloadEvents) : Promise.resolve();
    try {
      await Promise.all([detailTask, eventsTask]);
    } catch (err) {
      if (
        !asyncRef.current.disposed &&
        selectionRef.current.deviceId === dev.id &&
        selectionRef.current.jobId === jobId &&
        asyncRef.current.detailLoadSeq === loadId
      ) {
        patchSelection((s) => ({
          ...s,
          errorBanner: err instanceof Error ? err.message : String(err),
        }));
      }
    }
  };

  const selectJob = async (
    deviceId: string,
    jobId: string,
    {
      openMobileDetail = true,
      historyMode = "replace",
    }: { openMobileDetail?: boolean; historyMode?: "push" | "replace" | "none" } = {},
  ) => {
    cancelUnlistedLookup();
    const sameJob =
      selectionRef.current.deviceId === deviceId && selectionRef.current.jobId === jobId;
    commitSelection(
      sameJob
        ? selectionRef.current.notFound
          ? { ...selectionRef.current, notFound: null }
          : selectionRef.current
        : { ...INITIAL_SELECTION, deviceId, jobId },
    );
    if (historyMode !== "none") {
      const hash = jobHash(deviceId, jobId);
      const target = hash || window.location.pathname + window.location.search;
      if (window.location.hash !== hash) {
        if (historyMode === "push") history.pushState(null, "", target);
        else history.replaceState(null, "", target);
      }
    }
    if (openMobileDetail && window.innerWidth <= 860) optsRef.current.onOpenMobileDetail();
    optsRef.current.onCloseRail();
    await refreshSelectedJob(sameJob ? "incremental" : "full");
  };

  const resolveUnlistedJob = async (
    hash: { deviceId: string | null; jobId: string },
    { openMobileDetail = false } = {},
  ): Promise<boolean> => {
    const lookupKey = `${hash.deviceId || ""}:${hash.jobId}`;
    if (asyncRef.current.unlistedInFlight?.key === lookupKey) return false;
    cancelUnlistedLookup();
    const seq = asyncRef.current.unlistedSeq;
    const controller = new AbortController();
    asyncRef.current.unlistedInFlight = { key: lookupKey, controller };
    const allDevices = optsRef.current.getDevices();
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
    if (asyncRef.current.unlistedInFlight?.controller === controller) {
      asyncRef.current.unlistedInFlight = null;
    }
    if (asyncRef.current.disposed || asyncRef.current.unlistedSeq !== seq) return false;
    const hit = results.find((r) => r.found);
    if (hit) {
      await selectJob(hit.dev.id, hash.jobId, { openMobileDetail, historyMode: "none" });
      return true;
    }
    const failed = results.filter((r) => r.status !== 404).map((r) => r.dev.name);
    const any404 = results.some((r) => r.status === 404);
    commitSelection({
      ...INITIAL_SELECTION,
      notFound: any404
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
          },
    });
    if (window.innerWidth <= 860) optsRef.current.onOpenMobileDetail();
    return false;
  };

  const maybeAutoSelect = async (): Promise<boolean> => {
    if (selectionRef.current.jobId || selectionRef.current.notFound) return false;
    const currentDevices = optsRef.current.getDevices();
    const hash = parseHashSelection();
    if (hash.invalidJobId) {
      cancelUnlistedLookup();
      commitSelection({
        ...INITIAL_SELECTION,
        notFound: invalidUuidNotFound(hash.invalidJobId, hash.deviceId),
      });
      if (window.innerWidth <= 860) optsRef.current.onOpenMobileDetail();
      return false;
    }
    if (hash.jobId) {
      const match = findJobInDevices(currentDevices, hash.jobId, hash.deviceId);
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
    const view = optsRef.current.viewRef.current;
    const pool = buildVisiblePool(currentDevices, view.deviceFilter);
    const waitMap = buildOldestWaitMap(currentDevices, view.deviceFilter);
    let currentScope = view.scope;
    let visible = filterAndSortJobs(pool, waitMap, currentScope, view.groupTab, view.sortBy);
    if (allLoaded && !asyncRef.current.bootFallbackDone) {
      asyncRef.current.bootFallbackDone = true;
      if (visible.length === 0 && currentScope === "attention" && pool.length > 0) {
        currentScope = pool.some((j) => !TERMINAL.has(j.phase)) ? "active" : "history";
        optsRef.current.onFallbackScope(currentScope);
        visible = filterAndSortJobs(pool, waitMap, currentScope, view.groupTab, view.sortBy);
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
  };

  const clearSelection = () => {
    asyncRef.current.detailLoadSeq += 1;
    cancelUnlistedLookup();
    commitSelection(INITIAL_SELECTION);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
  };

  const reconcileSelectionForView = (
    nextScope: string,
    nextGroupTab: GroupTab,
    nextDeviceFilter: string | null,
  ) => {
    const devices = optsRef.current.getDevices();
    const nextVisible = filterAndSortJobs(
      buildVisiblePool(devices, nextDeviceFilter),
      buildOldestWaitMap(devices, nextDeviceFilter),
      nextScope,
      nextGroupTab,
      optsRef.current.viewRef.current.sortBy,
    );
    const { deviceId: currDev, jobId: currJob } = selectionRef.current;
    if (
      currDev !== null &&
      currJob !== null &&
      nextVisible.some((j) => j._device.id === currDev && j.job_id === currJob)
    ) {
      return;
    }
    clearSelection();
    if (nextVisible.length > 0 && window.innerWidth > 860) {
      void selectJob(nextVisible[0]._device.id, nextVisible[0].job_id, {
        openMobileDetail: false,
        historyMode: "replace",
      });
    }
  };

  const onHashChangeRef = useRef<() => void>(() => {});
  onHashChangeRef.current = () => {
    optsRef.current.onCloseStats();
    cancelUnlistedLookup();
    const hash = parseHashSelection();
    if (hash.invalidJobId) {
      commitSelection({
        ...INITIAL_SELECTION,
        notFound: invalidUuidNotFound(hash.invalidJobId, hash.deviceId),
      });
      if (window.innerWidth <= 860) optsRef.current.onOpenMobileDetail();
      return;
    }
    if (!hash.jobId) {
      patchSelection((s) => (s.notFound ? { ...s, notFound: null } : s));
      optsRef.current.onCloseMobileDetail();
      return;
    }
    const currentDevices = optsRef.current.getDevices();
    if (currentDevices.length === 0) return;
    const targetDeviceId = hash.deviceId || "local";
    if (
      selectionRef.current.jobId === hash.jobId &&
      (!hash.deviceId || selectionRef.current.deviceId === targetDeviceId)
    ) {
      if (window.innerWidth <= 860) optsRef.current.onOpenMobileDetail();
      return;
    }
    const match = findJobInDevices(currentDevices, hash.jobId, hash.deviceId);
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

  // Wire live device sync callbacks into useDevices.
  opts.syncRef.current = {
    getSelected: () => ({
      deviceId: selectionRef.current.deviceId,
      jobId: selectionRef.current.jobId,
    }),
    onSseEvent: (deviceId, ev) => {
      if (selectionRef.current.deviceId !== deviceId || selectionRef.current.jobId !== ev.job_id) {
        return;
      }
      patchSelection((s) => {
        if (s.events.some((x) => x.seq === ev.seq)) return s;
        const events = [...s.events, ev].sort((a, b) => a.seq - b.seq);
        const contiguousEventSeq =
          s.contiguousEventSeq !== null ? advanceContiguousSeq(s.contiguousEventSeq, events) : null;
        return { ...s, events, contiguousEventSeq };
      });
    },
    onJobStatus: (deviceId, status) => {
      if (
        selectionRef.current.deviceId !== deviceId ||
        selectionRef.current.jobId !== status.job_id
      ) {
        return;
      }
      patchSelection((s) => {
        const waits = getReplyableWaits(status);
        const nextWaitId = waits.some((w) => w.wait_id === s.selectedWaitId)
          ? s.selectedWaitId
          : (waits[0]?.wait_id ?? null);
        return {
          ...s,
          job: status,
          errorBanner: clearTransientRefreshError(s.errorBanner),
          selectedWaitId: nextWaitId,
          dockError: nextWaitId !== s.selectedWaitId ? "" : s.dockError,
        };
      });
    },
    onDeviceReady: () => {
      if (selectionRef.current.notFound?.retryable) {
        patchSelection((s) => ({ ...s, notFound: null }));
      }
    },
    onDeviceSynced: async (deviceId, { refreshSelected, reloadEvents }) => {
      if (selectionRef.current.jobId === null) {
        patchSelection((s) => {
          const next = clearTransientRefreshError(s.errorBanner);
          return next === s.errorBanner ? s : { ...s, errorBanner: next };
        });
        await maybeAutoSelect();
        return;
      }
      if (refreshSelected && selectionRef.current.deviceId === deviceId) {
        await refreshSelectedJob(reloadEvents);
      } else if (selectionRef.current.deviceId === deviceId) {
        patchSelection((s) => {
          const next = clearTransientRefreshError(s.errorBanner);
          return next === s.errorBanner ? s : { ...s, errorBanner: next };
        });
      }
    },
    onDeviceLoadSettled: async () => {
      await maybeAutoSelect();
    },
    onError: (deviceId, message) => {
      if (message !== null) {
        patchSelection((s) => (s.errorBanner === message ? s : { ...s, errorBanner: message }));
      } else if (selectionRef.current.deviceId === deviceId) {
        patchSelection((s) => {
          const next = clearTransientRefreshError(s.errorBanner);
          return next === s.errorBanner ? s : { ...s, errorBanner: next };
        });
      }
    },
    onDeviceRemoved: (deviceId) => {
      optsRef.current.onDeviceRemoved(deviceId);
      if (selectionRef.current.deviceId === deviceId) clearSelection();
    },
  };

  useEffect(() => {
    const state = asyncRef.current;
    state.disposed = false;
    const listener = () => onHashChangeRef.current();
    window.addEventListener("hashchange", listener);
    return () => {
      state.disposed = true;
      window.removeEventListener("hashchange", listener);
      state.unlistedSeq += 1;
      state.unlistedInFlight?.controller.abort();
      state.unlistedInFlight = null;
    };
  }, []);

  const handleControlAction = async (action: "pause" | "resume" | "abandon") => {
    const { deviceId, job } = selectionRef.current;
    const dev = optsRef.current.getDevices().find((d) => d.id === deviceId);
    if (!dev || !job || busyAction) return;
    if (action === "abandon") {
      optsRef.current.onRequestAbandonModal(dev.id, job);
      return;
    }
    const jobId = job.job_id;
    setBusyAction(true);
    patchSelection((s) => ({ ...s, errorBanner: null }));
    try {
      const updated = await controlJob(dev.baseUrl, jobId, action);
      asyncRef.current.detailLoadSeq += 1;
      optsRef.current.applyJobStatus(dev.id, updated);
    } catch (err) {
      if (selectionRef.current.deviceId === dev.id && selectionRef.current.jobId === jobId) {
        patchSelection((s) => ({
          ...s,
          errorBanner: err instanceof Error ? err.message : String(err),
        }));
      }
    } finally {
      setBusyAction(false);
    }
  };

  const handleConfirmAbandon = async (deviceId: string, jobId: string) => {
    const dev = optsRef.current.getDevices().find((d) => d.id === deviceId);
    if (!dev) return;
    const updated = await controlJob(dev.baseUrl, jobId, "abandon");
    optsRef.current.onCloseAbandonModal();
    asyncRef.current.detailLoadSeq += 1;
    optsRef.current.applyJobStatus(dev.id, updated);
    await reloadSelectedEventsSafe(dev, jobId);
  };

  const handleSubmitWaitReply = async (waitId: string, value: ReplyRequest["value"]) => {
    const { deviceId, job } = selectionRef.current;
    const dev = optsRef.current.getDevices().find((d) => d.id === deviceId);
    const pending = getReplyableWaits(job).find((w) => w.wait_id === waitId);
    if (!dev || !job || !pending || submittingWait) return;
    const jobId = job.job_id;
    setSubmittingWait(true);
    patchSelection((s) => ({ ...s, dockError: "" }));
    try {
      const payload: ReplyRequest = pending.wait.version
        ? { value, version: pending.wait.version }
        : { value };
      const updated = await replyToWait(dev.baseUrl, jobId, waitId, payload);
      const draftKey = `${dev.id}:${jobId}:${waitId}`;
      setDrafts((prev) => {
        const next = { ...prev };
        delete next[draftKey];
        return next;
      });
      asyncRef.current.detailLoadSeq += 1;
      optsRef.current.applyJobStatus(dev.id, updated);
      await reloadSelectedEventsSafe(dev, jobId);
    } catch (err) {
      if (selectionRef.current.deviceId === dev.id && selectionRef.current.jobId === jobId) {
        patchSelection((s) => ({
          ...s,
          dockError: err instanceof Error ? err.message : String(err),
        }));
        if ((err as ApiError).status === 409) await refreshSelectedJob("incremental");
      }
    } finally {
      setSubmittingWait(false);
    }
  };

  const handleOpenDiff = () => {
    const { deviceId, jobId } = selectionRef.current;
    const dev = optsRef.current.getDevices().find((d) => d.id === deviceId);
    if (!dev || !jobId || openingDiffJobId !== null) return;
    setOpeningDiffJobId(jobId);
    patchSelection((s) => ({ ...s, errorBanner: null }));
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    openJobDiff(dev.baseUrl, jobId)
      .then((href) => {
        if (popup && !popup.closed) popup.location.href = href;
        else if (selectionRef.current.jobId === jobId) {
          patchSelection((s) => ({
            ...s,
            errorBanner: `Popup blocked — open diff manually: ${href}`,
          }));
        }
      })
      .catch((err: unknown) => {
        if (popup && !popup.closed) popup.close();
        if (selectionRef.current.jobId === jobId) {
          patchSelection((s) => ({
            ...s,
            errorBanner: err instanceof Error ? err.message : String(err),
          }));
        }
      })
      .finally(() => setOpeningDiffJobId((curr) => (curr === jobId ? null : curr)));
  };

  return {
    selection,
    drafts,
    busyAction,
    openingDiffJobId,
    submittingWait,
    selectJob,
    reconcileSelectionForView,
    markBootFallbackDone: () => {
      asyncRef.current.bootFallbackDone = true;
    },
    handleBackToDashboard: () => {
      clearSelection();
      optsRef.current.onCloseMobileDetail();
      void maybeAutoSelect();
    },
    handleRetryUnlisted: () => {
      const curr = selectionRef.current.notFound;
      if (!curr || !curr.retryable) return;
      patchSelection((s) => ({ ...s, notFound: null }));
      void resolveUnlistedJob(
        { deviceId: curr.deviceId, jobId: curr.jobId },
        { openMobileDetail: window.innerWidth <= 860 },
      );
    },
    handleControlAction,
    handleConfirmAbandon,
    handleSubmitWaitReply,
    handleOpenDiff,
    handleSelectWait: (waitId: string) =>
      patchSelection((s) => ({ ...s, selectedWaitId: waitId, dockError: "" })),
    setDockError: (message: string) =>
      patchSelection((s) => (s.dockError === message ? s : { ...s, dockError: message })),
    updateDraft: (waitId: string, patch: Partial<WaitDraft>) => {
      const { deviceId, jobId } = selectionRef.current;
      if (!deviceId || !jobId) return;
      const key = `${deviceId}:${jobId}:${waitId}`;
      setDrafts((prev) => ({
        ...prev,
        [key]: { ...(prev[key] || EMPTY_DRAFT), ...patch },
      }));
    },
  };
}
