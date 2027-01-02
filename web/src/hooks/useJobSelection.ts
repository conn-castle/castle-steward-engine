import { type RefObject, useEffect, useRef, useState } from "react";
import {
  type ApiError,
  controlJob,
  fetchAllJobEvents,
  fetchAllJobs,
  fetchJobDetail,
  mergeEvents,
  openJobDiff,
  replyToWait,
} from "../api";
import { errorText, getReplyableWaits, jobHash, TERMINAL } from "../format";
import type { JobStatus, JobSummary, ReplyRequest } from "../types";
import {
  type DeviceInfo,
  type JobWithDevice,
  type RunEvent,
  EMPTY_DRAFT,
  type NotFoundState,
  type ViewFilterState,
  type WaitDraft,
} from "../view-types";
import {
  buildOldestWaitMap,
  buildVisiblePool,
  countEnded,
  getActiveDevices,
  isInView,
  listOpenJobs,
  type useDevices,
} from "./useDevices";
import type { useResponsiveShell } from "./useResponsiveShell";

export interface SelectionState {
  deviceId: string | null;
  jobId: string | null;
  job: JobStatus | null;
  /** The job's parent and children. */
  related: JobSummary[];
  events: RunEvent[];
  eventsTruncated: boolean;
  selectedWaitId: string | null;
  nodeFilter: string | null;
  notFound: NotFoundState | null;
  errorBanner: string | null;
  dockError: string;
}

const INITIAL_SELECTION: SelectionState = {
  deviceId: null,
  jobId: null,
  job: null,
  related: [],
  events: [],
  eventsTruncated: false,
  selectedWaitId: null,
  nodeFilter: null,
  notFound: null,
  errorBanner: null,
  dockError: "",
};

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

/** The device a job link is for. Links to this device's own jobs do not name it. */
const linkedDevice = (devices: DeviceInfo[], deviceId: string | null) =>
  devices.find((d) => (deviceId ? d.id === deviceId : d.isLocal));

/** Find an open job. Ended jobs are not listed, so only the linked device's own list can rule. */
function findJobInDevices(
  devices: DeviceInfo[],
  jobId: string,
  deviceId: string | null,
): DeviceInfo | undefined {
  const hasJob = (dev: DeviceInfo) => dev.jobs.some((j) => j.job_id === jobId);
  const linked = linkedDevice(devices, deviceId);
  return linked ? [linked].find(hasJob) : devices.find(hasJob);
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

// The hook arguments are only used through refs and stable callbacks, so async work may keep
// calling the ones it captured.
export function useJobSelection({
  devices,
  shell,
  viewRef,
  historyJobs,
  onFallbackScope,
}: {
  devices: ReturnType<typeof useDevices>;
  shell: ReturnType<typeof useResponsiveShell>;
  viewRef: RefObject<ViewFilterState>;
  historyJobs: JobWithDevice[] | null;
  onFallbackScope: (nextScope: string) => void;
}) {
  const [selection, setSelection] = useState<SelectionState>(INITIAL_SELECTION);
  const [warningsOpen, setWarningsOpen] = useState(false);
  const [drafts, setDrafts] = useState<Record<string, WaitDraft>>({});
  const [busyAction, setBusyAction] = useState(false);
  const [openingDiffJobId, setOpeningDiffJobId] = useState<string | null>(null);
  const [submittingWait, setSubmittingWait] = useState(false);

  const selectionRef = useRef<SelectionState>(INITIAL_SELECTION);
  const historyJobsRef = useRef(historyJobs);
  historyJobsRef.current = historyJobs;
  const asyncRef = useRef({
    disposed: false,
    detailLoadSeq: 0,
    unlistedSeq: 0,
    unlistedInFlight: null as { key: string; controller: AbortController } | null,
    // Only fall back from default empty "attention" scope once during initial boot.
    bootFallbackDone: false,
  });

  const commit = (next: SelectionState) => {
    selectionRef.current = next;
    setSelection(next);
  };
  const patch = (changes: Partial<SelectionState>) => commit({ ...selectionRef.current, ...changes });
  const isSelected = (deviceId: string, jobId: string) =>
    selectionRef.current.deviceId === deviceId && selectionRef.current.jobId === jobId;
  const selectedDevice = () =>
    devices.getDevices().find((d) => d.id === selectionRef.current.deviceId);
  const showMobileDetail = () => {
    if (window.innerWidth <= 860) shell.setShowMobileDetail(true);
  };

  const cancelUnlistedLookup = () => {
    asyncRef.current.unlistedSeq += 1;
    asyncRef.current.unlistedInFlight?.controller.abort();
    asyncRef.current.unlistedInFlight = null;
  };

  const loadEvents = async (dev: DeviceInfo, jobId: string) => {
    const { events, truncated } = await fetchAllJobEvents(dev.baseUrl, jobId);
    if (asyncRef.current.disposed || !isSelected(dev.id, jobId)) return;
    patch({
      events: mergeEvents(selectionRef.current.events, events, jobId),
      eventsTruncated: truncated,
    });
  };

  const loadRelated = async (dev: DeviceInfo, jobId: string) => {
    const fetched = await fetchAllJobs(dev.baseUrl, { related_to: jobId });
    if (asyncRef.current.disposed || !isSelected(dev.id, jobId)) return;
    const related = new Map(fetched.map((j) => [j.job_id, j]));
    // A live update can beat this response. Ended jobs never reopen, and new children can be missing.
    for (const job of selectionRef.current.related) {
      const row = related.get(job.job_id);
      if (!row || TERMINAL.has(job.phase) || job.updated_at > row.updated_at) related.set(job.job_id, job);
    }
    patch({ related: [...related.values()] });
  };

  const refreshSelectedJob = async (reloadEvents = false) => {
    const { jobId } = selectionRef.current;
    const dev = selectedDevice();
    const loadId = ++asyncRef.current.detailLoadSeq;
    if (!dev || !jobId) {
      patch({ job: null, related: [], events: [], eventsTruncated: false });
      return;
    }
    try {
      // Each shows its own result, so one that fails does not hide the others.
      await Promise.all([
        devices.refreshJob(dev.id, jobId),
        reloadEvents ? loadEvents(dev, jobId) : null,
        loadRelated(dev, jobId),
      ]);
    } catch (err) {
      if (
        !asyncRef.current.disposed &&
        isSelected(dev.id, jobId) &&
        asyncRef.current.detailLoadSeq === loadId
      ) {
        patch({ errorBanner: errorText(err) });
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
    commit(
      isSelected(deviceId, jobId)
        ? { ...selectionRef.current, notFound: null }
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
    if (openMobileDetail) showMobileDetail();
    shell.setRailOpen(false);
    await refreshSelectedJob(true);
  };

  const showNotFound = (notFound: NotFoundState) => {
    commit({ ...INITIAL_SELECTION, notFound });
    showMobileDetail();
  };

  const resolveUnlistedJob = async (
    hash: { deviceId: string | null; jobId: string },
    /** Checked once the lookup is done. If false, a device that is still loading will retry it. */
    shouldReport: () => boolean = () => true,
  ): Promise<boolean> => {
    const lookupKey = `${hash.deviceId || ""}:${hash.jobId}`;
    if (asyncRef.current.unlistedInFlight?.key === lookupKey) return false;
    cancelUnlistedLookup();
    const seq = asyncRef.current.unlistedSeq;
    const controller = new AbortController();
    asyncRef.current.unlistedInFlight = { key: lookupKey, controller };
    const allDevices = devices.getDevices();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]);
    const failed: string[] = [];
    const lookups = allDevices.map(async (dev) => {
      try {
        await fetchJobDetail(dev.baseUrl, hash.jobId, signal);
        return dev;
      } catch (error) {
        if ((error as ApiError).status !== 404) failed.push(dev.name);
        throw error;
      }
    });
    // Copied state can put a job on several devices. Open it on the one the link is for, or else on
    // the first to answer, without waiting for slow peers.
    const anyHit = Promise.any(lookups).catch(() => null);
    const linked = linkedDevice(allDevices, hash.deviceId);
    const hit = await (linked ? lookups[allDevices.indexOf(linked)].catch(() => anyHit) : anyHit);
    controller.abort();
    if (asyncRef.current.unlistedInFlight?.controller === controller) {
      asyncRef.current.unlistedInFlight = null;
    }
    if (asyncRef.current.disposed || asyncRef.current.unlistedSeq !== seq) return false;
    if (hit) {
      await selectJob(hit.id, hash.jobId, { historyMode: "none" });
      return true;
    }
    if (!shouldReport()) return false;
    showNotFound(
      failed.length < allDevices.length
        ? {
            ...hash,
            heading: "Job not found",
            detail:
              failed.length > 0
                ? `No responding device has this job. Devices that did not respond cleanly: ${failed.join(", ")}.`
                : "No connected device has a job with this ID.",
            retryable: failed.length > 0,
          }
        : {
            ...hash,
            heading: "Could not load job",
            detail:
              failed.length > 0
                ? `Could not check ${failed.join(", ")} for this job.`
                : "Could not reach any device to check for this job.",
            retryable: true,
          },
    );
    return false;
  };

  const openJobs = (view: ViewFilterState) => {
    const current = devices.getDevices();
    return listOpenJobs(
      buildVisiblePool(current, view.deviceFilter),
      buildOldestWaitMap(current, view.deviceFilter),
      view,
    );
  };

  const maybeAutoSelect = async (): Promise<boolean> => {
    if (selectionRef.current.jobId || selectionRef.current.notFound) return false;
    const currentDevices = devices.getDevices();
    const hash = parseHashSelection();
    if (hash.invalidJobId) {
      cancelUnlistedLookup();
      showNotFound(invalidUuidNotFound(hash.invalidJobId, hash.deviceId));
      return false;
    }
    if (hash.jobId) {
      const match = findJobInDevices(currentDevices, hash.jobId, hash.deviceId);
      if (match) {
        await selectJob(match.id, hash.jobId, { historyMode: "none" });
        return true;
      }
      return resolveUnlistedJob(
        { deviceId: hash.deviceId, jobId: hash.jobId },
        () => devices.getDevices().every((d) => d.loaded),
      );
    }

    const allLoaded = currentDevices.every((d) => d.loaded);
    let visible = historyJobsRef.current ?? openJobs(viewRef.current);
    if (allLoaded && !asyncRef.current.bootFallbackDone) {
      asyncRef.current.bootFallbackDone = true;
      if (visible.length === 0 && viewRef.current.scope === "attention") {
        const active = getActiveDevices(currentDevices, viewRef.current.deviceFilter);
        if (active.some((d) => d.jobs.some((j) => !TERMINAL.has(j.phase)))) onFallbackScope("active");
        else if (countEnded(active) > 0) onFallbackScope("history");
        visible = openJobs(viewRef.current);
      }
    }
    // While devices are still loading, only a job awaiting a reply may claim the detail pane early,
    // so a fast device's failure cannot preempt a slower device's open wait.
    const target = allLoaded
      ? visible[0]
      : viewRef.current.scope === "attention"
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

  useEffect(() => {
    if (historyJobs?.length) void maybeAutoSelect();
  }, [historyJobs]);

  const clearSelection = () => {
    asyncRef.current.detailLoadSeq += 1;
    cancelUnlistedLookup();
    commit(INITIAL_SELECTION);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
  };

  const reconcileSelectionForView = (next: ViewFilterState) => {
    const { job, deviceId } = selectionRef.current;
    // The selected job can belong in history without being on the page that loads.
    if (job && (!next.deviceFilter || next.deviceFilter === deviceId) && isInView(job, next)) return;
    const nextVisible = openJobs(next);
    if (nextVisible.some((j) => isSelected(j._device.id, j.job_id))) return;
    clearSelection();
    if (nextVisible.length > 0 && window.innerWidth > 860) {
      void selectJob(nextVisible[0]._device.id, nextVisible[0].job_id, { openMobileDetail: false });
    }
  };

  const onHashChangeRef = useRef<() => void>(() => {});
  onHashChangeRef.current = () => {
    shell.setStatsOpen(false);
    cancelUnlistedLookup();
    const hash = parseHashSelection();
    if (hash.invalidJobId) {
      showNotFound(invalidUuidNotFound(hash.invalidJobId, hash.deviceId));
      return;
    }
    if (!hash.jobId) {
      patch({ notFound: null });
      shell.setShowMobileDetail(false);
      return;
    }
    const currentDevices = devices.getDevices();
    if (currentDevices.length === 0) return;
    if (
      selectionRef.current.jobId === hash.jobId &&
      selectionRef.current.deviceId === linkedDevice(currentDevices, hash.deviceId)?.id
    ) {
      showMobileDetail();
      return;
    }
    const match = findJobInDevices(currentDevices, hash.jobId, hash.deviceId);
    if (match) void selectJob(match.id, hash.jobId, { historyMode: "none" });
    else void resolveUnlistedJob({ deviceId: hash.deviceId, jobId: hash.jobId });
  };

  devices.listenerRef.current = {
    onEvent: (deviceId, ev) => {
      const { events } = selectionRef.current;
      if (!isSelected(deviceId, ev.job_id) || events.some((x) => x.seq === ev.seq)) return;
      patch({ events: [...events, ev].sort((a, b) => a.seq - b.seq) });
    },
    onJob: (deviceId, job) => {
      const prev = selectionRef.current;
      if (prev.deviceId !== deviceId) return;
      if (job.parent_job_id === prev.jobId || job.job_id === prev.job?.parent_job_id) {
        patch({ related: [...prev.related.filter((j) => j.job_id !== job.job_id), job] });
        return;
      }
      if (prev.jobId !== job.job_id) return;
      const waits = getReplyableWaits(job);
      const selectedWaitId = waits.some((w) => w.wait_id === prev.selectedWaitId)
        ? prev.selectedWaitId
        : (waits[0]?.wait_id ?? null);
      patch({
        job,
        errorBanner: clearTransientRefreshError(prev.errorBanner),
        selectedWaitId,
        dockError: selectedWaitId === prev.selectedWaitId ? prev.dockError : "",
      });
    },
    onRefreshed: async (deviceId, { full, reloadEvents, error, failedJobs, settled }) => {
      const { deviceId: selectedId, jobId, notFound, errorBanner } = selectionRef.current;
      const onDevice = selectedId === deviceId;
      const dev = devices.getDevices().find((d) => d.id === deviceId);
      const isLocal = Boolean(dev?.isLocal);
      const selectedFailure = onDevice && jobId ? failedJobs?.get(jobId)?.message : undefined;
      const firstTransientBg =
        !jobId && isLocal
          ? [...(failedJobs?.values() ?? [])].find((f) => !f.notFound)?.message
          : undefined;
      const bannerError = error ?? selectedFailure ?? firstTransientBg;

      if (bannerError) {
        if (onDevice || isLocal) patch({ errorBanner: bannerError });
      } else if (!settled) {
        if (full && notFound?.retryable) patch({ notFound: null });
        if (full && onDevice && jobId) await refreshSelectedJob(reloadEvents);
        else if (
          (onDevice && (!jobId || !failedJobs?.has(jobId))) ||
          (!jobId && isLocal && !failedJobs?.size)
        ) {
          patch({ errorBanner: clearTransientRefreshError(errorBanner) });
        }
      }
      await maybeAutoSelect();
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

  const handleControlAction = async (action: "pause" | "resume") => {
    const { job } = selectionRef.current;
    const dev = selectedDevice();
    if (!dev || !job || busyAction) return;
    setBusyAction(true);
    patch({ errorBanner: null });
    const beforeSeq = devices.reserveSeq();
    try {
      const updated = await controlJob(dev.baseUrl, job.job_id, action);
      if (!devices.applyJob(dev.id, updated, { seq: beforeSeq })) {
        await devices.refreshJob(dev.id, job.job_id);
      }
    } catch (err) {
      if (isSelected(dev.id, job.job_id)) patch({ errorBanner: errorText(err) });
    } finally {
      setBusyAction(false);
    }
  };

  const abandonJob = async (deviceId: string, jobId: string) => {
    const dev = devices.getDevices().find((d) => d.id === deviceId);
    if (!dev) return;
    const beforeSeq = devices.reserveSeq();
    const updated = await controlJob(dev.baseUrl, jobId, "abandon");
    const applied = devices.applyJob(dev.id, updated, { seq: beforeSeq });
    if (isSelected(dev.id, jobId)) void refreshSelectedJob(true);
    else if (!applied) void devices.refreshJob(dev.id, jobId);
  };

  const handleSubmitWaitReply = async (waitId: string, value: ReplyRequest["value"]) => {
    const { job } = selectionRef.current;
    const dev = selectedDevice();
    const pending = getReplyableWaits(job).find((w) => w.wait_id === waitId);
    if (!dev || !job || !pending || submittingWait) return;
    const jobId = job.job_id;
    setSubmittingWait(true);
    patch({ dockError: "" });
    const beforeSeq = devices.reserveSeq();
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
      const applied = devices.applyJob(dev.id, updated, { seq: beforeSeq });
      if (isSelected(dev.id, jobId)) await refreshSelectedJob(true);
      else if (!applied) await devices.refreshJob(dev.id, jobId);
    } catch (err) {
      if (isSelected(dev.id, jobId)) {
        patch({ dockError: errorText(err) });
        if ((err as ApiError).status === 409) await refreshSelectedJob(true);
      }
    } finally {
      setSubmittingWait(false);
    }
  };

  const handleOpenDiff = () => {
    const { jobId } = selectionRef.current;
    const dev = selectedDevice();
    if (!dev || !jobId || openingDiffJobId !== null) return;
    setOpeningDiffJobId(jobId);
    patch({ errorBanner: null });
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    const showError = (errorBanner: string) => {
      if (selectionRef.current.jobId === jobId) patch({ errorBanner });
    };
    openJobDiff(dev.baseUrl, jobId)
      .then((href) => {
        if (popup && !popup.closed) popup.location.href = href;
        else showError(`Popup blocked — open diff manually: ${href}`);
      })
      .catch((err: unknown) => {
        if (popup && !popup.closed) popup.close();
        showError(errorText(err));
      })
      .finally(() => setOpeningDiffJobId((curr) => (curr === jobId ? null : curr)));
  };

  return {
    selection,
    warningsOpen,
    drafts,
    busyAction,
    openingDiffJobId,
    submittingWait,
    selectJob,
    reconcileSelectionForView,
    toggleWarnings: () => setWarningsOpen((v) => !v),
    toggleNodeFilter: (nodeName: string) =>
      patch({ nodeFilter: selectionRef.current.nodeFilter === nodeName ? null : nodeName }),
    clearNodeFilter: () => patch({ nodeFilter: null }),
    markBootFallbackDone: () => {
      asyncRef.current.bootFallbackDone = true;
    },
    deselectDevice: (deviceId: string) => {
      if (selectionRef.current.deviceId === deviceId) clearSelection();
    },
    handleBackToDashboard: () => {
      clearSelection();
      shell.setShowMobileDetail(false);
      void maybeAutoSelect();
    },
    handleRetryUnlisted: () => {
      const curr = selectionRef.current.notFound;
      if (!curr?.retryable) return;
      patch({ notFound: null });
      void resolveUnlistedJob({ deviceId: curr.deviceId, jobId: curr.jobId });
    },
    handleControlAction,
    abandonJob,
    handleSubmitWaitReply,
    handleOpenDiff,
    handleSelectWait: (waitId: string) => patch({ selectedWaitId: waitId, dockError: "" }),
    setDockError: (dockError: string) => patch({ dockError }),
    updateDraft: (waitId: string, changes: Partial<WaitDraft>) => {
      const { deviceId, jobId } = selectionRef.current;
      if (!deviceId || !jobId) return;
      const key = `${deviceId}:${jobId}:${waitId}`;
      setDrafts((prev) => ({ ...prev, [key]: { ...(prev[key] || EMPTY_DRAFT), ...changes } }));
    },
  };
}
