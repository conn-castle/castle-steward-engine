import { useMemo, useRef, useState } from "react";
import { fetchJobArtifact } from "./api";
import { JobDetailPane } from "./components/JobDetailPane";
import { JobList } from "./components/JobList";
import { ModalHost } from "./components/Modals";
import { Rail } from "./components/Rail";
import { MenuIcon, SidebarToggleIcon } from "./components/Shared";
import { StatsPane } from "./components/StatsPane";
import { WaitDock } from "./components/WaitDock";
import { getReplyableWaits, TERMINAL } from "./format";
import { useAutoReload } from "./hooks/useAutoReload";
import {
  buildOldestWaitMap,
  buildVisiblePool,
  computeLivePill,
  type DeviceSyncListener,
  filterAndSortJobs,
  getActiveDevices,
  useDevices,
} from "./hooks/useDevices";
import { useJobSelection } from "./hooks/useJobSelection";
import { useResponsiveShell } from "./hooks/useResponsiveShell";
import {
  EMPTY_DRAFT,
  type GroupTab,
  hasWaitDraft,
  type ModalState,
  type SortBy,
  type ViewFilterState,
} from "./view-types";

const INITIAL_VIEW: ViewFilterState = {
  scope: "attention",
  groupTab: "active",
  sortBy: "updated",
  deviceFilter: null,
};

export function App() {
  const [view, setView] = useState<ViewFilterState>(INITIAL_VIEW);
  const [statsOpen, setStatsOpen] = useState(false);
  const [modal, setModal] = useState<ModalState | null>(null);
  const [modalError, setModalError] = useState("");
  const [submittingModal, setSubmittingModal] = useState(false);

  const viewRef = useRef<ViewFilterState>(INITIAL_VIEW);
  const syncRef = useRef<DeviceSyncListener | null>(null);
  const artifactAbortRef = useRef<AbortController | null>(null);

  const updateView = (patch: Partial<ViewFilterState>) => {
    const next = { ...viewRef.current, ...patch };
    viewRef.current = next;
    setView(next);
    return next;
  };

  const closeModal = () => {
    artifactAbortRef.current?.abort();
    artifactAbortRef.current = null;
    setModal(null);
    setModalError("");
  };

  const openModal = (next: ModalState) => {
    artifactAbortRef.current?.abort();
    artifactAbortRef.current = null;
    setModalError("");
    setModal(next);
  };

  const devicesState = useDevices(syncRef);

  const shell = useResponsiveShell({
    modalOpen: modal !== null,
    statsOpen,
    onEscape: closeModal,
    onVisible: devicesState.checkLocalHealth,
  });

  const jobState = useJobSelection({
    getDevices: devicesState.getDevices,
    reserveJobSeq: devicesState.reserveJobSeq,
    applyJobStatus: devicesState.applyJobStatus,
    syncRef,
    viewRef,
    onFallbackScope: (nextScope) => updateView({ scope: nextScope }),
    onDeviceRemoved: (deviceId) => {
      if (viewRef.current.deviceFilter === deviceId) updateView({ deviceFilter: null });
    },
    onRequestAbandonModal: (deviceId, job) => openModal({ kind: "abandon", deviceId, job }),
    onCloseAbandonModal: () => setModal(null),
    onOpenMobileDetail: () => shell.setShowMobileDetail(true),
    onCloseMobileDetail: () => shell.setShowMobileDetail(false),
    onCloseRail: () => shell.setRailOpen(false),
    onCloseStats: () => setStatsOpen(false),
  });

  const { devices, bootError } = devicesState;
  const { selection, drafts } = jobState;

  const activeDevices = useMemo(
    () => getActiveDevices(devices, view.deviceFilter),
    [devices, view.deviceFilter],
  );
  const pool = useMemo(
    () => buildVisiblePool(devices, view.deviceFilter),
    [devices, view.deviceFilter],
  );
  const waitMap = useMemo(
    () => buildOldestWaitMap(devices, view.deviceFilter),
    [devices, view.deviceFilter],
  );
  const jobs = useMemo(
    () => filterAndSortJobs(pool, waitMap, view.scope, view.groupTab, view.sortBy),
    [pool, waitMap, view.scope, view.groupTab, view.sortBy],
  );
  const selectedDevice = devices.find((d) => d.id === selection.deviceId) || null;
  const filteredDevice = view.deviceFilter
    ? devices.find((d) => d.id === view.deviceFilter) || null
    : null;
  const replyableWaits = useMemo(() => getReplyableWaits(selection.job), [selection.job]);

  const hasUnsavedInput =
    (modal?.kind === "manage_devices" && (modal.name !== "" || modal.url !== "")) ||
    (selectedDevice &&
      selection.job &&
      replyableWaits.some(({ wait_id }) =>
        hasWaitDraft(drafts[`${selectedDevice.id}:${selection.job!.job_id}:${wait_id}`]),
      )) ||
    devices.some((dev) =>
      dev.openWaits.some(
        ({ job_id, wait_id }) =>
          (dev.id !== selection.deviceId || job_id !== selection.job?.job_id) &&
          hasWaitDraft(drafts[`${dev.id}:${job_id}:${wait_id}`]),
      ),
    );
  const reloadBlocked =
    jobState.submittingWait ||
    submittingModal ||
    jobState.busyAction ||
    jobState.openingDiffJobId !== null;
  const deferAutoReload =
    hasUnsavedInput || modal?.kind === "abandon" || modal?.kind === "view_artifact";

  const { updateVersion, reloadForUpdate } = useAutoReload(devicesState.localHealth, {
    deferAutoReload,
    reloadBlocked,
  });

  const handleViewArtifact = async (name: string, label: string) => {
    const dev = devicesState.getDevices().find((d) => d.id === selection.deviceId);
    const jobId = selection.jobId;
    if (!dev || !jobId) return;
    artifactAbortRef.current?.abort();
    const controller = new AbortController();
    artifactAbortRef.current = controller;
    setModal({ kind: "view_artifact", name, label: label || name, content: "", loading: true });
    try {
      const text = await fetchJobArtifact(dev.baseUrl, jobId, name, controller.signal);
      if (artifactAbortRef.current !== controller) return;
      setModal({
        kind: "view_artifact",
        name,
        label: label || name,
        content: text,
        loading: false,
      });
    } catch (err) {
      if (artifactAbortRef.current !== controller) return;
      setModal({
        kind: "view_artifact",
        name,
        label: label || name,
        content: `Could not load artifact: ${err instanceof Error ? err.message : String(err)}`,
        loading: false,
      });
    }
  };

  const handleAddDevice = async (name: string, url: string) => {
    if (submittingModal) return;
    if (url.replace(/\/+$/, "") === window.location.origin) {
      setModalError("This host is already connected locally.");
      return;
    }
    setSubmittingModal(true);
    setModalError("");
    try {
      await devicesState.addDevice(name, url);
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
  };

  const handleRemoveDevice = async (deviceId: string) => {
    const dev = devicesState.getDevices().find((d) => d.id === deviceId);
    if (!dev || dev.isLocal || submittingModal) return;
    setSubmittingModal(true);
    setModalError("");
    try {
      await devicesState.removeDevice(deviceId);
    } catch (err) {
      setModalError(`Failed to remove device: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSubmittingModal(false);
    }
  };

  const handleConfirmAbandon = async (deviceId: string, jobId: string) => {
    if (submittingModal) return;
    setSubmittingModal(true);
    setModalError("");
    try {
      await jobState.handleConfirmAbandon(deviceId, jobId);
    } catch (err) {
      setModalError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingModal(false);
    }
  };

  const handleMobileBack = () => {
    shell.setShowMobileDetail(false);
    const cleanUrl = window.location.pathname + window.location.search;
    if (window.location.hash) history.replaceState(null, "", cleanUrl);
  };

  const setStatsView = (open: boolean) => {
    if (open && bootError) return;
    setStatsOpen(open);
    if (!open) shell.setShowMobileDetail(false);
  };

  const handleSelectJob = (deviceId: string, jobId: string) => {
    setStatsOpen(false);
    void jobState.selectJob(deviceId, jobId, { openMobileDetail: true, historyMode: "push" });
  };

  const livePill = computeLivePill(devices, bootError);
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

  const activeWait =
    replyableWaits.find((w) => w.wait_id === selection.selectedWaitId) ||
    replyableWaits[0] ||
    null;
  const activeDraftKey =
    selectedDevice && selection.job && activeWait
      ? `${selectedDevice.id}:${selection.job.job_id}:${activeWait.wait_id}`
      : null;
  const activeDraft = activeDraftKey ? drafts[activeDraftKey] || EMPTY_DRAFT : EMPTY_DRAFT;

  const waitDock =
    selectedDevice && selection.job && replyableWaits.length > 0 ? (
      <WaitDock
        device={selectedDevice}
        job={selection.job}
        events={selection.events}
        waits={replyableWaits}
        selectedWaitId={selection.selectedWaitId}
        draft={activeDraft}
        submittingWait={jobState.submittingWait}
        dockError={selection.dockError}
        onSelectWait={jobState.handleSelectWait}
        onUpdateDraft={jobState.updateDraft}
        onSetDockError={jobState.setDockError}
        onSubmitReply={jobState.handleSubmitWaitReply}
        onViewArtifact={(name, label) => void handleViewArtifact(name, label)}
      />
    ) : null;

  return (
    <>
      <header className="top-bar">
        <div className="top-left">
          <button
            ref={shell.menuBtnRef}
            type="button"
            className="nav-toggle-btn"
            title={shell.navToggleLabel}
            aria-label={shell.navToggleLabel}
            aria-expanded={shell.isNarrowViewport ? shell.railOpen : shell.railPinned}
            aria-controls="nav-rail"
            onClick={shell.toggleNav}
          >
            {shell.isNarrowViewport ? (
              <MenuIcon open={shell.railOpen} />
            ) : (
              <SidebarToggleIcon open={shell.railPinned} />
            )}
          </button>
          <span className="top-brand">Steward Engine</span>
        </div>
        <div className="top-right">
          <button
            type="button"
            className={`live-pill ${livePill.className}`.trim()}
            title="Manage devices"
            onClick={() => openModal({ kind: "manage_devices", name: "", url: "" })}
          >
            <span className="live-dot" />
            <span>
              {livePill.prefix && <span className="live-pill-prefix">{livePill.prefix}</span>}
              {livePill.status}
            </span>
            <span className="live-caret" aria-hidden="true">
              {"\u25BE"}
            </span>
          </button>
          <div className="theme-controls">
            <div className="seg" role="group" aria-label="Theme family">
              <button
                type="button"
                className={shell.family === "swiss" ? "active" : ""}
                aria-pressed={shell.family === "swiss"}
                onClick={() => shell.setFamily("swiss")}
              >
                Swiss
              </button>
              <button
                type="button"
                className={shell.family === "classic" ? "active" : ""}
                aria-pressed={shell.family === "classic"}
                onClick={() => shell.setFamily("classic")}
              >
                Classic
              </button>
            </div>
            <div className="seg" role="group" aria-label="Color mode">
              <button
                type="button"
                className={shell.mode === "light" ? "active" : ""}
                aria-pressed={shell.mode === "light"}
                onClick={() => shell.setMode("light")}
              >
                Light
              </button>
              <button
                type="button"
                className={shell.mode === "dark" ? "active" : ""}
                aria-pressed={shell.mode === "dark"}
                onClick={() => shell.setMode("dark")}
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
        ref={shell.shellRef}
        className={`shell ${shell.railOpen ? "rail-open" : ""} ${shell.railPinned ? "" : "rail-collapsed"} ${shell.showMobileDetail || (statsOpen && !bootError) ? "show-detail" : ""}`.trim()}
      >
        {shell.railOpen && (
          <div
            className="rail-scrim"
            aria-hidden="true"
            onClick={() => shell.setRailOpen(false)}
          />
        )}
        <Rail
          devices={devices}
          pool={pool}
          scope={view.scope}
          deviceFilter={view.deviceFilter}
          family={shell.family}
          mode={shell.mode}
          onSetFamily={shell.setFamily}
          onSetMode={shell.setMode}
          onSelectScope={(nextScope) => {
            jobState.markBootFallbackDone();
            const next = updateView({ scope: nextScope });
            shell.setRailOpen(false);
            if (!statsOpen) shell.setShowMobileDetail(false);
            jobState.reconcileSelectionForView(next.scope, next.groupTab, next.deviceFilter);
          }}
          onToggleDeviceFilter={(devId) => {
            jobState.markBootFallbackDone();
            const nextFilter = viewRef.current.deviceFilter === devId ? null : devId;
            const next = updateView({ deviceFilter: nextFilter });
            shell.setRailOpen(false);
            if (!statsOpen) shell.setShowMobileDetail(false);
            jobState.reconcileSelectionForView(next.scope, next.groupTab, next.deviceFilter);
          }}
        />

        <JobList
          jobs={jobs}
          waitMap={waitMap}
          scope={view.scope}
          groupTab={view.groupTab}
          sortBy={view.sortBy}
          filteredDevice={filteredDevice}
          anyTruncated={activeDevices.some((d) => d.jobsTruncated)}
          selectedDeviceId={selection.deviceId}
          selectedJobId={selection.jobId}
          statsOpen={statsOpen && !bootError}
          onToggleStats={() => setStatsView(!statsOpen)}
          onSelectGroupTab={(nextTab: GroupTab) => {
            const next = updateView({ groupTab: nextTab });
            jobState.reconcileSelectionForView(next.scope, next.groupTab, next.deviceFilter);
          }}
          onSelectSort={(nextSort: SortBy) => updateView({ sortBy: nextSort })}
          onSelectJob={handleSelectJob}
        />

        {statsOpen && !bootError ? (
          <StatsPane
            devices={
              filteredDevice ? [filteredDevice] : devices.filter((d) => d.status !== "offline")
            }
            group={view.scope.startsWith("group:") ? view.scope.slice(6) : null}
            onSelectJob={handleSelectJob}
            onMobileBack={() => setStatsView(false)}
          />
        ) : (
          <JobDetailPane
            bootError={bootError}
            notFound={selection.notFound}
            errorBanner={selection.errorBanner}
            device={selectedDevice}
            job={selection.job}
            events={selection.events}
            eventsTruncated={selection.eventsTruncated}
            mobileDetailOpen={shell.showMobileDetail}
            busyAction={jobState.busyAction}
            openingDiff={jobState.openingDiffJobId !== null}
            waitDock={waitDock}
            onRetryUnlisted={jobState.handleRetryUnlisted}
            onBackToDashboard={jobState.handleBackToDashboard}
            onMobileBack={handleMobileBack}
            onOpenDiff={jobState.handleOpenDiff}
            onControlAction={(action) => void jobState.handleControlAction(action)}
            onViewArtifact={(name, label) => void handleViewArtifact(name, label)}
          />
        )}
      </div>

      <ModalHost
        modal={modal}
        devices={devices}
        modalError={modalError}
        submittingModal={submittingModal}
        updateBanner={updateBanner}
        onClose={closeModal}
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
