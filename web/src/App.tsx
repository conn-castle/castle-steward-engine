import { useEffect, useMemo, useRef, useState } from "react";
import { fetchEndedJobs, fetchJobArtifact } from "./api";
import { JobDetailPane } from "./components/JobDetailPane";
import { JobList } from "./components/JobList";
import { ModalHost } from "./components/Modals";
import { Rail } from "./components/Rail";
import { BellIcon, MenuIcon, SidebarToggleIcon } from "./components/Shared";
import { StatsPane } from "./components/StatsPane";
import { WaitDock } from "./components/WaitDock";
import { errorText, getReplyableWaits, TERMINAL } from "./format";
import { useAutoReload } from "./hooks/useAutoReload";
import {
  buildOldestWaitMap,
  buildVisiblePool,
  computeLivePill,
  countEnded,
  getActiveDevices,
  historyList,
  isOnline,
  listOpenJobs,
  useDevices,
} from "./hooks/useDevices";
import { useJobNotifications } from "./hooks/useJobNotifications";
import { useJobSelection } from "./hooks/useJobSelection";
import { useDebounced, useLocalPages, usePages } from "./hooks/usePages";
import { useResponsiveShell } from "./hooks/useResponsiveShell";
import {
  EMPTY_DRAFT,
  type GroupTab,
  type JobWithDevice,
  type ModalState,
  type SortBy,
  type ViewFilterState,
  type WaitDraft,
} from "./view-types";

function hasWaitDraft(draft: WaitDraft | undefined): boolean {
  return draft !== undefined &&
    (draft.summary !== "" || draft.answers.some((answer) => answer.mode !== null || answer.text !== ""));
}

const INITIAL_VIEW: ViewFilterState = {
  scope: "attention",
  groupTab: "active",
  sortBy: "updated",
  search: "",
  deviceFilter: null,
};

const NOTIFICATION_TITLES = {
  on: "Notifications on for waiting and failed jobs",
  off: "Turn on notifications for waiting and failed jobs",
  denied: "Notifications are blocked in this browser's site settings",
  unsupported: "This browser does not support notifications",
};

export function App() {
  const [view, setView] = useState<ViewFilterState>(INITIAL_VIEW);
  const [modal, setModal] = useState<ModalState | null>(null);
  const [modalError, setModalError] = useState("");
  const [submittingModal, setSubmittingModal] = useState(false);

  const viewRef = useRef<ViewFilterState>(INITIAL_VIEW);
  const historyRef = useRef<{ view: ViewFilterState; jobs: JobWithDevice[] }>({ view: INITIAL_VIEW, jobs: [] });
  const artifactReqRef = useRef<symbol | null>(null);

  const updateView = (patch: Partial<ViewFilterState>) => {
    const next = { ...viewRef.current, ...patch };
    viewRef.current = next;
    setView(next);
    return next;
  };

  const setModalState = (next: ModalState | null) => {
    artifactReqRef.current = null;
    setModalError("");
    setModal(next);
  };

  const devicesState = useDevices();
  const shell = useResponsiveShell({
    modalOpen: modal !== null,
    onEscape: () => setModalState(null),
    onVisible: devicesState.checkLocalHealth,
  });
  const jobState = useJobSelection({
    devices: devicesState,
    shell,
    viewRef,
    listJobs: (next) => {
      if (historyList(next)) return historyRef.current.view === next ? historyRef.current.jobs : [];
      const current = devicesState.getDevices();
      return listOpenJobs(current, buildOldestWaitMap(current, next.deviceFilter), next);
    },
    onFallbackScope: (scope) => updateView({ scope }),
  });

  const { devices, bootError } = devicesState;
  const { statsOpen, setStatsOpen } = shell;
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
  const search = useDebounced(view.search);
  const ended = historyList({ ...view, search });
  const historyDevices = activeDevices.filter(isOnline);
  const historyPages = usePages({
    sources: historyDevices.map((device) => ({
      id: device.id,
      device,
      fetchPage: (request) => fetchEndedJobs(device.baseUrl, ended!.query, request),
    })),
    scope: ended && (ended.query.group ?? ""),
    query: JSON.stringify(ended?.query),
    version: historyDevices.map((d) => countEnded([d])).join(),
    compare: (a, b) => ended!.compare(a, b),
  });
  const { rows: historyRows, loading: historyLoading } = historyPages;
  const openJobs = useMemo(() => listOpenJobs(devices, waitMap, view), [devices, waitMap, view]);
  const openPages = useLocalPages(openJobs, JSON.stringify(view));
  const historyJobs = useMemo(
    () => historyRows.map(({ device, row }) => ({ ...row, _device: device })),
    [historyRows],
  );
  // Only a loaded page may choose which job to open.
  historyRef.current = { view, jobs: ended && !historyLoading ? historyJobs : [] };
  useEffect(() => {
    if (historyRows.length > 0 && !historyLoading) void jobState.maybeAutoSelect();
  }, [historyRows, historyLoading]);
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
    const { jobId } = selection;
    if (!selectedDevice || !jobId) return;
    const reqId = Symbol("artifact");
    artifactReqRef.current = reqId;
    const show = (content: string, loading = false) => {
      if (artifactReqRef.current !== reqId) return;
      setModal({ kind: "view_artifact", name, label: label || name, content, loading });
    };
    show("", true);
    try {
      show(await fetchJobArtifact(selectedDevice.baseUrl, jobId, name));
    } catch (err) {
      show(`Could not load artifact: ${errorText(err)}`);
    }
  };

  const runModalAction = async (action: () => Promise<void>, errorPrefix = "") => {
    if (submittingModal) return;
    setSubmittingModal(true);
    setModalError("");
    try {
      await action();
    } catch (err) {
      setModalError(errorPrefix + errorText(err));
    } finally {
      setSubmittingModal(false);
    }
  };

  const handleAddDevice = async (name: string, url: string) => {
    if (url.replace(/\/+$/, "") === window.location.origin) {
      if (!submittingModal) setModalError("This host is already connected locally.");
      return;
    }
    await runModalAction(async () => {
      await devicesState.addDevice(name, url);
      setModal((m) =>
        m?.kind === "manage_devices" && m.name.trim() === name && m.url.trim() === url
          ? { ...m, name: "", url: "" }
          : m,
      );
    });
  };

  const handleRemoveDevice = async (deviceId: string) => {
    if (!devices.some((d) => d.id === deviceId && !d.isLocal)) return;
    await runModalAction(async () => {
      await devicesState.removeDevice(deviceId);
      if (viewRef.current.deviceFilter === deviceId) updateView({ deviceFilter: null });
      jobState.deselectDevice(deviceId);
    }, "Failed to remove device: ");
  };

  const handleConfirmAbandon = (deviceId: string, jobId: string) =>
    runModalAction(async () => {
      await jobState.abandonJob(deviceId, jobId);
      setModal(null);
    });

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

  const notifications = useJobNotifications(devicesState, (deviceId, jobId) => {
    if (!devicesState.getDevices().some((d) => d.id === deviceId)) return;
    jobState.markBootFallbackDone();
    setModalState(null);
    // The cached job phase can lag behind the event that triggered the notification.
    updateView({
      scope: "attention",
      search: "",
      deviceFilter: viewRef.current.deviceFilter === deviceId ? deviceId : null,
    });
    handleSelectJob(deviceId, jobId);
  });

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

  // A refresh can replace the wait while its confirmation is open.
  const waitKey = `${activeDraftKey}:${activeWait?.wait.version ?? ""}`;
  if (modal?.kind === "confirm_reply" && modal.waitKey !== waitKey) setModal(null);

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
        onConfirmReply={(options, submit) => setModalState({
          kind: "confirm_reply", options, waitKey,
          submit: () => {
            setModalState(null);
            submit();
          },
        })}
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
            className={`notify-btn ${notifications.status}`}
            title={NOTIFICATION_TITLES[notifications.status]}
            aria-label="Job notifications"
            aria-pressed={notifications.on}
            disabled={notifications.disabled}
            onClick={notifications.toggle}
          >
            <BellIcon on={notifications.on} disabled={notifications.disabled} />
          </button>
          <button
            type="button"
            className={`live-pill ${livePill.className}`.trim()}
            title="Manage devices"
            onClick={() => setModalState({ kind: "manage_devices", name: "", url: "" })}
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
          activeDevices={activeDevices}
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
            jobState.reconcileSelectionForView(next);
          }}
          onToggleDeviceFilter={(devId) => {
            jobState.markBootFallbackDone();
            const nextFilter = viewRef.current.deviceFilter === devId ? null : devId;
            const next = updateView({ deviceFilter: nextFilter });
            shell.setRailOpen(false);
            if (!statsOpen) shell.setShowMobileDetail(false);
            jobState.reconcileSelectionForView(next);
          }}
        />

        <JobList
          jobs={ended ? historyJobs : openPages.rows}
          waitMap={waitMap}
          scope={view.scope}
          groupTab={view.groupTab}
          sortBy={view.sortBy}
          search={view.search}
          filteredDevice={filteredDevice}
          isHistory={ended !== null}
          pages={ended ? historyPages : openPages}
          selectedDeviceId={selection.deviceId}
          selectedJobId={selection.jobId}
          statsOpen={statsOpen && !bootError}
          onToggleStats={() => setStatsView(!statsOpen)}
          onSelectGroupTab={(nextTab: GroupTab) => {
            const next = updateView({ groupTab: nextTab });
            jobState.reconcileSelectionForView(next);
          }}
          onSelectSort={(nextSort: SortBy) => updateView({ sortBy: nextSort })}
          onSearch={(nextSearch) => updateView({ search: nextSearch })}
          onSelectJob={handleSelectJob}
        />

        {statsOpen && !bootError ? (
          <StatsPane
            devices={historyDevices}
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
            related={selection.related}
            events={selection.events}
            eventsTruncated={selection.eventsTruncated}
            nodeFilter={selection.nodeFilter}
            warningsOpen={jobState.warningsOpen}
            mobileDetailOpen={shell.showMobileDetail}
            busyAction={jobState.busyAction}
            openingDiff={jobState.openingDiffJobId !== null}
            waitDock={waitDock}
            onRetryUnlisted={jobState.handleRetryUnlisted}
            onBackToDashboard={jobState.handleBackToDashboard}
            onMobileBack={handleMobileBack}
            onToggleWarnings={jobState.toggleWarnings}
            onToggleNode={jobState.toggleNodeFilter}
            onClearNodeFilter={jobState.clearNodeFilter}
            onOpenDiff={jobState.handleOpenDiff}
            onControlAction={(action) => {
              if (action !== "abandon") void jobState.handleControlAction(action);
              else if (selectedDevice && selection.job) {
                setModalState({ kind: "abandon", deviceId: selectedDevice.id, job: selection.job });
              }
            }}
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
        onClose={() => setModalState(null)}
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
