import { useEffect, useMemo, useRef } from "react";
import { parseCodingStats } from "../api";
import { computeDagLayout } from "../dag";
import {
  formatAge,
  formatCost,
  humanizeNode,
  jobTitle,
  NON_ABANDONABLE,
  PAUSABLE,
  RESUMABLE,
} from "../format";
import type {
  JobStatus,
  JobWarningEvent,
  PendingWait,
  ReplyRequest,
  RunEvent,
  WorkflowDescription,
} from "../types";
import type { DeviceInfo, WaitDraft } from "../view-types";
import { DagSvg } from "./DagSvg";
import { CopyIcon, PhasePill, PrLink, WarnIcon } from "./Shared";
import { getDetailScrollContainer, getStickyTopInset, TimelineThread, WarningsPanel } from "./Timeline";
import { WaitDock } from "./WaitDock";

export interface NotFoundState {
  jobId: string;
  deviceId: string | null;
  heading: string;
  detail: string;
  retryable: boolean;
}

function formatCheckoutName(location: string): string {
  const trimmed = location.trim();
  if (!trimmed) return "";
  const parts = trimmed.split(trimmed.startsWith("/") ? "/" : /[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || trimmed;
}

export function JobDetailPane({
  bootError,
  notFound,
  errorBanner,
  device,
  job,
  workflow,
  events,
  eventsTruncated,
  warnings,
  warningsOpen,
  dagOpen,
  nodeFilter,
  replyableWaits,
  selectedWaitId,
  activeDraft,
  nowMs,
  mobileDetailOpen = false,
  busyAction,
  openingDiff,
  submittingWait,
  dockError,
  copyStatus,
  onRetryUnlisted,
  onBackToDashboard,
  onMobileBack,
  onToggleWarnings,
  onToggleDag,
  onToggleNode,
  onClearNodeFilter,
  onOpenDiff,
  onControlAction,
  onCopyJobId,
  onViewArtifact,
  onSelectWait,
  onUpdateDraft,
  onSetDockError,
  onSubmitReply,
}: {
  bootError: string | null;
  notFound: NotFoundState | null;
  errorBanner: string | null;
  device: DeviceInfo | null;
  job: JobStatus | null;
  workflow: WorkflowDescription | undefined;
  events: RunEvent[];
  eventsTruncated: boolean;
  warnings: JobWarningEvent[];
  warningsOpen: boolean;
  dagOpen: boolean;
  nodeFilter: string | null;
  replyableWaits: PendingWait[];
  selectedWaitId: string | null;
  activeDraft: WaitDraft;
  nowMs?: number;
  mobileDetailOpen?: boolean;
  busyAction: boolean;
  openingDiff: boolean;
  submittingWait: boolean;
  dockError: string;
  copyStatus: string;
  onRetryUnlisted: () => void;
  onBackToDashboard: () => void;
  onMobileBack: () => void;
  onToggleWarnings: () => void;
  onToggleDag: () => void;
  onToggleNode: (nodeName: string) => void;
  onClearNodeFilter: () => void;
  onOpenDiff: () => void;
  onControlAction: (action: "pause" | "resume" | "abandon") => void;
  onCopyJobId: (jobId: string) => void;
  onViewArtifact: (name: string, label: string) => void;
  onSelectWait: (waitId: string) => void;
  onUpdateDraft: (waitId: string, patch: Partial<WaitDraft>) => void;
  onSetDockError: (msg: string) => void;
  onSubmitReply: (waitId: string, value: ReplyRequest["value"]) => Promise<void>;
}) {
  const dagScrollRef = useRef<HTMLDivElement>(null);
  const lastCenteredJobRef = useRef<string | null>(null);
  const dagLayout = useMemo(
    () => (workflow && job && dagOpen ? computeDagLayout(workflow, job, events, nodeFilter) : null),
    [workflow, job, events, nodeFilter, dagOpen],
  );
  const focusNodeX = dagLayout?.focusNode?.x ?? null;
  const focusNodeY = dagLayout?.focusNode?.y ?? null;

  useEffect(() => {
    const el = dagScrollRef.current;
    if (!dagOpen || !job) {
      lastCenteredJobRef.current = null;
      return;
    }
    if (!el || focusNodeX === null || focusNodeY === null) return;
    if (lastCenteredJobRef.current === job.job_id) return;
    lastCenteredJobRef.current = job.job_id;
    el.scrollLeft = Math.max(0, focusNodeX - el.clientWidth / 2);
    el.scrollTop = Math.max(0, focusNodeY - el.clientHeight / 2);
  }, [dagOpen, job, focusNodeX, focusNodeY]);

  if (bootError) {
    return (
      <section className="detail-pane" aria-label="Job detail">
        <div className="error-banner">Failed to connect to Steward Engine: {bootError}</div>
      </section>
    );
  }

  if (notFound) {
    return (
      <section className="detail-pane" aria-label="Job detail">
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
              <button type="button" className="primary" onClick={onRetryUnlisted}>
                Retry
              </button>
            )}
            <button type="button" className="secondary" onClick={onBackToDashboard}>
              Back to dashboard
            </button>
          </div>
        </div>
      </section>
    );
  }

  if (!device || !job) {
    return (
      <section className="detail-pane" aria-label="Job detail">
        {errorBanner && (
          <div className="error-banner" role="alert">
            {errorBanner}
          </div>
        )}
        <div className="empty-detail">
          Select a job to inspect its graph, live event thread, and open waits.
        </div>
      </section>
    );
  }

  const titleText = jobTitle(job);
  const checkoutPath = typeof job.target_path === "string" ? job.target_path.trim() : "";
  const checkoutName = formatCheckoutName(checkoutPath);
  const showCheckout = Boolean(checkoutName && checkoutName !== job.group);
  const coding = parseCodingStats(job.workflow_stats);
  const copyLabel = `Copy job ID: ${job.job_id}`;
  const warnCount = warnings.length;
  const devDotClass =
    device.status === "live" ? "live" : device.status === "offline" ? "offline" : "reconnecting";
  const jobError = job.last_error || null;
  const transientError = errorBanner && errorBanner !== jobError ? errorBanner : null;

  return (
    <section className="detail-pane" aria-label="Job detail">
      <div className="detail-header">
        <div className="detail-header-main">
          <div className="detail-heading">
            <button type="button" className="text-btn mobile-back" onClick={onMobileBack}>
              {"\u2190"} Jobs
            </button>
            <h2 className="detail-title" title={titleText}>
              {titleText}
            </h2>
          </div>
          <div className="detail-actions">
            {replyableWaits.length > 0 && (
              <button
                type="button"
                className="text-btn reply-jump-btn"
                onClick={() => {
                  const dock = document.getElementById("wait-dock");
                  if (dock) {
                    const scroller = getDetailScrollContainer(dock);
                    const visibleHeight = scroller.clientHeight - getStickyTopInset(scroller);
                    const block =
                      visibleHeight > 0 && dock.offsetHeight > visibleHeight
                        ? "start"
                        : "end";
                    dock.scrollIntoView({ behavior: "smooth", block });
                    dock.focus({ preventScroll: true });
                  }
                }}
              >
                Reply {"\u2193"}
              </button>
            )}
            {workflow && (
              <button
                type="button"
                className={`text-btn ${dagOpen ? "active" : ""}`}
                onClick={onToggleDag}
              >
                DAG
              </button>
            )}
            {job.diff && (
              <button
                type="button"
                className="text-btn"
                title={job.diff.label || "Open view-only diff in a new tab"}
                disabled={openingDiff}
                onClick={onOpenDiff}
              >
                {openingDiff ? "Opening\u2026" : "Diff"}
              </button>
            )}
            {PAUSABLE.has(job.phase) && (
              <button
                type="button"
                className="text-btn"
                disabled={busyAction}
                onClick={() => onControlAction("pause")}
              >
                Pause
              </button>
            )}
            {RESUMABLE.has(job.phase) && (
              <button
                type="button"
                className="text-btn"
                disabled={busyAction}
                onClick={() => onControlAction("resume")}
              >
                {job.phase === "failed" ? "Retry" : "Resume"}
              </button>
            )}
            {!NON_ABANDONABLE.has(job.phase) && (
              <button
                type="button"
                className="text-btn danger"
                disabled={busyAction}
                onClick={() => onControlAction("abandon")}
              >
                Abandon
              </button>
            )}
            <button
              type="button"
              className="text-btn copy-id-btn"
              aria-label={copyLabel}
              title={copyLabel}
              onClick={() => onCopyJobId(job.job_id)}
            >
              <CopyIcon />
            </button>
          </div>
        </div>
        <div className="detail-meta">
          <PhasePill phase={job.phase} />
          {job.cost_usd != null && (
            <span className="job-cost" title="Tracked cost for priced turns only. May include API-equivalent estimates.">{formatCost(job.cost_usd)}</span>
          )}
          {coding && <PrLink coding={coding} />}
          <span title={`Workflow: ${job.workflow}`}>{job.group}</span>
          <span className="device-tag" title={`Running on ${device.name} (${device.status})`}>
            <span className={`dev-dot ${devDotClass}`} />
            {device.name}
          </span>
          {showCheckout && (
            <span className="detail-checkout" title={checkoutPath}>
              {checkoutName}
            </span>
          )}
          {warnCount > 0 && (
            <button
              type="button"
              className="warn-chip"
              title="Toggle non-fatal warnings"
              onClick={onToggleWarnings}
            >
              <WarnIcon /> {warnCount} warning{warnCount === 1 ? "" : "s"}
            </button>
          )}
          <span title={job.updated_at}>{formatAge(job.updated_at, nowMs)}</span>
        </div>
        <div className="copy-id-status" role="status">
          {copyStatus}
        </div>
      </div>

      {workflow && dagOpen && dagLayout && (
        <div className="dag-panel">
          <div className="dag-bar">
            <span className="dag-caption">Workflow graph · click node to filter</span>
            <div className="dag-legend">
              <span>
                <span className="phase-dot" style={{ background: "var(--ok)" }} />
                Done
              </span>
              <span>
                <span className="phase-dot" style={{ background: "var(--running)" }} />
                Active
              </span>
              <span>
                <span className="phase-dot" style={{ background: "var(--wait)" }} />
                Waiting
              </span>
              <span>
                <span className="phase-dot" style={{ background: "var(--danger)" }} />
                Failed
              </span>
              <span>
                <span className="phase-dot dag-dot-cancelled" />
                Cancelled
              </span>
            </div>
          </div>
          <div className="dag-scroll" ref={dagScrollRef}>
            <DagSvg layout={dagLayout} onToggleNode={onToggleNode} />
          </div>
        </div>
      )}

      {nodeFilter && (
        <div className="filter-banner">
          <span>
            Filtered to step: <strong>{humanizeNode(nodeFilter)}</strong> <code>{nodeFilter}</code>
          </span>
          <button type="button" className="text-btn" onClick={onClearNodeFilter}>
            Show All
          </button>
        </div>
      )}

      {transientError && (
        <div className="error-banner" role="alert">
          {transientError}
        </div>
      )}
      {jobError && (
        <div className="error-banner" role="alert">
          {jobError}
        </div>
      )}

      <WarningsPanel warnings={warnings} open={warningsOpen} onToggle={onToggleWarnings} />

      <div className="detail-scroll">
        <TimelineThread
          events={events}
          job={job}
          nodeFilter={nodeFilter}
          eventsTruncated={eventsTruncated}
          mobileDetailOpen={mobileDetailOpen}
          onViewArtifact={onViewArtifact}
        />

        <WaitDock
          device={device}
          job={job}
          events={events}
          waits={replyableWaits}
          selectedWaitId={selectedWaitId}
          draft={activeDraft}
          nowMs={nowMs}
          submittingWait={submittingWait}
          dockError={dockError}
          onSelectWait={onSelectWait}
          onUpdateDraft={onUpdateDraft}
          onSetDockError={onSetDockError}
          onSubmitReply={onSubmitReply}
          onViewArtifact={onViewArtifact}
        />
      </div>
    </section>
  );
}
