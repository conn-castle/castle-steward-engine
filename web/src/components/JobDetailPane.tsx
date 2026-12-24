import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { copyToClipboard, parseCodingStats } from "../api";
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
import type { JobStatus, JobWarningEvent, RunEvent } from "../types";
import {
  type DeviceInfo,
  type NotFoundState,
  readPreference,
  savePreference,
} from "../view-types";
import { DagSvg } from "./DagSvg";
import { CopyIcon, PhasePill, PrLink, WarnIcon } from "./Shared";
import { TimelineThread, WarningsPanel } from "./Timeline";

export type { NotFoundState };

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
  events,
  eventsTruncated,
  mobileDetailOpen,
  busyAction,
  openingDiff,
  waitDock,
  onRetryUnlisted,
  onBackToDashboard,
  onMobileBack,
  onOpenDiff,
  onControlAction,
  onViewArtifact,
}: {
  bootError: string | null;
  notFound: NotFoundState | null;
  errorBanner: string | null;
  device: DeviceInfo | null;
  job: JobStatus | null;
  events: RunEvent[];
  eventsTruncated: boolean;
  mobileDetailOpen: boolean;
  busyAction: boolean;
  openingDiff: boolean;
  waitDock: ReactNode;
  onRetryUnlisted: () => void;
  onBackToDashboard: () => void;
  onMobileBack: () => void;
  onOpenDiff: () => void;
  onControlAction: (action: "pause" | "resume" | "abandon") => void;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const [dagOpen, setDagOpen] = useState(() => readPreference("stew.dagOpen") === "1");
  const [warningsOpen, setWarningsOpen] = useState(false);
  const [nodeFilterState, setNodeFilterState] = useState<{
    jobKey: string;
    node: string;
  } | null>(null);
  const [copyFeedback, setCopyFeedback] = useState<{ jobId: string; message: string } | null>(null);

  const dagScrollRef = useRef<HTMLDivElement>(null);
  const lastCenteredJobRef = useRef<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    savePreference("stew.dagOpen", dagOpen ? "1" : "0");
  }, [dagOpen]);

  useEffect(
    () => () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    },
    [],
  );

  const jobKey = device && job ? `${device.id}:${job.job_id}` : "";
  const nodeFilter = nodeFilterState?.jobKey === jobKey ? nodeFilterState.node : null;
  const workflow = device && job ? device.workflowMap.get(job.workflow) : undefined;
  const warnings = useMemo(
    () => events.filter((ev): ev is JobWarningEvent => ev.type === "job_warning"),
    [events],
  );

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

  const handleToggleNode = (nodeName: string) => {
    if (!jobKey) return;
    setNodeFilterState((prev) =>
      prev?.jobKey === jobKey && prev.node === nodeName ? null : { jobKey, node: nodeName },
    );
  };

  const handleCopyJobId = (id: string) => {
    const showFeedback = (message: string) => {
      setCopyFeedback({ jobId: id, message });
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        setCopyFeedback((curr) => (curr?.jobId === id ? null : curr));
      }, 1400);
    };
    void copyToClipboard(id)
      .then(() => showFeedback("Copied job ID"))
      .catch(() => showFeedback("Copy failed"));
  };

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
  const copyStatus = copyFeedback?.jobId === job.job_id ? copyFeedback.message : "";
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
            {waitDock && (
              <button
                type="button"
                className="text-btn reply-jump-btn"
                onClick={() => {
                  const dock = document.getElementById("wait-dock");
                  if (dock) {
                    dock.scrollIntoView({ behavior: "smooth", block: "start" });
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
                onClick={() => setDagOpen((v) => !v)}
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
              onClick={() => handleCopyJobId(job.job_id)}
            >
              <CopyIcon />
            </button>
          </div>
        </div>
        <div className="detail-meta">
          <PhasePill phase={job.phase} />
          {job.cost_usd != null && (
            <span
              className="job-cost"
              title="Tracked cost for priced turns only. May include API-equivalent estimates."
            >
              {formatCost(job.cost_usd)}
            </span>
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
              onClick={() => setWarningsOpen((v) => !v)}
            >
              <WarnIcon /> {warnCount} warning{warnCount === 1 ? "" : "s"}
            </button>
          )}
          <span title={job.updated_at}>{formatAge(job.updated_at)}</span>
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
            <DagSvg layout={dagLayout} onToggleNode={handleToggleNode} />
          </div>
        </div>
      )}

      {nodeFilter && (
        <div className="filter-banner">
          <span>
            Filtered to step: <strong>{humanizeNode(nodeFilter)}</strong> <code>{nodeFilter}</code>
          </span>
          <button
            type="button"
            className="text-btn"
            onClick={() => setNodeFilterState(null)}
          >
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

      <WarningsPanel
        warnings={warnings}
        open={warningsOpen}
        onToggle={() => setWarningsOpen((v) => !v)}
      />

      <div className="detail-scroll">
        <TimelineThread
          events={events}
          job={job}
          nodeFilter={nodeFilter}
          eventsTruncated={eventsTruncated}
          mobileDetailOpen={mobileDetailOpen}
          onViewArtifact={onViewArtifact}
        />

        {waitDock}
      </div>
    </section>
  );
}
