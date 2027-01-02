import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { copyToClipboard, parseCodingStats } from "../api";
import { computeDagLayout } from "../dag";
import {
  distinctJobTitle,
  formatAge,
  formatCost,
  humanizeName,
  jobHash,
  NON_ABANDONABLE,
  PAUSABLE,
  PHASES_BY_URGENCY,
  RESUMABLE,
  shortId,
} from "../format";
import type { JobStatus, JobSummary, JobWarningEvent, Phase } from "../types";
import { type RunEvent, type DeviceInfo, type NotFoundState, readPreference, savePreference } from "../view-types";
import { DagSvg } from "./DagSvg";
import { CopyIcon, PhasePill, PrLink, WarnIcon } from "./Shared";
import { TimelineThread, WarningsPanel } from "./Timeline";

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
  related,
  events,
  eventsTruncated,
  nodeFilter,
  warningsOpen,
  mobileDetailOpen,
  busyAction,
  openingDiff,
  waitDock,
  onRetryUnlisted,
  onBackToDashboard,
  onMobileBack,
  onToggleWarnings,
  onToggleNode,
  onClearNodeFilter,
  onOpenDiff,
  onControlAction,
  onViewArtifact,
}: {
  bootError: string | null;
  notFound: NotFoundState | null;
  errorBanner: string | null;
  device: DeviceInfo | null;
  job: JobStatus | null;
  /** The parent and children of `job`. */
  related: JobSummary[];
  events: RunEvent[];
  eventsTruncated: boolean;
  nodeFilter: string | null;
  warningsOpen: boolean;
  mobileDetailOpen: boolean;
  busyAction: boolean;
  openingDiff: boolean;
  waitDock: ReactNode;
  onRetryUnlisted: () => void;
  onBackToDashboard: () => void;
  onMobileBack: () => void;
  onToggleWarnings: () => void;
  onToggleNode: (nodeName: string) => void;
  onClearNodeFilter: () => void;
  onOpenDiff: () => void;
  onControlAction: (action: "pause" | "resume" | "abandon") => void;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const [dagOpen, setDagOpen] = useState(() => readPreference("stew.dagOpen") === "1");
  const [childrenOpenFor, setChildrenOpenFor] = useState<string | null>(null);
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

  const titleText = distinctJobTitle(job);
  const checkoutPath = typeof job.target_path === "string" ? job.target_path.trim() : "";
  const checkoutName = formatCheckoutName(checkoutPath);
  const showCheckout = Boolean(checkoutName && checkoutName !== job.group);
  const parentId = job.parent_job_id;
  const parent = related.find((j) => j.job_id === parentId);
  const childJobs = related
    .filter((j) => j.parent_job_id === job.job_id)
    .sort(
      (a, b) =>
        PHASES_BY_URGENCY.indexOf(a.phase) - PHASES_BY_URGENCY.indexOf(b.phase) ||
        a.created_at.localeCompare(b.created_at) ||
        a.job_id.localeCompare(b.job_id),
    );
  const childCounts = new Map<Phase, number>();
  for (const { phase } of childJobs) childCounts.set(phase, (childCounts.get(phase) ?? 0) + 1);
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
            <span className="job-cost" title="Tracked cost for priced turns only. May include API-equivalent estimates.">{formatCost(job.cost_usd)}</span>
          )}
          {coding && <PrLink coding={coding} />}
          {parentId && (
            <a className="detail-parent" href={jobHash(device.id, parentId)} title="Open parent job">
              {"\u2191"} {parent ? distinctJobTitle(parent) : shortId(parentId)}
            </a>
          )}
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
          <span title={job.updated_at}>{formatAge(job.updated_at)}</span>
        </div>
        {childJobs.length > 0 && (
          <details
            key={job.job_id}
            className="tl-details child-jobs"
            open={childrenOpenFor === job.job_id}
            onToggle={(e) => setChildrenOpenFor(e.currentTarget.open ? job.job_id : null)}
          >
            <summary className="tl-details-summary">
              <span className="tl-group-caret" aria-hidden="true" />
              {childJobs.length} child job{childJobs.length === 1 ? "" : "s"}
              {[...childCounts].map(([phase, count]) => (
                <PhasePill key={phase} phase={phase} count={count} />
              ))}
            </summary>
            <nav aria-label="Child jobs">
              {childJobs.map((child) => (
                <a key={child.job_id} href={jobHash(device.id, child.job_id)} title={distinctJobTitle(child)}>
                  <PhasePill phase={child.phase} />
                  <span className="child-job-title">{distinctJobTitle(child)}</span>
                </a>
              ))}
            </nav>
          </details>
        )}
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
            Filtered to step: <strong>{humanizeName(nodeFilter)}</strong> <code>{nodeFilter}</code>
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

        {waitDock}
      </div>
    </section>
  );
}
