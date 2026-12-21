import { useEffect, useRef } from "react";
import { formatAge, isPlainLeftClick, jobHash, jobTitle, shortId, SORT_LABELS } from "../format";
import type { DeviceInfo, GroupTab, JobWithDevice, SortBy } from "../view-types";
import { PhasePill, StatsIcon, WarnIcon } from "./Shared";

const SCOPE_HEADINGS: Record<string, string> = {
  attention: "Needs Attention",
  active: "All Active Jobs",
  history: "History",
};

export function JobList({
  jobs,
  waitMap,
  nowMs,
  scope,
  groupTab,
  sortBy,
  sortOpen,
  filteredDevice,
  anyTruncated,
  selectedDeviceId,
  selectedJobId,
  statsOpen,
  onToggleStats,
  onSelectGroupTab,
  onToggleSortOpen,
  onCloseSort,
  onSelectSort,
  onSelectJob,
}: {
  jobs: JobWithDevice[];
  waitMap: Map<string, number>;
  nowMs?: number;
  scope: string;
  groupTab: GroupTab;
  sortBy: SortBy;
  sortOpen: boolean;
  filteredDevice: DeviceInfo | null;
  anyTruncated: boolean;
  selectedDeviceId: string | null;
  selectedJobId: string | null;
  statsOpen: boolean;
  onToggleStats: () => void;
  onSelectGroupTab: (tab: GroupTab) => void;
  onToggleSortOpen: () => void;
  onCloseSort: () => void;
  onSelectSort: (sort: SortBy) => void;
  onSelectJob: (deviceId: string, jobId: string) => void;
}) {
  const selectRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!sortOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (selectRef.current && !selectRef.current.contains(e.target as Node)) {
        onCloseSort();
      }
    };
    document.addEventListener("click", onDocClick);
    return () => document.removeEventListener("click", onDocClick);
  }, [sortOpen, onCloseSort]);

  const isGroup = scope.startsWith("group:");
  const baseHeading = SCOPE_HEADINGS[scope] || scope.slice(6);
  const heading = filteredDevice ? `${baseHeading} · ${filteredDevice.name}` : baseHeading;

  return (
    <section className="list-pane" aria-label="Job list">
      <div className={`list-header ${isGroup ? "has-tabs" : ""}`.trim()}>
        <div className="list-heading-row">
          <div className="list-heading" title={heading}>
            {heading}
          </div>
          <button
            type="button"
            className={`text-btn stats-btn ${statsOpen ? "active" : ""}`.trim()}
            title="Statistics"
            aria-label="Statistics"
            aria-pressed={statsOpen}
            onClick={onToggleStats}
          >
            <StatsIcon />
          </button>
        </div>
        <div className="list-subcontrols">
          {isGroup && (
            <div className="seg-tabs" role="tablist">
              <button
                type="button"
                className={groupTab === "active" ? "active" : ""}
                onClick={() => onSelectGroupTab("active")}
              >
                Active
              </button>
              <button
                type="button"
                className={groupTab === "history" ? "active" : ""}
                onClick={() => onSelectGroupTab("history")}
              >
                History
              </button>
            </div>
          )}
          <div className={`custom-select ${sortOpen ? "open" : ""}`} ref={selectRef}>
            <button
              type="button"
              className="custom-select-btn"
              aria-haspopup="listbox"
              aria-expanded={sortOpen}
              onClick={(e) => {
                e.stopPropagation();
                onToggleSortOpen();
              }}
            >
              <span>{SORT_LABELS[sortBy]}</span>
              <span className="custom-select-caret">{"\u25BE"}</span>
            </button>
            <div className="custom-select-menu" role="listbox">
              {(Object.entries(SORT_LABELS) as [SortBy, string][]).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  className={`custom-select-opt ${sortBy === k ? "active" : ""}`}
                  role="option"
                  aria-selected={sortBy === k}
                  onClick={() => {
                    onSelectSort(k);
                    onCloseSort();
                  }}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
      <div className="list-scroll">
        {jobs.length === 0 ? (
          <div className="empty-list">No jobs in this view.</div>
        ) : (
          jobs.map((job) => {
            const key = `${job._device.id}:${job.job_id}`;
            const waitTs = waitMap.get(key);
            const ageIso = waitTs ? new Date(waitTs).toISOString() : job.updated_at;
            const selected =
              job._device.id === selectedDeviceId && job.job_id === selectedJobId;
            return (
              <a
                key={key}
                href={jobHash(job._device.id, job.job_id)}
                className={`row-item ${selected ? "selected" : ""}`}
                onClick={(e) => {
                  if (!isPlainLeftClick(e)) return;
                  e.preventDefault();
                  onSelectJob(job._device.id, job.job_id);
                }}
              >
                <div className="row-top">
                  <span className="row-group">{job.group}</span>
                  <span className={`row-age ${waitTs !== undefined ? "urgent" : ""}`}>
                    {formatAge(ageIso, nowMs)}
                  </span>
                </div>
                <div className="row-title">{jobTitle(job)}</div>
                <div className="row-meta">
                  <span className="row-meta-left">
                    <PhasePill phase={job.phase} />
                    {job.warning_count > 0 && (
                      <span
                        className="warn-pill"
                        title={`${job.warning_count} warning${job.warning_count === 1 ? "" : "s"}`}
                      >
                        <WarnIcon /> {job.warning_count}
                      </span>
                    )}
                  </span>
                  <span className="row-meta-right">
                    {job.workflow} · {shortId(job.job_id)}
                  </span>
                </div>
              </a>
            );
          })
        )}
        {anyTruncated && <div className="empty-list">Some device job lists were truncated.</div>}
      </div>
    </section>
  );
}
