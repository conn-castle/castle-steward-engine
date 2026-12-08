import { useEffect, useRef } from "react";
import { formatAge, jobTitle, shortId, SORT_LABELS } from "../format";
import type { DeviceInfo, GroupTab, JobWithDevice, SortBy } from "../types";
import { PhasePill } from "./Shared";

const SCOPE_HEADINGS: Record<string, string> = {
  waiting: "Waiting on You",
  active: "All Active Jobs",
  history: "History",
};

export function JobList({
  jobs,
  waitMap,
  scope,
  groupTab,
  sortBy,
  sortOpen,
  filteredDevice,
  anyTruncated,
  selectedDeviceId,
  selectedJobId,
  onSelectGroupTab,
  onToggleSortOpen,
  onCloseSort,
  onSelectSort,
  onSelectJob,
}: {
  jobs: JobWithDevice[];
  waitMap: Map<string, number>;
  scope: string;
  groupTab: GroupTab;
  sortBy: SortBy;
  sortOpen: boolean;
  filteredDevice: DeviceInfo | null;
  anyTruncated: boolean;
  selectedDeviceId: string | null;
  selectedJobId: string | null;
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
    <section className="list-pane" id="listPane" aria-label="Job list">
      <div className="list-header">
        <div className="list-heading" title={heading}>
          {heading}
        </div>
        <div className="list-subcontrols">
          {isGroup && (
            <div className="seg-tabs" role="tablist">
              <button
                type="button"
                className={groupTab === "active" ? "active" : ""}
                data-group-tab="active"
                onClick={() => onSelectGroupTab("active")}
              >
                Active
              </button>
              <button
                type="button"
                className={groupTab === "history" ? "active" : ""}
                data-group-tab="history"
                onClick={() => onSelectGroupTab("history")}
              >
                History
              </button>
            </div>
          )}
          <div className={`custom-select ${sortOpen ? "open" : ""}`} id="sortSelect" ref={selectRef}>
            <button
              type="button"
              className="custom-select-btn"
              id="sortSelectBtn"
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
                  data-sort={k}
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
              <button
                key={key}
                type="button"
                className={`row-item ${selected ? "selected" : ""}`}
                data-job-id={job.job_id}
                data-job-device={job._device.id}
                onClick={() => onSelectJob(job._device.id, job.job_id)}
              >
                <div className="row-top">
                  <span className="row-group">{job.group}</span>
                  <span className={`row-age ${waitTs !== undefined ? "urgent" : ""}`}>
                    {formatAge(ageIso)}
                  </span>
                </div>
                <div className="row-title">{jobTitle(job)}</div>
                <div className="row-meta">
                  <PhasePill phase={job.phase} />
                  {job.warning_count > 0 && (
                    <span
                      className="warn-pill"
                      title={`${job.warning_count} warning${job.warning_count === 1 ? "" : "s"}`}
                    >
                      {"\u26A0"} {job.warning_count}
                    </span>
                  )}
                  <span>
                    {job.workflow} · {shortId(job.job_id)}
                  </span>
                </div>
              </button>
            );
          })
        )}
        {anyTruncated && <div className="empty-list">Some device job lists were truncated.</div>}
      </div>
    </section>
  );
}
