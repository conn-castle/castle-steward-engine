import { useEffect, useRef, useState } from "react";
import { formatAge, isPlainLeftClick, jobHash, jobTitle, shortId, SORT_LABELS } from "../format";
import type { DeviceInfo, GroupTab, JobWithDevice, OldestWaitMap, SortBy } from "../view-types";
import type { Pages } from "../hooks/usePages";
import { PagedList, PhasePill, SearchBox, StatsIcon, WaitPill, WarnIcon } from "./Shared";

const SCOPE_HEADINGS: Record<string, string> = {
  attention: "Needs Attention",
  active: "All Active Jobs",
  history: "History",
};

export function JobList({
  waitMap,
  scope,
  groupTab,
  sortBy,
  search,
  filteredDevice,
  isHistory,
  pages,
  selectedDeviceId,
  selectedJobId,
  statsOpen,
  onToggleStats,
  onSelectGroupTab,
  onSelectSort,
  onSearch,
  onSelectJob,
}: {
  waitMap: OldestWaitMap;
  scope: string;
  groupTab: GroupTab;
  sortBy: SortBy;
  search: string;
  filteredDevice: DeviceInfo | null;
  isHistory: boolean;
  pages: Pages<JobWithDevice>;
  selectedDeviceId: string | null;
  selectedJobId: string | null;
  statsOpen: boolean;
  onToggleStats: () => void;
  onSelectGroupTab: (tab: GroupTab) => void;
  onSelectSort: (sort: SortBy) => void;
  onSearch: (search: string) => void;
  onSelectJob: (deviceId: string, jobId: string) => void;
}) {
  const [sortOpen, setSortOpen] = useState(false);
  const selectRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!sortOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (selectRef.current && !selectRef.current.contains(e.target as Node)) {
        setSortOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSortOpen(false);
    };
    document.addEventListener("click", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [sortOpen]);

  const { rows: jobs } = pages;
  const sorts = (Object.keys(SORT_LABELS) as SortBy[]).filter((k) => !isHistory || k !== "wait_age");
  const sort = sorts.includes(sortBy) ? sortBy : "updated";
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
                setSortOpen((v) => !v);
              }}
            >
              <span>{SORT_LABELS[sort]}</span>
              <span className="custom-select-caret">{"\u25BE"}</span>
            </button>
            <div className="custom-select-menu" role="listbox">
              {sorts.map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`custom-select-opt ${sort === k ? "active" : ""}`}
                  role="option"
                  aria-selected={sort === k}
                  onClick={() => {
                    onSelectSort(k);
                    setSortOpen(false);
                  }}
                >
                  {SORT_LABELS[k]}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
      <div className="list-search">
        <SearchBox label="Search jobs" value={search} onSearch={onSearch} />
      </div>
      <PagedList className="list-scroll" pages={pages}>
        {jobs.length === 0 ? (
          !pages.loading && !pages.errors.length && (
            <div className="empty-list">
              {search.trim() ? "No jobs match this search." : "No jobs in this view."}
            </div>
          )
        ) : (
          jobs.map((job) => {
            const key = `${job._device.id}:${job.job_id}`;
            const wait = waitMap.get(key);
            const badge = job.phase === "waiting" && wait?.badge;
            const ageIso = wait ? new Date(wait.timestamp).toISOString() : job.updated_at;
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
                  <span className={`row-age ${wait ? "urgent" : ""}`}>
                    {formatAge(ageIso)}
                  </span>
                </div>
                <div className="row-title">{jobTitle(job)}</div>
                <div className="row-meta">
                  <span className="row-meta-left">
                    {badge ? <WaitPill badge={badge} /> : <PhasePill phase={job.phase} />}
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
      </PagedList>
    </section>
  );
}
