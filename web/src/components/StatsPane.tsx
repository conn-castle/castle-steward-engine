import { memo, type MouseEvent, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type CodingWorkflowStats,
  fetchStats,
  fetchStatsSummary,
  fetchUnfinishedDetails,
  fetchUnfinishedStats,
  parseCodingStats,
  RETROSPECTIVE,
} from "../api";
import {
  formatCost,
  formatDiffStats,
  formatSeconds,
  isPlainLeftClick,
  jobHash,
  jobTitle,
  plural,
  shortId,
  STATS_STATUS_LABELS,
  type StatsStatus,
  statsStatus,
} from "../format";
import { matchesSearch } from "../hooks/useDevices";
import { compareBy, loadErrors, type PageSource, useDebounced, usePages } from "../hooks/usePages";
import type { JobStats, StatsSummary, UnfinishedStats } from "../types";
import type { DeviceInfo, StatsOrder } from "../view-types";
import { PagedList, PrLink, SearchBox, WarnIcon } from "./Shared";

const WINDOW_HOURS = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30, All: null } as const;
type WindowKey = keyof typeof WINDOW_HOURS;
const STATUS_ORDER = Object.keys(STATS_STATUS_LABELS) as StatsStatus[];
// Only built-in coding workflows promise coding stats even when the payload is malformed.
const BUILTIN_CODING = new Set(["code", "ship", "code-and-ship", "single-agent-code"]);
const DASH = "—";

const sum = (values: number[]) => values.reduce((total, n) => total + n, 0);
const mean = (values: number[]) => sum(values) / values.length;

function retrospective(job: JobStats) {
  const ratings = job.evaluations
    .filter((e) => e.kind === RETROSPECTIVE && Object.keys(e.scores).length > 0)
    .map((e) => ({ ...e, average: mean(Object.values(e.scores)) }));
  return ratings.length ? { ratings, average: mean(ratings.map((r) => r.average)) } : null;
}

/** The server's totals count this same flag, whatever else the workflow reports. */
const MERGED = "pr_merged";

const jobStatus = (job: UnfinishedStats) => statsStatus(job.phase, job.flags.includes(MERGED));

/** A full row, with the values that an ended job's row leaves to be derived. */
type ListedStats = JobStats & UnfinishedStats;

const listEnded = (job: JobStats): ListedStats => ({
  ...job,
  rating: retrospective(job)?.average ?? null,
  flags: job.workflow_stats?.[MERGED] === true ? [MERGED] : [],
});

const SORT_VALUES: Record<StatsOrder["sort"], (job: UnfinishedStats) => number | string | null> = {
  created: (job) => job.created_at,
  cost: (job) => job.cost_usd,
  engine_time: (job) => job.engine_seconds,
  human_wait: (job) => job.human_wait_seconds,
  rating: (job) => job.rating,
};

function Retrospective({ retro }: { retro: ReturnType<typeof retrospective> }) {
  if (!retro) return DASH;
  return (
    <details
      className="stat-retro"
      onClick={(e) => e.stopPropagation()}
      onToggle={({ currentTarget }) => {
        if (currentTarget.open) currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
      }}
    >
      <summary>
        {retro.average.toFixed(1)}
        {retro.ratings.length === 1 && <span className="stat-esc"> · 1/2 raters</span>}
      </summary>
      {retro.ratings.map((rating) => (
        <div key={rating.rater} className="retro-rating">
          <strong>{rating.model} · {rating.average.toFixed(1)}</strong>
          <div>{rating.rater}</div>
          {Object.entries(rating.scores).map(([axis, score]) => (
            <Kv key={axis} k={axis.replaceAll("_", " ")}>{score}</Kv>
          ))}
          <p>{rating.summary}</p>
        </div>
      ))}
    </details>
  );
}

const formatDispositions = (c: { fixed: number; deferred: number; disagreed: number }) =>
  `${c.fixed} fix · ${c.deferred} def · ${c.disagreed} dis`;

function Kv({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div className="stat-kv">
      <span className="stat-k">{k}</span>
      <span>{children}</span>
    </div>
  );
}

function CodingCells({ coding }: { coding: CodingWorkflowStats | null }) {
  if (!coding) return [0, 1, 2, 3].map((i) => <td key={i}>{DASH}</td>);
  const { stage1_findings: f, pr_comments: c } = coding;
  const hasPr =
    coding.pr_number !== null ||
    coding.pr_url !== null ||
    coding.pr_merged ||
    coding.stage3_fix_rounds > 0 ||
    c.total > 0;
  return (
    <>
      <td>
        <Kv k="Level">{coding.difficulty ?? DASH}</Kv>
        <Kv k="Coder">{coding.coder_model ?? DASH}</Kv>
        <Kv k="Simp">{coding.simplifier_model ?? DASH}</Kv>
      </td>
      <td>
        <div>{plural(coding.stage1_review_rounds, "round")}</div>
        <div title="Findings: blocking / non-blocking">
          {f.blocking} blk / {f.non_blocking} non-blk
        </div>
        <div title="Blocking findings: fixed · deferred · disagreed">{formatDispositions(f)}</div>
      </td>
      <td>
        {hasPr ? (
          <>
            <div>{plural(coding.stage3_fix_rounds, "fix round")}</div>
            <div title="PR comments: fixed · deferred · disagreed · open">
              {c.total === 0 ? "no comments" : `${formatDispositions(c)} · ${c.open} open`}
            </div>
          </>
        ) : (
          DASH
        )}
      </td>
      <td>
        <Kv k="Pre">{formatDiffStats(coding.pre_simplify_diff)}</Kv>
        <Kv k="Post">{formatDiffStats(coding.post_simplify_diff)}</Kv>
        <Kv k="Final">{formatDiffStats(coding.final_diff)}</Kv>
        <Kv k="Commits">{coding.commit_count ?? DASH}</Kv>
      </td>
    </>
  );
}

function jobLink(
  deviceId: string,
  jobId: string,
  title: string,
  onSelectJob: (deviceId: string, jobId: string) => void,
) {
  return {
    href: jobHash(deviceId, jobId),
    title,
    onClick(e: MouseEvent<HTMLAnchorElement>) {
      e.stopPropagation();
      if (!isPlainLeftClick(e)) return;
      e.preventDefault();
      onSelectJob(deviceId, jobId);
    },
  };
}

/** Memoized because the dashboard renders on every live event, and these rows are expensive. */
const StatsTable = memo(function StatsTable({
  rows,
  showGroup,
  order,
  onSort,
  onSelectJob,
}: {
  rows: (ListedStats & { _device: DeviceInfo })[];
  showGroup: boolean;
  order: StatsOrder;
  onSort: (sort: StatsOrder["sort"]) => void;
  onSelectJob: (deviceId: string, jobId: string) => void;
}) {
  function header(sorts: [StatsOrder["sort"], string][], label?: string) {
    const direction = order.descending ? "descending" : "ascending";
    return (
      <th aria-sort={sorts.some(([sort]) => sort === order.sort) ? direction : undefined}>
        {label && <span>{label}</span>}
        {sorts.map(([sort, name]) => (
          <button
            key={sort}
            type="button"
            className={`sort-btn ${sort === order.sort ? "active" : ""}`.trim()}
            aria-label={`Sort by ${name.toLowerCase()}`}
            onClick={() => onSort(sort)}
          >
            {name}
            <span aria-hidden="true">{sort !== order.sort ? "↕" : order.descending ? "↓" : "↑"}</span>
          </button>
        ))}
      </th>
    );
  }

  return (
    <table className="stats-table">
      <thead>
        <tr>
          <th aria-label="Status" />
          {header([["created", "Created"]], "Job")}
          {header([["engine_time", "Engine time"], ["human_wait", "Human wait"]])}
          {header([["cost", "Cost"]])}
          {header([["rating", "Retrospective"]])}
          <th>Difficulty &amp; Models</th>
          <th>S1 Review</th>
          <th>S3 PR</th>
          <th>Diffs &amp; Commits</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((job) => {
          const deviceId = job._device.id;
          const coding = parseCodingStats(job.workflow_stats);
          const status = jobStatus(job);
          return (
            <tr
              key={`${deviceId}:${job.job_id}`}
              onClick={() => onSelectJob(deviceId, job.job_id)}
            >
              <td>
                <span
                  className={`stat-dot ${status}`}
                  role="img"
                  title={STATS_STATUS_LABELS[status]}
                  aria-label={STATS_STATUS_LABELS[status]}
                />
              </td>
              <td className="stat-job">
                <a
                  className="stat-title"
                  {...jobLink(deviceId, job.job_id, jobTitle(job), onSelectJob)}
                >
                  <span>{jobTitle(job)}</span>
                </a>
                <div className="stat-meta">
                  <span>{job.workflow}</span>
                  <span>{shortId(job.job_id)}</span>
                  {showGroup && <span>{job.group}</span>}
                  {coding && <PrLink coding={coding} />}
                  {job.is_triage_follow_up && job.parent_job_id && (
                    <a
                      className="stat-triage"
                      {...jobLink(deviceId, job.parent_job_id,
                        `Created by post-merge triage · Open parent ${shortId(job.parent_job_id)}`, onSelectJob)}
                    >
                      ↑ Parent
                    </a>
                  )}
                  {job.triage_follow_up_ids.map((id, i, ids) => (
                    <a
                      key={id}
                      className="stat-triage"
                      {...jobLink(deviceId, id, `Open post-merge triage follow-up ${shortId(id)}`, onSelectJob)}
                    >
                      ↓ Follow-up{ids.length > 1 && ` ${i + 1}`}
                    </a>
                  ))}
                  {BUILTIN_CODING.has(job.workflow) && job.workflow_stats !== null && coding === null && (
                    <span
                      className="warn-pill"
                      title="This job's workflow statistics are not in the coding format this table understands."
                    >
                      <WarnIcon /> Unrecognized stats
                    </span>
                  )}
                </div>
              </td>
              <td>
                <Kv k="Engine">{formatSeconds(job.engine_seconds)}</Kv>
                <Kv k="Human">{formatSeconds(job.human_wait_seconds)}</Kv>
                <Kv k="Waits">
                  {job.planned_wait_count} planned
                  {job.escalation_wait_count > 0 && (
                    <span className="stat-esc"> · {job.escalation_wait_count} esc</span>
                  )}
                </Kv>
              </td>
              <td>{formatCost(job.cost_usd)}</td>
              <td><Retrospective retro={retrospective(job)} /></td>
              <CodingCells coding={coding} />
            </tr>
          );
        })}
      </tbody>
    </table>
  );
});

/** Add the ended jobs' totals from each device to the unfinished jobs listed here. */
function totalStats(summaries: StatsSummary[], unfinished: UnfinishedStats[]) {
  const statuses = new Map<StatsStatus, number>();
  const count = (status: StatsStatus, jobs: number) =>
    statuses.set(status, (statuses.get(status) ?? 0) + jobs);
  for (const { phase, jobs, flags } of summaries.flatMap((s) => s.phases)) {
    const merged = flags[MERGED] ?? 0;
    count(statsStatus(phase, true), merged);
    count(statsStatus(phase, false), jobs - merged);
  }
  for (const job of unfinished) count(jobStatus(job), 1);
  const all = [...summaries, ...unfinished];
  const costs = all.flatMap((s) => s.cost_usd ?? []);
  const retros = [
    ...summaries.flatMap((s) => s.evaluations).filter((e) => e.kind === RETROSPECTIVE),
    ...unfinished.flatMap(({ rating }) => (rating === null ? [] : { average: rating, jobs: 1 })),
  ];
  const rated = sum(retros.map((e) => e.jobs));
  const retro = sum(retros.map((e) => e.average * e.jobs)) / rated;
  const tiles = [
    ["Jobs", String(sum([...statuses.values()]))],
    ["Cost", formatCost(costs.length ? sum(costs) : null)],
    ["Avg Retro", rated ? `${retro.toFixed(1)} (N=${rated})` : DASH],
    ["Engine time", formatSeconds(sum(all.map((s) => s.engine_seconds)))],
    ["Human wait", formatSeconds(sum(all.map((s) => s.human_wait_seconds)))],
  ] as const;
  return { statuses, tiles };
}

/** Live refreshes replace device objects. Only repeat the requests when their key changes. */
function useStatsRequests<T, R>(
  key: string | null,
  requests: { device: DeviceInfo; load: (signal: AbortSignal) => Promise<T> }[],
  combine: (values: T[]) => R,
) {
  const [result, setResult] = useState<{ key: string; data: R; errors: string[] } | null>(null);
  useEffect(() => {
    if (key === null) return;
    const controller = new AbortController();
    void Promise.allSettled(requests.map((r) => r.load(controller.signal))).then((results) => {
      if (controller.signal.aborted) return;
      setResult({
        key,
        data: combine(results.flatMap((r) => r.status === "fulfilled" ? [r.value] : [])),
        errors: loadErrors(results, requests),
      });
    });
    return () => controller.abort();
  }, [key]);
  return { data: result?.data, errors: result?.errors ?? [], loading: result?.key !== key };
}

export function StatsPane({
  devices,
  group,
  onSelectJob,
  onMobileBack,
}: {
  /** The online devices to query. */
  devices: DeviceInfo[];
  group: string | null;
  onSelectJob: (deviceId: string, jobId: string) => void;
  onMobileBack: () => void;
}) {
  const [windowKey, setWindowKey] = useState<WindowKey>("All");
  const [order, setOrder] = useState<StatsOrder>({ sort: "created", descending: true });
  const [searchText, setSearchText] = useState("");
  const search = useDebounced(searchText).trim() || null;
  const deviceIds = devices.map((d) => d.id).join();
  // A new group or device set loads everything again, so the window must end now again too.
  const since = useMemo(() => {
    const hours = WINDOW_HOURS[windowKey];
    return hours === null ? null : new Date(Date.now() - hours * 3_600_000).toISOString();
  }, [windowKey, group, deviceIds]);
  const onSelectRef = useRef(onSelectJob);
  onSelectRef.current = onSelectJob;
  const selectJob = useCallback(
    (deviceId: string, jobId: string) => onSelectRef.current(deviceId, jobId),
    [],
  );
  const sortBy = useCallback(
    (sort: StatsOrder["sort"]) =>
      setOrder((prev) => ({ sort, descending: prev.sort !== sort || !prev.descending })),
    [],
  );

  // Freeze unfinished values once per device so jobs changing mid-list cannot shift later pages.
  const scope = JSON.stringify([group, since, deviceIds]);
  const unfinished = useStatsRequests(
    scope,
    devices.map((device) => ({
      device,
      load: async (signal) => {
        const { jobs, as_of } = await fetchUnfinishedStats(device.baseUrl, { group, since }, signal);
        return { device, jobs, asOf: as_of };
      },
    })),
    (lists) => lists,
  );
  const compare = useMemo(() => compareBy(SORT_VALUES[order.sort], order.descending), [order]);
  const lists = useMemo(() => {
    if (unfinished.loading || !unfinished.data) return [];
    return unfinished.data.map(({ jobs, ...list }) => ({
      ...list,
      jobs: jobs.filter((job) => matchesSearch(job, search ?? "")).sort(compare),
    }));
  }, [unfinished.loading, unfinished.data, search, compare]);
  const snapshot = unfinished.loading ? null : JSON.stringify([scope, lists.map((list) => list.asOf)]);
  const filters = { group, since, search };
  const pages = usePages({
    sources: lists.flatMap(({ device, asOf, jobs }): PageSource<ListedStats>[] => [
      {
        device,
        fetchPage: async ({ offset, limit, signal }) => {
          const listed = jobs.slice(offset, offset + limit);
          const rows = await fetchUnfinishedDetails(device.baseUrl, listed, asOf, signal);
          return { rows, total: jobs.length, asOf };
        },
      },
      {
        device,
        fetchPage: async (page) => {
          const ended = await fetchStats(device.baseUrl, { ended: true, ...filters, ...order }, { ...page, asOf });
          return { ...ended, rows: ended.rows.map(listEnded) };
        },
      },
    ]),
    scope: snapshot,
    query: { search, order },
    compare,
  });
  const totals = useStatsRequests(
    snapshot && JSON.stringify([snapshot, search]),
    lists.map(({ device, asOf, jobs }) => ({
      device,
      load: async (signal) => ({ jobs, summary: await fetchStatsSummary(device.baseUrl, filters, asOf, signal) }),
    })),
    (loaded) =>
      loaded.length ? totalStats(loaded.map((d) => d.summary), loaded.flatMap((d) => d.jobs)) : null,
  );
  const shown = totals.data;
  const loading = unfinished.loading || pages.loading;
  const errors = [...new Set([...unfinished.errors, ...pages.errors, ...totals.errors])];

  return (
    <section className="detail-pane" aria-label="Statistics">
      <div className="detail-header">
        <div className="detail-header-main">
          <div className="detail-heading">
            <button type="button" className="text-btn mobile-back" onClick={onMobileBack}>
              {"←"} Jobs
            </button>
            <h2 className="detail-title">Statistics</h2>
          </div>
          <div className="detail-actions">
            <div className="seg" role="group" aria-label="Time window">
              {(Object.keys(WINDOW_HOURS) as WindowKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  className={windowKey === key ? "active" : ""}
                  aria-pressed={windowKey === key}
                  onClick={() => setWindowKey(key)}
                >
                  {key}
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="detail-meta">
          <span>{group ?? "All groups"}</span>
          <span>·</span>
          <span>{devices.length === 1 ? devices[0].name : plural(devices.length, "device")}</span>
        </div>
      </div>
      <div className="list-search">
        <SearchBox label="Search statistics" value={searchText} onSearch={setSearchText} />
      </div>
      {devices.length === 0 ? (
        <div className="empty-detail">No online devices to load statistics from.</div>
      ) : (
        <>
          {!shown && totals.loading && <div className="stats-summary">Adding up totals…</div>}
          {shown && (
            <div className="stats-summary" aria-busy={totals.loading}>
              {shown.tiles.map(([label, value]) => (
                <div key={label} className="stat-tile">
                  <span className="stat-k">{label}</span>
                  <span className="stat-tile-value">{value}</span>
                </div>
              ))}
              <div className="stats-breakdown">
                {STATUS_ORDER.map((status) => (
                  <span key={status} className="stats-count">
                    <span className={`stat-dot ${status}`} aria-hidden="true" />
                    {STATS_STATUS_LABELS[status]}
                    <b>{shown.statuses.get(status) ?? 0}</b>
                  </span>
                ))}
              </div>
            </div>
          )}
          <PagedList className="stats-scroll" pages={{ ...pages, loading, errors }}>
            {pages.rows.length > 0 ? (
              <StatsTable
                rows={pages.rows}
                showGroup={group === null}
                order={order}
                onSort={sortBy}
                onSelectJob={selectJob}
              />
            ) : loading ? (
              <div className="empty-detail">Loading statistics…</div>
            ) : (
              errors.length === 0 && (
                <div className="empty-detail">No jobs match this scope, time window and search.</div>
              )
            )}
          </PagedList>
        </>
      )}
    </section>
  );
}
