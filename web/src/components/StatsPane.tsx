import { memo, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type CodingWorkflowStats,
  fetchStats,
  fetchStatsSummary,
  parseCodingStats,
  RETROSPECTIVE,
  type StatsScope,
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
import { compareBy, loadErrors, useDebounced, usePages } from "../hooks/usePages";
import type { JobStats, StatsSummary } from "../types";
import type { DeviceInfo, StatsOrder } from "../view-types";
import { PagedList, PrLink, SearchBox, WarnIcon } from "./Shared";

const WINDOW_HOURS = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30, All: null } as const;
type WindowKey = keyof typeof WINDOW_HOURS;
const STATUS_ORDER = Object.keys(STATS_STATUS_LABELS) as StatsStatus[];
// Only built-in coding workflows promise coding stats even when the payload is malformed.
const BUILTIN_CODING = new Set(["code", "ship", "code-and-ship", "single-agent-code"]);
const DASH = "—";

interface StatsRow {
  deviceId: string;
  job: JobStats;
  coding: CodingWorkflowStats | null;
  status: StatsStatus;
  retro: ReturnType<typeof retrospective>;
}

const sum = (values: number[]) => values.reduce((total, n) => total + n, 0);
const mean = (values: number[]) => sum(values) / values.length;

function retrospective(job: JobStats) {
  const ratings = job.evaluations
    .filter((e) => e.kind === RETROSPECTIVE && Object.keys(e.scores).length > 0)
    .map((e) => ({ ...e, average: mean(Object.values(e.scores)) }));
  return ratings.length ? { ratings, average: mean(ratings.map((r) => r.average)) } : null;
}

const SORT_VALUES: Record<StatsOrder["sort"], (job: JobStats) => number | string | null> = {
  created: (job) => job.created_at,
  cost: (job) => job.cost_usd,
  engine_time: (job) => job.engine_seconds,
  human_wait: (job) => job.human_wait_seconds,
  rating: (job) => retrospective(job)?.average ?? null,
};

/** A column header that sorts the whole list on the server. */
function SortHeader({
  label,
  sorts,
  order,
  onSort,
}: {
  label?: string;
  sorts: [StatsOrder["sort"], string][];
  order: StatsOrder;
  onSort: (sort: StatsOrder["sort"]) => void;
}) {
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

function Retrospective({ retro }: Pick<StatsRow, "retro">) {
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

/** Memoized because the dashboard renders on every live event, and these rows are expensive. */
const StatsTable = memo(function StatsTable({
  rows,
  showGroup,
  order,
  onSort,
  onSelectJob,
}: {
  rows: StatsRow[];
  showGroup: boolean;
  order: StatsOrder;
  onSort: (sort: StatsOrder["sort"]) => void;
  onSelectJob: (deviceId: string, jobId: string) => void;
}) {
  return (
    <table className="stats-table">
      <thead>
        <tr>
          <th aria-label="Status" />
          <SortHeader label="Job" sorts={[["created", "Created"]]} order={order} onSort={onSort} />
          <SortHeader
            sorts={[["engine_time", "Engine time"], ["human_wait", "Human wait"]]}
            order={order}
            onSort={onSort}
          />
          <SortHeader sorts={[["cost", "Cost"]]} order={order} onSort={onSort} />
          <SortHeader sorts={[["rating", "Retrospective"]]} order={order} onSort={onSort} />
          <th>Difficulty &amp; Models</th>
          <th>S1 Review</th>
          <th>S3 PR</th>
          <th>Diffs &amp; Commits</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ deviceId, job, coding, status, retro }) => (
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
                href={jobHash(deviceId, job.job_id)}
                title={jobTitle(job)}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!isPlainLeftClick(e)) return;
                  e.preventDefault();
                  onSelectJob(deviceId, job.job_id);
                }}
              >
                <span>{jobTitle(job)}</span>
              </a>
              <div className="stat-meta">
                <span>{job.workflow}</span>
                <span>{shortId(job.job_id)}</span>
                {showGroup && <span>{job.group}</span>}
                {coding && <PrLink coding={coding} />}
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
            <td><Retrospective retro={retro} /></td>
            <CodingCells coding={coding} />
          </tr>
        ))}
      </tbody>
    </table>
  );
});

function totalStats(summaries: StatsSummary[]) {
  const statuses = new Map<StatsStatus, number>();
  const count = (status: StatsStatus, jobs: number) =>
    statuses.set(status, (statuses.get(status) ?? 0) + jobs);
  for (const { phase, jobs, flags } of summaries.flatMap((s) => s.phases)) {
    const merged = flags.pr_merged ?? 0;
    count(statsStatus(phase, true), merged);
    count(statsStatus(phase, false), jobs - merged);
  }
  const costs = summaries.flatMap((s) => s.cost_usd ?? []);
  const retros = summaries.flatMap((s) => s.evaluations).filter((e) => e.kind === RETROSPECTIVE);
  const rated = sum(retros.map((e) => e.jobs));
  const retro = sum(retros.map((e) => e.average * e.jobs)) / rated;
  const tiles = [
    ["Jobs", String(sum([...statuses.values()]))],
    ["Cost", formatCost(costs.length ? sum(costs) : null)],
    ["Avg Retro", rated ? `${retro.toFixed(1)} (N=${rated})` : DASH],
    ["Engine time", formatSeconds(sum(summaries.map((s) => s.engine_seconds)))],
    ["Human wait", formatSeconds(sum(summaries.map((s) => s.human_wait_seconds)))],
  ] as const;
  return { statuses, tiles };
}

/** Totals for every job in scope, added up across devices as of the time their rows describe. */
function useTotals(devices: DeviceInfo[], scope: StatsScope, asOf: Record<string, string> | null) {
  const [loaded, setLoaded] = useState<{ key: string; summaries: StatsSummary[]; errors: string[] } | null>(null);
  // Device objects are replaced on every live refresh; refetch only when the set changes.
  const key = JSON.stringify([asOf, scope]);
  const latestRef = useRef({ devices, scope });
  latestRef.current = { devices, scope };
  useEffect(() => {
    if (!asOf) return;
    const { scope } = latestRef.current;
    const devices = latestRef.current.devices.filter((d) => d.id in asOf);
    const controller = new AbortController();
    void Promise.allSettled(
      devices.map((device) =>
        fetchStatsSummary(device.baseUrl, scope, asOf[device.id], controller.signal),
      ),
    ).then((results) => {
      if (controller.signal.aborted) return;
      setLoaded({
        key,
        summaries: results.flatMap((res) => (res.status === "fulfilled" ? [res.value] : [])),
        errors: loadErrors(results, devices),
      });
    });
    return () => controller.abort();
  }, [key]);
  const shown = useMemo(
    () => (loaded?.summaries.length ? totalStats(loaded.summaries) : null),
    [loaded],
  );
  return { shown, loading: loaded?.key !== key, errors: loaded?.errors ?? [] };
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
  const since = useMemo(() => {
    const hours = WINDOW_HOURS[windowKey];
    return hours === null ? null : new Date(Date.now() - hours * 3_600_000).toISOString();
  }, [windowKey]);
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

  const pages = usePages({
    devices,
    scope: JSON.stringify([group, since]),
    query: JSON.stringify([search, order]),
    fetchPage: (device, page) =>
      fetchStats(device.baseUrl, { group, since, search, ...order }, page),
    compare: compareBy(SORT_VALUES[order.sort], order.descending),
  });
  const totals = useTotals(devices, { group, since, search }, pages.asOf);
  const rows = useMemo(
    () =>
      pages.rows.map(({ device, row: job }): StatsRow => {
        const coding = parseCodingStats(job.workflow_stats);
        return {
          deviceId: device.id,
          job,
          coding,
          retro: retrospective(job),
          // The totals count this same field, whatever else the workflow reports.
          status: statsStatus(job.phase, job.workflow_stats?.pr_merged === true),
        };
      }),
    [pages.rows],
  );
  // A device that is failing usually fails both requests the same way.
  const errors = [...new Set([...pages.errors, ...totals.errors])];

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
          {!totals.shown && totals.loading && <div className="stats-summary">Adding up totals…</div>}
          {totals.shown && (
            <div className="stats-summary" aria-busy={totals.loading}>
              {totals.shown.tiles.map(([label, value]) => (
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
                    <b>{totals.shown!.statuses.get(status) ?? 0}</b>
                  </span>
                ))}
              </div>
            </div>
          )}
          <PagedList className="stats-scroll" pages={{ ...pages, errors }}>
            {rows.length > 0 ? (
              <StatsTable
                rows={rows}
                showGroup={group === null}
                order={order}
                onSort={sortBy}
                onSelectJob={selectJob}
              />
            ) : pages.loading ? (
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
