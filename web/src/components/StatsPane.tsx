import { memo, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  type CodingWorkflowStats,
  fetchStats,
  fetchStatsSummary,
  PAGE_SIZE,
  parseCodingStats,
  type StatsScope,
} from "../api";
import {
  errorText,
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
import { pageCutoff } from "../hooks/useDevices";
import type { JobStats, StatsSummary } from "../types";
import type { DeviceInfo } from "../view-types";
import { LoadMore, PrLink, WarnIcon } from "./Shared";

const WINDOW_HOURS = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30, All: null } as const;
type WindowKey = keyof typeof WINDOW_HOURS;
const STATUS_ORDER = Object.keys(STATS_STATUS_LABELS) as StatsStatus[];
// Only built-in coding workflows promise coding stats even when the payload is malformed.
const BUILTIN_CODING = new Set(["code", "ship", "code-and-ship", "single-agent-code"]);
const RETROSPECTIVE = "pr_retrospective";
const DASH = "—";

/** One device's totals and the newest rows loaded so far. */
interface DeviceStats {
  device: DeviceInfo;
  summary: StatsSummary;
  jobs: JobStats[];
  hasMore: boolean;
}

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
  onSelectJob,
}: {
  rows: StatsRow[];
  showGroup: boolean;
  onSelectJob: (deviceId: string, jobId: string) => void;
}) {
  return (
    <table className="stats-table">
      <thead>
        <tr>
          <th aria-label="Status" />
          <th>Job</th>
          <th>Timing &amp; Waits</th>
          <th>Cost</th>
          <th>Retrospective</th>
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

function mergeRows(loaded: DeviceStats[]): StatsRow[] {
  const created = (job: JobStats) => Date.parse(job.created_at);
  // Devices serve jobs newest first.
  const cutoff = pageCutoff(
    loaded.map(({ jobs, hasMore }) => (hasMore ? created(jobs[jobs.length - 1]) : -Infinity)),
  );
  return loaded
    .flatMap(({ device, jobs }) =>
      jobs
        .filter((job) => created(job) >= cutoff)
        .map((job) => {
          const coding = parseCodingStats(job.workflow_stats);
          return {
            deviceId: device.id,
            job,
            coding,
            retro: retrospective(job),
            status: statsStatus(job.phase, Boolean(coding?.pr_merged)),
          };
        }),
    )
    .sort((a, b) => created(b.job) - created(a.job));
}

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

const errorsFrom = (results: PromiseSettledResult<unknown>[], targets: DeviceInfo[]) =>
  results.flatMap((res, idx) =>
    res.status === "rejected"
      ? [`Could not load statistics from ${targets[idx].name}: ${errorText(res.reason)}`]
      : [],
  );

export function StatsPane({
  devices,
  group,
  onSelectJob,
  onMobileBack,
}: {
  /** Devices to query: the filtered device, or every online device. */
  devices: DeviceInfo[];
  group: string | null;
  onSelectJob: (deviceId: string, jobId: string) => void;
  onMobileBack: () => void;
}) {
  const [windowKey, setWindowKey] = useState<WindowKey>("All");
  const [state, setState] = useState<{
    loading: boolean;
    loadingMore: boolean;
    loaded: DeviceStats[];
    errors: string[];
  }>({ loading: true, loadingMore: false, loaded: [], errors: [] });
  const { loading, loadingMore, loaded, errors } = state;
  const requestRef = useRef<{ scope: StatsScope; controller: AbortController } | null>(null);
  const devicesRef = useRef(devices);
  devicesRef.current = devices;
  const onSelectRef = useRef(onSelectJob);
  onSelectRef.current = onSelectJob;
  const [selectJob] = useState(
    () => (deviceId: string, jobId: string) => onSelectRef.current(deviceId, jobId),
  );
  // Device objects are replaced on every live refresh; refetch only when the set changes.
  const deviceKey = devices.map((d) => d.id).join("\n");

  useEffect(() => {
    const targets = devicesRef.current;
    const hours = WINDOW_HOURS[windowKey];
    const since = hours === null ? null : new Date(Date.now() - hours * 3_600_000).toISOString();
    const scope = { group, since };
    const controller = new AbortController();
    const { signal } = controller;
    requestRef.current = { scope, controller };
    setState({ loading: targets.length > 0, loadingMore: false, loaded: [], errors: [] });
    void Promise.allSettled(
      targets.map(async (device): Promise<DeviceStats> => {
        const [summary, jobs] = await Promise.all([
          fetchStatsSummary(device.baseUrl, scope, signal),
          fetchStats(device.baseUrl, scope, 0, signal),
        ]);
        return { device, summary, jobs, hasMore: jobs.length === PAGE_SIZE };
      }),
    ).then((results) => {
      if (signal.aborted) return;
      const loaded = results.flatMap((res) => (res.status === "fulfilled" ? [res.value] : []));
      setState({ loading: false, loadingMore: false, loaded, errors: errorsFrom(results, targets) });
    });
    return () => controller.abort();
  }, [deviceKey, group, windowKey]);

  const loadMore = async () => {
    const request = requestRef.current;
    if (!request) return;
    const { scope, controller: { signal } } = request;
    setState((prev) => ({ ...prev, loadingMore: true, errors: [] }));
    const results = await Promise.allSettled(
      loaded.map(async (stats): Promise<DeviceStats> => {
        if (!stats.hasMore) return stats;
        const page = await fetchStats(stats.device.baseUrl, scope, stats.jobs.length, signal);
        // Jobs created since the last page shift this one, so it can repeat rows.
        const seen = new Set(stats.jobs.map((job) => job.job_id));
        const jobs = [...stats.jobs, ...page.filter((job) => !seen.has(job.job_id))];
        return { ...stats, jobs, hasMore: page.length === PAGE_SIZE };
      }),
    );
    if (signal.aborted) return;
    setState({
      loading: false,
      loadingMore: false,
      loaded: results.map((res, idx) => (res.status === "fulfilled" ? res.value : loaded[idx])),
      errors: errorsFrom(results, loaded.map((stats) => stats.device)),
    });
  };

  const rows = useMemo(() => mergeRows(loaded), [loaded]);
  const { statuses, tiles } = useMemo(() => totalStats(loaded.map((d) => d.summary)), [loaded]);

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
      {errors.map((msg, i) => (
        <div key={i} className="error-banner" role="alert">
          {msg}
        </div>
      ))}
      {loading ? (
        <div className="empty-detail">Loading statistics…</div>
      ) : devices.length === 0 ? (
        <div className="empty-detail">No online devices to load statistics from.</div>
      ) : loaded.length === 0 ? null : (
        <>
          <div className="stats-summary">
            {tiles.map(([label, value]) => (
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
                  <b>{statuses.get(status) ?? 0}</b>
                </span>
              ))}
            </div>
          </div>
          {rows.length === 0 ? (
            <div className="empty-detail">No jobs in this scope and time window.</div>
          ) : (
            <div className="stats-scroll">
              <StatsTable rows={rows} showGroup={group === null} onSelectJob={selectJob} />
              <LoadMore
                loading={loadingMore}
                errors={[]}
                hasMore={loaded.some((stats) => stats.hasMore)}
                onLoadMore={() => void loadMore()}
              />
            </div>
          )}
        </>
      )}
    </section>
  );
}
