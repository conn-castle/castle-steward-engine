import { type MouseEvent, type ReactNode, useEffect, useRef, useState } from "react";
import { type CodingWorkflowStats, fetchStats, parseCodingStats } from "../api";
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
import type { JobStats } from "../types";
import type { DeviceInfo } from "../view-types";
import { PrLink, WarnIcon } from "./Shared";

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

const mean = (values: number[]) => values.reduce((sum, n) => sum + n, 0) / values.length;

function retrospective(job: JobStats) {
  const ratings = job.evaluations
    .filter((e) => e.kind === "pr_retrospective" && Object.keys(e.scores).length > 0)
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
  function jobLink(deviceId: string, jobId: string, title: string) {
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

  const [windowKey, setWindowKey] = useState<WindowKey>("All");
  const [state, setState] = useState<{
    loading: boolean;
    rows: StatsRow[];
    errors: string[];
    succeeded: number;
  }>({
    loading: true,
    rows: [],
    errors: [],
    succeeded: 0,
  });
  const devicesRef = useRef(devices);
  devicesRef.current = devices;
  // Device objects are replaced on every live refresh; refetch only when the set changes.
  const deviceKey = devices.map((d) => d.id).join("\n");

  useEffect(() => {
    const targets = devicesRef.current;
    if (targets.length === 0) {
      setState({ loading: false, rows: [], errors: [], succeeded: 0 });
      return;
    }
    const hours = WINDOW_HOURS[windowKey];
    const since = hours === null ? null : new Date(Date.now() - hours * 3_600_000).toISOString();
    const controller = new AbortController();
    setState({ loading: true, rows: [], errors: [], succeeded: 0 });
    void Promise.allSettled(
      targets.map((dev) => fetchStats(dev.baseUrl, { group, since }, controller.signal)),
    ).then((results) => {
      if (controller.signal.aborted) return;
      const rows: StatsRow[] = [];
      const errors: string[] = [];
      let succeeded = 0;
      results.forEach((res, idx) => {
        const dev = targets[idx];
        if (res.status === "rejected") {
          const msg = res.reason instanceof Error ? res.reason.message : String(res.reason);
          errors.push(`Could not load statistics from ${dev.name}: ${msg}`);
          return;
        }
        succeeded += 1;
        for (const job of res.value) {
          const coding = parseCodingStats(job.workflow_stats);
          rows.push({
            deviceId: dev.id,
            job,
            coding,
            retro: coding || BUILTIN_CODING.has(job.workflow) ? retrospective(job) : null,
            status: statsStatus(job.phase, Boolean(coding?.pr_merged)),
          });
        }
      });
      rows.sort((a, b) => Date.parse(b.job.created_at) - Date.parse(a.job.created_at));
      setState({ loading: false, rows, errors, succeeded });
    });
    return () => controller.abort();
  }, [deviceKey, group, windowKey]);

  const { loading, rows, errors, succeeded } = state;
  const totalCost = rows.reduce<number | null>(
    (sum, { job }) => (job.cost_usd === null ? sum : (sum ?? 0) + job.cost_usd),
    null,
  );
  const rated = rows.flatMap(({ retro }) => retro ? [retro.average] : []);
  const summaryTiles = [
    ["Jobs", String(rows.length)],
    ["Cost", formatCost(totalCost)],
    ["Avg Retro", rated.length ? `${mean(rated).toFixed(1)} (N=${rated.length})` : DASH],
    ["Engine time", formatSeconds(rows.reduce((acc, r) => acc + r.job.engine_seconds, 0))],
    ["Human wait", formatSeconds(rows.reduce((acc, r) => acc + r.job.human_wait_seconds, 0))],
  ] as const;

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
      ) : errors.length > 0 && succeeded === 0 ? null : (
        <>
          <div className="stats-summary">
            {summaryTiles.map(([label, value]) => (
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
                  <b>{rows.filter((r) => r.status === status).length}</b>
                </span>
              ))}
            </div>
          </div>
          {rows.length === 0 ? (
            <div className="empty-detail">No jobs in this scope and time window.</div>
          ) : (
            <div className="stats-scroll">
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
                        <a className="stat-title" {...jobLink(deviceId, job.job_id, jobTitle(job))}>
                          <span>{jobTitle(job)}</span>
                        </a>
                        <div className="stat-meta">
                          <span>{job.workflow}</span>
                          <span>{shortId(job.job_id)}</span>
                          {group === null && <span>{job.group}</span>}
                          {coding && <PrLink coding={coding} />}
                          {job.is_triage_follow_up && job.parent_job_id && (
                            <a
                              className="stat-triage"
                              {...jobLink(deviceId, job.parent_job_id,
                                `Created by post-merge triage · Open parent ${shortId(job.parent_job_id)}`)}
                            >
                              ↑ Parent
                            </a>
                          )}
                          {job.triage_follow_up_ids.map((id, i, ids) => (
                            <a
                              key={id}
                              className="stat-triage"
                              {...jobLink(deviceId, id, `Open post-merge triage follow-up ${shortId(id)}`)}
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
                      <td><Retrospective retro={retro} /></td>
                      <CodingCells coding={coding} />
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
