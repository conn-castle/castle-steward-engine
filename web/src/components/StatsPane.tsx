import { useEffect, useRef, useState } from "react";
import { fetchStats } from "../api";
import {
  formatCost,
  formatSeconds,
  isPlainLeftClick,
  jobHash,
  jobTitle,
  mean,
  plural,
  shortId,
  STATS_STATUS_LABELS,
  type StatsStatus,
  statsStatus,
} from "../format";
import type { JobStats } from "../types";
import type { DeviceInfo } from "../view-types";
import { Kv } from "./Shared";
import { CodingCells, CodingHeaders, CodingMeta, codingStats } from "./CodingStats";

const WINDOW_HOURS = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30, All: null } as const;
type WindowKey = keyof typeof WINDOW_HOURS;
const STATUS_ORDER = Object.keys(STATS_STATUS_LABELS) as StatsStatus[];
const DASH = "—";

interface StatsRow {
  deviceId: string;
  job: JobStats;
  coding: ReturnType<typeof codingStats>;
  status: StatsStatus;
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
          const coding = codingStats(job);
          rows.push({
            deviceId: dev.id,
            job,
            coding,
            status: statsStatus(job.phase, Boolean(coding?.stats?.pr_merged)),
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
  const rated = rows.flatMap(({ coding }) => coding?.retro ? [coding.retro.average] : []);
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
                    <CodingHeaders />
                  </tr>
                </thead>
                <tbody>
                  {rows.map(({ deviceId, job, coding, status }) => (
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
                          {group === null && <span>{job.group}</span>}
                          {coding && <CodingMeta coding={coding} />}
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
