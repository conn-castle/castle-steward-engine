import { NEEDS_ATTENTION, TERMINAL } from "../format";
import type { Phase } from "../types";
import type { ColorMode, DeviceInfo, JobWithDevice, ThemeFamily } from "../view-types";

type NavDot = "failed" | "wait" | null;

const DOT_LABELS = { failed: "Has failed jobs", wait: "Has waiting jobs" } as const;

// A failed job outranks a waiting one so failures are never masked by the wait dot.
function worstDot(dot: NavDot, phase: Phase): NavDot {
  if (dot === "failed" || phase === "failed") return "failed";
  return dot ?? (phase === "waiting" ? "wait" : null);
}

export function Rail({
  devices,
  activeDevices,
  pool,
  scope,
  deviceFilter,
  family,
  mode,
  onSetFamily,
  onSetMode,
  onSelectScope,
  onToggleDeviceFilter,
}: {
  devices: DeviceInfo[];
  /** The devices that `pool` covers. */
  activeDevices: DeviceInfo[];
  pool: JobWithDevice[];
  scope: string;
  deviceFilter: string | null;
  family: ThemeFamily;
  mode: ColorMode;
  onSetFamily: (family: ThemeFamily) => void;
  onSetMode: (mode: ColorMode) => void;
  onSelectScope: (nextScope: string) => void;
  onToggleDeviceFilter: (deviceId: string) => void;
}) {
  const attentionCount = pool.filter((j) => NEEDS_ATTENTION.has(j.phase)).length;
  const activeCount = pool.filter((j) => !TERMINAL.has(j.phase)).length;
  // `pool` has only the ended jobs loaded so far, so count those on the server.
  const serverGroups = activeDevices.flatMap((d) => d.groups);
  const endedCount = serverGroups.reduce((sum, g) => sum + g.ended_jobs, 0);
  const groups = new Map<string, { active: number; dot: NavDot }>(
    serverGroups.map((g) => [g.name, { active: 0, dot: null }]),
  );
  for (const job of pool) {
    const g = groups.get(job.group) || { active: 0, dot: null };
    if (!TERMINAL.has(job.phase)) g.active += 1;
    g.dot = worstDot(g.dot, job.phase);
    groups.set(job.group, g);
  }
  const sortedGroups = [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));

  const renderNavBtn = (
    targetScope: string,
    label: string,
    count: number,
    dot: NavDot = null,
  ) => (
    <button
      key={targetScope}
      type="button"
      className={`nav-item ${scope === targetScope ? "active" : ""}`}
      onClick={() => onSelectScope(targetScope)}
    >
      <span className="nav-label">
        {dot && (
          <span
            className={`nav-dot ${dot}`}
            role="img"
            aria-label={DOT_LABELS[dot]}
            title={DOT_LABELS[dot]}
          />
        )}
        {label}
      </span>
      <span className="nav-count">{count}</span>
    </button>
  );

  return (
    <aside id="nav-rail" className="rail" aria-label="Scopes and groups">
      <div>
        <div className="rail-section-title">Overview</div>
        {renderNavBtn(
          "attention",
          "Needs Attention",
          attentionCount,
          pool.reduce<NavDot>((dot, j) => worstDot(dot, j.phase), null),
        )}
        {renderNavBtn("active", "All Active Jobs", activeCount)}
        {renderNavBtn("history", "History", endedCount)}
      </div>
      <div>
        <div className="rail-section-title">Devices</div>
        {devices.map((dev) => {
          const devActive = dev.jobs.filter((j) => !TERMINAL.has(j.phase)).length;
          const devFailed = dev.jobs.filter((j) => j.phase === "failed").length;
          const countLabel = dev.status === "offline" ? "off" : !dev.loaded ? "—" : devActive;
          const active = deviceFilter === dev.id;
          const dotClass =
            dev.status === "live"
              ? "live"
              : dev.status === "offline"
                ? "offline"
                : "reconnecting";
          return (
            <button
              key={dev.id}
              type="button"
              className={`nav-item ${active ? "active" : ""}`}
              title={`${dev.baseUrl || "This host"} (${dev.status}) · click to filter`}
              onClick={() => onToggleDeviceFilter(dev.id)}
            >
              <span className="nav-label">
                <span className={`dev-dot ${dotClass}`} />
                {dev.name}
              </span>
              <span className="nav-trail">
                {devFailed > 0 && (
                  <span className="nav-fail" title={`${devFailed} failed job${devFailed === 1 ? "" : "s"}`}>
                    {devFailed} failed
                  </span>
                )}
                <span className="nav-count">{countLabel}</span>
              </span>
            </button>
          );
        })}
      </div>
      <div>
        <div className="rail-section-title">Groups</div>
        {sortedGroups.length === 0 ? (
          <div className="empty-list" style={{ padding: "4px 8px" }}>
            No groups yet
          </div>
        ) : (
          sortedGroups.map(([name, info]) =>
            renderNavBtn(`group:${name}`, name, info.active, info.dot),
          )
        )}
      </div>
      <div className="rail-theme-section">
        <div className="rail-section-title">Appearance</div>
        <div className="rail-theme-controls">
          <div className="seg" role="group" aria-label="Theme family">
            <button
              type="button"
              className={family === "swiss" ? "active" : ""}
              aria-pressed={family === "swiss"}
              onClick={() => onSetFamily("swiss")}
            >
              Swiss
            </button>
            <button
              type="button"
              className={family === "classic" ? "active" : ""}
              aria-pressed={family === "classic"}
              onClick={() => onSetFamily("classic")}
            >
              Classic
            </button>
          </div>
          <div className="seg" role="group" aria-label="Color mode">
            <button
              type="button"
              className={mode === "light" ? "active" : ""}
              aria-pressed={mode === "light"}
              onClick={() => onSetMode("light")}
            >
              Light
            </button>
            <button
              type="button"
              className={mode === "dark" ? "active" : ""}
              aria-pressed={mode === "dark"}
              onClick={() => onSetMode("dark")}
            >
              Dark
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
