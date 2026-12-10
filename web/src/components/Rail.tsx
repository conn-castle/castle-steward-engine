import { TERMINAL } from "../format";
import type { ColorMode, DeviceInfo, JobWithDevice, ThemeFamily } from "../view-types";

export function Rail({
  devices,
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
  const waitingCount = pool.filter((j) => j.phase === "waiting").length;
  const activeCount = pool.filter((j) => !TERMINAL.has(j.phase)).length;
  const groups = new Map<string, { active: number; total: number; waiting: boolean }>();
  for (const job of pool) {
    const g = groups.get(job.group) || { active: 0, total: 0, waiting: false };
    g.total += 1;
    if (!TERMINAL.has(job.phase)) g.active += 1;
    if (job.phase === "waiting") g.waiting = true;
    groups.set(job.group, g);
  }
  const sortedGroups = [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));

  const renderNavBtn = (
    targetScope: string,
    label: string,
    count: number,
    dot = false,
  ) => (
    <button
      key={targetScope}
      type="button"
      className={`nav-item ${scope === targetScope ? "active" : ""}`}
      onClick={() => onSelectScope(targetScope)}
    >
      <span className="nav-label">
        {dot && <span className="nav-dot" />}
        {label}
      </span>
      <span className="nav-count">{count}</span>
    </button>
  );

  return (
    <aside id="nav-rail" className="rail" aria-label="Scopes and groups">
      <div>
        <div className="rail-section-title">Overview</div>
        {renderNavBtn("waiting", "Waiting on You", waitingCount, waitingCount > 0)}
        {renderNavBtn("active", "All Active Jobs", activeCount)}
        {renderNavBtn("history", "History", pool.length - activeCount)}
      </div>
      <div>
        <div className="rail-section-title">Devices</div>
        {devices.map((dev) => {
          const devWaiting = dev.jobs.filter((j) => j.phase === "waiting").length;
          const devActive = dev.jobs.filter((j) => !TERMINAL.has(j.phase)).length;
          const countLabel =
            dev.status === "offline" ? "off" : devWaiting || devActive || dev.jobs.length;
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
              <span className="nav-count">{countLabel}</span>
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
            renderNavBtn(`group:${name}`, name, info.active || info.total, info.waiting),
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
