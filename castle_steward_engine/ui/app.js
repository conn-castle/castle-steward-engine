import { computeNodeRounds, escHtml, humanizeNode, renderDagSvg } from "/dag.js";

const TERMINAL = new Set(["completed", "abandoned"]);
const PAUSABLE = new Set(["queued", "running", "waiting"]);
const RESUMABLE = new Set(["paused", "failed"]);
const NON_ABANDONABLE = new Set(["completed", "abandoned", "abandoning"]);
const WAIT_OPENED_TYPES = new Set(["wait_opened", "agent_wait_opened"]);
const WAIT_CLOSED_TYPES = new Set(["wait_withdrawn", "reply_recorded"]);
const WAIT_STATUS_GRACE_MS = 3000;
const SSE_TYPES = [
  "job_created", "job_started", "job_waiting", "job_pausing", "job_paused", "job_resumed",
  "job_abandon_requested", "job_abandoned", "job_completed", "job_failed", "job_warning",
  "step_started", "step_completed", "turn_started", "turn_completed",
  ...WAIT_OPENED_TYPES, ...WAIT_CLOSED_TYPES,
];
const SORT_LABELS = { updated: "Recently updated", created: "Newest first", wait_age: "Longest waiting" };

const state = {
  family: localStorage.getItem("stew.family") === "classic" ? "classic" : "swiss",
  mode: localStorage.getItem("stew.mode") === "dark" ? "dark" : "light",
  scope: "waiting",
  groupTab: "active",
  sortBy: "updated",
  devices: [],
  deviceFilter: null,
  selectedDeviceId: null,
  selectedJobId: null,
  selectedJob: null,
  selectedEvents: [],
  selectedWaitId: null,
  waitStatusEventSeq: 0,
  waitOpeningsAwaitingStatus: new Set(),
  dagOpen: window.innerWidth > 860,
  warningsOpen: false,
  nodeFilter: null,
  drafts: new Map(),
  dockSignature: null,
  busyAction: false,
  submittingWait: false,
  submittingModal: false,
  eventsTruncated: false,
  errorBanner: null,
  modal: null,
};

const $ = (id) => document.getElementById(id);
let detailLoadSeq = 0;

// --- API & formatting ---

async function api(method, path, body, baseUrl = "") {
  const opts = { method, headers: {} };
  if (method !== "GET" && method !== "HEAD") {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body === undefined ? {} : body);
  }
  const res = await fetch(`${baseUrl}${path}`, opts);
  const text = await res.text();
  let data = null;
  if (text) {
    try { data = JSON.parse(text); } catch { data = { message: text }; }
  }
  if (!res.ok) {
    const err = new Error(data?.message || data?.detail || `${res.status} ${res.statusText}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

function safeHref(raw) {
  try {
    const u = new URL(String(raw));
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
  } catch { return null; }
}

function formatAge(iso) {
  const ts = Date.parse(iso || "");
  if (Number.isNaN(ts)) return "";
  const secs = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (secs < 45) return "just now";
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  return hrs < 24 ? `${hrs}h ago` : `${Math.floor(hrs / 24)}d ago`;
}

function formatClock(iso) {
  const d = new Date(iso || "");
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatDuration(startIso, endIso) {
  const a = Date.parse(startIso || "");
  const b = Date.parse(endIso || "");
  if (Number.isNaN(a) || Number.isNaN(b) || b < a) return "";
  const secs = Math.round((b - a) / 1000);
  if (secs < 1) return "<1s";
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  if (mins < 60) return rem ? `${mins}m ${rem}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remM = mins % 60;
  return remM ? `${hrs}h ${remM}m` : `${hrs}h`;
}

function formatSessionLabel(sessionName) {
  if (!sessionName) return "";
  const parts = String(sessionName).split(":").filter(Boolean);
  if (parts.length <= 1) return parts[0] || "";
  if (parts[0] === "orchestrator" && parts[1]) return `orchestrator · ${parts[1].replaceAll("_", " ")}`;
  return parts.join(" · ").replaceAll("_", " ");
}

function formatAgentModel(agent) {
  if (!agent) return "agent";
  const model = agent.model || agent.agent;
  return agent.reasoning_effort ? `${model} · ${agent.reasoning_effort}` : model;
}

function formatOutcomeLabel(status, outcome, errorKind) {
  if (status === "running") return "running";
  if (status === "failed") {
    return errorKind && errorKind !== "turn_failed" ? `failed · ${errorKind.replaceAll("_", " ")}` : "failed";
  }
  if (status === "cancelled") return "cancelled";
  const labels = {
    submission: "submitted",
    question: "asked human",
    missing: "nudge needed",
    invalid: "invalid output",
    failed: "failed",
    cancelled: "cancelled",
  };
  return labels[outcome] || outcome || status;
}

async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.cssText = "position:fixed;opacity:0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard copy failed");
}

const shortId = (id) => String(id || "").slice(0, 8);
const jobTitle = (job) => job.title || `${job.workflow} · ${shortId(job.job_id)}`;
const phasePill = (phase) => `<span class="phase-pill ${escHtml(phase)}"><span class="phase-dot"></span>${escHtml(phase)}</span>`;
const unansweredWaits = () => (state.selectedJob?.pending_waits || []).filter((w) => !w.answered);
const getDevice = (id) => state.devices.find((d) => d.id === id) || null;
const selectedDevice = () => getDevice(state.selectedDeviceId);

function createDeviceEntry({ id, isLocal, name, baseUrl }) {
  return {
    id,
    isLocal,
    name,
    baseUrl,
    status: "connecting",
    loaded: false,
    jobs: [],
    openWaits: [],
    workflowMap: new Map(),
    jobsTruncated: false,
    es: null,
    refreshTimer: null,
    reconnectTimer: null,
    jobRefreshPending: false,
    eventsReloadPending: false,
  };
}

function activeDevices() {
  return state.deviceFilter ? state.devices.filter((d) => d.id === state.deviceFilter) : state.devices;
}

function visibleJobsPool() {
  const out = [];
  for (const dev of activeDevices()) {
    for (const job of dev.jobs) out.push({ ...job, _device: dev });
  }
  return out;
}

function applyTheme() {
  document.documentElement.dataset.family = state.family;
  document.documentElement.dataset.mode = state.mode;
  $("famSwiss").classList.toggle("active", state.family === "swiss");
  $("famClassic").classList.toggle("active", state.family === "classic");
  $("modeLight").classList.toggle("active", state.mode === "light");
  $("modeDark").classList.toggle("active", state.mode === "dark");
  localStorage.setItem("stew.family", state.family);
  localStorage.setItem("stew.mode", state.mode);
}

function updateLivePill() {
  const pill = $("livePill");
  pill.classList.remove("live", "reconnecting", "offline");
  if (state.devices.length <= 1) {
    const dev = state.devices[0];
    const status = dev?.status || "connecting";
    const labels = {
      live: "Devices · live",
      reconnecting: "Devices · reconnecting",
      offline: "Devices · offline",
      connecting: "Devices · connecting",
    };
    if (status !== "connecting") pill.classList.add(status);
    $("liveText").textContent = labels[status] || "Devices · connecting";
  } else {
    const liveCount = state.devices.filter((d) => d.status === "live").length;
    if (liveCount === state.devices.length) pill.classList.add("live");
    else if (liveCount > 0) pill.classList.add("reconnecting");
    else pill.classList.add("offline");
    $("liveText").textContent = `Devices · ${liveCount}/${state.devices.length} live`;
  }
  if (state.modal?.kind === "manage_devices") renderConnectedDevicesList();
}

// --- Data loading & per-device SSE ---

async function fetchAllJobs(dev) {
  const byId = new Map();
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = (await api("GET", `/api/jobs?limit=500&offset=${page * 500}`, undefined, dev.baseUrl)).jobs || [];
    for (const job of batch) byId.set(job.job_id, job);
    if (batch.length < 500) return { jobs: [...byId.values()], truncated: false };
    truncated = true;
  }
  return { jobs: [...byId.values()], truncated };
}

async function loadDeviceWorkflows(dev) {
  const res = await api("GET", "/api/workflows", undefined, dev.baseUrl);
  dev.workflowMap = new Map((res.workflows || []).map((wf) => [wf.name, wf]));
}

async function maybeAutoSelect() {
  if (state.selectedJobId) return false;
  const hash = parseHashSelection();
  if (hash.jobId) {
    const match = findJobByHash(hash);
    if (match) {
      await selectJob(match.device.id, match.jobId, { openMobileDetail: false });
      return true;
    }
    // Wait until every configured device settles before falling back and rewriting the hash.
    if (state.devices.some((d) => !d.loaded)) return false;
  }
  const allLoaded = state.devices.every((d) => d.loaded);
  let visible = filteredJobs();
  if (visible.length === 0 && state.scope === "waiting" && allLoaded && visibleJobsPool().length > 0) {
    state.scope = visibleJobsPool().some((j) => !TERMINAL.has(j.phase)) ? "active" : "history";
    visible = filteredJobs();
  }
  if (visible.length > 0 && (allLoaded || state.scope === "waiting")) {
    await selectJob(visible[0]._device.id, visible[0].job_id, { openMobileDetail: false });
    return true;
  }
  return false;
}

async function refreshDevice(dev, { autoSelect = false } = {}) {
  const [{ jobs, truncated }, waitsRes] = await Promise.all([
    fetchAllJobs(dev),
    api("GET", "/api/waits", undefined, dev.baseUrl),
  ]);
  dev.jobs = jobs;
  dev.jobsTruncated = truncated;
  dev.openWaits = waitsRes.waits || [];
  dev.loaded = true;
  if (dev.workflowMap.size === 0) {
    try { await loadDeviceWorkflows(dev); } catch { /* best effort */ }
  }
  if (autoSelect && await maybeAutoSelect()) return;
  renderRail();
  renderList();
}

function parseHashSelection() {
  const raw = window.location.hash.replace(/^#/, "");
  const params = new URLSearchParams(raw);
  const jobId = params.get("job");
  const deviceId = params.get("device");
  return {
    jobId: jobId && /^[0-9a-f-]{36}$/i.test(jobId) ? jobId : null,
    deviceId: deviceId || null,
  };
}

function findJobByHash({ deviceId, jobId }) {
  if (!jobId) return null;
  if (deviceId) {
    const dev = getDevice(deviceId);
    if (dev?.jobs.some((j) => j.job_id === jobId)) return { device: dev, jobId };
  }
  for (const dev of state.devices) {
    if (dev.jobs.some((j) => j.job_id === jobId)) return { device: dev, jobId };
  }
  return null;
}

async function fetchAllJobEvents(dev, jobId) {
  const all = [];
  let afterSeq = 0;
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = (await api("GET", `/api/jobs/${jobId}/events?after_seq=${afterSeq}&limit=2000`, undefined, dev.baseUrl)).events || [];
    all.push(...batch);
    if (batch.length < 2000) return { events: all, truncated: false };
    afterSeq = batch[batch.length - 1].seq;
    truncated = true;
  }
  return { events: all, truncated };
}

function mergeEvents(existing, incoming, jobId) {
  const bySeq = new Map();
  for (const ev of incoming) {
    if (ev.job_id === jobId) bySeq.set(ev.seq, ev);
  }
  for (const ev of existing) {
    if (ev.job_id === jobId && !bySeq.has(ev.seq)) bySeq.set(ev.seq, ev);
  }
  return [...bySeq.values()].sort((a, b) => a.seq - b.seq);
}

async function selectJob(deviceId, jobId, { openMobileDetail = true } = {}) {
  if (state.selectedDeviceId !== deviceId || state.selectedJobId !== jobId) {
    state.selectedDeviceId = deviceId;
    state.selectedJobId = jobId;
    state.selectedJob = null;
    state.selectedEvents = [];
    state.eventsTruncated = false;
    state.nodeFilter = null;
    state.selectedWaitId = null;
    state.waitStatusEventSeq = 0;
    state.waitOpeningsAwaitingStatus = new Set();
    state.dockSignature = null;
    state.errorBanner = null;
  }
  const hash = !jobId ? "" : (deviceId === "local" ? `#job=${jobId}` : `#device=${encodeURIComponent(deviceId)}&job=${jobId}`);
  const target = hash || window.location.pathname + window.location.search;
  if (window.location.hash !== hash) history.replaceState(null, "", target);
  if (openMobileDetail && window.innerWidth <= 860) $("shell").classList.add("show-detail");
  $("shell").classList.remove("rail-open");
  renderRail();
  renderList();
  await refreshSelectedJob(true);
}

function latestSelectedEventSeq() {
  return state.selectedEvents.at(-1)?.seq ?? 0;
}

function stageWaitOpenings(seqs) {
  if (!seqs.length) return;
  const pending = state.waitOpeningsAwaitingStatus;
  for (const seq of seqs) pending.add(seq);
  window.setTimeout(() => {
    if (state.waitOpeningsAwaitingStatus !== pending) return;
    let expired = false;
    for (const seq of seqs) {
      if (pending.delete(seq)) expired = true;
    }
    if (expired) renderThreadAndDock(false);
  }, WAIT_STATUS_GRACE_MS);
}

function releaseWaitOpenings(throughSeq) {
  for (const seq of state.waitOpeningsAwaitingStatus) {
    if (seq <= throughSeq) state.waitOpeningsAwaitingStatus.delete(seq);
  }
}

function acceptSelectedJob(job, eventSeqAtRequest) {
  if (eventSeqAtRequest < state.waitStatusEventSeq) return false;
  state.selectedJob = job;
  state.waitStatusEventSeq = eventSeqAtRequest;
  releaseWaitOpenings(eventSeqAtRequest);
  return true;
}

async function refreshSelectedJob(reloadEvents = false) {
  const dev = selectedDevice();
  const jobId = state.selectedJobId;
  if (!dev || !jobId) {
    state.selectedJob = null;
    state.selectedEvents = [];
    state.eventsTruncated = false;
    renderDetail(true);
    return;
  }
  const pending = state.waitOpeningsAwaitingStatus;
  const isSelected = () => state.selectedDeviceId === dev.id && state.selectedJobId === jobId
    && state.waitOpeningsAwaitingStatus === pending;
  let loadId = detailLoadSeq;
  let eventSeqAtRequest = latestSelectedEventSeq();
  try {
    if (reloadEvents) {
      const evRes = await fetchAllJobEvents(dev, jobId);
      if (!isSelected()) return;
      const seen = new Set(state.selectedEvents.map((ev) => ev.seq));
      state.selectedEvents = mergeEvents(state.selectedEvents, evRes.events, jobId);
      state.eventsTruncated = evRes.truncated;
      const newOpenings = state.selectedEvents.filter((ev) => !seen.has(ev.seq) && WAIT_OPENED_TYPES.has(ev.type));
      stageWaitOpenings(newOpenings.map((ev) => ev.seq));
      renderThreadAndDock(false);
    }
    // The status request must follow the events it is used to confirm.
    loadId = ++detailLoadSeq;
    eventSeqAtRequest = latestSelectedEventSeq();
    const job = await api("GET", `/api/jobs/${jobId}`, undefined, dev.baseUrl);
    if (!isSelected() || detailLoadSeq !== loadId) return;
    acceptSelectedJob(job, eventSeqAtRequest);
    if (state.errorBanner?.startsWith("Refresh failed:") || state.errorBanner?.startsWith("Stream resync failed:")) {
      state.errorBanner = null;
    }
    renderDetail(reloadEvents);
  } catch (err) {
    if (isSelected() && detailLoadSeq === loadId) {
      releaseWaitOpenings(eventSeqAtRequest);
      state.errorBanner = err.message;
      renderDetail(true);
    }
  }
}

function scheduleDeviceRefresh(dev, includeSelectedJob, reloadEvents = false) {
  if (includeSelectedJob) dev.jobRefreshPending = true;
  if (reloadEvents) dev.eventsReloadPending = true;
  if (dev.refreshTimer !== null) return;
  dev.refreshTimer = window.setTimeout(async () => {
    dev.refreshTimer = null;
    const pending = state.selectedDeviceId === dev.id ? state.waitOpeningsAwaitingStatus : null;
    const eventSeqAtRequest = latestSelectedEventSeq();
    const refreshJob = dev.jobRefreshPending;
    const reloadEv = dev.eventsReloadPending;
    dev.jobRefreshPending = false;
    dev.eventsReloadPending = false;
    try {
      await refreshDevice(dev, { autoSelect: true });
      if (refreshJob && state.selectedDeviceId === dev.id && state.selectedJobId) {
        await refreshSelectedJob(reloadEv);
      } else if (
        state.selectedDeviceId === dev.id &&
        (state.errorBanner?.startsWith("Refresh failed:") || state.errorBanner?.startsWith("Stream resync failed:"))
      ) {
        state.errorBanner = null;
        renderDetail(false);
      }
    } catch (err) {
      if (state.waitOpeningsAwaitingStatus === pending) releaseWaitOpenings(eventSeqAtRequest);
      if (dev.isLocal || state.selectedDeviceId === dev.id) {
        state.errorBanner = `Refresh failed: ${err.message}`;
        renderDetail(false);
      }
    }
  }, 120);
}

function disconnectDevice(dev) {
  if (dev.es) { dev.es.close(); dev.es = null; }
  if (dev.refreshTimer !== null) { window.clearTimeout(dev.refreshTimer); dev.refreshTimer = null; }
  if (dev.reconnectTimer !== null) { window.clearTimeout(dev.reconnectTimer); dev.reconnectTimer = null; }
}

function scheduleDeviceReconnect(dev) {
  if (dev.reconnectTimer !== null || !state.devices.includes(dev)) return;
  dev.reconnectTimer = window.setTimeout(() => {
    dev.reconnectTimer = null;
    if (state.devices.includes(dev)) connectDeviceSse(dev);
  }, 5000);
}

function connectDeviceSse(dev) {
  if (dev.es) dev.es.close();
  if (dev.reconnectTimer !== null) { window.clearTimeout(dev.reconnectTimer); dev.reconnectTimer = null; }
  dev.status = "connecting";
  updateLivePill();
  const es = new EventSource(`${dev.baseUrl}/api/events`);
  dev.es = es;
  const setStatus = (next) => {
    if (dev.es !== es) return;
    dev.status = next;
    updateLivePill();
    renderRail();
  };
  es.onopen = () => setStatus("live");
  es.onerror = () => {
    if (dev.es !== es) return;
    const closed = es.readyState === EventSource.CLOSED;
    setStatus(closed ? "offline" : (dev.isLocal ? "reconnecting" : "offline"));
    if (closed) {
      dev.es = null;
      scheduleDeviceReconnect(dev);
    }
  };
  es.addEventListener("ready", () => {
    setStatus("live");
    scheduleDeviceRefresh(dev, state.selectedDeviceId === dev.id, true);
  });
  es.addEventListener("reset", async () => {
    setStatus("live");
    const pending = state.selectedDeviceId === dev.id ? state.waitOpeningsAwaitingStatus : null;
    const eventSeqAtRequest = latestSelectedEventSeq();
    try {
      await refreshDevice(dev, { autoSelect: true });
      if (state.selectedDeviceId === dev.id && state.selectedJobId) await refreshSelectedJob(true);
    } catch (err) {
      if (state.selectedDeviceId === dev.id) {
        if (state.waitOpeningsAwaitingStatus === pending) releaseWaitOpenings(eventSeqAtRequest);
        state.errorBanner = `Stream resync failed: ${err.message}`;
        renderDetail(false);
      }
    }
  });
  for (const type of SSE_TYPES) {
    es.addEventListener(type, (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        const isSelected = state.selectedDeviceId === dev.id && ev.job_id === state.selectedJobId;
        if (isSelected && !state.selectedEvents.some((x) => x.seq === ev.seq)) {
          state.selectedEvents.push(ev);
          state.selectedEvents.sort((a, b) => a.seq - b.seq);
          if (WAIT_OPENED_TYPES.has(ev.type)) stageWaitOpenings([ev.seq]);
          if (ev.type === "job_warning") renderDetail(false);
          else renderThreadAndDock(false);
        }
        scheduleDeviceRefresh(dev, isSelected);
      } catch {
        scheduleDeviceRefresh(dev, state.selectedDeviceId === dev.id, true);
      }
    });
  }
}

async function startDevice(dev) {
  try {
    connectDeviceSse(dev);
    await loadDeviceWorkflows(dev);
    await refreshDevice(dev, { autoSelect: true });
  } catch {
    dev.loaded = true;
    if (dev.status === "connecting") dev.status = "offline";
    updateLivePill();
    await maybeAutoSelect();
    renderRail();
    renderList();
  }
}

// --- Filtering & sorting ---

function oldestWaitByJobKey() {
  const map = new Map();
  for (const dev of activeDevices()) {
    for (const w of dev.openWaits) {
      const key = `${dev.id}:${w.job_id}`;
      const ts = Date.parse(w.opened_at);
      if (!Number.isNaN(ts) && (map.get(key) ?? Infinity) > ts) map.set(key, ts);
    }
  }
  return map;
}

function filteredJobs() {
  const waitMap = oldestWaitByJobKey();
  const list = visibleJobsPool().filter((j) => {
    if (state.scope === "waiting") return j.phase === "waiting";
    if (state.scope === "active") return !TERMINAL.has(j.phase);
    if (state.scope === "history") return TERMINAL.has(j.phase);
    if (state.scope.startsWith("group:")) {
      return j.group === state.scope.slice(6) && (state.groupTab === "history" ? TERMINAL.has(j.phase) : !TERMINAL.has(j.phase));
    }
    return true;
  });
  return list.sort((a, b) => {
    if (state.sortBy === "created") return Date.parse(b.created_at) - Date.parse(a.created_at);
    if (state.sortBy === "wait_age") {
      const wa = waitMap.get(`${a._device.id}:${a.job_id}`) ?? Infinity;
      const wb = waitMap.get(`${b._device.id}:${b.job_id}`) ?? Infinity;
      if (wa !== wb) return wa - wb;
    }
    return Date.parse(b.updated_at) - Date.parse(a.updated_at);
  });
}

// --- Render: Rail & List ---

function renderRail() {
  const pool = visibleJobsPool();
  const waitingCount = pool.filter((j) => j.phase === "waiting").length;
  const activeCount = pool.filter((j) => !TERMINAL.has(j.phase)).length;
  const groups = new Map();
  for (const job of pool) {
    const g = groups.get(job.group) || { active: 0, total: 0, waiting: false };
    g.total += 1;
    if (!TERMINAL.has(job.phase)) g.active += 1;
    if (job.phase === "waiting") g.waiting = true;
    groups.set(job.group, g);
  }
  const navBtn = (scope, label, count, dot = false) => `
    <button type="button" class="nav-item ${state.scope === scope ? "active" : ""}" data-scope="${escHtml(scope)}">
      <span class="nav-label">${dot ? '<span class="nav-dot"></span>' : ""}${escHtml(label)}</span>
      <span class="nav-count">${count}</span>
    </button>`;
  const groupHtml = groups.size === 0
    ? `<div class="empty-list" style="padding:4px 8px">No groups yet</div>`
    : [...groups.entries()].sort(([a], [b]) => a.localeCompare(b))
        .map(([name, info]) => navBtn(`group:${name}`, name, info.active || info.total, info.waiting)).join("");

  const devicesHtml = state.devices.map((dev) => {
    const devWaiting = dev.jobs.filter((j) => j.phase === "waiting").length;
    const devActive = dev.jobs.filter((j) => !TERMINAL.has(j.phase)).length;
    const countLabel = dev.status === "offline" ? "off" : (devWaiting || devActive || dev.jobs.length);
    const active = state.deviceFilter === dev.id;
    const dotClass = dev.status === "live" ? "live" : (dev.status === "offline" ? "offline" : "reconnecting");
    return `
      <button type="button" class="nav-item ${active ? "active" : ""}" data-device-filter="${escHtml(dev.id)}" title="${escHtml(dev.baseUrl || "This host")} (${escHtml(dev.status)}) · click to filter">
        <span class="nav-label"><span class="dev-dot ${dotClass}"></span>${escHtml(dev.name)}</span>
        <span class="nav-count">${countLabel}</span>
      </button>`;
  }).join("");

  $("rail").innerHTML = `
    <div>
      <div class="rail-section-title">Overview</div>
      ${navBtn("waiting", "Waiting on You", waitingCount, waitingCount > 0)}
      ${navBtn("active", "All Active Jobs", activeCount)}
      ${navBtn("history", "History", pool.length - activeCount)}
    </div>
    <div>
      <div class="rail-section-title">Devices</div>
      ${devicesHtml}
    </div>
    <div>
      <div class="rail-section-title">Groups</div>
      ${groupHtml}
    </div>`;
}

function renderList() {
  const jobs = filteredJobs();
  const waitMap = oldestWaitByJobKey();
  const isGroup = state.scope.startsWith("group:");
  const baseHeading = { waiting: "Waiting on You", active: "All Active Jobs", history: "History" }[state.scope] || state.scope.slice(6);
  const filteredDev = state.deviceFilter ? getDevice(state.deviceFilter) : null;
  const heading = filteredDev ? `${baseHeading} · ${filteredDev.name}` : baseHeading;
  const groupTabs = isGroup ? `
    <div class="seg-tabs" role="tablist">
      <button type="button" class="${state.groupTab === "active" ? "active" : ""}" data-group-tab="active">Active</button>
      <button type="button" class="${state.groupTab === "history" ? "active" : ""}" data-group-tab="history">History</button>
    </div>` : "";
  const sortMenu = `
    <div class="custom-select" id="sortSelect">
      <button type="button" class="custom-select-btn" id="sortSelectBtn" aria-haspopup="listbox" aria-expanded="false">
        <span>${escHtml(SORT_LABELS[state.sortBy])}</span><span class="custom-select-caret">\u25BE</span>
      </button>
      <div class="custom-select-menu" role="listbox">
        ${Object.entries(SORT_LABELS).map(([k, lbl]) => `
          <button type="button" class="custom-select-opt ${state.sortBy === k ? "active" : ""}" data-sort="${escHtml(k)}" role="option" aria-selected="${state.sortBy === k}">${escHtml(lbl)}</button>`).join("")}
      </div>
    </div>`;
  const anyTruncated = activeDevices().some((d) => d.jobsTruncated);
  const rows = jobs.length === 0
    ? `<div class="empty-list">No jobs in this view.</div>`
    : jobs.map((job) => {
        const key = `${job._device.id}:${job.job_id}`;
        const waitTs = waitMap.get(key);
        const ageIso = waitTs ? new Date(waitTs).toISOString() : job.updated_at;
        const selected = job._device.id === state.selectedDeviceId && job.job_id === state.selectedJobId;
        return `
          <button type="button" class="row-item ${selected ? "selected" : ""}" data-job-id="${escHtml(job.job_id)}" data-job-device="${escHtml(job._device.id)}">
            <div class="row-top">
              <span class="row-group">${escHtml(job.group)}</span>
              <span class="row-age ${waitTs !== undefined ? "urgent" : ""}">${escHtml(formatAge(ageIso))}</span>
            </div>
            <div class="row-title">${escHtml(jobTitle(job))}</div>
            <div class="row-meta">${phasePill(job.phase)}${job.warning_count > 0 ? `<span class="warn-pill" title="${escHtml(job.warning_count)} warning${job.warning_count === 1 ? "" : "s"}">\u26A0 ${escHtml(job.warning_count)}</span>` : ""}<span>${escHtml(job.workflow)} · ${escHtml(shortId(job.job_id))}</span></div>
          </button>`;
      }).join("");
  $("listPane").innerHTML = `
    <div class="list-header">
      <div class="list-heading" title="${escHtml(heading)}">${escHtml(heading)}</div>
      <div class="list-subcontrols">${groupTabs}${sortMenu}</div>
    </div>
    <div class="list-scroll">${rows}${anyTruncated ? `<div class="empty-list">Some device job lists were truncated.</div>` : ""}</div>`;
}

// --- Render: Detail, Thread & Wait Dock ---

const EXT_LINK_ICON = `<svg class="ext-link-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6.5 3H3a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1V9.5"/><path d="M9.5 2H14v4.5"/><path d="M14 2L7.5 8.5"/></svg>`;
const DOC_ICON = `<svg class="ref-link-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9.5 2H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5.5L9.5 2z"/><path d="M9.5 2v3.5H13"/><path d="M5.5 8.5h5M5.5 11h3.5"/></svg>`;

function waitStepLabel(node) {
  let raw = String(node || "");
  if (raw.startsWith("escalate_")) raw = raw.slice("escalate_".length);
  else if (raw.startsWith("ask_")) raw = raw.slice("ask_".length);
  return humanizeNode(raw);
}

function relativeDisplayPath(rawPath, checkout) {
  const path = String(rawPath || "");
  const root = String(checkout || "").replace(/\/+$/, "");
  if (root && path.startsWith(`${root}/`)) return path.slice(root.length + 1);
  const marker = "/.agent-layer/";
  const idx = path.lastIndexOf(marker);
  if (idx !== -1) return path.slice(idx + 1);
  const parts = path.split("/").filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : path;
}

function renderRef(ref, job = state.selectedJob) {
  if (!ref || typeof ref !== "object") return "";
  const checkout = job?.state?.input?.checkout || "";
  if (ref.type === "link") {
    const href = safeHref(ref.url);
    const label = ref.label || ref.url;
    return href
      ? `<a class="ext-link" href="${escHtml(href)}" target="_blank" rel="noopener noreferrer"><span>${escHtml(label)}</span>${EXT_LINK_ICON}</a>`
      : `<span>${escHtml(label)}</span>`;
  }
  if (ref.type === "artifact") {
    const label = ref.label || ref.name;
    if (job?.job_id) {
      return `<button type="button" class="ref-link" data-view-artifact="${escHtml(ref.name)}" data-view-label="${escHtml(label)}" title="${escHtml(ref.name)}">${DOC_ICON}<span>${escHtml(label)}</span></button>`;
    }
    return `<code>${escHtml(label)}</code>`;
  }
  if (ref.type === "file" || ref.type === "patch") {
    const rel = relativeDisplayPath(ref.path, checkout);
    return `<code title="${escHtml(rel)}">${escHtml(ref.label ? `${ref.label}: ${rel}` : rel)}</code>`;
  }
  if (ref.type === "commit_diff") {
    const range = `${ref.base}${ref.merge_base ? "..." : ".."}${ref.head}`;
    const repo = relativeDisplayPath(ref.repo, "");
    return `<code>${escHtml(ref.label || `${repo} (${range})`)}</code>`;
  }
  if (ref.type === "working_tree_diff") {
    const repo = relativeDisplayPath(ref.repo, "");
    return `<code>${escHtml(ref.label || `${repo} (vs ${ref.base})`)}</code>`;
  }
  return "";
}

function joinRefs(refs, job = state.selectedJob) {
  return (refs || []).map((r) => renderRef(r, job)).filter(Boolean).join(`<span class="ref-sep" aria-hidden="true">·</span>`);
}

function waitStepRoundLabel(node, opening) {
  const step = waitStepLabel(node);
  return opening?.nodeTotal > 1 ? `${step} · Round ${opening.round}` : step;
}

function buildTimelineItems(events) {
  const { counts: totalRounds, roundBySeq } = computeNodeRounds(events);
  const items = [];
  const openSteps = new Map();
  const openTurns = new Map();

  for (const ev of events || []) {
    const round = roundBySeq.get(ev.seq) || 1;
    const nodeTotal = ev.node ? (totalRounds.get(ev.node) || 1) : 1;

    if (ev.type === "step_started") {
      const prev = openSteps.get(ev.node);
      if (prev) {
        prev.status = "interrupted";
        prev.endedAt = ev.ts;
      }
      const item = { kind: "step", node: ev.node, round, nodeTotal, startedAt: ev.ts, endedAt: null, status: "running" };
      items.push(item);
      openSteps.set(ev.node, item);
      continue;
    }
    if (ev.type === "step_completed") {
      const open = openSteps.get(ev.node);
      if (open) {
        open.endedAt = ev.ts;
        open.status = "completed";
        openSteps.delete(ev.node);
      } else {
        items.push({ kind: "step", node: ev.node, round, nodeTotal, startedAt: ev.ts, endedAt: ev.ts, status: "completed" });
      }
      continue;
    }
    if (ev.type === "job_failed" || ev.type === "job_paused" || ev.type === "job_abandoned") {
      const nextStatus = ev.type === "job_failed" ? "failed" : "interrupted";
      for (const open of openSteps.values()) {
        open.status = nextStatus;
        open.endedAt = ev.ts;
      }
      openSteps.clear();
    }
    if (ev.type === "turn_started") {
      const key = `${ev.turn_key}:${ev.attempt}`;
      const isFollowUp = Boolean(ev.turn_key && !String(ev.turn_key).endsWith(":0"));
      const item = {
        kind: "turn",
        node: ev.node,
        round,
        nodeTotal,
        attempt: ev.attempt || 1,
        isFollowUp,
        sessionName: ev.session_name,
        agent: ev.agent,
        startedAt: ev.ts,
        endedAt: null,
        status: "running",
        outcome: null,
        error: null,
        errorKind: null,
      };
      items.push(item);
      openTurns.set(key, item);
      continue;
    }
    if (ev.type === "turn_completed") {
      const key = `${ev.turn_key}:${ev.attempt}`;
      const open = openTurns.get(key);
      if (open) {
        open.endedAt = ev.ts;
        open.status = ev.status;
        open.outcome = ev.outcome;
        open.error = ev.error || null;
        open.errorKind = ev.error_kind || null;
        openTurns.delete(key);
      } else {
        const isFollowUp = Boolean(ev.turn_key && !String(ev.turn_key).endsWith(":0"));
        items.push({
          kind: "turn",
          node: ev.node,
          round,
          nodeTotal,
          attempt: ev.attempt || 1,
          isFollowUp,
          sessionName: ev.session_name,
          agent: ev.agent,
          startedAt: ev.ts,
          endedAt: ev.ts,
          status: ev.status,
          outcome: ev.outcome,
          error: ev.error || null,
          errorKind: ev.error_kind || null,
        });
      }
      continue;
    }
    items.push({ kind: "raw", node: ev.node || null, round, nodeTotal, ev });
  }
  return items;
}

function renderTimelineItem(item) {
  if (item.kind === "step") {
    const tone =
      item.status === "completed" ? "done"
      : item.status === "failed" ? "failed"
      : item.status === "interrupted" ? "cancelled"
      : "running";
    const icon = { done: "\u2713", running: "\u25CF", failed: "\u2715", cancelled: "\u25CB" }[tone];
    const dur = item.endedAt ? formatDuration(item.startedAt, item.endedAt) : "running";
    const statusLabel = item.status === "failed" ? "failed" : (item.status === "interrupted" ? "stopped" : dur);
    const roundTag = item.nodeTotal > 1 ? `<span class="tl-chip round">Round ${item.round}</span>` : "";
    return `
      <div class="tl-step ${tone}" data-event-node="${escHtml(item.node)}" title="${escHtml(item.node)}">
        <span class="tl-icon">${icon}</span>
        <span class="tl-step-name">${escHtml(humanizeNode(item.node))}</span>
        ${roundTag}
        <span class="tl-spacer"></span>
        ${statusLabel ? `<span class="tl-dur">${escHtml(statusLabel)}</span>` : ""}
        <span class="tl-time">${escHtml(formatClock(item.startedAt))}</span>
      </div>`;
  }

  if (item.kind === "turn") {
    const tone =
      item.status === "failed" ? "failed"
      : item.status === "cancelled" ? "cancelled"
      : item.status === "running" ? "running"
      : (item.outcome === "missing" || item.outcome === "invalid") ? "warn"
      : "done";
    const icon = { done: "\u2713", running: "\u25CF", warn: "\u26A0", failed: "\u2715", cancelled: "\u25CB" }[tone];
    const dur = item.endedAt ? formatDuration(item.startedAt, item.endedAt) : "running\u2026";
    const roundTag = item.nodeTotal > 1 ? `<span class="tl-chip round">Round ${item.round}</span>` : "";
    const followTag = item.isFollowUp ? `<span class="tl-chip">Follow-up</span>` : "";
    const retryTag = item.attempt > 1 ? `<span class="tl-chip warn">Retry #${item.attempt}</span>` : "";
    const outcomeText = formatOutcomeLabel(item.status, item.outcome, item.errorKind);
    const showErr = item.error && item.status !== "cancelled";
    const errBox = showErr ? `
      <div class="tl-err ${tone === "warn" ? "warn" : ""}">
        ${item.errorKind ? `<strong>${escHtml(item.errorKind.replaceAll("_", " "))}:</strong> ` : ""}${escHtml(item.error)}
      </div>` : "";
    return `
      <div class="tl-card ${tone}" data-event-node="${escHtml(item.node)}" title="${escHtml(item.node)}">
        <div class="tl-card-head">
          <div class="tl-card-title">
            <span class="tl-icon ${tone}">${icon}</span>
            <strong>${escHtml(humanizeNode(item.node))}</strong>
            ${roundTag}${followTag}${retryTag}
          </div>
          <div class="tl-card-right">
            <span class="tl-dur">${escHtml(dur)}</span>
            <span class="tl-time">${escHtml(formatClock(item.startedAt))}</span>
          </div>
        </div>
        <div class="tl-card-meta">
          ${item.sessionName ? `<span class="tl-chip">${escHtml(formatSessionLabel(item.sessionName))}</span>` : ""}
          <span class="tl-chip model">${escHtml(formatAgentModel(item.agent))}</span>
          <span class="tl-chip outcome ${tone}">${escHtml(outcomeText)}</span>
        </div>
        ${errBox}
      </div>`;
  }

  const ev = item.ev;
  const time = formatClock(ev.ts);
  const nodeAttr = ev.node ? ` data-event-node="${escHtml(ev.node)}"` : "";
  if (ev.type === "job_created") return `<div class="sys-note">Job created · ${escHtml(ev.workflow)} · ${escHtml(ev.group)} · ${escHtml(time)}</div>`;
  if (ev.type === "job_warning") {
    return `
      <div class="tl-warn-row"${nodeAttr}>
        <span class="tl-icon warn">\u26A0</span>
        <span class="tl-warn-msg">${escHtml(ev.message)}</span>
        ${ev.provider ? `<span class="tl-chip warn">${escHtml(ev.provider)}</span>` : ""}
        <span class="tl-time">${escHtml(time)}</span>
      </div>`;
  }
  if (ev.type === "job_failed") {
    const meta = [ev.error_kind?.replaceAll("_", " "), ev.provider].filter(Boolean);
    return `
      <div class="error-banner" style="margin:0">
        <div class="tl-fail-head">
          <strong>Job failed</strong>
          ${meta.map((m) => `<span class="tl-chip danger">${escHtml(m)}</span>`).join("")}
          <span class="tl-spacer"></span>
          <span class="tl-time">${escHtml(time)}</span>
        </div>
        <div class="tl-fail-body">${escHtml(ev.error)}</div>
      </div>`;
  }
  if (ev.type.startsWith("job_")) return `<div class="stage-line">${escHtml(ev.type.replaceAll("_", " "))} · ${escHtml(time)}</div>`;
  if (ev.type === "wait_withdrawn") return `<div class="sys-note"${nodeAttr}>Wait withdrawn on ${escHtml(waitStepLabel(ev.node))} · ${escHtml(time)}</div>`;
  if (WAIT_OPENED_TYPES.has(ev.type)) {
    const w = ev.wait || {};
    const nodeLabel = waitStepRoundLabel(ev.node, item);
    const who = ev.agent ? `${nodeLabel} · ${formatAgentModel(ev.agent)}` : nodeLabel;
    const targetRef = w.diff || w.page || null;
    const links = joinRefs(w.links);
    return `
      <div class="msg agent"${nodeAttr}>
        <div class="msg-by">${w.is_escalation ? "Escalation · " : ""}${escHtml(who)} · ${escHtml(time)}</div>
        <div class="bubble">
          <div>${escHtml(w.question || "")}</div>
          ${w.context ? `<div class="bubble-detail">${escHtml(w.context)}</div>` : ""}
          ${targetRef ? `<div class="bubble-detail">${renderRef(targetRef)}</div>` : ""}
          ${links ? `<div class="bubble-foot">${links}</div>` : ""}
        </div>
      </div>`;
  }
  if (ev.type === "reply_recorded") {
    const r = ev.reply || {};
    let body = "";
    if (r.type === "text") body = escHtml(r.text || "");
    else if (r.type === "choice") body = `<strong>${escHtml(r.choice)}</strong>${r.note ? `<div class="bubble-detail">${escHtml(r.note)}</div>` : ""}`;
    else if (r.type === "code_review" || r.type === "html_review") {
      const n = Array.isArray(r.comments) ? r.comments.length : 0;
      body = `<strong>${r.approved ? "Approved" : "Changes requested"}</strong>${n ? ` · ${n} comment${n === 1 ? "" : "s"}` : ""}${r.summary ? `<div class="bubble-detail">${escHtml(r.summary)}</div>` : ""}`;
    }
    return `<div class="msg human"${nodeAttr}><div class="msg-by">You · ${escHtml(waitStepLabel(ev.node))} · ${escHtml(time)}</div><div class="bubble">${body}</div></div>`;
  }
  return `<div class="sys-note">${escHtml(ev.type)} · ${escHtml(time)}</div>`;
}

function renderWarningsPanel(warnings) {
  if (!warnings.length) return "";
  const body = state.warningsOpen
    ? `<div class="warnings-list">${warnings.map((w) => `
        <div class="warning-item">
          <span class="tl-icon warn">\u26A0</span>
          <div class="warning-item-body">
            <div>${escHtml(w.message)}</div>
            <div class="warning-item-meta">
              ${w.provider ? `<span class="tl-chip warn">${escHtml(w.provider)}</span>` : ""}
              ${w.node ? `<span class="tl-chip">${escHtml(humanizeNode(w.node))}</span>` : ""}
              <span class="tl-chip">${escHtml(w.code)}</span>
              <span class="tl-time">${escHtml(formatClock(w.ts))}</span>
            </div>
          </div>
        </div>`).join("")}</div>`
    : "";
  return `
    <div class="warnings-panel">
      <button type="button" class="warnings-head" id="toggleWarningsBtn" aria-expanded="${state.warningsOpen}">
        <span>\u26A0 ${warnings.length} warning${warnings.length === 1 ? "" : "s"} (non-fatal)</span>
        <span>${state.warningsOpen ? "Hide" : "Show"}</span>
      </button>
      ${body}
    </div>`;
}

function renderThreadAndDock(scrollToBottom) {
  const thread = $("detailThread");
  const dev = selectedDevice();
  const job = state.selectedJob;
  if (!thread || !dev || !job) return;
  const nearBottom = scrollToBottom || thread.scrollHeight - thread.scrollTop - thread.clientHeight < 64;
  const items = buildTimelineItems(state.selectedEvents);
  const openItems = new Map();
  const lastClosures = new Map();
  for (const item of items) {
    const { ev } = item;
    if (!ev) continue;
    if (WAIT_OPENED_TYPES.has(ev.type)) openItems.set(ev.wait_id, item);
    if (WAIT_CLOSED_TYPES.has(ev.type)) {
      openItems.delete(ev.wait_id);
      lastClosures.set(ev.wait_id, ev);
    }
  }

  const hiddenOpenings = new Set();
  for (const { ev } of openItems.values()) {
    if (state.waitOpeningsAwaitingStatus.has(ev.seq)) hiddenOpenings.add(ev.seq);
  }
  const waits = [];
  for (const wait of unansweredWaits()) {
    const latest = openItems.get(wait.wait_id);
    const closed = lastClosures.get(wait.wait_id);
    // A status read after a closure can confirm a reopened wait, including one
    // whose opening is beyond the loaded history. Only newer closures override it.
    if (closed && closed.seq > state.waitStatusEventSeq) continue;
    const opening = latest && latest.ev.seq <= state.waitStatusEventSeq
      && !state.waitOpeningsAwaitingStatus.has(latest.ev.seq) ? latest : null;
    if (opening) hiddenOpenings.add(opening.ev.seq);
    const step = waitStepRoundLabel(wait.node, opening);
    const agent = opening?.ev.agent ? formatAgentModel(opening.ev.agent) : null;
    const session = formatSessionLabel(opening?.ev.session_name);
    waits.push({ ...wait, step, agent, session });
  }

  const active = waits.find((wait) => wait.wait_id === state.selectedWaitId) || waits[0];
  state.selectedWaitId = active?.wait_id ?? null;
  renderWaitDock(dev, job, waits, active);

  const { nodeFilter } = state;
  const filtered = items.filter((it) => (!nodeFilter || it.node === nodeFilter) && !hiddenOpenings.has(it.ev?.seq));
  let body = filtered.map(renderTimelineItem).join("");
  if (filtered.length === 0) {
    const hasDockedWait = waits.some((w) => !nodeFilter || w.node === nodeFilter);
    const message = hasDockedWait && nodeFilter && active.node !== nodeFilter ? `Select a tab for ${waitStepLabel(nodeFilter)} in the reply dock below.`
      : hasDockedWait ? "See the reply dock below for open prompts."
      : nodeFilter ? `No events recorded for "${humanizeNode(nodeFilter)}" yet.`
      : "No events recorded yet.";
    body = `<div class="sys-note">${escHtml(message)}</div>`;
  }
  const truncation = state.eventsTruncated ? `<div class="sys-note">Event history truncated at ${state.selectedEvents.length} events.</div>` : "";
  thread.innerHTML = body + truncation;
  if (nearBottom) thread.scrollTop = thread.scrollHeight;
}

function getDraft(deviceId, jobId, waitId) {
  const key = `${deviceId}:${jobId}:${waitId}`;
  if (!state.drafts.has(key)) state.drafts.set(key, { text: "", choice: "", note: "", summary: "" });
  return state.drafts.get(key);
}

function buildWaitDockHeading(waits, active) {
  const tabs = waits.length > 1
    ? `<div class="wait-tabs">${waits.map((it, i) => {
      const label = [it.step, it.agent, it.session].filter(Boolean).join(" · ");
      return `<button type="button" class="wait-tab ${it.wait_id === active.wait_id ? "active" : ""}" data-wait-tab="${escHtml(it.wait_id)}">${i + 1}. ${escHtml(label)}</button>`;
    }).join("")}</div>`
    : "";
  const badge = active.wait.is_escalation
    ? `<span class="wait-badge">Escalation</span>`
    : active.agent ? `<span class="wait-badge agent-ask">Question</span>` : "";
  const headingText = [active.agent, active.step, active.session].filter(Boolean).join(" · ");
  return `${tabs}
    <div class="wait-dock-head">
      <span class="wait-dock-title">${badge}<span class="wait-step-label">${escHtml(headingText)}</span></span>
      <span class="wait-age">${escHtml(formatAge(active.opened_at))}</span>
    </div>`;
}

function renderWaitDock(dev, job, waits, active) {
  const dock = $("detailDock");
  if (!active) {
    dock.replaceChildren();
    state.dockSignature = null;
    return;
  }
  const draft = getDraft(dev.id, job.job_id, active.wait_id);
  const composer = JSON.stringify([dev.id, job.job_id, active.wait_id, active.opened_at,
    active.wait, job.state?.input?.checkout, draft.choice]);
  const heading = buildWaitDockHeading(waits, active);
  if (state.dockSignature?.composer !== composer) {
    dock.innerHTML = buildWaitDock(job, active, draft, heading);
  } else if (state.dockSignature.heading !== heading) {
    const head = dock.querySelector(".wait-dock-head");
    dock.querySelector(".wait-tabs")?.remove();
    head.insertAdjacentHTML("beforebegin", heading);
    head.remove();
  }
  state.dockSignature = { composer, heading };
}

function buildWaitDock(job, active, draft, heading) {
  const w = active.wait;
  const renderedLinks = joinRefs(w.links, job);
  const links = renderedLinks ? `<div class="wait-links">${renderedLinks}</div>` : "";

  let composer = "";
  if (w.type === "text") {
    composer = `
      <form class="compose-row" id="waitReplyForm" data-wait-id="${escHtml(active.wait_id)}">
        <input type="text" id="waitTextInput" placeholder="Type your reply..." value="${escHtml(draft.text)}" autocomplete="off" />
        <button type="submit" class="primary">Send Reply</button>
      </form>`;
  } else if (w.type === "choice") {
    const sel = w.options.some((o) => o.id === draft.choice) ? draft.choice : (w.options[0]?.id || "");
    const notePolicy = w.options.find((o) => o.id === sel)?.note || "none";
    const opts = w.options.map((o) => `
      <label class="opt-label">
        <input type="radio" name="waitChoice" value="${escHtml(o.id)}" ${o.id === sel ? "checked" : ""} />
        <span>${escHtml(o.label)}${o.note === "required" ? " (note required)" : o.note === "optional" ? " (optional note)" : ""}</span>
      </label>`).join("");
    const noteInput = notePolicy === "none" ? "" : `<input type="text" id="waitNoteInput" placeholder="${notePolicy === "required" ? "Required note..." : "Optional note..."}" value="${escHtml(draft.note)}" autocomplete="off" />`;
    composer = `
      <form id="waitReplyForm" class="wait-form-col" data-wait-id="${escHtml(active.wait_id)}">
        <div class="opt-row">${opts}</div>
        <div class="compose-row">${noteInput}<button type="submit" class="primary">Submit Choice</button></div>
      </form>`;
  } else if (w.type === "code_review" || w.type === "html_review") {
    const targetRef = w.type === "code_review" ? w.diff : w.page;
    const label = w.type === "code_review" ? "Open Code Review" : "Open HTML Review";
    composer = `
      <div class="wait-dock-ctx">Target: ${renderRef(targetRef, job)}</div>
      <form id="waitReplyForm" class="wait-form-col" data-wait-id="${escHtml(active.wait_id)}">
        <div class="compose-row">
          <button type="button" class="primary ext-link" data-open-review="${escHtml(active.wait_id)}"><span>${label}</span>${EXT_LINK_ICON}</button>
          <button type="button" class="secondary" data-review-approve="true">Quick Approve</button>
          <button type="button" class="secondary" data-review-approve="false">Request Changes</button>
          <span class="wait-links" id="openReviewLink"></span>
        </div>
        <textarea id="waitSummaryInput" rows="2" placeholder="Optional summary for quick approve/request changes, or click Open Review above for inline comments...">${escHtml(draft.summary)}</textarea>
      </form>`;
  }

  return `
    <div class="wait-dock">
      ${heading}
      <p class="wait-dock-prompt">${escHtml(w.question)}</p>
      ${w.context ? `<pre class="wait-dock-ctx">${escHtml(w.context)}</pre>` : ""}
      ${links}
      ${composer}
      <div class="dock-error" id="dockError" role="alert"></div>
    </div>`;
}

function renderDetail(scrollToBottom = false) {
  const pane = $("detailPane");
  const dev = selectedDevice();
  const job = state.selectedJob;
  if (!dev || !job) {
    state.dockSignature = null;
    pane.innerHTML = `${state.errorBanner ? `<div class="error-banner" role="alert">${escHtml(state.errorBanner)}</div>` : ""}<div class="empty-detail">Select a job to inspect its graph, live event thread, and open waits.</div>`;
    return;
  }
  if (!$("detailHeader")) {
    pane.innerHTML = `<div id="detailHeader"></div><div id="detailDag"></div><div id="detailFilter"></div><div id="detailError"></div><div id="detailWarnings"></div><div class="thread" id="detailThread"></div><div id="detailDock"></div>`;
  }
  const wf = dev.workflowMap.get(job.workflow);
  const dis = state.busyAction ? "disabled" : "";
  const warnings = state.selectedEvents.filter((ev) => ev.type === "job_warning");
  const warnCount = Math.max(warnings.length, job.warning_count || 0);
  const devDotClass = dev.status === "live" ? "live" : (dev.status === "offline" ? "offline" : "reconnecting");
  $("detailHeader").innerHTML = `
    <div class="detail-header">
      <div>
        <button type="button" class="text-btn mobile-back" id="mobileBackBtn">\u2190 Jobs</button>
        <h2 class="detail-title">${escHtml(jobTitle(job))}</h2>
        <div class="detail-meta">
          ${phasePill(job.phase)}<span>${escHtml(job.group)}</span>
          <span class="device-tag" title="Running on ${escHtml(dev.name)} (${escHtml(dev.status)})"><span class="dev-dot ${devDotClass}"></span>${escHtml(dev.name)}</span>
          <span>${escHtml(job.workflow)}</span>
          <button type="button" class="copy-id-btn" data-copy-id="${escHtml(job.job_id)}" title="Copy full job ID: ${escHtml(job.job_id)}">${escHtml(shortId(job.job_id))} · Copy</button>
          ${warnCount > 0 ? `<button type="button" class="warn-chip" data-toggle-warnings title="Toggle non-fatal warnings">\u26A0 ${warnCount} warning${warnCount === 1 ? "" : "s"}</button>` : ""}
          <span>updated ${escHtml(formatAge(job.updated_at))}</span>
        </div>
      </div>
      <div class="detail-actions">
        ${wf ? `<button type="button" class="text-btn ${state.dagOpen ? "active" : ""}" id="toggleDagBtn">DAG</button>` : ""}
        ${PAUSABLE.has(job.phase) ? `<button type="button" class="text-btn" data-control="pause" ${dis}>Pause</button>` : ""}
        ${RESUMABLE.has(job.phase) ? `<button type="button" class="text-btn" data-control="resume" ${dis}>Resume</button>` : ""}
        ${!NON_ABANDONABLE.has(job.phase) ? `<button type="button" class="text-btn danger" data-control="abandon" ${dis}>Abandon</button>` : ""}
      </div>
    </div>`;

  $("detailDag").innerHTML = wf && state.dagOpen ? `
    <div class="dag-panel">
      <div class="dag-bar">
        <span>Workflow graph · click a node to filter events</span>
        <div class="dag-legend">
          <span><span class="phase-dot" style="background:var(--ok)"></span>Done</span>
          <span><span class="phase-dot" style="background:var(--accent)"></span>Active</span>
          <span><span class="phase-dot" style="background:var(--wait)"></span>Waiting</span>
        </div>
      </div>
      <div class="dag-scroll">${renderDagSvg(wf, job, state.selectedEvents, state.nodeFilter)}</div>
    </div>` : "";

  $("detailFilter").innerHTML = state.nodeFilter ? `
    <div class="filter-banner">
      <span>Filtered to step: <strong>${escHtml(humanizeNode(state.nodeFilter))}</strong> <code>${escHtml(state.nodeFilter)}</code></span>
      <button type="button" class="text-btn" id="clearNodeFilterBtn">Show All</button>
    </div>` : "";

  const errText = state.errorBanner || job.last_error;
  $("detailError").innerHTML = errText ? `<div class="error-banner" role="alert">${escHtml(errText)}</div>` : "";
  $("detailWarnings").innerHTML = renderWarningsPanel(warnings);

  renderThreadAndDock(scrollToBottom);
}

// --- Actions & Modals ---

function openModal(html, { wide = false } = {}) {
  $("modalBody").classList.toggle("wide", wide);
  $("modalBody").innerHTML = html;
  $("modalBg").classList.add("open");
  $("modalBg").setAttribute("aria-hidden", "false");
}

function closeModal() {
  state.modal = null;
  $("modalBg").classList.remove("open");
  $("modalBg").setAttribute("aria-hidden", "true");
  $("modalBody").classList.remove("wide");
  $("modalBody").innerHTML = "";
}

async function openArtifactViewer(name, label) {
  const dev = selectedDevice();
  const job = state.selectedJob;
  if (!dev || !job) return;
  const reqId = Symbol("artifact");
  state.modal = { kind: "view_artifact", reqId };
  openModal(
    `<h3>${escHtml(label || name)}</h3>
     <div class="file-modal-path">${escHtml(name)}</div>
     <pre class="file-modal-body" id="fileModalBody">Loading...</pre>
     <div class="modal-foot"><button type="button" class="secondary" id="modalCancelBtn">Close</button></div>`,
    { wide: true },
  );
  try {
    const res = await fetch(`${dev.baseUrl}/api/jobs/${job.job_id}/artifacts/${encodeURIComponent(name)}`);
    const text = await res.text();
    if (state.modal?.reqId !== reqId) return;
    const body = $("fileModalBody");
    if (!body) return;
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      try { msg = JSON.parse(text).message || msg; } catch {}
      body.textContent = `Could not load artifact: ${msg}`;
      return;
    }
    body.textContent = text;
  } catch (err) {
    if (state.modal?.reqId !== reqId) return;
    if ($("fileModalBody")) $("fileModalBody").textContent = `Could not load artifact: ${err.message}`;
  }
}

function renderConnectedDevicesList() {
  const el = $("manageDevicesList");
  if (!el) return;
  el.innerHTML = state.devices.map((dev) => {
    const dotClass = dev.status === "live" ? "live" : (dev.status === "offline" ? "offline" : "reconnecting");
    return `
      <div class="manage-dev-row">
        <div class="manage-dev-info">
          <span class="manage-dev-name"><span class="dev-dot ${dotClass}"></span>${escHtml(dev.name)}</span>
          <span class="manage-dev-url">${escHtml(dev.isLocal ? window.location.origin : dev.baseUrl)} · ${escHtml(dev.status)}</span>
        </div>
        ${dev.isLocal
          ? `<span class="manage-dev-badge">This host</span>`
          : `<button type="button" class="text-btn danger" data-remove-device="${escHtml(dev.id)}" aria-label="Remove ${escHtml(dev.name)}">Remove</button>`}
      </div>`;
  }).join("");
}

async function loadDiscoverPeers() {
  const el = $("discoverPeers");
  if (!el) return;
  try {
    const res = await api("GET", "/api/devices/discover");
    if (state.modal?.kind !== "manage_devices" || !$("discoverPeers")) return;
    const peers = res.peers || [];
    $("discoverPeers").innerHTML = peers.length === 0
      ? ""
      : `<div class="rail-section-title" style="padding:0 0 4px">Tailscale Peers (1-tap add)</div>` +
        peers.map((p) => `
          <button type="button" class="discover-btn" data-add-peer-name="${escHtml(p.name)}" data-add-peer-url="${escHtml(p.url)}">
            <span class="nav-label"><span class="dev-dot ${p.online ? "live" : "offline"}"></span><strong>${escHtml(p.name)}</strong></span>
            <span class="discover-url">${escHtml(p.url)}</span>
          </button>`).join("");
  } catch {
    if ($("discoverPeers")) $("discoverPeers").innerHTML = "";
  }
}

async function openManageDevicesModal() {
  state.modal = { kind: "manage_devices" };
  openModal(`
    <h3>Manage Devices</h3>
    <p>Stream jobs directly from multiple <code>stew-engine serve</code> hosts over Tailscale HTTPS.</p>
    <div class="rail-section-title" style="padding:0 0 6px">Connected Devices</div>
    <div id="manageDevicesList" class="manage-dev-list"></div>
    <div id="discoverPeers" class="discover-list"><span class="sys-note">Checking Tailscale peers...</span></div>
    <div class="rail-section-title" style="padding:0 0 6px">Add Device</div>
    <form id="addDeviceForm" class="wait-form-col">
      <input type="text" id="deviceNameInput" placeholder="Display name (e.g. MacBook)" autocomplete="off" required />
      <input type="text" id="deviceUrlInput" placeholder="Origin URL (e.g. https://laptop.example.ts.net)" autocomplete="off" required />
      <div class="dock-error" id="modalError" role="alert"></div>
      <div class="modal-foot">
        <button type="button" class="secondary" id="modalCancelBtn">Done</button>
        <button type="submit" class="primary">Add Device</button>
      </div>
    </form>`);
  renderConnectedDevicesList();
  await loadDiscoverPeers();
}

async function submitAddDevice(name, url) {
  if (state.submittingModal) return;
  if (url.replace(/\/+$/, "") === window.location.origin) {
    if ($("modalError")) $("modalError").textContent = "This host is already connected locally.";
    return;
  }
  state.submittingModal = true;
  if ($("modalError")) $("modalError").textContent = "";
  try {
    const created = await api("POST", "/api/devices", { name, url });
    const dev = createDeviceEntry({ id: created.device_id, isLocal: false, name: created.name, baseUrl: created.url });
    state.devices.push(dev);
    if ($("deviceNameInput")) $("deviceNameInput").value = "";
    if ($("deviceUrlInput")) $("deviceUrlInput").value = "";
    updateLivePill();
    renderRail();
    renderList();
    if (state.modal?.kind === "manage_devices") {
      renderConnectedDevicesList();
      loadDiscoverPeers();
    }
    await startDevice(dev);
  } catch (err) {
    if ($("modalError")) $("modalError").textContent = err.message;
  } finally {
    state.submittingModal = false;
  }
}

async function removeRemoteDevice(deviceId) {
  const dev = getDevice(deviceId);
  if (!dev || dev.isLocal) return;
  if ($("modalError")) $("modalError").textContent = "";
  try {
    await api("DELETE", `/api/devices/${encodeURIComponent(deviceId)}`);
    disconnectDevice(dev);
    state.devices = state.devices.filter((d) => d.id !== deviceId);
    if (state.deviceFilter === deviceId) state.deviceFilter = null;
    if (state.selectedDeviceId === deviceId) {
      state.selectedDeviceId = null;
      state.selectedJobId = null;
      state.selectedJob = null;
      state.selectedEvents = [];
      state.waitStatusEventSeq = 0;
      state.waitOpeningsAwaitingStatus = new Set();
      renderDetail(true);
    }
    updateLivePill();
    renderRail();
    renderList();
    if (state.modal?.kind === "manage_devices") {
      renderConnectedDevicesList();
      loadDiscoverPeers();
    }
  } catch (err) {
    if ($("modalError")) {
      $("modalError").textContent = `Failed to remove device: ${err.message}`;
    } else {
      state.errorBanner = `Failed to remove device: ${err.message}`;
      renderDetail(false);
    }
  }
}

async function runControlAction(action) {
  const dev = selectedDevice();
  const job = state.selectedJob;
  if (!dev || !job || state.busyAction) return;
  if (action === "abandon") {
    state.modal = { kind: "abandon", deviceId: dev.id, job };
    openModal(`
      <h3>Abandon job?</h3>
      <p>This requests terminal abandonment for <strong>${escHtml(jobTitle(job))}</strong> (${escHtml(shortId(job.job_id))}). Active turns will be cancelled and the job cannot be resumed.</p>
      <div class="dock-error" id="modalError" role="alert"></div>
      <div class="modal-foot">
        <button type="button" class="secondary" id="modalCancelBtn">Cancel</button>
        <button type="button" class="primary danger-fill" id="confirmAbandonBtn">Abandon Job</button>
      </div>`);
    return;
  }
  const jobId = job.job_id;
  state.busyAction = true;
  state.errorBanner = null;
  renderDetail(false);
  const eventSeqAtRequest = latestSelectedEventSeq();
  try {
    const updated = await api("POST", `/api/jobs/${jobId}/${action}`, undefined, dev.baseUrl);
    if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId
      && !acceptSelectedJob(updated, eventSeqAtRequest)) await refreshSelectedJob();
    await refreshDevice(dev);
  } catch (err) {
    if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) state.errorBanner = err.message;
  } finally {
    state.busyAction = false;
    renderDetail(state.selectedDeviceId === dev.id && state.selectedJobId === jobId);
  }
}

async function submitWaitReply(waitId, value) {
  const dev = selectedDevice();
  const job = state.selectedJob;
  const pending = job?.pending_waits?.find((w) => w.wait_id === waitId);
  if (!dev || !job || !pending || state.submittingWait) return;
  const jobId = job.job_id;
  state.submittingWait = true;
  const btns = [...document.querySelectorAll("#waitReplyForm button")];
  btns.forEach((b) => { b.disabled = true; });
  if ($("dockError")) $("dockError").textContent = "";
  const eventSeqAtRequest = latestSelectedEventSeq();
  try {
    const payload = pending.wait.version ? { value, version: pending.wait.version } : { value };
    const updated = await api("POST", `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/reply`, payload, dev.baseUrl);
    state.drafts.delete(`${dev.id}:${jobId}:${waitId}`);
    if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) acceptSelectedJob(updated, eventSeqAtRequest);
    await refreshDevice(dev);
    if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) await refreshSelectedJob(true);
  } catch (err) {
    if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) {
      if ($("dockError")) $("dockError").textContent = err.message;
      if (err.status === 409) await refreshSelectedJob(true);
    }
  } finally {
    state.submittingWait = false;
    btns.forEach((b) => { b.disabled = false; });
  }
}

// --- Event Wiring & Boot ---

function closeDropdowns() {
  document.querySelectorAll(".custom-select.open").forEach((el) => {
    el.classList.remove("open");
    el.querySelector(".custom-select-btn")?.setAttribute("aria-expanded", "false");
  });
}

function wireEvents() {
  $("famSwiss").addEventListener("click", () => { state.family = "swiss"; applyTheme(); });
  $("famClassic").addEventListener("click", () => { state.family = "classic"; applyTheme(); });
  $("modeLight").addEventListener("click", () => { state.mode = "light"; applyTheme(); });
  $("modeDark").addEventListener("click", () => { state.mode = "dark"; applyTheme(); });
  $("mobileMenuBtn").addEventListener("click", () => $("shell").classList.toggle("rail-open"));
  $("livePill").addEventListener("click", () => openManageDevicesModal());

  $("rail").addEventListener("click", (e) => {
    const devBtn = e.target.closest("[data-device-filter]");
    if (devBtn) {
      const id = devBtn.dataset.deviceFilter;
      state.deviceFilter = state.deviceFilter === id ? null : id;
      $("shell").classList.remove("rail-open", "show-detail");
      renderRail();
      renderList();
      return;
    }
    const btn = e.target.closest("[data-scope]");
    if (!btn) return;
    state.scope = btn.dataset.scope;
    $("shell").classList.remove("rail-open", "show-detail");
    renderRail();
    renderList();
  });

  $("listPane").addEventListener("click", (e) => {
    const tab = e.target.closest("[data-group-tab]");
    if (tab) { state.groupTab = tab.dataset.groupTab; renderList(); return; }
    const sortBtn = e.target.closest("#sortSelectBtn");
    if (sortBtn) {
      e.stopPropagation();
      sortBtn.setAttribute("aria-expanded", String($("sortSelect").classList.toggle("open")));
      return;
    }
    const opt = e.target.closest("[data-sort]");
    if (opt) { state.sortBy = opt.dataset.sort; closeDropdowns(); renderList(); return; }
    const row = e.target.closest("[data-job-id]");
    if (row) selectJob(row.dataset.jobDevice || "local", row.dataset.jobId, { openMobileDetail: true });
  });

  $("detailPane").addEventListener("click", (e) => {
    if (e.target.closest("#mobileBackBtn")) { $("shell").classList.remove("show-detail"); return; }
    if (e.target.closest("#toggleDagBtn")) { state.dagOpen = !state.dagOpen; renderDetail(false); return; }
    if (e.target.closest("#toggleWarningsBtn") || e.target.closest("[data-toggle-warnings]")) {
      state.warningsOpen = !state.warningsOpen;
      renderDetail(false);
      return;
    }
    if (e.target.closest("#clearNodeFilterBtn")) { state.nodeFilter = null; renderDetail(false); return; }
    const copyBtn = e.target.closest("[data-copy-id]");
    if (copyBtn) {
      const fullId = copyBtn.dataset.copyId;
      copyToClipboard(fullId).then(() => {
        copyBtn.textContent = `${shortId(fullId)} · Copied`;
        window.setTimeout(() => {
          if (copyBtn.isConnected) copyBtn.textContent = `${shortId(fullId)} · Copy`;
        }, 1200);
      }).catch(() => {});
      return;
    }
    const dagNode = e.target.closest(".dag-node[data-node]");
    if (dagNode) { state.nodeFilter = state.nodeFilter === dagNode.dataset.node ? null : dagNode.dataset.node; renderDetail(false); return; }
    const ctrl = e.target.closest("[data-control]");
    if (ctrl) { runControlAction(ctrl.dataset.control); return; }
    const waitTab = e.target.closest("[data-wait-tab]");
    if (waitTab) { state.selectedWaitId = waitTab.dataset.waitTab; renderDetail(true); return; }
    const viewArtBtn = e.target.closest("[data-view-artifact]");
    if (viewArtBtn) {
      openArtifactViewer(viewArtBtn.dataset.viewArtifact, viewArtBtn.dataset.viewLabel);
      return;
    }
    const openReviewBtn = e.target.closest("[data-open-review]");
    const dev = selectedDevice();
    if (openReviewBtn && dev && state.selectedJob) {
      const waitId = openReviewBtn.dataset.openReview;
      const jobId = state.selectedJob.job_id;
      openReviewBtn.disabled = true;
      if ($("dockError")) $("dockError").textContent = "";
      const popup = window.open("", "_blank");
      if (popup) popup.opener = null;
      api("POST", `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`, undefined, dev.baseUrl)
        .then((res) => {
          const href = safeHref(res.url);
          if (!href) throw new Error("Review launcher returned an invalid URL");
          if (popup && !popup.closed) popup.location.href = href;
          if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId && $("openReviewLink")) {
            $("openReviewLink").innerHTML = `<a class="ext-link" href="${escHtml(href)}" target="_blank" rel="noopener noreferrer"><span>Open active review</span>${EXT_LINK_ICON}</a>`;
          }
        })
        .catch((err) => {
          if (popup && !popup.closed) popup.close();
          if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId && $("dockError")) {
            $("dockError").textContent = err.message;
          }
        })
        .finally(() => { openReviewBtn.disabled = false; });
      return;
    }
    const reviewBtn = e.target.closest("[data-review-approve]");
    if (reviewBtn) {
      const form = $("waitReplyForm");
      const pending = state.selectedJob?.pending_waits?.find((w) => w.wait_id === form?.dataset.waitId);
      if (!pending) return;
      const approved = reviewBtn.dataset.reviewApprove === "true";
      const summary = ($("waitSummaryInput")?.value || "").trim();
      if (!approved && !summary) { $("dockError").textContent = "Please provide a summary when requesting changes."; return; }
      submitWaitReply(pending.wait_id, { type: pending.wait.type, approved, comments: [], ...(summary ? { summary } : {}) });
    }
  });

  $("detailPane").addEventListener("keydown", (e) => {
    const dagNode = e.target.closest(".dag-node[data-node]");
    if (dagNode && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      state.nodeFilter = state.nodeFilter === dagNode.dataset.node ? null : dagNode.dataset.node;
      renderDetail(false);
    }
  });

  $("detailPane").addEventListener("input", (e) => {
    const form = $("waitReplyForm");
    if (!form || !state.selectedJob || !state.selectedDeviceId) return;
    const draft = getDraft(state.selectedDeviceId, state.selectedJob.job_id, form.dataset.waitId);
    if (e.target.id === "waitTextInput") draft.text = e.target.value;
    if (e.target.id === "waitNoteInput") draft.note = e.target.value;
    if (e.target.id === "waitSummaryInput") draft.summary = e.target.value;
  });

  $("detailPane").addEventListener("change", (e) => {
    const form = $("waitReplyForm");
    if (e.target.name === "waitChoice" && form && state.selectedJob && state.selectedDeviceId) {
      getDraft(state.selectedDeviceId, state.selectedJob.job_id, form.dataset.waitId).choice = e.target.value;
      renderDetail(true);
    }
  });

  $("detailPane").addEventListener("submit", (e) => {
    if (e.target.id !== "waitReplyForm") return;
    e.preventDefault();
    const waitId = e.target.dataset.waitId;
    const w = state.selectedJob?.pending_waits?.find((x) => x.wait_id === waitId)?.wait;
    if (!w) return;
    if (w.type === "text") {
      const text = ($("waitTextInput")?.value || "").trim();
      if (!text) { $("dockError").textContent = "Reply text cannot be empty."; return; }
      submitWaitReply(waitId, { type: "text", text });
    } else if (w.type === "choice") {
      const choice = e.target.querySelector('input[name="waitChoice"]:checked')?.value;
      const opt = w.options.find((o) => o.id === choice);
      const note = ($("waitNoteInput")?.value || "").trim();
      if (!opt) { $("dockError").textContent = "Please choose an option."; return; }
      if (opt.note === "required" && !note) { $("dockError").textContent = "Selected option requires a note."; return; }
      submitWaitReply(waitId, { type: "choice", choice, ...(opt.note !== "none" && note ? { note } : {}) });
    }
  });

  $("modalBg").addEventListener("click", async (e) => {
    if (e.target === $("modalBg") || e.target.closest("#modalCancelBtn")) { closeModal(); return; }
    const delBtn = e.target.closest("[data-remove-device]");
    if (delBtn && state.modal?.kind === "manage_devices") {
      await removeRemoteDevice(delBtn.dataset.removeDevice);
      return;
    }
    const peerBtn = e.target.closest("[data-add-peer-url]");
    if (peerBtn && state.modal?.kind === "manage_devices") {
      await submitAddDevice(peerBtn.dataset.addPeerName, peerBtn.dataset.addPeerUrl);
      return;
    }
    if (e.target.closest("#confirmAbandonBtn") && state.modal?.kind === "abandon") {
      if (state.submittingModal) return;
      const dev = getDevice(state.modal.deviceId);
      const jobId = state.modal.job.job_id;
      if (!dev) return;
      state.submittingModal = true;
      const btn = $("confirmAbandonBtn");
      if (btn) btn.disabled = true;
      const eventSeqAtRequest = latestSelectedEventSeq();
      try {
        const updated = await api("POST", `/api/jobs/${jobId}/abandon`, undefined, dev.baseUrl);
        closeModal();
        if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) acceptSelectedJob(updated, eventSeqAtRequest);
        await refreshDevice(dev);
        if (state.selectedDeviceId === dev.id && state.selectedJobId === jobId) await refreshSelectedJob(true);
      } catch (err) {
        if ($("modalError")) $("modalError").textContent = err.message;
      } finally {
        state.submittingModal = false;
        if (btn) btn.disabled = false;
      }
    }
  });

  $("modalBg").addEventListener("submit", async (e) => {
    if (e.target.id !== "addDeviceForm" || state.modal?.kind !== "manage_devices") return;
    e.preventDefault();
    const name = ($("deviceNameInput")?.value || "").trim();
    const url = ($("deviceUrlInput")?.value || "").trim();
    if (!name || !url) return;
    await submitAddDevice(name, url);
  });

  document.addEventListener("click", (e) => { if (!e.target.closest(".custom-select")) closeDropdowns(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeDropdowns(); if (state.modal) closeModal(); } });
}

async function boot() {
  applyTheme();
  wireEvents();
  try {
    const devRes = await api("GET", "/api/devices");
    const localName = devRes.self?.name || "This device";
    state.devices = [
      createDeviceEntry({ id: "local", isLocal: true, name: localName, baseUrl: "" }),
      ...(devRes.devices || []).map((d) =>
        createDeviceEntry({ id: d.device_id, isLocal: false, name: d.name, baseUrl: d.url })
      ),
    ];
    renderRail();
    renderList();
    renderDetail(true);
    await Promise.all(state.devices.map((dev) => startDevice(dev)));
  } catch (err) {
    $("livePill").classList.add("offline");
    $("liveText").textContent = "Error";
    $("detailPane").innerHTML = `<div class="error-banner">Failed to connect to Steward Engine: ${escHtml(err.message)}</div>`;
  }
}

boot();
