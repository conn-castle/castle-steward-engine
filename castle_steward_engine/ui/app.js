import { escHtml, renderDagSvg } from "/dag.js";

const TERMINAL = new Set(["completed", "abandoned"]);
const PAUSABLE = new Set(["queued", "running", "waiting"]);
const RESUMABLE = new Set(["paused", "failed"]);
const NON_ABANDONABLE = new Set(["completed", "abandoned", "abandoning"]);
const SSE_TYPES = [
  "job_created", "job_started", "job_waiting", "job_pausing", "job_paused", "job_resumed",
  "job_abandon_requested", "job_abandoned", "job_completed", "job_failed",
  "step_started", "step_completed", "turn_started", "turn_completed",
  "wait_opened", "agent_wait_opened", "wait_withdrawn", "reply_recorded",
];
const SORT_LABELS = { updated: "Recently updated", created: "Newest first", wait_age: "Longest waiting" };

const state = {
  family: localStorage.getItem("stew.family") === "classic" ? "classic" : "swiss",
  mode: localStorage.getItem("stew.mode") === "dark" ? "dark" : "light",
  scope: "waiting",
  groupTab: "active",
  sortBy: "updated",
  workflows: [],
  workflowMap: new Map(),
  jobs: [],
  openWaits: [],
  selectedJobId: null,
  selectedJob: null,
  selectedEvents: [],
  selectedWaitId: null,
  dagOpen: window.innerWidth > 860,
  nodeFilter: null,
  drafts: new Map(),
  dockSignature: "",
  busyAction: false,
  submittingWait: false,
  submittingModal: false,
  jobsTruncated: false,
  eventsTruncated: false,
  errorBanner: null,
  modal: null,
};

const $ = (id) => document.getElementById(id);
let refreshTimer = null;
let jobRefreshPending = false;
let eventsReloadPending = false;
let detailLoadSeq = 0;
let eventSource = null;

// --- API & formatting ---

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (method !== "GET" && method !== "HEAD") {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body === undefined ? {} : body);
  }
  const res = await fetch(path, opts);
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

const shortId = (id) => String(id || "").slice(0, 8);
const jobTitle = (job) => job.title || `${job.workflow} · ${shortId(job.job_id)}`;
const phasePill = (phase) => `<span class="phase-pill ${escHtml(phase)}"><span class="phase-dot"></span>${escHtml(phase)}</span>`;
const unansweredWaits = () => (state.selectedJob?.pending_waits || []).filter((w) => !w.answered);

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

function setSseStatus(status, label) {
  const pill = $("livePill");
  pill.classList.remove("live", "reconnecting", "offline");
  if (status !== "connecting") pill.classList.add(status);
  $("liveText").textContent = label;
}

// --- Data loading & SSE ---

async function fetchAllJobs() {
  const byId = new Map();
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = (await api("GET", `/api/jobs?limit=500&offset=${page * 500}`)).jobs || [];
    for (const job of batch) byId.set(job.job_id, job);
    if (batch.length < 500) return { jobs: [...byId.values()], truncated: false };
    truncated = true;
  }
  return { jobs: [...byId.values()], truncated };
}

async function refreshOverview() {
  const [{ jobs, truncated }, waitsRes] = await Promise.all([fetchAllJobs(), api("GET", "/api/waits")]);
  state.jobs = jobs;
  state.jobsTruncated = truncated;
  state.openWaits = waitsRes.waits || [];

  if (!state.selectedJobId) {
    const hashMatch = /^#job=([0-9a-f-]{36})$/i.exec(window.location.hash);
    const hashId = hashMatch?.[1];
    if (hashId && state.jobs.some((j) => j.job_id === hashId)) {
      await selectJob(hashId, { openMobileDetail: false });
      return;
    }
    let visible = filteredJobs();
    if (visible.length === 0 && state.scope === "waiting" && state.jobs.length > 0) {
      state.scope = state.jobs.some((j) => !TERMINAL.has(j.phase)) ? "active" : "history";
      visible = filteredJobs();
    }
    if (visible.length > 0) {
      await selectJob(visible[0].job_id, { openMobileDetail: false });
      return;
    }
  }
  renderRail();
  renderList();
}

async function fetchAllJobEvents(jobId) {
  const all = [];
  let afterSeq = 0;
  let truncated = false;
  for (let page = 0; page < 20; page++) {
    const batch = (await api("GET", `/api/jobs/${jobId}/events?after_seq=${afterSeq}&limit=2000`)).events || [];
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

async function selectJob(jobId, { openMobileDetail = true } = {}) {
  if (state.selectedJobId !== jobId) {
    state.selectedJobId = jobId;
    state.selectedJob = null;
    state.selectedEvents = [];
    state.eventsTruncated = false;
    state.nodeFilter = null;
    state.selectedWaitId = null;
    state.dockSignature = "";
    state.errorBanner = null;
  }
  const hash = jobId ? `#job=${jobId}` : window.location.pathname + window.location.search;
  if (window.location.hash !== (jobId ? `#job=${jobId}` : "")) history.replaceState(null, "", hash);
  if (openMobileDetail && window.innerWidth <= 860) $("shell").classList.add("show-detail");
  $("shell").classList.remove("rail-open");
  renderRail();
  renderList();
  await refreshSelectedJob(true);
}

async function refreshSelectedJob(reloadEvents = false) {
  const jobId = state.selectedJobId;
  const loadId = ++detailLoadSeq;
  if (!jobId) {
    state.selectedJob = null;
    state.selectedEvents = [];
    state.eventsTruncated = false;
    renderDetail(true);
    return;
  }
  try {
    const [job, evRes] = await Promise.all([
      api("GET", `/api/jobs/${jobId}`),
      reloadEvents ? fetchAllJobEvents(jobId) : Promise.resolve(null),
    ]);
    if (state.selectedJobId !== jobId) return;
    if (evRes !== null) {
      state.selectedEvents = mergeEvents(state.selectedEvents, evRes.events, jobId);
      state.eventsTruncated = evRes.truncated;
    }
    if (detailLoadSeq !== loadId) {
      if (evRes !== null && state.selectedJob) renderDetail(false);
      return;
    }
    state.selectedJob = job;
    if (state.errorBanner?.startsWith("Refresh failed:") || state.errorBanner?.startsWith("Stream resync failed:")) {
      state.errorBanner = null;
    }
    const waits = unansweredWaits();
    state.selectedWaitId = waits.some((w) => w.wait_id === state.selectedWaitId)
      ? state.selectedWaitId
      : (waits[0]?.wait_id ?? null);
    renderDetail(reloadEvents);
  } catch (err) {
    if (state.selectedJobId === jobId && detailLoadSeq === loadId) {
      state.errorBanner = err.message;
      renderDetail(true);
    }
  }
}

function scheduleRefresh(includeSelectedJob, reloadEvents = false) {
  if (includeSelectedJob) jobRefreshPending = true;
  if (reloadEvents) eventsReloadPending = true;
  if (refreshTimer !== null) return;
  refreshTimer = window.setTimeout(async () => {
    refreshTimer = null;
    const refreshJob = jobRefreshPending;
    const reloadEv = eventsReloadPending;
    jobRefreshPending = false;
    eventsReloadPending = false;
    try {
      await refreshOverview();
      if (refreshJob && state.selectedJobId) await refreshSelectedJob(reloadEv);
      else if (state.errorBanner?.startsWith("Refresh failed:") || state.errorBanner?.startsWith("Stream resync failed:")) {
        state.errorBanner = null;
        renderDetail(false);
      }
    } catch (err) {
      state.errorBanner = `Refresh failed: ${err.message}`;
      renderDetail(false);
    }
  }, 120);
}

function connectSse() {
  if (eventSource) eventSource.close();
  setSseStatus("connecting", "Connecting");
  const es = new EventSource("/api/events");
  eventSource = es;
  es.onopen = () => setSseStatus("live", "SSE live");
  es.onerror = () => setSseStatus(es.readyState === EventSource.CLOSED ? "offline" : "reconnecting", es.readyState === EventSource.CLOSED ? "Offline" : "Reconnecting");
  es.addEventListener("ready", () => {
    setSseStatus("live", "SSE live");
    // Re-sync after SSE subscribes (covers startup gap between REST boot and stream open, plus reconnects).
    scheduleRefresh(true, true);
  });
  es.addEventListener("reset", async () => {
    setSseStatus("live", "SSE live");
    try {
      await refreshOverview();
      if (state.selectedJobId) await refreshSelectedJob(true);
    } catch (err) {
      state.errorBanner = `Stream resync failed: ${err.message}`;
      renderDetail(false);
    }
  });
  for (const type of SSE_TYPES) {
    es.addEventListener(type, (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        const isSelected = ev.job_id === state.selectedJobId;
        if (isSelected && !state.selectedEvents.some((x) => x.seq === ev.seq)) {
          state.selectedEvents.push(ev);
          state.selectedEvents.sort((a, b) => a.seq - b.seq);
          renderThreadOnly(false);
        }
        scheduleRefresh(isSelected);
      } catch {
        scheduleRefresh(true, true);
      }
    });
  }
}

// --- Filtering & sorting ---

function oldestWaitByJob() {
  const map = new Map();
  for (const w of state.openWaits) {
    const ts = Date.parse(w.opened_at);
    if (!Number.isNaN(ts) && (map.get(w.job_id) ?? Infinity) > ts) map.set(w.job_id, ts);
  }
  return map;
}

function filteredJobs() {
  const waitMap = oldestWaitByJob();
  let list = state.jobs.filter((j) => {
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
      const wa = waitMap.get(a.job_id) ?? Infinity;
      const wb = waitMap.get(b.job_id) ?? Infinity;
      if (wa !== wb) return wa - wb;
    }
    return Date.parse(b.updated_at) - Date.parse(a.updated_at);
  });
}

// --- Render: Rail & List ---

function renderRail() {
  const waitingCount = state.jobs.filter((j) => j.phase === "waiting").length;
  const activeCount = state.jobs.filter((j) => !TERMINAL.has(j.phase)).length;
  const groups = new Map();
  for (const job of state.jobs) {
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
  $("rail").innerHTML = `
    <div>
      <div class="rail-section-title">Overview</div>
      ${navBtn("waiting", "Waiting on You", waitingCount, waitingCount > 0)}
      ${navBtn("active", "All Active Jobs", activeCount)}
      ${navBtn("history", "History", state.jobs.length - activeCount)}
    </div>
    <div>
      <div class="rail-section-title">Groups</div>
      ${groupHtml}
    </div>`;
}

function renderList() {
  const jobs = filteredJobs();
  const waitMap = oldestWaitByJob();
  const isGroup = state.scope.startsWith("group:");
  const heading = { waiting: "Waiting on You", active: "All Active Jobs", history: "History" }[state.scope] || state.scope.slice(6);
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
  const rows = jobs.length === 0
    ? `<div class="empty-list">No jobs in this view.</div>`
    : jobs.map((job) => {
        const waitTs = waitMap.get(job.job_id);
        const ageIso = waitTs ? new Date(waitTs).toISOString() : job.updated_at;
        return `
          <button type="button" class="row-item ${job.job_id === state.selectedJobId ? "selected" : ""}" data-job-id="${escHtml(job.job_id)}">
            <div class="row-top">
              <span class="row-group">${escHtml(job.group)}</span>
              <span class="row-age ${waitTs !== undefined ? "urgent" : ""}">${escHtml(formatAge(ageIso))}</span>
            </div>
            <div class="row-title">${escHtml(jobTitle(job))}</div>
            <div class="row-meta">${phasePill(job.phase)}<span>${escHtml(job.workflow)} · ${escHtml(shortId(job.job_id))}</span></div>
          </button>`;
      }).join("");
  $("listPane").innerHTML = `
    <div class="list-header">
      <div class="list-heading" title="${escHtml(heading)}">${escHtml(heading)}</div>
      <div class="list-subcontrols">${groupTabs}${sortMenu}</div>
    </div>
    <div class="list-scroll">${rows}${state.jobsTruncated ? `<div class="empty-list">Showing first ${state.jobs.length} jobs (list truncated).</div>` : ""}</div>`;
}

// --- Render: Detail, Thread & Wait Dock ---

function renderRef(ref) {
  if (!ref || typeof ref !== "object") return "";
  if (ref.type === "link") {
    const href = safeHref(ref.url);
    const label = ref.label || ref.url;
    return href ? `<a href="${escHtml(href)}" target="_blank" rel="noopener noreferrer">${escHtml(label)}</a>` : `<span>${escHtml(label)}</span>`;
  }
  if (ref.type === "file" || ref.type === "patch") return `<code>${escHtml(ref.label ? `${ref.label}: ${ref.path}` : ref.path)}</code>`;
  if (ref.type === "commit_diff") return `<code>${escHtml(ref.label ? `${ref.label}: ` : "")}${escHtml(ref.repo)} (${escHtml(ref.base)}${ref.merge_base ? "..." : ".."}${escHtml(ref.head)})</code>`;
  if (ref.type === "working_tree_diff") return `<code>${escHtml(ref.label ? `${ref.label}: ` : "")}${escHtml(ref.repo)} (vs ${escHtml(ref.base)})</code>`;
  return "";
}

function renderEventItem(ev) {
  const time = formatClock(ev.ts);
  const nodeAttr = ev.node ? ` data-event-node="${escHtml(ev.node)}"` : "";
  if (ev.type === "job_created") return `<div class="sys-note">Job created · ${escHtml(ev.workflow)} · ${escHtml(ev.group)} · ${escHtml(time)}</div>`;
  if (ev.type === "job_failed") return `<div class="error-banner" style="margin:0">Job failed (${escHtml(time)}): ${escHtml(ev.error)}</div>`;
  if (ev.type.startsWith("job_")) return `<div class="stage-line">${escHtml(ev.type.replaceAll("_", " "))} · ${escHtml(time)}</div>`;
  if (ev.type === "step_started" || ev.type === "step_completed") {
    return `<div class="step-row"${nodeAttr}>${ev.type === "step_started" ? "Started" : "Completed"} step <strong>${escHtml(ev.node)}</strong> · ${escHtml(time)}</div>`;
  }
  if (ev.type === "turn_started" || ev.type === "turn_completed") {
    const spec = ev.agent ? [ev.agent.agent, ev.agent.model, ev.agent.reasoning_effort].filter(Boolean).join(" / ") : "agent";
    const tail = ev.type === "turn_completed" ? ` -> ${ev.status} (${ev.outcome})` : " (running)";
    return `<div class="step-row"${nodeAttr}>Turn #${escHtml(ev.attempt)} · <strong>${escHtml(ev.node)}</strong> [${escHtml(ev.session_name)}] · ${escHtml(spec)}${escHtml(tail)} · ${escHtml(time)}</div>`;
  }
  if (ev.type === "wait_withdrawn") return `<div class="sys-note"${nodeAttr}>Wait withdrawn on ${escHtml(ev.node)} · ${escHtml(time)}</div>`;
  if (ev.type === "wait_opened" || ev.type === "agent_wait_opened") {
    const w = ev.wait || {};
    const who = ev.type === "agent_wait_opened" && ev.agent ? `${ev.node} · ${ev.agent.agent}${ev.agent.model ? `/${ev.agent.model}` : ""}` : ev.node;
    const targetRef = w.diff || w.page || null;
    const links = (w.links || []).map(renderRef).filter(Boolean).join(" · ");
    return `
      <div class="msg agent"${nodeAttr}>
        <div class="msg-by">${escHtml(who)} · ${escHtml(w.type || "wait")} · ${escHtml(time)}</div>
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
    return `<div class="msg human"${nodeAttr}><div class="msg-by">You · ${escHtml(ev.node)} · ${escHtml(time)}</div><div class="bubble">${body}</div></div>`;
  }
  return `<div class="sys-note">${escHtml(ev.type)} · ${escHtml(time)}</div>`;
}

function renderThreadOnly(forceScrollBottom = false) {
  const thread = $("detailThread");
  if (!thread) return;
  const nearBottom = forceScrollBottom || thread.scrollHeight - thread.scrollTop - thread.clientHeight < 64;
  const events = state.nodeFilter ? state.selectedEvents.filter((ev) => ev.node === state.nodeFilter) : state.selectedEvents;
  thread.innerHTML = events.length === 0
    ? `<div class="sys-note">${state.nodeFilter ? `No events recorded for node "${escHtml(state.nodeFilter)}" yet.` : "No events recorded yet."}</div>`
    : events.map(renderEventItem).join("") + (state.eventsTruncated ? `<div class="sys-note">Event history truncated at ${state.selectedEvents.length} events.</div>` : "");
  if (nearBottom) thread.scrollTop = thread.scrollHeight;
}

function getDraft(jobId, waitId) {
  const key = `${jobId}:${waitId}`;
  if (!state.drafts.has(key)) state.drafts.set(key, { text: "", choice: "", note: "", summary: "" });
  return state.drafts.get(key);
}

function buildWaitDock(job) {
  const waits = unansweredWaits();
  if (waits.length === 0) return "";
  const active = waits.find((w) => w.wait_id === state.selectedWaitId) || waits[0];
  const w = active.wait;
  const draft = getDraft(job.job_id, active.wait_id);
  const tabs = waits.length > 1
    ? `<div class="wait-tabs">${waits.map((it, i) => `<button type="button" class="wait-tab ${it.wait_id === active.wait_id ? "active" : ""}" data-wait-tab="${escHtml(it.wait_id)}">${i + 1}. ${escHtml(it.node)}</button>`).join("")}</div>`
    : "";
  const links = w.links?.length ? `<div class="wait-links">${w.links.map(renderRef).filter(Boolean).join(" · ")}</div>` : "";

  let composer = "";
  if (w.type === "text") {
    composer = `
      <form class="compose-row" id="waitReplyForm" data-wait-id="${escHtml(active.wait_id)}">
        <input type="text" id="waitTextInput" placeholder="Type your reply..." value="${escHtml(draft.text)}" autocomplete="off" />
        <button type="submit" class="primary">Send Reply</button>
      </form>`;
  } else if (w.type === "choice") {
    const sel = w.options.some((o) => o.id === draft.choice) ? draft.choice : (w.options[0]?.id || "");
    draft.choice = sel;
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
    const label = w.type === "code_review" ? "Open Code Review \u2197" : "Open HTML Review \u2197";
    composer = `
      <div class="wait-dock-ctx">Target: ${renderRef(targetRef)}</div>
      <form id="waitReplyForm" class="wait-form-col" data-wait-id="${escHtml(active.wait_id)}">
        <div class="compose-row">
          <button type="button" class="primary" data-open-review="${escHtml(active.wait_id)}">${label}</button>
          <button type="button" class="secondary" data-review-approve="true">Quick Approve</button>
          <button type="button" class="secondary" data-review-approve="false">Request Changes</button>
          <span class="wait-links" id="openReviewLink"></span>
        </div>
        <textarea id="waitSummaryInput" rows="2" placeholder="Optional summary for quick approve/request changes, or click Open Review above for inline comments...">${escHtml(draft.summary)}</textarea>
      </form>`;
  }

  return `
    <div class="wait-dock">
      ${tabs}
      <div class="wait-dock-head">
        <span>${w.is_escalation ? "Escalation · " : ""}${escHtml(active.node)} · ${escHtml(w.type)}</span>
        <span>${escHtml(formatAge(active.opened_at))}</span>
      </div>
      <p class="wait-dock-prompt">${escHtml(w.question)}</p>
      ${w.context ? `<pre class="wait-dock-ctx">${escHtml(w.context)}</pre>` : ""}
      ${links}
      ${composer}
      <div class="dock-error" id="dockError" role="alert"></div>
    </div>`;
}

function renderDetail(forceDock = false) {
  const pane = $("detailPane");
  const job = state.selectedJob;
  if (!job) {
    state.dockSignature = "";
    pane.innerHTML = `<div class="empty-detail">Select a job to inspect its graph, live event thread, and open waits.</div>`;
    return;
  }
  if (!$("detailHeader")) {
    pane.innerHTML = `<div id="detailHeader"></div><div id="detailDag"></div><div id="detailFilter"></div><div id="detailError"></div><div class="thread" id="detailThread"></div><div id="detailDock"></div>`;
  }
  const wf = state.workflowMap.get(job.workflow);
  const dis = state.busyAction ? "disabled" : "";
  $("detailHeader").innerHTML = `
    <div class="detail-header">
      <div>
        <button type="button" class="text-btn mobile-back" id="mobileBackBtn">\u2190 Jobs</button>
        <h2 class="detail-title">${escHtml(jobTitle(job))}</h2>
        <div class="detail-meta">
          ${phasePill(job.phase)}<span>${escHtml(job.group)}</span><span>${escHtml(job.workflow)}</span>
          <span title="${escHtml(job.job_id)}">${escHtml(shortId(job.job_id))}</span>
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
      <span>Filtered to node: <strong>${escHtml(state.nodeFilter)}</strong></span>
      <button type="button" class="text-btn" id="clearNodeFilterBtn">Show All</button>
    </div>` : "";

  const errText = state.errorBanner || job.last_error;
  $("detailError").innerHTML = errText ? `<div class="error-banner" role="alert">${escHtml(errText)}</div>` : "";

  const sig = `${job.job_id}|${state.selectedWaitId || ""}|${unansweredWaits().map((w) => `${w.wait_id}:${w.wait.version || ""}`).join(",")}`;
  if (forceDock || sig !== state.dockSignature) {
    state.dockSignature = sig;
    $("detailDock").innerHTML = buildWaitDock(job);
  }
  renderThreadOnly(forceDock);
}

// --- Actions & Modals ---

async function runControlAction(action) {
  const job = state.selectedJob;
  if (!job || state.busyAction) return;
  if (action === "abandon") {
    state.modal = { kind: "abandon", job };
    $("modalBody").innerHTML = `
      <h3>Abandon job?</h3>
      <p>This requests terminal abandonment for <strong>${escHtml(jobTitle(job))}</strong> (${escHtml(shortId(job.job_id))}). Active turns will be cancelled and the job cannot be resumed.</p>
      <div class="dock-error" id="modalError" role="alert"></div>
      <div class="modal-foot">
        <button type="button" class="secondary" id="modalCancelBtn">Cancel</button>
        <button type="button" class="primary danger-fill" id="confirmAbandonBtn">Abandon Job</button>
      </div>`;
    $("modalBg").classList.add("open");
    $("modalBg").setAttribute("aria-hidden", "false");
    return;
  }
  const jobId = job.job_id;
  state.busyAction = true;
  state.errorBanner = null;
  renderDetail(false);
  try {
    const updated = await api("POST", `/api/jobs/${jobId}/${action}`);
    if (state.selectedJobId === jobId) state.selectedJob = updated;
    await refreshOverview();
  } catch (err) {
    if (state.selectedJobId === jobId) state.errorBanner = err.message;
  } finally {
    state.busyAction = false;
    renderDetail(state.selectedJobId === jobId);
  }
}

async function submitWaitReply(waitId, value) {
  const job = state.selectedJob;
  const pending = job?.pending_waits?.find((w) => w.wait_id === waitId);
  if (!job || !pending || state.submittingWait) return;
  const jobId = job.job_id;
  state.submittingWait = true;
  const btns = [...document.querySelectorAll("#waitReplyForm button")];
  btns.forEach((b) => { b.disabled = true; });
  if ($("dockError")) $("dockError").textContent = "";
  try {
    const payload = pending.wait.version ? { value, version: pending.wait.version } : { value };
    const updated = await api("POST", `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/reply`, payload);
    state.drafts.delete(`${jobId}:${waitId}`);
    if (state.selectedJobId === jobId) state.selectedJob = updated;
    await refreshOverview();
    if (state.selectedJobId === jobId) await refreshSelectedJob(true);
  } catch (err) {
    if (state.selectedJobId === jobId) {
      if ($("dockError")) $("dockError").textContent = err.message;
      if (err.status === 409) await refreshSelectedJob(true);
    }
  } finally {
    state.submittingWait = false;
    btns.forEach((b) => { b.disabled = false; });
  }
}

function closeModal() {
  state.modal = null;
  $("modalBg").classList.remove("open");
  $("modalBg").setAttribute("aria-hidden", "true");
  $("modalBody").innerHTML = "";
}

function resolveSchemaProp(prop, defs) {
  if (!prop || typeof prop !== "object") return { type: "string" };
  if (prop.$ref) return resolveSchemaProp(defs[prop.$ref.replace(/^#\/\$defs\//, "")], defs);
  if (Array.isArray(prop.anyOf)) {
    const inner = prop.anyOf.find((x) => x && x.type !== "null");
    if (inner) return { ...prop, ...resolveSchemaProp(inner, defs) };
  }
  return prop;
}

function schemaSkeleton(schema) {
  const defs = schema?.$defs || {};
  const required = new Set(schema?.required || []);
  const out = {};
  for (const [key, raw] of Object.entries(schema?.properties || {})) {
    if (!required.has(key)) continue;
    const p = resolveSchemaProp(raw, defs);
    if (p.default !== undefined) out[key] = p.default;
    else if (p.enum?.length) out[key] = p.enum[0];
    else if (p.type === "boolean") out[key] = false;
    else if (p.type === "integer" || p.type === "number") out[key] = 1;
    else if (p.type === "array") out[key] = [];
    else if (p.type === "object") out[key] = schemaSkeleton({ ...p, $defs: defs });
    else out[key] = "";
  }
  return out;
}

function renderNewJobModal() {
  const m = state.modal;
  const wf = state.workflowMap.get(m.workflow) || state.workflows[0];
  const schema = wf.input_schema || {};
  const defs = schema.$defs || {};
  const required = new Set(schema.required || []);
  const wfDropdown = `
    <div class="custom-select" id="modalWfSelect">
      <button type="button" class="custom-select-btn" id="modalWfBtn" style="width:100%;justify-content:space-between">
        <span>${escHtml(wf.name)}</span><span class="custom-select-caret">\u25BE</span>
      </button>
      <div class="custom-select-menu" style="left:0;right:0">
        ${state.workflows.map((it) => `<button type="button" class="custom-select-opt ${it.name === wf.name ? "active" : ""}" data-modal-wf="${escHtml(it.name)}">${escHtml(it.name)}</button>`).join("")}
      </div>
    </div>`;

  let fields = "";
  if (m.mode === "json") {
    fields = `<div class="form-field"><label for="newJobRawJson">Input JSON</label><textarea id="newJobRawJson" rows="10">${escHtml(m.rawJson)}</textarea></div>`;
  } else {
    const entries = Object.entries(schema.properties || {});
    fields = entries.length === 0 ? `<p>This workflow requires no input fields.</p>` : entries.map(([key, raw]) => {
      const p = resolveSchemaProp(raw, defs);
      const isReq = required.has(key);
      const label = `${key}${isReq ? " *" : ""}`;
      const desc = raw.description || p.description || "";
      if (Array.isArray(p.enum)) {
        const defVal = raw.default ?? p.enum[0] ?? "";
        return `<div class="form-field"><label>${escHtml(label)}</label><div class="compose-row">${p.enum.map((v) => `<label class="opt-label"><input type="radio" name="field_${escHtml(key)}" value="${escHtml(v)}" ${v === defVal ? "checked" : ""} /><span>${escHtml(v)}</span></label>`).join("")}</div></div>`;
      }
      if (p.type === "boolean") {
        return `<div class="form-field"><label class="opt-label"><input type="checkbox" data-field="${escHtml(key)}" data-ftype="boolean" ${raw.default === true ? "checked" : ""} /><span>${escHtml(label)}</span></label></div>`;
      }
      if (p.type === "object" || p.type === "array") {
        const pre = isReq ? JSON.stringify(p.type === "array" ? [] : schemaSkeleton({ ...p, $defs: defs }), null, 2) : "";
        return `<div class="form-field"><label for="f_${escHtml(key)}">${escHtml(label)} (JSON${isReq ? "" : ", optional"})</label><textarea id="f_${escHtml(key)}" rows="3" data-field="${escHtml(key)}" data-ftype="json" placeholder="${escHtml(desc || "{}")}">${escHtml(pre)}</textarea></div>`;
      }
      const ftype = p.type === "integer" || p.type === "number" ? p.type : "string";
      return `<div class="form-field"><label for="f_${escHtml(key)}">${escHtml(label)}</label><input class="field-input" id="f_${escHtml(key)}" type="text" data-field="${escHtml(key)}" data-ftype="${ftype}" value="${escHtml(raw.default != null ? String(raw.default) : "")}" placeholder="${escHtml(desc || (isReq ? "Required" : "Optional"))}" /></div>`;
    }).join("");
  }

  $("modalBody").innerHTML = `
    <div class="modal-head">
      <h3>New Job</h3>
      <div class="seg-tabs">
        <button type="button" class="${m.mode === "form" ? "active" : ""}" data-modal-mode="form">Form</button>
        <button type="button" class="${m.mode === "json" ? "active" : ""}" data-modal-mode="json">Raw JSON</button>
      </div>
    </div>
    <form id="newJobForm">
      <div class="form-field"><label>Workflow</label>${wfDropdown}</div>
      ${fields}
      <div class="dock-error" id="modalError" role="alert"></div>
      <div class="modal-foot">
        <button type="button" class="secondary" id="modalCancelBtn">Cancel</button>
        <button type="submit" class="primary">Start Job</button>
      </div>
    </form>`;
}

function collectNewJobInput() {
  if (state.modal.mode === "json") {
    const parsed = JSON.parse($("newJobRawJson").value);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Input JSON must be an object");
    return parsed;
  }
  const input = {};
  const schema = state.workflowMap.get(state.modal.workflow)?.input_schema || {};
  const required = new Set(schema.required || []);
  for (const key of Object.keys(schema.properties || {})) {
    const radio = $("modalBody").querySelector(`input[type="radio"][name="field_${CSS.escape(key)}"]:checked`);
    if (radio) { input[key] = radio.value; continue; }
    const el = $("modalBody").querySelector(`[data-field="${CSS.escape(key)}"]`);
    if (!el) continue;
    if (el.dataset.ftype === "boolean") { input[key] = el.checked; continue; }
    const raw = el.value.trim();
    if (!raw) { if (required.has(key)) throw new Error(`Field "${key}" is required`); continue; }
    if (el.dataset.ftype === "integer") {
      if (!/^-?\d+$/.test(raw)) throw new Error(`Field "${key}" must be an integer`);
      input[key] = Number.parseInt(raw, 10);
    } else if (el.dataset.ftype === "number") {
      const n = Number(raw);
      if (Number.isNaN(n)) throw new Error(`Field "${key}" must be a number`);
      input[key] = n;
    } else {
      input[key] = el.dataset.ftype === "json" ? JSON.parse(raw) : raw;
    }
  }
  return input;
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
  $("newJobBtn").addEventListener("click", () => {
    if (state.workflows.length === 0) return;
    const wf = state.workflows[0];
    state.modal = { kind: "new_job", workflow: wf.name, mode: "form", rawJson: JSON.stringify(schemaSkeleton(wf.input_schema), null, 2) };
    renderNewJobModal();
    $("modalBg").classList.add("open");
    $("modalBg").setAttribute("aria-hidden", "false");
  });

  $("rail").addEventListener("click", (e) => {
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
    if (row) selectJob(row.dataset.jobId, { openMobileDetail: true });
  });

  $("detailPane").addEventListener("click", (e) => {
    if (e.target.closest("#mobileBackBtn")) { $("shell").classList.remove("show-detail"); return; }
    if (e.target.closest("#toggleDagBtn")) { state.dagOpen = !state.dagOpen; renderDetail(false); return; }
    if (e.target.closest("#clearNodeFilterBtn")) { state.nodeFilter = null; renderDetail(false); return; }
    const dagNode = e.target.closest(".dag-node[data-node]");
    if (dagNode) { state.nodeFilter = state.nodeFilter === dagNode.dataset.node ? null : dagNode.dataset.node; renderDetail(false); return; }
    const ctrl = e.target.closest("[data-control]");
    if (ctrl) { runControlAction(ctrl.dataset.control); return; }
    const waitTab = e.target.closest("[data-wait-tab]");
    if (waitTab) { state.selectedWaitId = waitTab.dataset.waitTab; renderDetail(true); return; }
    const openReviewBtn = e.target.closest("[data-open-review]");
    if (openReviewBtn && state.selectedJob) {
      const waitId = openReviewBtn.dataset.openReview;
      const jobId = state.selectedJob.job_id;
      openReviewBtn.disabled = true;
      if ($("dockError")) $("dockError").textContent = "";
      const popup = window.open("", "_blank");
      if (popup) popup.opener = null;
      api("POST", `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`)
        .then((res) => {
          const href = safeHref(res.url);
          if (!href) throw new Error("Review launcher returned an invalid URL");
          if (popup && !popup.closed) popup.location.href = href;
          if (state.selectedJobId === jobId && $("openReviewLink")) {
            $("openReviewLink").innerHTML = `<a href="${escHtml(href)}" target="_blank" rel="noopener noreferrer">Open active review \u2197</a>`;
          }
        })
        .catch((err) => {
          if (popup && !popup.closed) popup.close();
          if (state.selectedJobId === jobId && $("dockError")) $("dockError").textContent = err.message;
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
    if (!form || !state.selectedJob) return;
    const draft = getDraft(state.selectedJob.job_id, form.dataset.waitId);
    if (e.target.id === "waitTextInput") draft.text = e.target.value;
    if (e.target.id === "waitNoteInput") draft.note = e.target.value;
    if (e.target.id === "waitSummaryInput") draft.summary = e.target.value;
  });

  $("detailPane").addEventListener("change", (e) => {
    const form = $("waitReplyForm");
    if (e.target.name === "waitChoice" && form && state.selectedJob) {
      getDraft(state.selectedJob.job_id, form.dataset.waitId).choice = e.target.value;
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
    if (e.target.closest("#confirmAbandonBtn") && state.modal?.kind === "abandon") {
      if (state.submittingModal) return;
      const jobId = state.modal.job.job_id;
      state.submittingModal = true;
      const btn = $("confirmAbandonBtn");
      if (btn) btn.disabled = true;
      try {
        const updated = await api("POST", `/api/jobs/${jobId}/abandon`);
        closeModal();
        if (state.selectedJobId === jobId) state.selectedJob = updated;
        await refreshOverview();
        if (state.selectedJobId === jobId) await refreshSelectedJob(true);
      } catch (err) {
        if ($("modalError")) $("modalError").textContent = err.message;
      } finally {
        state.submittingModal = false;
        if (btn) btn.disabled = false;
      }
      return;
    }
    if (e.target.closest("#modalWfBtn")) { e.stopPropagation(); $("modalWfSelect").classList.toggle("open"); return; }
    const wfOpt = e.target.closest("[data-modal-wf]");
    if (wfOpt && state.modal?.kind === "new_job") {
      state.modal.workflow = wfOpt.dataset.modalWf;
      state.modal.rawJson = JSON.stringify(schemaSkeleton(state.workflowMap.get(state.modal.workflow)?.input_schema), null, 2);
      renderNewJobModal();
      return;
    }
    const modeBtn = e.target.closest("[data-modal-mode]");
    if (modeBtn && state.modal?.kind === "new_job" && modeBtn.dataset.modalMode !== state.modal.mode) {
      if (modeBtn.dataset.modalMode === "json") {
        try { state.modal.rawJson = JSON.stringify(collectNewJobInput(), null, 2); }
        catch { state.modal.rawJson = JSON.stringify(schemaSkeleton(state.workflowMap.get(state.modal.workflow)?.input_schema), null, 2); }
      }
      state.modal.mode = modeBtn.dataset.modalMode;
      renderNewJobModal();
    }
  });

  $("modalBg").addEventListener("submit", async (e) => {
    if (e.target.id !== "newJobForm" || state.modal?.kind !== "new_job" || state.submittingModal) return;
    e.preventDefault();
    $("modalError").textContent = "";
    state.submittingModal = true;
    const submitBtn = e.target.querySelector('button[type="submit"]');
    if (submitBtn) submitBtn.disabled = true;
    try {
      const created = await api("POST", "/api/jobs", { workflow: state.modal.workflow, input: collectNewJobInput() });
      closeModal();
      if (state.scope === "history") state.scope = "active";
      await refreshOverview();
      await selectJob(created.job_id, { openMobileDetail: true });
    } catch (err) {
      if ($("modalError")) $("modalError").textContent = err.message;
    } finally {
      state.submittingModal = false;
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  document.addEventListener("click", (e) => { if (!e.target.closest(".custom-select")) closeDropdowns(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeDropdowns(); if (state.modal) closeModal(); } });
}

async function boot() {
  applyTheme();
  wireEvents();
  try {
    const res = await api("GET", "/api/workflows");
    state.workflows = (res.workflows || []).slice().sort((a, b) => a.name.localeCompare(b.name));
    state.workflowMap = new Map(state.workflows.map((wf) => [wf.name, wf]));
    await refreshOverview();
    renderDetail(true);
    connectSse();
  } catch (err) {
    setSseStatus("offline", "Error");
    $("detailPane").innerHTML = `<div class="error-banner">Failed to connect to Steward Engine: ${escHtml(err.message)}</div>`;
  }
}

boot();
