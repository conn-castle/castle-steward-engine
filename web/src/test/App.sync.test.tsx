import { locks } from "node:worker_threads";
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { useDevices } from "../hooks/useDevices";
import type { JobStatus, RunEvent } from "../types";
import { makeJob, makeWaitJob, textWait, workflowDefaults } from "./fixtures";
import { jsonResponse, mockDashboard } from "./dashboard";

describe("App live updates", () => {
  const buildWorkflow = {
    ...workflowDefaults(), name: "code", entry_node: "build", nodes: [{ name: "build", kind: "step" }], edges: [],
  };
  const settle = () => act(() => new Promise((done) => setTimeout(done, 160)));

  it("opens SSE and fetches jobs once on ready, including after adding a remote device", async () => {
    const remoteUrl = "https://laptop.example.ts.net";
    const { openedUrls: openedSse, instances, fetched: fetchedUrls } = mockDashboard({
      respond(url, method) {
        if (url === "/api/devices" && method === "POST") {
          return jsonResponse({ device_id: "dev-2", name: "Laptop", url: remoteUrl }, 201);
        }
      },
    });

    render(<App />);
    await waitFor(() => expect(openedSse).toContain("/api/events"));
    await waitFor(() =>
      expect(fetchedUrls.filter((u) => u.startsWith("GET /api/jobs?")).length).toBe(1),
    );

    // Reconnect ready re-syncs the device cleanly.
    instances[0].emit("ready");
    await waitFor(() =>
      expect(fetchedUrls.filter((u) => u.startsWith("GET /api/jobs?")).length).toBe(2),
    );

    fireEvent.click(screen.getByTitle("Manage devices"));
    fireEvent.change(screen.getByPlaceholderText(/Display name/i), { target: { value: "Laptop" } });
    fireEvent.change(screen.getByPlaceholderText(/Origin URL/i), { target: { value: remoteUrl } });
    fireEvent.click(screen.getByRole("button", { name: "Add Device" }));

    await waitFor(() => expect(openedSse).toContain(`${remoteUrl}/api/events`));
    await waitFor(() =>
      expect(fetchedUrls.some((u) => u.startsWith(`GET ${remoteUrl}/api/jobs?`))).toBe(true),
    );
  });

  it("refreshes only changed jobs on live events and keeps newer data when responses land out of order", async () => {
    const wait = { wait_id: "w1", node: "ask", opened_at: "2026-01-01T00:00:05Z", wait: textWait("Proceed?") };
    const waiting = { phase: "waiting", pending_waits: [wait] } satisfies Partial<JobStatus>;
    const a = makeJob("22222222-2222-4222-8222-222222222221", "Job A", waiting);
    const b = makeJob("22222222-2222-4222-8222-222222222222", "Job B");
    const jobs = new Map([[a.job_id, a], [b.job_id, b]]);
    let failWaits = true;
    const { instances, fetched, hold } = mockDashboard({
      get jobs() { return [...jobs.values()]; },
      respond(url) {
        if (url === "/api/workflows") return jsonResponse({ workflows: [buildWorkflow] });
        if (url === "/api/waits" && failWaits) return jsonResponse({ message: "db busy" }, 500);
        if (url === `/api/jobs/${a.job_id}/pause`) return jsonResponse({ ...a, phase: "paused", desired_state: "paused" });
      },
    });
    const emit = (type: string, job: JobStatus) =>
      act(() => instances[0].emit(type, JSON.stringify({ seq: 1, job_id: job.job_id, ts: job.updated_at, type })));
    const set = (job: JobStatus, extra: Partial<JobStatus>) => jobs.set(job.job_id, { ...job, ...extra });

    render(<App />);
    const list = within(screen.getByRole("region", { name: "Job list" }));
    const row = (title: string) => list.queryByRole("link", { name: new RegExp(title) });

    // A failed full refresh is retried by the next event.
    await screen.findByText(/Refresh failed: db busy/);
    failWaits = false;
    emit("job_waiting", a);
    await screen.findByRole("heading", { name: "Job A" });
    expect(screen.queryByText(/Refresh failed/)).toBeNull();

    // An event refetches only its own job, and its row and wait age update.
    fetched.length = 0;
    set(b, waiting);
    emit("job_waiting", b);
    await waitFor(() => expect(row("Job B")?.querySelector(".row-age.urgent")).toBeTruthy());
    expect(fetched).toEqual([`GET /api/jobs/${b.job_id}`]);

    // The step filter survives toggling Stats and resets when switching jobs.
    fireEvent.click(screen.getByRole("button", { name: "DAG" }));
    fireEvent.click(screen.getByRole("button", { name: /^Build \(step\)/ }));
    expect(screen.getByText(/Filtered to step:/)).toBeTruthy();
    const statsToggle = screen.getByRole("button", { name: "Statistics" });
    fireEvent.click(statsToggle);
    await screen.findByRole("heading", { name: "Statistics" });
    fireEvent.click(statsToggle);
    expect(screen.getByText(/Filtered to step:/)).toBeTruthy();
    fireEvent.click(row("Job B")!);
    await screen.findByRole("heading", { name: "Job B" });
    fireEvent.click(row("Job A")!);
    await screen.findByRole("heading", { name: "Job A" });
    expect(screen.queryByText(/Filtered to step:/)).toBeNull();

    set(a, { ...waiting, title: "Fix login timeout" });
    emit("job_title_changed", a);
    await screen.findByRole("heading", { name: "Fix login timeout" });
    expect(row("Fix login timeout")).toBeTruthy();

    // A control action applies the returned status without refetching.
    fetched.length = 0;
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    await screen.findByRole("button", { name: "Resume" });
    expect(row("Job A")).toBeNull();
    expect(fetched).toEqual([`POST /api/jobs/${a.job_id}/pause`]);

    // A full refresh that started before a newer job update cannot revert it.
    const releaseHealth = hold("GET /api/health");
    act(() => instances[0].emit("ready"));
    await settle();
    set(b, {});
    emit("job_started", b);
    await waitFor(() => expect(row("Job B")).toBeNull());
    fetched.length = 0;
    await releaseHealth({ status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null });
    await waitFor(() => expect(fetched).toContain(`GET /api/jobs/${a.job_id}/events?after_seq=0&limit=2000`));
    expect(row("Job B")).toBeNull();

    // A job response that started before a newer full refresh cannot overwrite it.
    const releaseStale = hold(`GET /api/jobs/${b.job_id}`);
    emit("job_started", b);
    await settle();
    set(b, waiting);
    act(() => instances[0].emit("ready"));
    await waitFor(() => expect(row("Job B")).toBeTruthy());
    await releaseStale(b);
    expect(row("Job B")).toBeTruthy();

    // A slow detail load cannot overwrite a newer update of the selected job.
    const releaseSlowDetail = hold(`GET /api/jobs/${b.job_id}`);
    fireEvent.click(row("Job B")!);
    set(b, { phase: "paused", desired_state: "paused" });
    emit("job_paused", b);
    await screen.findByRole("button", { name: "Resume" });
    await releaseSlowDetail({ ...b, ...waiting });
    expect(screen.getByRole("heading", { name: "Job B" })).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Reply to open wait" })).toBeNull();
  });

  it("shows a peer as offline while its refreshes fail, and retries them without an event", async () => {
    vi.useFakeTimers();
    const after = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));
    const peer = { device_id: "rem", name: "Peer", url: "https://peer.example.ts.net" };
    let job = makeJob("22222222-2222-4222-8222-222222222223", "Peer wait", {
      phase: "waiting",
      pending_waits: [{ wait_id: "w1", node: "ask", opened_at: "2026-01-01T00:00:05Z", wait: textWait("Proceed?") }],
    });
    let down = true;
    const { instances } = mockDashboard({
      devices: [peer],
      get peerJobs() { return [job]; },
      respond(url) {
        if (down && url.startsWith(`${peer.url}/api/jobs`)) return jsonResponse({ message: "busy" }, 500);
      },
    });
    render(<App />);
    await after(200);
    // A resumed stream sends no ready event. The refresh fails again.
    act(() => {
      instances[1].onerror?.();
      instances[1].onopen?.();
    });
    await after(200);
    screen.getByTitle(/peer.* \(offline\)/);
    down = false;
    await after(5200);
    screen.getByTitle(/peer.* \(live\)/);
    screen.getByText("Proceed?");

    down = true;
    job = { ...job, title: "Renamed" };
    instances[1].emit("job_warning", JSON.stringify({ seq: 1, job_id: job.job_id, ts: job.updated_at, type: "job_warning" }));
    await after(200);
    down = false;
    await after(5200);
    screen.getByRole("heading", { name: "Renamed" });
  });

  it("drops ended jobs and keeps the newest group counts when responses cross", async () => {
    const jobs = [1, 2].map((n) => makeJob(`66666666-6666-4666-8666-66666666666${n}`, `Job ${n}`));
    const { instances, fetched, hold } = mockDashboard({ jobs });
    const { result } = renderHook(() => useDevices());
    await waitFor(() => expect(result.current.devices[0]?.jobs).toHaveLength(2));
    const finish = async (job: JobStatus) => {
      const release = hold("GET /api/groups");
      fetched.length = 0;
      job.phase = "completed";
      act(() => instances[0].emit("job_completed", JSON.stringify({ seq: 1, job_id: job.job_id, type: "job_completed" })));
      await waitFor(() => expect(fetched).toContain("GET /api/groups"));
      return (ended_jobs: number) => release({ groups: [{ name: "repo", ended_jobs }] });
    };
    const releaseFirst = await finish(jobs[0]);
    const releaseSecond = await finish(jobs[1]);
    await releaseSecond(2);
    await releaseFirst(1);
    expect(result.current.devices[0]).toMatchObject({ jobs: [], groups: [{ name: "repo", ended_jobs: 2 }] });
  });

  it("reconciles delayed mutations, retries failed job/workflow/event syncs, and isolates errors and unlisted jobs", async () => {
    const remoteUrl = "https://peer.example.ts.net";
    const a = makeJob("44444444-4444-4444-8444-444444444441", "Job A", { phase: "paused", desired_state: "paused" });
    const b = makeJob("44444444-4444-4444-8444-444444444442", "Job B");
    const unlisted = makeJob("44444444-4444-4444-8444-444444444449", "Archived Job", { phase: "completed", ended_at: "2026-01-01T00:00:01Z" });
    const jobs = new Map([[a.job_id, a], [b.job_id, b]]);
    const events: RunEvent[] = [];
    let failLocalWaits = true;
    let failWorkflows = true;
    let failBOnce = true;
    const { instances, hold } = mockDashboard({
      devices: [{ device_id: "rem", name: "Peer", url: remoteUrl }],
      get jobs() { return [...jobs.values()]; },
      respond(url) {
        if (url === "/api/workflows") {
          if (failWorkflows) return jsonResponse({ message: "wf err" }, 500);
          return jsonResponse({ workflows: [buildWorkflow] });
        }
        if (url === "/api/waits" && failLocalWaits) return jsonResponse({ message: "local down" }, 500);
        if (url === `/api/jobs/${a.job_id}/events?after_seq=0&limit=2000`) {
          return jsonResponse({ events });
        }
        if (url === `/api/jobs/${b.job_id}` && failBOnce) {
          failBOnce = false;
          return jsonResponse({ message: "bg 500" }, 500);
        }
        if (url === `/api/jobs/${unlisted.job_id}`) return jsonResponse(unlisted);
      },
    });

    const emit = (type: string, jobId: string) =>
      act(() => instances[0].emit(type, JSON.stringify({ seq: 1, job_id: jobId, ts: "2026-01-01T00:00:02Z", type })));

    render(<App />);
    // 1. Remote device succeeding does not clear local's boot error banner.
    await screen.findByText(/Refresh failed: local down/);
    act(() => instances[1].emit("ready"));
    await settle();
    expect(screen.getByText(/Refresh failed: local down/)).toBeTruthy();

    // 2. Recover local boot (with /api/workflows still failing); select Job A, then verify retry of workflows,
    //    failed per-job refresh, and 404 background job isolation.
    failLocalWaits = false;
    emit("job_started", b.job_id);
    await waitFor(() => expect(screen.getByRole("button", { name: /All Active Jobs\s*2/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /All Active Jobs/i }));
    const list = within(screen.getByRole("region", { name: "Job list" }));
    fireEvent.click(list.getByRole("link", { name: /Job A/ }));
    await screen.findByRole("heading", { name: "Job A" });
    expect(screen.queryByRole("button", { name: "DAG" })).toBeNull();

    // Background 500 is hidden from Job A and retried on the next event; workflows also retry; 404 is isolated.
    failWorkflows = false;
    jobs.set(b.job_id, { ...b, phase: "failed", last_error: "oops" });
    emit("job_failed", b.job_id);
    await settle();
    expect(screen.queryByText(/Refresh failed/)).toBeNull();
    await screen.findByRole("button", { name: "DAG" });

    emit("job_started", "55555555-5555-4555-8555-555555555555");
    await waitFor(() => expect(list.getByRole("link", { name: /Job B/ }).querySelector(".phase-pill.failed")).toBeTruthy());
    expect(screen.queryByText(/Refresh failed/)).toBeNull();

    // 3. Failed full refresh retains eventsReloadPending so the next event reloads missed events.
    failLocalWaits = true;
    events.push({ seq: 1, job_id: a.job_id, ts: "2026-01-01T00:00:03Z", type: "step_started", node: "recovered_step" });
    act(() => instances[0].emit("ready"));
    await screen.findByText(/Refresh failed: local down/);
    failLocalWaits = false;
    emit("job_started", b.job_id);
    await screen.findByText("Recovered step");

    // 4. Delayed Resume response cannot revert a newer SSE completion.
    const releaseResume = hold(`POST /api/jobs/${a.job_id}/resume`);
    fireEvent.click(screen.getByRole("button", { name: "Resume" }));
    const completedA: JobStatus = { ...a, phase: "completed", desired_state: "active", ended_at: "2026-01-01T00:00:05Z" };
    jobs.set(a.job_id, completedA);
    emit("job_completed", a.job_id);
    await waitFor(() => expect(list.queryByRole("link", { name: /Job A/ })).toBeNull());
    await releaseResume({ ...a, phase: "running", desired_state: "active" });
    expect(list.queryByRole("link", { name: /Job A/ })).toBeNull();

    // 5. Opening an unlisted job by URL displays it without inserting it into dev.jobs / History.
    window.history.replaceState(null, "", `/#job=${unlisted.job_id}`);
    act(() => window.dispatchEvent(new HashChangeEvent("hashchange")));
    await screen.findByRole("heading", { name: "Archived Job" });
    expect(screen.getByRole("button", { name: /History/i }).querySelector(".nav-count")?.textContent).toBe("1");
  });

  const toggle = () => screen.getByRole<HTMLButtonElement>("button", { name: "Job notifications" });

  it.each(["granted", "denied"])("requests permission on click and remembers %s", async (answer) => {
    mockDashboard();
    const api = { permission: "default", requestPermission: vi.fn(async () => (api.permission = answer)) };
    vi.stubGlobal("Notification", api);
    const { unmount } = render(<App />);
    expect(toggle().ariaPressed).toBe("false");
    expect(api.requestPermission).not.toHaveBeenCalled();
    await act(async () => fireEvent.click(toggle()));
    expect(toggle().disabled).toBe(answer === "denied");
    unmount();
    render(<App />);
    expect(toggle().ariaPressed).toBe(String(answer === "granted"));
    expect(toggle().disabled).toBe(answer === "denied");
    expect(api.requestPermission).toHaveBeenCalledTimes(1);
    localStorage.clear();
    act(() => window.dispatchEvent(new StorageEvent("storage")));
    expect(toggle().ariaPressed).toBe("false");
  });

  it("disables notifications in unsupported browsers", () => {
    mockDashboard();
    render(<App />);
    expect(toggle().disabled).toBe(true);
    expect(toggle().title).toMatch(/does not support/);
  });

  const stubAlerts = () => {
    const Notify = vi.fn(class { onclick?: () => void; close = vi.fn(); });
    vi.stubGlobal("Notification", Object.assign(Notify, { permission: "granted" }));
    const hasFocus = vi.spyOn(document, "hasFocus").mockReturnValue(false);
    const focus = vi.spyOn(window, "focus").mockImplementation(() => {});
    return { Notify, hasFocus, focus };
  };

  const startAlerts = async () => {
    const stubs = stubAlerts();
    const local = { ...makeWaitJob(), title: "Local job", updated_at: new Date().toISOString() };
    const remote = makeJob(local.job_id, null, { phase: "failed" });
    const url = "https://peer.example.ts.net";
    const jobs = [local];
    const { instances, hold } = mockDashboard({
      jobs, devices: [{ device_id: "rem", name: "Peer", url }],
      respond: (u) => u === `${url}/api/jobs/${remote.job_id}` ? jsonResponse(remote) : undefined,
    });
    const emit = async (device: number, seq: number, ...types: string[]) => {
      for (const type of types) {
        const reply = { type: "questions", answers: [] };
        const event = { seq: seq++, type, job_id: local.job_id, ts: local.updated_at, reply };
        for (const stream of instances) {
          if (stream.url === instances[device].url) act(() => stream.emit(type, JSON.stringify(event)));
        }
      }
      await settle();
    };

    render(<App />);
    fireEvent.click(toggle());
    await screen.findByRole("heading", { name: "Local job" });
    return { ...stubs, jobs, local, remote, url, instances, hold, emit };
  };

  it("alerts once per live transition while unfocused and opens the job on click", async () => {
    const { Notify, hasFocus, focus, remote, local, instances, hold, emit } = await startAlerts();
    act(() => { instances[0].emit("ready"); instances[0].emit("reset"); });
    await emit(0, 1, "job_completed");
    hasFocus.mockReturnValue(true);
    await emit(0, 2, "job_waiting");
    hasFocus.mockReturnValue(false);
    await emit(0, 2, "job_waiting");
    await emit(0, 3, "job_waiting", "reply_recorded");
    expect(Notify).not.toHaveBeenCalled();

    // Another job's stalled refresh must not hold back the alert.
    hold("GET /api/jobs/other");
    act(() => instances[0].emit("job_started", JSON.stringify({ seq: 1, type: "job_started", job_id: "other" })));
    await emit(0, 5, "job_failed", "job_started", "job_waiting");
    await emit(1, 5, "job_failed");
    await emit(1, 5, "job_failed");
    // A reset drops pending alerts and accepts restarted sequence numbers.
    await emit(0, 8, "job_waiting", "reset");
    await emit(0, 1, "job_failed");
    expect(Notify.mock.calls).toEqual([
      ["Waiting: Local job", { body: "repo · Local", tag: `local:${local.job_id}`, renotify: true }],
      ["Failed: Code · 11111111", { body: "repo · Peer", tag: `rem:${remote.job_id}`, renotify: true }],
      ["Failed: Local job", { body: "repo · Local", tag: `local:${local.job_id}`, renotify: true }],
    ]);

    fireEvent.click(screen.getByRole("button", { name: /^History/ }));
    fireEvent.click(screen.getByTitle(/This host .* click to filter/));
    const alert = Notify.mock.instances[1];
    await act(async () => alert.onclick!());
    expect(focus).toHaveBeenCalled();
    expect(alert.close).toHaveBeenCalled();
    expect(location.hash).toBe(`#device=rem&job=${remote.job_id}`);
    const list = within(screen.getByRole("region", { name: "Job list" }));
    expect(list.getByRole("link", { name: /failed/ }).classList).toContain("selected");
  });

  it("shows Needs Attention when a clicked alert's job is still cached as running", async () => {
    const { Notify } = stubAlerts();
    const other = makeJob("66666666-6666-4666-8666-666666666661", "Other job", { updated_at: "2026-01-02T00:00:00Z" });
    const job = makeJob("66666666-6666-4666-8666-666666666662", "Alerted job");
    const { instances } = mockDashboard({ jobs: [other, job] });
    render(<App />);
    fireEvent.click(toggle());
    await screen.findByRole("heading", { name: "Other job" });
    const scope = (name: RegExp) => screen.getByRole("button", { name }).classList;
    expect(scope(/^All Active Jobs/)).toContain("active");

    const event = { seq: 1, type: "job_waiting", job_id: job.job_id, ts: new Date().toISOString() };
    act(() => instances[0].emit("job_waiting", JSON.stringify(event)));
    await waitFor(() => expect(Notify).toHaveBeenCalledTimes(1));
    await act(async () => Notify.mock.instances[0].onclick!());
    expect(scope(/^Needs Attention/)).toContain("active");
    expect(scope(/^All Active Jobs/)).not.toContain("active");
    expect(location.hash).toContain(`job=${job.job_id}`);
    expect(screen.getByRole("heading", { name: "Alerted job" })).toBeTruthy();
  });

  it("closes alerts on resolution, including a replay or reset", async () => {
    const { Notify, local, emit } = await startAlerts();
    let seq = 0;
    for (const type of ["reply_recorded", "job_started", "job_completed", "job_abandoned", "job_paused", "reset"]) {
      Notify.mockClear();
      local.updated_at = new Date().toISOString();
      await emit(0, ++seq, "job_waiting");
      const { close } = Notify.mock.instances[0];
      expect(close, type).not.toHaveBeenCalled();
      if (type === "reset") local.phase = "running";
      local.updated_at = local.created_at;
      await emit(0, ++seq, type);
      expect(close, type).toHaveBeenCalled();
    }
  });

  it("ignores stale events, and events that age out or are reset while the job loads", async () => {
    const { Notify, local, url, hold, emit } = await startAlerts();
    const path = `GET ${url}/api/jobs/${local.job_id}`;
    const now = local.updated_at;
    local.updated_at = local.created_at;
    await emit(0, 1, "job_waiting");
    local.updated_at = now;
    const releaseLate = hold(path);
    await emit(1, 1, "job_waiting");
    const clock = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 60_000);
    await releaseLate(local);
    clock.mockRestore();
    expect(Notify).not.toHaveBeenCalled();
    await emit(1, 0, "reset");
    const releaseReset = hold(path);
    await emit(1, 1, "job_waiting");
    await emit(1, 0, "reset");
    await emit(1, 1, "job_failed"); // Reuses the sequence number.
    await releaseReset(local);
    expect(Notify.mock.calls).toEqual([[expect.stringMatching(/^Failed/), expect.anything()]]);
  });

  it("closes alerts on a full refresh only when it shows they are resolved", async () => {
    const { Notify, jobs, local, hold, emit } = await startAlerts();
    // This refresh reads the job before it starts waiting, but finishes afterwards.
    local.phase = "running";
    const releaseRefresh = hold("GET /api/health");
    await emit(0, 0, "ready");
    await emit(0, 1, "job_waiting");
    await releaseRefresh({ status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null });
    Object.assign(local, { phase: "pausing", last_error: "boom" }); // Failed, but still holding the job lock.
    await emit(0, 0, "ready");
    expect(Notify.mock.instances[0].close).not.toHaveBeenCalled();
    await emit(0, 2, "job_failed");
    expect(Notify).toHaveBeenCalledTimes(2);
    jobs.length = 0;
    await emit(0, 0, "ready");
    expect(Notify.mock.instances[1].close).toHaveBeenCalled();
  });

  it("alerts from one tab unless another is focused", async () => {
    vi.stubGlobal("navigator", { locks });
    const { Notify, hasFocus, emit } = await startAlerts();
    await emit(0, 1, "job_waiting");
    hasFocus.mockReturnValue(true);
    render(<App />); // Opening a focused sibling dismisses the first tab's alert.
    await waitFor(() => expect(Notify.mock.instances[0].close).toHaveBeenCalled());
    hasFocus.mockReturnValue(false); // Only the sibling still holds focus.
    await emit(0, 2, "job_waiting");
    expect(Notify).toHaveBeenCalledTimes(1);
    window.dispatchEvent(new Event("blur"));
    let seq = 2;
    for (const [target, event] of [[window, "focus"], [document, "visibilitychange"]] as const) {
      Notify.mockClear();
      await emit(0, ++seq, "job_waiting");
      expect(Notify).toHaveBeenCalledTimes(1);
      hasFocus.mockReturnValue(true);
      target.dispatchEvent(new Event(event));
      expect(Notify.mock.instances[0].close).toHaveBeenCalled();
      hasFocus.mockReturnValue(false);
      window.dispatchEvent(new Event("blur"));
    }
  });
});
