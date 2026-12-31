import { locks } from "node:worker_threads";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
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

  const openWait = { wait_id: "w1", node: "ask", opened_at: "2026-01-01T00:00:05Z", wait: textWait("Proceed?") };
  const stubAlerts = () => {
    const Notify = vi.fn(class { onclick?: () => void; close = vi.fn(); });
    vi.stubGlobal("Notification", Object.assign(Notify, { permission: "granted" }));
    const hasFocus = vi.spyOn(document, "hasFocus").mockReturnValue(false);
    const focus = vi.spyOn(window, "focus").mockImplementation(() => {});
    return { Notify, hasFocus, focus };
  };

  it("alerts once per live transition while unfocused and opens the job on click", async () => {
    const { Notify, hasFocus, focus } = stubAlerts();
    const local = { ...makeWaitJob(), title: "Local job" };
    const remote = makeJob(local.job_id, null, { phase: "failed" });
    const url = "https://peer.example.ts.net";
    const { instances, hold } = mockDashboard({
      jobs: [local], devices: [{ device_id: "rem", name: "Peer", url }],
      respond: (u) => u === `${url}/api/jobs/${remote.job_id}` ? jsonResponse(remote) : undefined,
    });
    const emit = async (device: number, seq: number, ...types: string[]) => {
      for (const type of types) {
        const reply = { type: "questions", answers: [] };
        const event = { seq: seq++, type, job_id: local.job_id, ts: new Date().toISOString(), reply };
        act(() => instances[device].emit(type, JSON.stringify(event)));
      }
      await settle();
    };

    render(<App />);
    fireEvent.click(toggle());
    await screen.findByRole("heading", { name: "Local job" });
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
      ["Waiting: Local job", expect.objectContaining({ body: "repo · Local" })],
      ["Failed: Code · 11111111", expect.objectContaining({ body: "repo · Peer" })],
      ["Failed: Local job", expect.objectContaining({ body: "repo · Local" })],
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
    const job = makeJob("66666666-6666-4666-8666-666666666662", "Alerted job", { pending_waits: [openWait] });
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

  const startAlerts = async (tabs = 1) => {
    const stubs = stubAlerts();
    const jobs = [makeWaitJob()];
    const { instances, hold } = mockDashboard({ jobs });
    for (let tab = 0; tab < tabs; tab++) render(<App />);
    fireEvent.click(screen.getAllByRole("button", { name: "Job notifications" })[0]);
    act(() => window.dispatchEvent(new StorageEvent("storage")));
    await settle();
    let seq = 0;
    const emit = async (types: string | string[], ageMs = 0) => {
      const ts = new Date(Date.now() - ageMs).toISOString();
      for (const type of [types].flat()) {
        const data = JSON.stringify({ seq: ++seq, type, job_id: jobs[0].job_id, ts, reply: {} });
        act(() => instances.forEach((stream) => stream.emit(type, data)));
      }
      await settle();
    };
    const setFocus = (focused: boolean) => {
      stubs.hasFocus.mockReturnValue(focused);
      return act(async () => window.dispatchEvent(new Event(focused ? "focus" : "blur")));
    };
    return { ...stubs, jobs, instances, hold, emit, setFocus };
  };

  it("reuses one tag per job and closes its alert once resolved or seen", async () => {
    const { Notify, hasFocus, jobs, instances, emit, setFocus } = await startAlerts();
    const sibling = new BroadcastChannel("stew.notifications.seen");
    const resolutions: [string, () => unknown][] = [
      ...["reply_recorded", "job_started", "job_completed", "job_abandoned", "job_paused"].map(
        (type): [string, () => unknown] => [type, () => emit(type, 3_600_000)],
      ),
      ["focus", () => setFocus(true)],
      ["visibility", () => {
        hasFocus.mockReturnValue(true);
        document.dispatchEvent(new Event("visibilitychange"));
      }],
      ["another tab", () => sibling.postMessage(null)],
      ["resync after missed events", () => {
        jobs[0] = { ...jobs[0], phase: "running" };
        act(() => instances[0].emit("reset"));
      }],
    ];
    for (const [name, resolve] of resolutions) {
      await setFocus(false);
      Notify.mockClear();
      await emit("job_waiting");
      await emit("job_failed");
      expect(Notify.mock.calls.map((call) => (call as unknown[])[1]), name).toEqual(
        Array(2).fill(expect.objectContaining({ tag: `local:${jobs[0].job_id}` })),
      );
      const alert = Notify.mock.instances[1];
      expect(alert.close, name).not.toHaveBeenCalled();
      await resolve();
      await waitFor(() => expect(alert.close, name).toHaveBeenCalled());
    }
    sibling.close();
  });

  it("ignores stale replays and jobs that no longer need attention", async () => {
    const { Notify, jobs, emit } = await startAlerts();
    await emit("job_waiting", 3_600_000);
    jobs[0] = { ...jobs[0], phase: "running" };
    await emit("job_waiting");
    expect(Notify).not.toHaveBeenCalled();
    // The job lock can outlive the event, so an open wait still counts while "running".
    jobs[0] = { ...jobs[0], pending_waits: [openWait] };
    await emit("job_waiting");
    expect(Notify).toHaveBeenCalledTimes(1);
  });

  it("rechecks an alert's age and the latest job state after loading the job", async () => {
    const { Notify, jobs, hold, emit } = await startAlerts();
    const waiting = jobs[0];
    const path = `GET /api/jobs/${waiting.job_id}`;
    // A refresh that started later already shows the job resolved.
    jobs[0] = { ...waiting, phase: "running" };
    const releaseSuperseded = hold(path);
    await emit("job_waiting");
    await releaseSuperseded(waiting);
    jobs[0] = waiting;
    const releaseMissing = hold(path);
    await emit("job_waiting");
    await releaseMissing({}, 404);
    const releaseLate = hold(path);
    await emit("job_waiting");
    const now = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 60_000);
    await releaseLate(waiting);
    now.mockRestore();
    expect(Notify).not.toHaveBeenCalled();
    // A failed load does not lose a live alert.
    const releaseError = hold(path);
    await emit("job_waiting");
    await releaseError({}, 500);
    expect(Notify).toHaveBeenCalledTimes(1);
  });

  it("keeps an alerted new job listed when its earlier load finishes last", async () => {
    const { Notify, jobs, hold, emit } = await startAlerts();
    jobs[0] = makeJob("77777777-7777-4777-8777-777777777777", "New job", { phase: "waiting" });
    const releaseFirst = hold(`GET /api/jobs/${jobs[0].job_id}`);
    await emit(["job_created", "job_waiting"]);
    await releaseFirst(jobs[0]);
    expect(Notify).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("link", { name: /New job/ })).toBeTruthy();
  });

  it("alerts from one tab, and from none while another tab is focused", async () => {
    Object.defineProperty(navigator, "locks", { value: locks, configurable: true });
    try {
      const { Notify, hasFocus, emit, setFocus } = await startAlerts(2);
      await emit("job_waiting");
      expect(Notify).toHaveBeenCalledTimes(1);
      // Without a blur event, the tabs keep reporting focus to each other as a focused sibling would.
      await setFocus(true);
      hasFocus.mockReturnValue(false);
      await emit("job_waiting");
      expect(Notify).toHaveBeenCalledTimes(1);
      await setFocus(false);
      await emit("job_waiting");
      expect(Notify).toHaveBeenCalledTimes(2);
    } finally {
      Reflect.deleteProperty(navigator, "locks");
    }
  });
});
