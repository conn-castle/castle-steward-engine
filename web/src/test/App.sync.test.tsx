import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { JobStatus, RunEvent } from "../types";
import { makeJob, textWait, workflowDefaults } from "./fixtures";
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

  describe("notifications", () => {
    class FakeNotification {
      static permission = "granted";
      static requestPermission = vi.fn();
      static shown: FakeNotification[] = [];
      onclick?: () => void;
      close = vi.fn();
      constructor(readonly title: string, readonly options: NotificationOptions) {
        FakeNotification.shown.push(this);
      }
    }
    const install = (permission: string, answer = permission) => {
      FakeNotification.permission = permission;
      FakeNotification.shown = [];
      FakeNotification.requestPermission = vi.fn(async () => (FakeNotification.permission = answer));
      vi.stubGlobal("Notification", FakeNotification);
    };
    const toggle = () => screen.getByRole<HTMLButtonElement>("button", { name: "Job notifications" });

    it.each([["granted", "true", false], ["denied", "false", true]])(
      "asks only on click and remembers a %s answer", async (answer, pressed, disabled) => {
        install("default", answer);
        mockDashboard();
        const { unmount } = render(<App />);
        expect(toggle().getAttribute("aria-pressed")).toBe("false");
        expect(FakeNotification.requestPermission).not.toHaveBeenCalled();
        await act(async () => fireEvent.click(toggle()));
        expect(toggle().disabled).toBe(disabled);
        unmount();
        render(<App />);
        expect(toggle().getAttribute("aria-pressed")).toBe(pressed);
        expect(toggle().disabled).toBe(disabled);
        expect(FakeNotification.requestPermission).toHaveBeenCalledTimes(1);
      });

    it("disables the toggle in unsupported browsers", () => {
      mockDashboard();
      render(<App />);
      expect(toggle().disabled).toBe(true);
      expect(toggle().title).toMatch(/does not support/);
    });

    it("alerts once per live transition while unfocused and opens the job on click", async () => {
      install("granted");
      localStorage.setItem("stew.notifications", "1");
      const url = "https://peer.example.ts.net";
      const local = makeJob("66666666-6666-4666-8666-666666666661", "Local job", { phase: "waiting" });
      const remote = makeJob("66666666-6666-4666-8666-666666666662", null, { phase: "failed" });
      const { instances } = mockDashboard({
        devices: [{ device_id: "rem", name: "Peer", url }],
        jobs: [local],
        respond: (u) => (u === `${url}/api/jobs/${remote.job_id}` ? jsonResponse(remote) : undefined),
      });
      const hasFocus = vi.spyOn(document, "hasFocus").mockReturnValue(false);
      const focus = vi.spyOn(window, "focus").mockImplementation(() => {});
      const emit = async (device: number, job: JobStatus, ...events: [number, string][]) => {
        act(() => {
          for (const [seq, type] of events) {
            instances[device].emit(type, JSON.stringify({ seq, type, job_id: job.job_id, ts: job.updated_at }));
          }
        });
        await act(() => new Promise((done) => setTimeout(done, 300)));
        return FakeNotification.shown.map((n) => [n.title, n.options.body]);
      };

      render(<App />);
      await screen.findByRole("heading", { name: "Local job" });
      act(() => { instances[0].emit("ready"); instances[0].emit("reset"); });
      expect(await emit(0, local, [1, "job_completed"])).toEqual([]);
      hasFocus.mockReturnValue(true);
      expect(await emit(0, local, [2, "job_waiting"])).toEqual([]);
      hasFocus.mockReturnValue(false);
      // A duplicate, then a replayed burst whose first transition is already over.
      const waiting = ["Waiting: Local job", "repo · Local"];
      expect(await emit(0, local, [2, "job_waiting"])).toEqual([]);
      expect(await emit(0, local, [3, "job_failed"], [4, "job_started"], [5, "job_waiting"])).toEqual([waiting]);
      expect(await emit(1, remote, [1, "job_failed"], [1, "job_failed"]))
        .toEqual([waiting, ["Failed: Code · 66666666", "repo · Peer"]]);

      fireEvent.click(screen.getByRole("button", { name: /^History/ }));
      fireEvent.click(screen.getByTitle(/This host .* click to filter/));
      const [, alert] = FakeNotification.shown;
      await act(async () => alert.onclick!());
      expect(focus).toHaveBeenCalled();
      expect(alert.close).toHaveBeenCalled();
      expect(location.hash).toBe(`#device=rem&job=${remote.job_id}`);
      const list = within(screen.getByRole("region", { name: "Job list" }));
      expect(list.getByRole("link", { name: /failed/ }).classList).toContain("selected");
    });
  });
});
