import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { JobStatus, Phase } from "../types";
import { makeJob, textWait } from "./fixtures";
import { jsonResponse, mockDashboard } from "./dashboard";

describe("App navigation and job selection", () => {
  const peer = { device_id: "rem", name: "Peer", url: "https://peer.example.ts.net" };
  const ended = (n: number, title = `Local ${n}`, minutesAgo = n) => {
    const time = new Date(Date.UTC(2026, 0, 2) - minutesAgo * 60_000).toISOString();
    return makeJob(`33333333-3333-4333-8333-${String(n).padStart(12, "0")}`, title, {
      phase: "completed", created_at: time, updated_at: time, ended_at: time,
    });
  };
  const list = () => within(screen.getByRole("region", { name: "Job list" }));
  const titles = () => list().queryAllByRole("link").map((a) => a.querySelector(".row-title")!.textContent);
  const pager = () => list().getByRole("navigation", { name: "Pages" }).querySelector("span")!.textContent;
  const click = (name: string) => fireEvent.click(list().getByRole("button", { name }));
  const event = (type: string, job: JobStatus, seq = 1) =>
    [type, JSON.stringify({ seq, type, job_id: job.job_id, ts: job.updated_at })] as const;

  it.each([
    ["Ready to Merge", "ready"], ["Code Review", "input"], ["Needs Judgment", "input"],
    ["Task Check", "warning"], ["Blocked", "blocked"], ["waiting", null],
  ] as const)("shows %s on the waiting row", async (label, tone) => {
    const wait = { ...textWait("Proceed?"), badge: tone && { label, tone } };
    const job = makeJob("11111111-1111-4111-8111-111111111111", "Ship", {
      phase: "waiting",
      pending_waits: [{ wait, wait_id: "w", node: "ask", opened_at: "2026-01-01T00:00:05Z" }],
    });
    mockDashboard({ jobs: [job] });
    render(<App />);
    const list = within(screen.getByRole("region", { name: "Job list" }));
    const pill = await list.findByText(label);
    expect(pill.classList.contains(tone ? `tone-${tone}` : "phase-pill")).toBe(true);
  });

  it.each<[Phase, Partial<JobStatus>, string[]]>([
    ["failed", { last_error: "runner failed" }, ["Stopped ship"]],
    ["abandoning", { desired_state: "abandoned" }, []],
  ])("excludes %s jobs from open-wait badges and hides reply controls", async (phase, fields, attentionTitles) => {
    const wait = { wait_id: "w1", node: "ask_ok", opened_at: "2026-01-01T00:00:05Z", wait: { ...textWait("Proceed?"), is_escalation: true } };
    const mkJob = (n: number, title: string, phase: Phase) =>
      makeJob(`11111111-1111-4111-8111-11111111111${n}`, title, {
        workflow: "ship", phase, updated_at: wait.opened_at, pending_waits: [wait],
      });
    const closedJob = { ...mkJob(1, "Stopped ship", phase), ...fields };
    const jobs = [closedJob, mkJob(2, "Paused ship", "paused")];
    mockDashboard({ jobs });

    render(<App />);
    await screen.findByRole("heading", { name: closedJob.title! });
    const listRegion = screen.getByRole("region", { name: "Job list" });
    const list = within(listRegion);
    expect(screen.getByRole("button", { name: /Needs Attention/i }).querySelector(".nav-count")?.textContent).toBe(
      String(attentionTitles.length),
    );
    fireEvent.click(screen.getByRole("button", { name: /All Active Jobs/i }));
    const pausedLink = list.getByRole("link", { name: /Paused ship/ });
    expect(list.getByRole("link", { name: /Stopped ship/ }).querySelector(".row-age.urgent")).toBeNull();
    expect(pausedLink.querySelector(".row-age.urgent")).not.toBeNull();
    expect(pausedLink.getAttribute("href")).toBe(`#job=${jobs[1].job_id}`);
    expect(screen.queryByRole("region", { name: "Reply to open wait" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Reply ↓" })).toBeNull();
    expect(fireEvent.click(pausedLink, { ctrlKey: true })).toBe(true);
    expect(screen.getByRole("heading", { name: closedJob.title! })).toBeTruthy();
    fireEvent.click(pausedLink);
    await screen.findByRole("heading", { name: "Paused ship" });
    expect(screen.getByRole("region", { name: "Reply to open wait" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Reply ↓" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Resume" })).toBeTruthy();

    // Failed jobs need attention (with red, non-urgent cards); paused jobs stay in All Active Jobs only.
    fireEvent.click(screen.getByRole("button", { name: /Needs Attention/i }));
    const rows = [...listRegion.querySelectorAll(".row-item")];
    expect(rows.map((r) => r.querySelector(".row-title")?.textContent)).toEqual(attentionTitles);
    for (const row of rows) {
      expect(row.querySelector(".phase-pill.failed")).not.toBeNull();
      expect(row.querySelector(".row-age.urgent")).toBeNull();
    }
  });

  it("summarizes child jobs by phase and links parent and children in both directions", async () => {
    const id = (n: number) => `22222222-2222-4222-8222-22222222222${n}`;
    const child = (n: number, title: string | null, phase: Phase, second = 1, parent = 0) =>
      makeJob(id(n), title, { phase, parent_job_id: id(parent), created_at: `2026-01-01T00:00:0${second}Z` });
    const parent = makeJob(id(0), "Batch", { phase: "queued", updated_at: "2026-01-02T00:00:00Z" });
    const children = [
      child(1, "Latest", "failed", 2), child(3, null, "failed"), child(2, "Second", "failed"),
      child(6, "Done", "completed", 0),
    ];
    const other = makeJob(id(4), null, { phase: "queued" });
    const { instances } = mockDashboard({ jobs: [...children, parent, other, child(5, "Fifth", "failed", 1, 4)] });
    location.hash = `#job=${id(0)}`;

    render(<App />);
    const summary = await screen.findByText("4 child jobs");
    expect(summary.textContent).toBe("4 child jobs3 failed1 completed");
    children[0].phase = "completed";
    act(() => instances[0].emit(...event("job_completed", children[0])));
    await waitFor(() => expect(summary.textContent).toBe("4 child jobs2 failed2 completed"));
    fireEvent.click(summary);
    const links = within(await screen.findByRole("navigation", { name: "Child jobs" })).getAllByRole("link");
    expect(links.map((a) => a.textContent)).toEqual(["failedSecond", "failedCode · 22222222", "completedDone", "completedLatest"]);
    fireEvent.click(links[0]);
    await screen.findByRole("heading", { name: "Second" });
    expect(screen.queryByRole("navigation", { name: "Child jobs" })).toBeNull();
    fireEvent.click(screen.getByRole("link", { name: "↑ Batch" }));
    await screen.findByRole("heading", { name: "Batch" });
    expect(document.querySelector<HTMLDetailsElement>(".child-jobs")!.open).toBe(true);
    location.hash = `#job=${id(4)}`;
    await screen.findByRole("heading", { name: "Code · 22222222" });
    expect(document.querySelector<HTMLDetailsElement>(".child-jobs")!.open).toBe(false);
  });

  it("pages, searches and sorts history merged from several devices", async () => {
    const jobs = Array.from({ length: 120 }, (_, n) => ended(n));
    const { instances } = mockDashboard({ devices: [peer], jobs, peerJobs: [ended(999, "Peer job", 70.5)] });
    render(<App />);

    // Nothing is open, so the dashboard falls back to history and opens its newest job.
    await screen.findByRole("heading", { name: "Local 0" });
    await waitFor(() => expect(pager()).toBe("1–50 of 121"));
    expect(titles()).toEqual(jobs.slice(0, 50).map((j) => j.title));
    click("Next");
    await waitFor(() => expect(pager()).toBe("51–100 of 121"));
    expect(titles().slice(20, 23)).toEqual(["Local 70", "Peer job", "Local 71"]);
    click("Next");
    await waitFor(() => expect(pager()).toBe("101–121 of 121"));
    expect(titles()).toEqual(jobs.slice(99).map((j) => j.title));
    expect(list().getByRole<HTMLButtonElement>("button", { name: "Next" }).disabled).toBe(true);
    click("Previous");
    await waitFor(() => expect(titles()[21]).toBe("Peer job"));
    click("First");
    await waitFor(() => expect(titles()[0]).toBe("Local 0"));

    // A job that ends joins the first page, but does not shift the pages after it.
    const finish = (n: number, title: string) => {
      const done = { ...ended(n, title, 0), updated_at: `2026-01-03T00:00:${n - 500}0Z` };
      jobs.unshift(done);
      act(() => instances[0].emit(...event("job_completed", done, n)));
    };
    finish(501, "Just finished");
    await waitFor(() => expect(titles()[0]).toBe("Just finished"));
    click("Next");
    await waitFor(() => expect(pager()).toBe("51–100 of 122"));
    finish(502, "Finished later");
    await waitFor(() => expect(screen.getByRole("button", { name: /History/ }).textContent).toContain("122"));
    expect(titles()[0]).toBe("Local 49");
    click("Next");
    await waitFor(() => expect(pager()).toBe("101–122 of 122"));
    expect(titles()[0]).toBe("Local 98");
    click("First");
    await waitFor(() => expect(titles().slice(0, 2)).toEqual(["Finished later", "Just finished"]));

    click("Next");
    await waitFor(() => expect(pager()).toBe("51–100 of 123"));
    const search = list().getByRole("searchbox", { name: "Search jobs" });
    fireEvent.change(search, { target: { value: "Local 11" } });
    await waitFor(() => expect(titles()).toEqual(["Local 11", ...Array.from({ length: 10 }, (_, n) => `Local ${110 + n}`)]));
    fireEvent.click(list().getByRole("option", { name: "Oldest first" }));
    await waitFor(() => expect(titles()[0]).toBe("Local 119"));
    fireEvent.change(search, { target: { value: "nothing" } });
    await list().findByText("No jobs match this search.");
    fireEvent.click(list().getByRole("option", { name: "Recently updated" }));
    fireEvent.change(search, { target: { value: "" } });
    await waitFor(() => expect(titles()[0]).toBe("Finished later"));
    expect(pager()).toBe("1–50 of 123");
  });

  it("can leave a later page that one device failed to load", async () => {
    const peerJobs = Array.from({ length: 5 }, (_, n) => ended(900 + n, `Peer ${n}`));
    mockDashboard({
      devices: [peer], peerJobs, jobs: Array.from({ length: 60 }, (_, n) => ended(n)),
      respond(url) {
        if (url.startsWith("/api/jobs?") && url.includes("offset=50")) return jsonResponse({ message: "db busy" }, 500);
      },
    });
    render(<App />);
    await waitFor(() => expect(pager()).toBe("1–50 of 65"));
    click("Next");
    await list().findByText(/Could not load jobs from Local: db busy/);
    expect(titles()).toEqual(peerJobs.map((j) => j.title));
    expect(pager()).toBe("Page 2");
    click("Previous");
    await waitFor(() => expect(pager()).toBe("1–50 of 65"));
  });

  it("bounds requests and rows for a large open backlog, and lists every child job", async () => {
    const parent = makeJob("22222222-2222-4222-8222-222222222220", "Batch", { phase: "waiting" });
    const children = Array.from({ length: 1200 }, (_, n) => ({
      ...ended(n, `Child ${n}`), phase: "failed" as const, ended_at: null, parent_job_id: parent.job_id,
    }));
    const { fetched } = mockDashboard({ jobs: [...children, parent] });
    location.hash = `#job=${parent.job_id}`;
    render(<App />);
    await screen.findByText("1200 child jobs");
    await waitFor(() => expect(pager()).toBe("1–50 of 1,201"));
    expect(titles()).toEqual(children.slice(0, 50).map((j) => j.title));
    expect(fetched.filter((url) => url.startsWith("GET /api/jobs?ended=false"))).toHaveLength(3);
    click("Next");
    expect(titles()).toEqual(children.slice(50, 100).map((j) => j.title));
  });

  it("keeps every open job when another ends while the list loads", async () => {
    const jobs = Array.from({ length: 501 }, (_, n) => makeJob(ended(n).job_id, `Open ${n}`, { phase: "failed" }));
    mockDashboard({
      jobs,
      respond(url) {
        if (url.includes("offset=500")) Object.assign(jobs[0], { phase: "completed", updated_at: "2026-01-03T00:00:00Z" });
        return undefined;
      },
    });
    render(<App />);
    await waitFor(() => expect(pager()).toBe("1–50 of 500"));
    fireEvent.change(list().getByRole("searchbox"), { target: { value: "Open 500" } });
    expect(titles()).toEqual(["Open 500"]);
  });

  it("searches open jobs by every word or the start of the ID", async () => {
    mockDashboard({
      jobs: [
        makeJob("44444444-4444-4444-8444-444444444444", "Fix login", { group: "web", phase: "failed" }),
        makeJob("55555555-5555-4555-8555-555555555555", null, { group: "api", phase: "failed" }),
      ],
    });
    render(<App />);
    await waitFor(() => expect(titles()).toHaveLength(2));
    for (const [text, count] of [["WEB login", 1], ["web missing", 0], ["55555555-5555", 1], [" ", 2], ["---", 0]] as const) {
      fireEvent.change(list().getByRole("searchbox"), { target: { value: text } });
      expect(titles(), text).toHaveLength(count);
    }
  });

  it("toggles desktop sidebar directly and opens drawer on narrow viewports", async () => {
    mockDashboard();
    vi.stubGlobal("innerWidth", 1440);
    const { unmount } = render(<App />);
    const shell = document.querySelector(".shell")!;
    fireEvent.click(screen.getByRole("button", { name: "Hide sidebar" }));
    expect(shell.className).toContain("rail-collapsed");
    expect(localStorage.getItem("stew.railPinned")).toBe("0");
    fireEvent.click(screen.getByRole("button", { name: "Show sidebar" }));
    expect(shell.className).not.toContain("rail-collapsed");
    expect(localStorage.getItem("stew.railPinned")).toBe("1");
    unmount();

    vi.stubGlobal("innerWidth", 900);
    render(<App />);
    const narrowShell = document.querySelector(".shell")!;
    fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(narrowShell.className).toContain("rail-open");
    fireEvent.click(screen.getByRole("button", { name: "Close navigation" }));
    expect(narrowShell.className).not.toContain("rail-open");
  });

  it("falls back to Active and auto-selects when a remote device is offline", async () => {
    const remoteUrl = "https://offline.example.ts.net";
    const jobId = "44444444-4444-4444-8444-444444444444";
    mockDashboard({
      offlineOrigin: remoteUrl,
      devices: [{ device_id: "rem-1", name: "Offline", url: remoteUrl }],
      jobs: [makeJob(jobId, "Build dashboard")],
    });

    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("heading", { name: "Build dashboard" })).toBeTruthy(),
    );
    expect(screen.getByText("All Active Jobs", { selector: ".list-heading" })).toBeTruthy();
  });

  it("lets only a waiting job claim the detail pane while other devices are still loading", async () => {
    const remoteUrl = "https://slow.example.ts.net";
    const failed = makeJob("77777777-7777-4777-8777-777777777771", "Broken run", {
      phase: "failed", updated_at: "2026-01-01T00:00:01Z",
    });
    const waiting = makeJob("77777777-7777-4777-8777-777777777772", "Needs reply", {
      phase: "waiting", updated_at: "2026-01-01T00:00:02Z",
    });
    const { hold } = mockDashboard({
      devices: [{ device_id: "rem-1", name: "Slow", url: remoteUrl }],
      jobs: [failed],
      peerJobs: [waiting],
    });
    const releaseRemote = hold(`GET ${remoteUrl}/api/jobs?ended=false&limit=500&offset=0`);

    render(<App />);
    const list = within(screen.getByRole("region", { name: "Job list" }));
    await list.findByRole("link", { name: /Broken run/ });
    expect(screen.queryByRole("heading", { name: "Broken run" })).toBeNull();
    await releaseRemote({ jobs: [waiting], total: 1, as_of: waiting.updated_at });
    await screen.findByRole("heading", { name: "Needs reply" });
    const link = list.getByRole<HTMLAnchorElement>("link", { name: /Needs reply/ });
    expect(link.hash).toBe(`#device=rem-1&job=${waiting.job_id}`);
  });

  it("shows Job not found for invalid/missing hash and recovers via Back to dashboard", async () => {
    const missingId = "99999999-9999-4999-8999-999999999999";
    const liveId = "55555555-5555-4555-8555-555555555555";
    window.history.replaceState(null, "", `/#job=${missingId}`);
    mockDashboard({ jobs: [makeJob(liveId, "Fix header", { target_path: "/tmp/worktrees/feat-header" })] });

    render(<App />);
    await waitFor(() => expect(screen.getByText("Job not found")).toBeTruthy());
    expect(screen.getByText(missingId)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Back to dashboard" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Fix header" })).toBeTruthy());
    expect(screen.getByText("feat-header")).toBeTruthy();
  });

  it("opens a linked job on its own device, and shows its timeline when related jobs fail", async () => {
    const copy = ended(1, "Local copy");
    const linked = { ...copy, title: "Peer original" };
    const { hold } = mockDashboard({
      devices: [peer], jobs: [copy], peerJobs: [linked],
      respond(url) {
        if (url.includes("related_to=")) return jsonResponse({ message: "related busy" }, 500);
        if (url.includes(`${copy.job_id}/events`)) {
          const warning = { type: "job_warning", seq: 1, ts: copy.updated_at, job_id: copy.job_id, code: "x", message: "Disk is nearly full" };
          return jsonResponse({ events: [warning] });
        }
      },
    });
    const release = hold(`GET ${peer.url}/api/jobs/${copy.job_id}`);
    location.hash = `#device=rem&job=${copy.job_id}`;
    render(<App />);
    await waitFor(() => expect(screen.getByRole("button", { name: /History/ }).textContent).toContain("2"));
    expect(screen.queryByRole("heading", { name: "Local copy" })).toBeNull();
    await release(linked);
    await screen.findByRole("heading", { name: "Peer original" });
    await screen.findByText(/related busy/);
    expect(screen.getAllByText(/Disk is nearly full/).length).toBeGreaterThan(0);

    // As when going Back to this device's copy, whose link names no device.
    location.hash = `#job=${copy.job_id}`;
    await screen.findByRole("heading", { name: "Local copy" });
  });

  it("lists a peer's history once a retry succeeds, and opens no history job after leaving it", async () => {
    let failures = 1;
    const mine = ended(1, "Mine");
    const { instances, hold } = mockDashboard({
      devices: [peer], jobs: [mine], peerJobs: [ended(2, "Peer job")],
      respond(url) {
        if (url.startsWith(`${peer.url}/api/jobs?ended=false`) && failures-- > 0) return jsonResponse({ message: "busy" }, 500);
      },
    });
    render(<App />);
    await waitFor(() => expect(titles()).toEqual(["Mine"]));
    act(() => instances[1].emit(...event("job_completed", mine)));
    await waitFor(() => expect(titles()).toEqual(["Mine", "Peer job"]));

    await screen.findByRole("heading", { name: "Mine" });
    const release = hold(`GET /api/jobs/${mine.job_id}`);
    instances[0].emit("ready");
    await waitFor(() => expect(() => hold(`GET /api/jobs/${mine.job_id}`)).not.toThrow());
    fireEvent.click(screen.getByRole("button", { name: /Needs Attention/ }));
    await release(mine);
    await act(async () => {});
    expect(location.hash).toBe("");
  });

  it("shows Job not found when the last device loads during the lookup", async () => {
    const remoteUrl = "https://slow.example.ts.net";
    const missingId = "99999999-9999-4999-8999-999999999999";
    // Unlike setting location.hash, this does not fire the event that starts a lookup of its own.
    window.history.replaceState(null, "", `/#job=${missingId}`);
    const { hold, fetched } = mockDashboard({ devices: [{ device_id: "rem", name: "Slow", url: remoteUrl }] });
    const releaseJobs = hold(`GET ${remoteUrl}/api/jobs?ended=false&limit=500&offset=0`);
    const releaseLookup = hold(`GET ${remoteUrl}/api/jobs/${missingId}`);
    render(<App />);
    await waitFor(() => expect(fetched).toContain(`GET ${remoteUrl}/api/jobs/${missingId}`));
    await releaseJobs({ jobs: [], total: 0, as_of: "2026-01-01T00:00:00Z" });
    expect(screen.queryByText("Job not found")).toBeNull();
    await releaseLookup({ message: "Not found" }, 404);
    await screen.findByText("Job not found");
  });

  it("renders both transient error banner and job last_error without hiding last_error", async () => {
    const jobId = "66666666-6666-4666-8666-666666666666";
    mockDashboard({
      jobs: [makeJob(jobId, "Broken run", { phase: "failed", last_error: "Worker crashed with exit code 2" })],
      respond(url) {
        if (url === `/api/jobs/${jobId}/resume`) return jsonResponse({ message: "Resume failed" }, 500);
      },
    });

    render(<App />);
    await waitFor(() => expect(screen.getByText("Worker crashed with exit code 2")).toBeTruthy());
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    expect(screen.getByRole("button", { name: "Abandon" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.getByText("Resume failed")).toBeTruthy());
    expect(screen.getByText("Worker crashed with exit code 2")).toBeTruthy();
  });

  it("traps and restores modal focus safely and focuses Display name on Manage Devices", async () => {
    const jobId = "77777777-7777-4777-8777-777777777777";
    const remoteUrl = "https://remote.example.ts.net";
    mockDashboard({
      devices: [{ device_id: "rem-1", name: "Remote", url: remoteUrl }],
      jobs: [makeJob(jobId, "Active task", { group: "repo-a" })],
    });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Active task" })).toBeTruthy());

    // Manage Devices opens with focus on Display name (NOT the destructive Remove button).
    fireEvent.click(screen.getByTitle("Manage devices"));
    const nameInput = screen.getByLabelText("Display name");
    expect(document.activeElement).toBe(nameInput);
    fireEvent.keyDown(document, { key: "Escape" });

    // Abandon opens with focus on Cancel, traps Tab/Shift+Tab, and restores focus on Escape.
    const abandonBtn = screen.getByRole("button", { name: "Abandon" });
    abandonBtn.focus();
    fireEvent.click(abandonBtn);
    const dialog = screen.getByRole("dialog");
    const cancelBtn = screen.getByRole("button", { name: "Cancel" });
    const confirmBtn = screen.getByRole("button", { name: "Abandon Job" });
    expect(dialog.getAttribute("aria-labelledby")).toBeTruthy();
    expect(document.documentElement.dataset.scrollLocked).toBe("1");
    expect(document.activeElement).toBe(cancelBtn);
    fireEvent.keyDown(document, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(confirmBtn);
    fireEvent.keyDown(document, { key: "Tab" });
    expect(document.activeElement).toBe(cancelBtn);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.documentElement.dataset.scrollLocked).toBeUndefined();
    expect(document.activeElement).toBe(abandonBtn);
  });

  it("clears stale detail when switching to an empty scope and preserves explicit scope across refreshes", async () => {
    const jobId = "88888888-8888-4888-8888-888888888888";
    const job = makeJob(jobId, "Running task", { group: "repo-a" });
    const job2 = {
      ...job,
      job_id: "88888888-8888-4888-8888-888888888889",
      title: "Second running task",
    };
    const jobs = [job];
    const { instances } = mockDashboard({ jobs });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Running task" })).toBeTruthy());

    // Explicitly choose empty Needs Attention -> clears detail and stays on Needs Attention after SSE refresh renders new active count.
    fireEvent.click(screen.getByRole("button", { name: /Needs Attention/i }));
    await waitFor(() =>
      expect(screen.getByText(/Select a job to inspect its graph/i)).toBeTruthy(),
    );
    jobs.push(job2);
    instances[0].emit("ready");
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /All Active Jobs\s*2/i })).toBeTruthy(),
    );
    expect(screen.getByText("Needs Attention", { selector: ".list-heading" })).toBeTruthy();
    expect(screen.getByText(/Select a job to inspect its graph/i)).toBeTruthy();
  });
});
