import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { type CodingWorkflowStats, parseCodingStats } from "../api";
import { App } from "../App";
import { StatsPane } from "../components/StatsPane";
import { TERMINAL } from "../format";
import { getDetailScrollContainer } from "../components/Timeline";
import type { JobStats, Phase, StatsSummary } from "../types";
import { makeWaitJob, makeLocalDevice, jobSummaryDefaults } from "./fixtures";
import { jsonResponse, mockDashboard } from "./dashboard";

const noTotals: StatsSummary = {
  cost_usd: null, engine_seconds: 0, human_wait_seconds: 0, phases: [], evaluations: [],
};

const unfinished = (jobs: JobStats[], as_of: string, ratings: Record<string, number> = {}) =>
  jsonResponse({
    jobs: jobs.map(({ evaluations, workflow_stats, ...job }) => ({
      ...job,
      rating: ratings[job.job_id] ?? null, flags: workflow_stats?.pr_merged ? ["pr_merged"] : [],
    })),
    as_of,
  });

describe("Statistics pane", () => {
  const row = (job_id: string, cost_usd: number | null, ended_at: string | null = "2026-01-01T00:00:01Z"): JobStats => ({
    ...makeWaitJob(), job_id, title: job_id, cost_usd, evaluations: [], workflow_stats: null,
    ended_at, phase: ended_at ? "completed" : "running", is_triage_follow_up: false, triage_follow_up_ids: [],
    engine_seconds: 0, human_wait_seconds: 0, planned_wait_count: 0, escalation_wait_count: 0,
  });
  const peer = { ...makeLocalDevice(), id: "remote", name: "Remote", baseUrl: "https://remote" };
  const counts = () => [...document.querySelectorAll(".stats-count")].map((c) => c.textContent);
  const rating = (model: string, n: number) => ({
    kind: "pr_retrospective", rubric_version: 1, rater: model + "_medium",
    agent: "agent", model, reasoning_effort: "medium", created_at: "2026-01-01T00:00:00Z",
    scores: { value: n, correctness: n, risk_control: n, reversibility: n,
      code_health: n, verification: n, strategy: n },
    summary: `Review by ${model}.`,
  });

  it.each([
    { evaluations: {} },
    { evaluations: null },
    { evaluations: [null] },
    { evaluations: [{ ...rating("astra", 8), model: null }] },
    { evaluations: [{ ...rating("astra", 8), scores: {} }] },
    { evaluations: [{ ...rating("astra", 8), scores: { value: "8" } }] },
    { is_triage_follow_up: true, parent_job_id: null },
    { triage_follow_up_ids: [42] },
  ])("isolates malformed peer stats %j", async (bad) => {
    const localDevice = makeLocalDevice();
    const job = row("Local job", null, null);
    vi.stubGlobal("fetch", async (url: string) => {
      const { origin, pathname, searchParams } = new URL(url, location.origin);
      if (pathname === "/api/stats/summary") return jsonResponse(noTotals);
      if (pathname === "/api/stats/unfinished") return unfinished([job], "2027-01-01T00:00:00Z");
      if (searchParams.get("ended") === "true") return jsonResponse({ stats: [], total: 0, as_of: job.created_at });
      return jsonResponse({ stats: [origin === peer.baseUrl ? { ...job, ...bad } : job], total: 1, as_of: job.created_at });
    });
    render(<StatsPane devices={[localDevice, peer]} group={null} onSelectJob={vi.fn()} onMobileBack={vi.fn()} />);
    const field = "evaluations" in bad ? "evaluations" : "triage links";
    expect((await screen.findByRole("alert")).textContent).toContain(`Remote: Malformed /api/stats ${field}`);
    await screen.findByText("Local job");
    expect((await screen.findByText("Avg Retro")).nextElementSibling?.textContent).toBe("—");
  });

  it("pages, sorts and searches every job, loading full rows only for the open page", async () => {
    // Each server already returns its rows in the requested order, as of the requested time.
    const running = row("running", 97.5, null);
    const backlog = Array.from({ length: 1000 }, (_, n) => row(`open-${n}`, null, null));
    const byCost = {
      local: [...Array.from({ length: 60 }, (_, n) => row(`local-${n}`, 100 - n)), running, ...backlog],
      peer: [row("peer-a", 95.5), row("peer-b", 42.5), row("peer-free", null)],
    };
    const urls: URL[] = [];
    let now = "2026-01-02T00:00:00Z";
    vi.stubGlobal("fetch", async (raw: string) => {
      const url = new URL(raw, location.origin);
      urls.push(url);
      const as_of = url.searchParams.get("as_of") ?? now;
      const rows = (url.origin === peer.baseUrl ? byCost.peer : byCost.local).filter((r) => r.created_at < as_of);
      const ended = rows.filter((r) => r.ended_at && r.ended_at < as_of);
      if (url.pathname === "/api/stats/summary") {
        return jsonResponse({ ...noTotals, phases: [{ phase: "completed", jobs: ended.length, flags: {} }] });
      }
      if (url.pathname === "/api/stats/unfinished") return unfinished(rows.filter((r) => !ended.includes(r)), as_of);
      const ids = url.searchParams.get("job_ids")?.split(",");
      const matching = ids ? rows.filter((r) => ids.includes(r.job_id)) : ended;
      const offset = Number(url.searchParams.get("offset"));
      return jsonResponse({ stats: matching.slice(offset, offset + 50), total: matching.length, as_of });
    });
    render(<StatsPane devices={[makeLocalDevice(), peer]} group={null} onSelectJob={vi.fn()} onMobileBack={vi.fn()} />);
    const titles = () => screen.queryAllByRole("link").map((a) => a.textContent);
    await screen.findByText("1–50 of 1,064");
    const detailed = () => urls.flatMap((u) => u.searchParams.get("job_ids")?.split(",") ?? []);
    expect(detailed()).toHaveLength(50);
    // Jobs that start, change or finish while the pane is open change neither its rows nor its totals.
    byCost.local.unshift({ ...row("new", 200, null), created_at: now });
    Object.assign(running, { cost_usd: 500, phase: "completed", ended_at: now });
    now = "2026-01-03T00:00:00Z";
    fireEvent.click(screen.getByRole("button", { name: "Sort by cost" }));
    await waitFor(() => expect(titles().slice(2, 8)).toEqual(["local-2", "running", "local-3", "local-4", "peer-a", "local-5"]));
    expect(screen.getByRole("button", { name: "Sort by cost" }).closest("th")!.ariaSort).toBe("descending");
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByText("51–100 of 1,064");
    expect(titles().slice(0, 14)).toEqual([
      ...Array.from({ length: 10 }, (_, n) => `local-${48 + n}`), "peer-b", "local-58", "local-59", "open-0",
    ]);
    expect(detailed()).toHaveLength(150);
    expect(screen.getByText("Jobs", { selector: ".stat-tile *" }).nextElementSibling?.textContent).toBe("1064");
    expect(counts()).toEqual(["Completed63", "Merged with issue0", "Failed0", "Abandoned0", "Ongoing1001"]);

    fireEvent.click(screen.getByRole("button", { name: "Sort by cost" }));
    await waitFor(() => expect(urls.at(-1)!.search).toMatch(/sort=cost&descending=false&.*offset=0/));
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: " retry " } });
    await waitFor(() => expect(urls.filter((u) => u.searchParams.get("search") === "retry").map((u) => u.pathname).sort())
      .toEqual(["/api/stats", "/api/stats", "/api/stats/summary", "/api/stats/summary"]));
    // The server rejects any other parameter.
    expect([...new Set(urls.flatMap((u) => [...u.searchParams.keys()]))].sort())
      .toEqual(["as_of", "descending", "ended", "job_ids", "limit", "offset", "rating_kind", "search", "sort"]);
  });

  it("links only post-merge triage relatives on their own device", async () => {
    const stats = [
      { ...row("parent", null), triage_follow_up_ids: ["first", "second"] },
      { ...row("first", null), parent_job_id: "parent", is_triage_follow_up: true },
      { ...row("cleanup", null), parent_job_id: "other", workflow: "cleanup-task" },
      row("other", null),
    ];
    const as_of = "2027-01-01T00:00:00Z";
    vi.stubGlobal("fetch", async (url: string) => {
      if (url.includes("/summary")) return jsonResponse(noTotals);
      return url.includes("/unfinished") ? unfinished([], as_of) : jsonResponse({ stats, total: 4, as_of });
    });
    const select = vi.fn();
    render(<StatsPane devices={[{ ...makeLocalDevice(), id: "peer" }]} group={null} onSelectJob={select} onMobileBack={vi.fn()} />);
    const links = await screen.findAllByTitle(/post-merge triage/);
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows.map((row) => within(row).queryAllByTitle(/post-merge triage/).length)).toEqual([2, 1, 0, 0]);
    expect(links.map((a) => a.getAttribute("href"))).toEqual(
      ["first", "second", "parent"].map((id) => `#device=peer&job=${id}`),
    );
    for (const link of links) fireEvent.click(link);
    expect(select.mock.calls).toEqual([["peer", "first"], ["peer", "second"], ["peer", "parent"]]);
  });

  it("keeps each device's order and totals, asks only devices with rows left, and moves the window", async () => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date("2026-01-02T00:00:00Z") });
    const rated = (id: string, score: number) => ({ ...row(id, null), evaluations: [{ ...rating("astra", 1), scores: { value: score } }] });
    // The server's rounding can differ from this browser's, as for the first two rows.
    const local = [rated("a", 0.3), rated("b", 0.1 + 0.2), ...Array.from({ length: 58 }, (_, n) => rated(`local-${n}`, 0.1))];
    const urls: URL[] = [];
    vi.stubGlobal("fetch", async (raw: string) => {
      const url = new URL(raw, location.origin);
      urls.push(url);
      const isPeer = url.origin === peer.baseUrl;
      const as_of = "2026-01-02T00:00:00Z";
      if (url.pathname.endsWith("/unfinished")) return unfinished(isPeer ? [row("open", null, null)] : [], as_of);
      if (url.pathname.endsWith("/summary")) {
        if (isPeer) return jsonResponse({ message: "busy" }, 500);
        return jsonResponse({ ...noTotals, phases: [{ phase: "completed", jobs: 60, flags: {} }] });
      }
      if (url.searchParams.has("job_ids")) return jsonResponse({ stats: [row("open", null, null)], total: 1, as_of });
      const stats = isPeer ? [rated("peer", 0.9)] : local;
      const offset = Number(url.searchParams.get("offset"));
      return jsonResponse({ stats: stats.slice(offset, offset + 50), total: stats.length, as_of });
    });
    const pane = (group: string | null) => (
      <StatsPane devices={[makeLocalDevice(), peer]} group={group} onSelectJob={vi.fn()} onMobileBack={vi.fn()} />
    );
    const { rerender } = render(pane(null));
    await screen.findByText("1–50 of 62");
    fireEvent.click(screen.getByRole("button", { name: "Sort by retrospective" }));
    await waitFor(() => expect(screen.getAllByRole("link").slice(0, 3).map((a) => a.textContent)).toEqual(["peer", "a", "b"]));
    // The peer's ended jobs could not be totalled, so its open job is left out too.
    expect(screen.getByText("Jobs", { selector: ".stat-tile *" }).nextElementSibling?.textContent).toBe("60");
    urls.length = 0;
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByText("Page 2");
    await waitFor(() => expect(screen.getAllByRole("link").at(-1)!.textContent).toBe("open"));
    expect(urls.filter((url) => url.origin === peer.baseUrl && url.searchParams.has("ended"))).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: "24h" }));
    await waitFor(() => expect(urls.at(-1)!.searchParams.get("since")).toBe("2026-01-01T00:00:00.000Z"));
    vi.setSystemTime(new Date("2026-01-03T00:00:00Z"));
    rerender(pane("repo"));
    await waitFor(() => expect(urls.at(-1)!.searchParams.get("group")).toBe("repo"));
    expect(urls.at(-1)!.searchParams.get("since")).toBe("2026-01-02T00:00:00.000Z");
    vi.useRealTimers();
  });

  it("accepts stats serialized by the coding plugin", () => {
    const raw = execFileSync(resolve("../.venv/bin/python"), ["-c",
      "from castle_steward_coding.stats import CodingWorkflowStats; print(CodingWorkflowStats().model_dump_json())",
    ], { encoding: "utf8" });
    expect(parseCodingStats(JSON.parse(raw))).not.toBeNull();
  });

  it("toggles from the list header, scopes /api/stats, derives statuses, and opens a job", async () => {
    const coding: CodingWorkflowStats = {
      difficulty: "high",
      coder_model: "gpt-6.2-sol",
      simplifier_model: null,
      stage1_review_rounds: 2,
      stage1_findings: { blocking: 3, non_blocking: 1, fixed: 2, deferred: 1, disagreed: 0 },
      stage3_fix_rounds: 1,
      pr_number: 42,
      pr_url: "https://github.com/o/r/pull/42",
      pr_merged: true,
      pr_comments: { total: 4, fixed: 2, deferred: 1, disagreed: 0, open: 1 },
      commit_count: 5,
      pre_simplify_diff: { files: 3, added: 120, deleted: 4 },
      post_simplify_diff: null,
      final_diff: { files: 4, added: 130, deleted: 9 },
    };
    const stat = (day: number, title: string, phase: Phase, ws: JobStats["workflow_stats"]): JobStats => ({
      ...jobSummaryDefaults,
      job_id: `0000000${day}-0000-4000-8000-000000000000`,
      workflow: "code",
      group: "repo-a",
      title,
      phase,
      created_at: `2026-01-0${day}T00:00:00Z`,
      updated_at: `2026-01-0${day}T00:00:00Z`,
      warning_count: 0,
      cost_usd: day === 1 ? 1.5 : null,
      engine_seconds: 125,
      human_wait_seconds: 3600,
      planned_wait_count: 2,
      escalation_wait_count: day === 1 ? 1 : 0,
      workflow_stats: ws,
      evaluations: [],
      is_triage_follow_up: false,
      triage_follow_up_ids: [],
    });
    // The server totals every ended job, including those not on this page.
    const totals: StatsSummary = {
      cost_usd: 99.5, engine_seconds: 7200, human_wait_seconds: 60,
      phases: [
        { phase: "completed", jobs: 900, flags: {} },
        { phase: "abandoned", jobs: 5, flags: { pr_merged: 2 } },
      ],
      evaluations: [{ kind: "pr_retrospective", average: 7.42, jobs: 800 }, { kind: "other", average: 1, jobs: 9 }],
    };
    const stats = [
      { ...stat(1, "Shipped", "completed", { ...coding }), workflow: "code-v2" },
      stat(2, "Merged then failed", "failed", { ...coding, pr_url: "javascript:alert(1)" }),
      { ...stat(3, "Broke", "failed", { runs: 2 }), workflow: "demo" },
      { ...stat(4, "Dropped", "abandoned", { ...coding, pr_merged: false }), workflow: "single-agent-code" },
      stat(5, "In flight", "running", { unexpected: 1 }),
      { ...stat(6, "Custom merge", "failed", { pr_merged: true }), workflow: "demo" },
    ];
    stats[0].evaluations = [rating("astra", 8), rating("neon", 10)];
    stats[0].evaluations[0].scores.value = 6;
    stats[1].evaluations = [rating("astra", 6), { ...rating("other", 1), kind: "other" }];
    const listed = { ...stats[4], workflow: "code-v2", pending_waits: [], cost_usd: 3.25, workflow_stats: { ...coding } };
    const statsUrls: string[] = [];
    let failStats = false;
    mockDashboard({
      jobs: [listed],
      respond(url) {
        if (url.startsWith("/api/stats")) {
          if (failStats) return jsonResponse({ error: "boom" }, 500);
          if (url.startsWith("/api/stats/summary")) return jsonResponse(url.includes("since=") ? noTotals : totals);
          statsUrls.push(url);
          const open = stats.toReversed().filter(({ phase }) => !TERMINAL.has(phase));
          if (url.startsWith("/api/stats/unfinished")) {
            return unfinished(open, "2026-01-09T00:00:00Z", { [stats[1].job_id]: 6 });
          }
          const found = url.includes("job_ids=") ? open : stats.toReversed().filter(({ phase }) => TERMINAL.has(phase));
          return jsonResponse({ stats: found, total: found.length, as_of: "2026-01-09T00:00:00Z" });
        }
        const job = [listed, ...stats].find((s) => url === `/api/jobs/${s.job_id}`);
        if (job) return jsonResponse({ ...job, pending_waits: [] });
      },
    });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "In flight" })).toBeTruthy());
    const list = within(screen.getByRole("region", { name: "Job list" }));
    expect(list.getByText("code-v2 · 00000005")).toBeTruthy();
    expect(list.queryByText("$3.25")).toBeNull();
    expect(list.queryByText("#42")).toBeNull();
    const detail = within(screen.getByRole("region", { name: "Job detail" }));
    expect(detail.getByText("$3.25")).toBeTruthy();
    expect(detail.getByRole("link", { name: "#42" }).getAttribute("href")).toBe(coding.pr_url);
    const toggle = screen.getByRole("button", { name: "Statistics" });
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    await waitFor(() => expect(screen.getByText("Shipped")).toBeTruthy());
    expect(statsUrls).toEqual([
      "/api/stats/unfinished?rating_kind=pr_retrospective",
      `/api/stats?job_ids=${[6, 5, 3, 2].map((n) => stats[n - 1].job_id).join("%2C")}&as_of=2026-01-09T00%3A00%3A00Z&offset=0&limit=4`,
      "/api/stats?ended=true&sort=created&descending=true&as_of=2026-01-09T00%3A00%3A00Z&offset=0&limit=50",
    ]);

    const [custom, ...rows] = screen.getAllByRole("row").slice(1);
    expect(within(custom).getByRole("img").getAttribute("aria-label")).toBe("Merged with issue");
    expect(rows.map((r) => within(r).getByRole("img").getAttribute("aria-label"))).toEqual([
      "Ongoing", "Abandoned", "Failed", "Merged with issue", "Completed",
    ]);
    await screen.findByText("Avg Retro");
    expect(counts()).toEqual(["Completed900", "Merged with issue4", "Failed1", "Abandoned3", "Ongoing1"]);
    const tiles = [...document.querySelectorAll(".stat-tile-value")].map((t) => t.textContent);
    expect(tiles).toEqual(["909", "$99.50", "7.4 (N=801)", "2h 8m", "4h 1m"]);

    const shipped = rows[4];
    const title = within(shipped).getByRole("link", { name: "Shipped" });
    expect(title).toMatchObject({ title: "Shipped", hash: `#job=${stats[0].job_id}` });
    expect(within(shipped).getByText("code-v2")).toBeTruthy();
    for (const text of [
      "2m 5s", "1h", "2 planned · 1 esc", "$1.50", "high", "gpt-6.2-sol",
      "3 blk / 1 non-blk", "2 fix · 1 def · 0 dis · 1 open", "3f +120/-4",
    ]) {
      expect(shipped.textContent).toContain(text);
    }
    expect(within(shipped).getByRole("link", { name: "#42" }).getAttribute("href")).toBe(coding.pr_url);
    expect(within(rows[3]).queryByRole("link", { name: "#42" })).toBeNull();
    expect(within(rows[3]).getByText("#42")).toBeTruthy();
    expect(within(rows[2]).getAllByText("\u2014")).toHaveLength(6);
    expect(rows[3].querySelector("summary")?.textContent).toBe("6.0 · 1/2 raters");
    const details = shipped.querySelector("details")!;
    details.scrollIntoView = vi.fn();
    fireEvent.click(within(shipped).getByText("8.9"));
    expect(details.open).toBe(true);
    expect(within(shipped).getByText("astra · 7.7")).toBeTruthy();
    expect(within(shipped).getByText("neon · 10.0")).toBeTruthy();
    expect(within(shipped).getByText("Review by neon.")).toBeTruthy();
    expect(shipped.querySelectorAll(".retro-rating .stat-kv")).toHaveLength(14);
    expect(screen.getByRole("table")).toBeTruthy();
    expect(within(rows[2]).queryByText("Unrecognized stats")).toBeNull();
    expect(within(rows[0]).getByText("Unrecognized stats")).toBeTruthy();

    fireEvent.click(within(screen.getByLabelText("Scopes and groups")).getByRole("button", { name: /repo-a/ }));
    await waitFor(() => expect(statsUrls.at(-1)).toContain("/api/stats?ended=true&group=repo-a&sort="));
    fireEvent.click(await screen.findByRole("button", { name: "24h" }));
    await waitFor(() => expect(statsUrls.at(-1)).toContain("since="));
    const params = new URL(statsUrls.at(-1)!, "http://x").searchParams;
    expect(params.get("group")).toBe("repo-a");
    expect(params.get("since")).toMatch(/Z$/);
    expect(Math.abs(Date.now() - 24 * 3_600_000 - Date.parse(params.get("since")!))).toBeLessThan(60_000);

    await waitFor(() => expect(screen.getByText("Avg Retro").nextElementSibling?.textContent).toBe("6.0 (N=1)"));
    failStats = true;
    fireEvent.click(screen.getByRole("button", { name: "7d" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Could not load jobs from Local");
    expect(screen.queryByText(/No jobs match/)).toBeNull();
    await waitFor(() => expect(screen.queryByText("Engine time")).toBeNull());
    failStats = false;
    fireEvent.click(screen.getByRole("button", { name: "All" }));
    const shippedLink = await screen.findByRole("link", { name: "Shipped" });
    expect(fireEvent.click(shippedLink, { metaKey: true })).toBe(true);
    expect(screen.getByRole("table")).toBeTruthy();
    vi.stubGlobal("innerWidth", 390);
    fireEvent.click(shippedLink);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Shipped" })).toBeTruthy());
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    expect(screen.queryByRole("table")).toBeNull();

    const thread = document.querySelector<HTMLElement>(".thread")!;
    const scroll = thread.closest<HTMLElement>(".detail-scroll")!;
    const pane = thread.closest<HTMLElement>(".detail-pane")!;
    scroll.style.overflowY = "auto";
    expect(getDetailScrollContainer(thread)).toBe(scroll);
    scroll.style.overflowY = "visible";
    pane.style.overflowY = "auto";
    expect(getDetailScrollContainer(thread)).toBe(pane);
    pane.style.overflowY = "visible";
    expect(getDetailScrollContainer(thread)).toBe(document.documentElement);

    // Mobile back button closes Stats and returns to the job list.
    fireEvent.click(toggle);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Statistics" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /← Jobs/ }));
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    expect(screen.queryByRole("heading", { name: "Statistics" })).toBeNull();

    // Non-link cells in Stats still select the job on modifier clicks.
    fireEvent.click(toggle);
    const shippedCell = within((await screen.findByRole("link", { name: "Shipped" })).closest("tr")!).getByText("$1.50");
    expect(fireEvent.click(shippedCell, { metaKey: true })).toBe(true);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Shipped" })).toBeTruthy());
    expect(screen.queryByRole("table")).toBeNull();
  });
});
