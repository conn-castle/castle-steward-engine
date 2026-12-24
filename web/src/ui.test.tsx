import { useState } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, expectTypeOf, it, vi } from "vitest";
import { fetchAllJobs, fetchJobArtifact, fetchJobEvents, mergeEvents } from "./api";
import { App } from "./App";
import { Markdown } from "./components/Markdown";
import { Rail } from "./components/Rail";
import { StatsPane } from "./components/StatsPane";
import { getDetailScrollContainer, TimelineThread, WarningsPanel } from "./components/Timeline";
import { WaitDock } from "./components/WaitDock";
import { computeDagLayout } from "./dag";
import {
  buildTimelineItems,
  computeNodeRounds,
  formatClock,
  formatCodeCommentLocation,
  formatTurnCost,
  formatTurnTokens,
  humanizeNode,
  jobHash,
  SSE_TYPES,
  waitStepLabel,
} from "./format";
import type {
  CodingWorkflowStats,
  HealthResponse,
  JobStats,
  JobStatus,
  JobSummary,
  JobWarningEvent,
  NodeSummary,
  Phase,
  QuestionsWait,
  RunEvent,
  TurnCompletedEvent,
  WorkflowDescription,
} from "./types";
import type { DeviceInfo, WaitDraft } from "./view-types";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  localStorage.clear();
  sessionStorage.clear();
  window.history.replaceState(null, "", "/");
});

const jobSummaryDefaults = {
  desired_state: "active",
  title: null,
  last_error: null,
  ended_at: null,
  cost_usd: null,
} satisfies Partial<JobSummary>;

const jobDefaults = {
  ...jobSummaryDefaults,
  workflow_stats: null,
  target_path: null,
  diff: null,
  next_nodes: [],
  pending_waits: [],
  active_turns: [],
} satisfies Partial<JobStatus>;

const workflowDefaults = { branches: [], fan_outs: [], input_schema: {} };

function textWait(prompt: string): QuestionsWait {
  return { type: "questions", questions: [{ prompt }] };
}

describe("format and DAG helpers", () => {
  it("subscribes to every run event type", () => {
    expectTypeOf<(typeof SSE_TYPES)[number]>().toEqualTypeOf<RunEvent["type"]>();
  });

  it("humanizes acronyms, hashes, and strips wait step prefixes", () => {
    expect(humanizeNode("check_pr_ci")).toBe("Check PR CI");
    expect(waitStepLabel("escalate_pr_stuck")).toBe("PR stuck");
    expect(waitStepLabel("ask_html_review")).toBe("HTML review");
    expect(jobHash("local", "a&b")).toBe("#job=a%26b");
    expect(jobHash("rem&1", "a&b")).toBe("#device=rem%261&job=a%26b");
  });

  it("groups parallel wave turns into one round and counts revisits", () => {
    const agent = { agent: "claude", model: "opus" };
    const events: RunEvent[] = [
      { seq: 1, job_id: "j1", ts: "2026-01-01T00:00:00Z", type: "turn_started", node: "review", turn_key: "t1:0", turn_index: 0, attempt: 1, session_name: "r1", agent },
      { seq: 2, job_id: "j1", ts: "2026-01-01T00:00:01Z", type: "turn_started", node: "review", turn_key: "t2:0", turn_index: 0, attempt: 1, session_name: "r2", agent },
      { seq: 3, job_id: "j1", ts: "2026-01-01T00:00:02Z", type: "turn_started", node: "review", turn_key: "opaque", turn_index: 1, attempt: 1, session_name: "r1", agent },
      { seq: 4, job_id: "j1", ts: "2026-01-01T00:00:03Z", type: "turn_started", node: "review", turn_key: "t3:0", turn_index: 0, attempt: 1, session_name: "r1", agent },
    ];
    const { counts, roundBySeq } = computeNodeRounds(events);
    expect(counts.get("review")).toBe(2);
    expect(roundBySeq.get(2)).toBe(1);
    expect(roundBySeq.get(3)).toBe(1);
    expect(roundBySeq.get(4)).toBe(2);
    const turns = buildTimelineItems(events).filter((it) => it.kind === "turn");
    expect(turns.map((t) => t.isFollowUp)).toEqual([false, false, true, false]);
  });

  it("computes DAG node states, back-edge lanes, and timeline pairings", () => {
    const wf: WorkflowDescription = {
      ...workflowDefaults,
      name: "ship",
      entry_node: "check",
      nodes: [
        { name: "check", kind: "step" },
        { name: "escalate_pr_stuck", kind: "wait" },
      ],
      edges: [["check", "escalate_pr_stuck"], ["escalate_pr_stuck", "check"]],
    };
    const job: JobStatus = {
      ...jobDefaults,
      job_id: "j1",
      workflow: "ship",
      group: "repo",
      phase: "waiting",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:05Z",
      warning_count: 0,
      pending_waits: [
        {
          wait_id: "w1",
          node: "escalate_pr_stuck",
          opened_at: "2026-01-01T00:00:05Z",
          wait: textWait("Continue?"),
        },
      ],
    };
    const events: RunEvent[] = [
      { seq: 1, job_id: "j1", ts: "2026-01-01T00:00:00Z", type: "step_started", node: "check" },
      { seq: 2, job_id: "j1", ts: "2026-01-01T00:00:02Z", type: "step_completed", node: "check" },
      { seq: 3, job_id: "j1", ts: "2026-01-01T00:00:03Z", type: "step_started", node: "check" },
      { seq: 4, job_id: "j1", ts: "2026-01-01T00:00:04Z", type: "step_completed", node: "check" },
    ];
    const layout = computeDagLayout(wf, job, events, "check");
    expect(layout).not.toBeNull();
    expect(layout!.edges.some((e) => e.className.includes("back"))).toBe(true);
    const checkNode = layout!.nodes.find((n) => n.name === "check")!;
    expect(checkNode.className).toContain("done");
    expect(checkNode.className).toContain("selected");
    expect(checkNode.rounds).toBe(2);
    expect(layout!.nodes.find((n) => n.name === "escalate_pr_stuck")!.className).toContain("wait");
    for (const phase of ["abandoning", "abandoned"] as const) {
      const stoppedJob: JobStatus = {
        ...job,
        phase,
        desired_state: "abandoned",
        ended_at: phase === "abandoned" ? job.updated_at : null,
        next_nodes: ["escalate_pr_stuck"],
      };
      const stoppedLayout = computeDagLayout(wf, stoppedJob, events, null)!;
      const stoppedWaitNode = stoppedLayout.nodes.find((n) => n.name === "escalate_pr_stuck")!;
      expect(stoppedWaitNode.className).toContain("pending");
    }
    const timeline = buildTimelineItems(events);
    expect(timeline).toHaveLength(1);
    expect(timeline[0].kind === "step-group" && timeline[0].steps).toHaveLength(2);
  });

  it("paginates jobs/events, merges events by seq, and loads artifacts via api.ts", async () => {
    const mkSum = (n: number): JobSummary => ({
      ...jobSummaryDefaults,
      job_id: `j-${n}`,
      workflow: "code",
      group: "repo",
      phase: "running",
      warning_count: 0,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    });
    const page1 = Array.from({ length: 500 }, (_, i) => mkSum(i));
    const page2 = [mkSum(499), mkSum(500)];
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url === "/api/jobs?limit=500&offset=0") return jsonResponse({ jobs: page1 });
      if (url === "/api/jobs?limit=500&offset=500") return jsonResponse({ jobs: page2 });
      if (url === "/api/jobs/j-1/events?after_seq=5&limit=2000") {
        return jsonResponse({
          events: [{ seq: 6, job_id: "j-1", ts: "2026-01-01T00:00:06Z", type: "step_started", node: "a" }],
        });
      }
      if (url === "/api/jobs/j-1/artifacts/report.md") return new Response("# Report", { status: 200 });
      if (url === "/api/jobs/j-1/artifacts/missing.md") {
        return jsonResponse({ message: "Artifact not found" }, 404);
      }
      return jsonResponse({}, 404);
    }));

    const jobsRes = await fetchAllJobs("");
    expect(jobsRes.truncated).toBe(false);
    expect(jobsRes.jobs).toHaveLength(501);

    const evRes = await fetchJobEvents("", "j-1", 5);
    expect(evRes).toEqual({
      events: [{ seq: 6, job_id: "j-1", ts: "2026-01-01T00:00:06Z", type: "step_started", node: "a" }],
      truncated: false,
    });
    expect(await fetchJobArtifact("", "j-1", "report.md")).toBe("# Report");
    await expect(fetchJobArtifact("", "j-1", "missing.md")).rejects.toThrow("Artifact not found");

    const ev = (seq: number, job_id: string, node: string): RunEvent => ({
      seq, job_id, ts: "2026-01-01T00:00:00Z", type: "step_started", node,
    });
    const merged = mergeEvents(
      [ev(3, "j-1", "old3"), ev(1, "j-1", "n1"), ev(2, "other", "skip")],
      [ev(3, "j-1", "new3"), ev(2, "j-1", "n2")],
      "j-1",
    );
    expect(merged.map((e) => [e.seq, e.type === "step_started" ? e.node : ""])).toEqual([
      [1, "n1"], [2, "n2"], [3, "new3"],
    ]);
  });
});

describe("WarningsPanel", () => {
  it.each([false, true])("shows the raw count and expands occurrences (same second: %s)", (sameSecond) => {
    const warnings: JobWarningEvent[] = [
      ["probe_quota", "claude", "00.123"],
      ["check_quota", "codex", sameSecond ? "00.456" : "01.123"],
      ["retry_probe", "claude", sameSecond ? "00.789" : "02.123"],
    ].map(([node, provider, seconds], i) => ({
      type: "job_warning", seq: i + 1, job_id: "j1", ts: `2026-01-01T00:00:${seconds}Z`,
      code: "quota_unavailable", message: "Quota unavailable", node, provider, details: {},
    }));
    render(<WarningsPanel warnings={warnings} open onToggle={vi.fn()} />);

    expect(screen.getByRole("button", { name: /3 warnings \(non-fatal\)/ })).toBeTruthy();
    const rows = screen.getAllByText("Quota unavailable");
    expect(rows).toHaveLength(2);
    const toggle = rows[0].closest("summary")!;
    const group = toggle.closest("details")!;
    expect(group.open).toBe(false);
    expect(within(toggle).getByText("×2")).toBeTruthy();
    const firstClock = formatClock(warnings[0].ts);
    const timeLabel = sameSecond ? firstClock : `${firstClock} – ${formatClock(warnings[2].ts)}`;
    expect(within(toggle).getByText(timeLabel)).toBeTruthy();
    expect(within(rows[1].parentElement!).getByText("Check quota")).toBeTruthy();

    fireEvent.click(toggle);
    expect(group.open).toBe(true);
    const occurrences = within(group).getAllByRole("listitem");
    expect(occurrences).toHaveLength(2);
    for (const [i, warning] of [warnings[0], warnings[2]].entries()) {
      expect(within(occurrences[i]).getByText(humanizeNode(warning.node))).toBeTruthy();
      expect(within(occurrences[i]).getByText(formatClock(warning.ts)).getAttribute("datetime")).toBe(warning.ts);
    }
  });
});

const localDevice: DeviceInfo = {
  id: "local",
  isLocal: true,
  name: "host",
  baseUrl: "",
  status: "live",
  loaded: true,
  jobs: [],
  openWaits: [],
  workflowMap: new Map(),
  jobsTruncated: false,
  drainingFor: null,
};

const baseWaitJob: JobStatus = {
  ...jobDefaults,
  job_id: "11111111-1111-4111-8111-111111111111",
  workflow: "ship",
  group: "repo",
  phase: "waiting",
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  warning_count: 0,
};

function renderDock(
  job: JobStatus,
  initial: WaitDraft = { answers: [], summary: "" },
) {
  const onSetDockError = vi.fn();
  const onSubmitReply = vi.fn().mockResolvedValue(undefined);
  const onViewArtifact = vi.fn();
  function Harness() {
    const [draft, setDraft] = useState<WaitDraft>(initial);
    return (
      <WaitDock
        device={localDevice}
        job={job}
        events={[]}
        waits={job.pending_waits!}
        selectedWaitId={job.pending_waits![0].wait_id}
        draft={draft}
        submittingWait={false}
        dockError=""
        onSelectWait={vi.fn()}
        onUpdateDraft={(_id, patch) => setDraft((prev) => ({ ...prev, ...patch }))}
        onSetDockError={onSetDockError}
        onSubmitReply={onSubmitReply}
        onViewArtifact={onViewArtifact}
      />
    );
  }
  render(<Harness />);
  return { onSetDockError, onSubmitReply, onViewArtifact };
}

describe("WaitDock", () => {
  it("keeps advice separate from the chosen answer in the dock and history", () => {
    const wait: QuestionsWait = { type: "questions", questions: [{
      prompt: "Report frequency?",
      options: [
        { id: "daily", label: "Daily", pros: ["Quiet"], cons: ["Delayed"] },
        { id: "live", label: "Live" },
        { id: "weekly", label: "Weekly" },
      ],
      recommendation: { option_id: "daily", rationale: "Reports can wait." },
    }] };
    const event = { job_id: baseWaitJob.job_id, wait_id: "w", node: "implement", ts: baseWaitJob.created_at };
    renderDock({ ...baseWaitJob, pending_waits: [{ ...event, session_name: "coder", opened_at: event.ts, wait }] });
    expect(screen.getByText("Question").classList.contains("tone-input")).toBe(true);
    expect(screen.getByRole<HTMLInputElement>("radio", { name: /Daily.*Pro:.*Con:.*Recommended/ }).checked).toBe(false);
    render(<TimelineThread job={baseWaitJob} nodeFilter={null} eventsTruncated={false} onViewArtifact={vi.fn()}
      events={[{ ...event, seq: 1, type: "agent_wait_opened", session_name: "coder", agent: { agent: "codex" }, wait },
        { ...event, seq: 2, type: "reply_recorded", reply: { type: "questions", answers: [{ choice: "live" }] } }]} />);
    expect(screen.getByText(/Answered · Question · Implement/)).toBeTruthy();
    expect(screen.getAllByRole("listitem").map(row => row.textContent)).toEqual([
      expect.stringContaining("Daily"), "Live", "Weekly",
    ]);
    for (const text of ["Quiet", "Delayed", "Reports can wait."]) expect(screen.getAllByText(text)).toHaveLength(2);
  });

  it("renders escalation badge, artifact ref button, and validates required choice note", () => {
    const job: JobStatus = {
      ...baseWaitJob,
      target_path: "/work/repos/demo",
      pending_waits: [
        {
          wait_id: "w1",
          node: "escalate_pr_stuck",
          session_name: "orchestrator:ship_pr",
          opened_at: "2026-01-01T00:00:00Z",
          wait: {
            type: "questions",
            is_escalation: true,
            links: [
              { type: "artifact", name: "merge-context-a3.md", label: "Merge context" },
              { type: "link", url: "https://example.test/pr/4", label: "PR #4" },
            ],
            questions: [
              {
                prompt: "PR #4 is stuck",
                allow_other: false,
                options: [{ id: "guide", label: "Retry with guidance", note: "required" }],
              },
            ],
          },
        },
      ],
    };
    const { onSetDockError, onSubmitReply, onViewArtifact } = renderDock(job, {
      answers: [{ mode: "option", choice: "guide", text: "" }],
      summary: "",
    });
    expect(screen.getByText("Escalation")).toBeTruthy();
    expect(screen.getByText("orchestrator · ship pr")).toBeTruthy();
    expect(screen.getByRole("link", { name: "PR #4" }).getAttribute("href")).toBe("https://example.test/pr/4");
    expect(screen.queryByText("Other")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Merge context" }));
    expect(onViewArtifact).toHaveBeenCalledWith("merge-context-a3.md", "Merge context");
    const submit = screen.getByRole<HTMLButtonElement>("button", { name: "Send Reply" });
    expect(submit.disabled).toBe(true);
    expect(screen.getByText("Selected option requires a note.")).toBeTruthy();
    fireEvent.submit(submit.form!);
    expect(onSetDockError).toHaveBeenCalledWith("Selected option requires a note.");
    expect(onSubmitReply).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Note (required)"), { target: { value: "Rebase first" } });
    expect(submit.disabled).toBe(false);
    fireEvent.click(submit);
    const answers = [{ choice: "guide", text: "Rebase first" }];
    expect(onSubmitReply).toHaveBeenCalledWith("w1", { type: "questions", answers });
  });

  it("renders D1 tone badge, status metrics, left-icon subject link, and inline details", () => {
    const wait: QuestionsWait = {
      type: "questions",
      badge: { label: "CI Timeout", tone: "warning" },
      subject: {
        type: "link",
        url: "https://github.com/org/repo/pull/6",
        label: "PR #6: Allow unknown Protobuf fields",
      },
      stats: [
        { label: "7 passed", tone: "ok" },
        { label: "1 pending", tone: "warning" },
      ],
      meta: ["feat/proto", "→ main", "511a9c2"],
      details: [{ label: "Checks", body: "- `Analyze (swift)` — in progress" }],
      context: "**Why it paused:** `Analyze (swift)` was still running.",
      questions: [
        {
          prompt: "Should the Engine keep waiting for CI?",
          allow_other: false,
          options: [{ id: "wait", label: "Recheck PR status (wait up to 1 hour)", note: "none" }],
        },
      ],
    };
    const longMeta = "feat/very-long-branch-name-that-truncates-cleanly → main";
    const waitWithLongBranch: typeof wait = {
      ...wait,
      meta: [longMeta, "511a9c28678d"],
      questions: [
        {
          prompt: "Should the Engine keep waiting for CI?",
          allow_other: false,
          options: [
            { id: "wait", label: "Recheck PR status", note: "none" },
            { id: "stop", label: "Stop workflow", note: "none" },
          ],
        },
      ],
    };
    const job: JobStatus = {
      ...baseWaitJob,
      pending_waits: [{ wait_id: "w-ci", node: "ask_ci_wait", opened_at: "2026-01-01T00:00:00Z", wait: waitWithLongBranch }],
    };
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(20);
    vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(40);
    renderDock(job);
    const dock = document.getElementById("wait-dock")!;
    expect(dock.className).toContain("tone-warning");
    expect(screen.getByText("CI Timeout").className).toContain("tone-warning");
    expect(screen.getByText("7 passed")).toBeTruthy();
    expect(screen.getByText("1 pending")).toBeTruthy();
    const link = screen.getByRole("link", { name: "PR #6: Allow unknown Protobuf fields" });
    expect(link.getAttribute("href")).toBe("https://github.com/org/repo/pull/6");
    expect(link.firstElementChild?.classList.contains("ext-link-icon")).toBe(true);
    expect(screen.getByTitle(longMeta).textContent).toBe(longMeta);
    expect(screen.getByTitle("511a9c28678d")).toBeTruthy();
    const checksDetails = screen.getByText("Checks").closest("details")!;
    const radioGroup = screen.getByRole("radiogroup");
    expect(checksDetails.compareDocumentPosition(radioGroup) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    const fullDetails = screen.getByText("Full details").closest("details")!;
    for (const text of ["Group:", "repo", "PR #6: Allow unknown Protobuf fields", "511a9c28678d"]) {
      expect(within(fullDetails).getByText(text)).toBeTruthy();
    }

    // Raw historical events can still contain unsupported links.
    const historicalWait = {
      ...waitWithLongBranch,
      links: JSON.parse('[{"type":"file","path":"/tmp/report"}]'),
    };
    const events: RunEvent[] = [
      { seq: 1, job_id: "j1", ts: "2026-01-01T00:00:00Z", type: "wait_opened", wait_id: "w-old", node: "ask_ci_wait", wait: historicalWait },
      { seq: 2, job_id: "j1", ts: "2026-01-01T00:01:00Z", type: "reply_recorded", wait_id: "w-old", node: "ask_ci_wait", reply: { type: "questions", answers: [{ choice: "wait" }] } },
    ];
    const { container } = render(
      <TimelineThread
        events={events}
        job={{ ...job, pending_waits: [] }}
        nodeFilter={null}
        eventsTruncated={false}
        onViewArtifact={vi.fn()}
      />,
    );
    expect(container.textContent).toContain("Answered · CI Timeout · CI wait");
    expect(container.querySelector(".bubble-foot")).toBeNull();
    expect(container.querySelector(".bubble-answered")?.textContent).toContain("Recheck PR status");
    expect(within(container).getByRole("link", { name: "PR #6: Allow unknown Protobuf fields" })).toBeTruthy();
    expect(within(container).getByText("Checks").closest("details")).toBeTruthy();
  });

  it("validates multi-question forms, clears text on Other toggle, and submits", () => {
    const job: JobStatus = {
      ...baseWaitJob,
      pending_waits: [
        {
          wait_id: "w-multi",
          node: "implement",
          opened_at: "2026-01-01T00:00:00Z",
          wait: {
            type: "questions",
            context: "Shared framing",
            questions: [
              {
                prompt: "Database?",
                context: "Postgres recommended",
                options: [{ id: "pg", label: "PostgreSQL", note: "optional" }],
              },
              { prompt: "Auth?", options: [{ id: "jwt", label: "JWT", note: "none" }] },
              { prompt: "Notes?" },
            ],
          },
        },
      ],
    };
    const { onSetDockError, onSubmitReply } = renderDock(job);
    expect(screen.getByText("Shared framing")).toBeTruthy();
    expect(screen.getByText("Postgres recommended")).toBeTruthy();
    const [g0, g1] = screen.getAllByRole("radiogroup");
    expect(within(g0).getAllByRole("radio")[0].getAttribute("name")).not.toBe(
      within(g1).getAllByRole("radio")[0].getAttribute("name"),
    );

    fireEvent.click(within(g0).getByLabelText("PostgreSQL"));
    fireEvent.change(screen.getByPlaceholderText("Optional note..."), { target: { value: "v16" } });
    fireEvent.click(within(g0).getByLabelText("Other"));
    expect((screen.getByLabelText("Other (required)") as HTMLTextAreaElement).value).toBe("");
    fireEvent.click(within(g0).getByLabelText("PostgreSQL"));
    fireEvent.change(screen.getByPlaceholderText("Optional note..."), { target: { value: "v16" } });
    fireEvent.click(within(g1).getByLabelText("Other"));
    fireEvent.change(screen.getByLabelText("Other (required)"), { target: { value: "mTLS" } });
    expect(screen.getByText("2 of 3 answered")).toBeTruthy();

    const submit = screen.getByRole<HTMLButtonElement>("button", { name: "Submit Answers" });
    expect(submit.disabled).toBe(true);
    expect(screen.getByText("Q3: Reply text cannot be empty.")).toBeTruthy();
    fireEvent.submit(submit.form!);
    expect(onSetDockError).toHaveBeenCalledWith("Question 3: Reply text cannot be empty.");
    expect(onSubmitReply).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Answer"), { target: { value: "Line 1\nLine 2" } });
    expect(submit.disabled).toBe(false);
    expect(screen.queryByText("Q3: Reply text cannot be empty.")).toBeNull();
    fireEvent.click(submit);
    expect(onSubmitReply).toHaveBeenCalledWith("w-multi", {
      type: "questions",
      answers: [{ choice: "pg", text: "v16" }, { text: "mTLS" }, { text: "Line 1\nLine 2" }],
    });
  });

  it("opens primary and alternate code reviews concurrently and shows both-open hint", async () => {
    const fetchMock = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      const { alternate } = JSON.parse(String(init?.body ?? "{}")) as { alternate?: boolean };
      const url = alternate ? "https://host/full/" : "https://host/inc/";
      return Promise.resolve(new Response(JSON.stringify({ url }), { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);
    const popups: Array<{ opener: unknown; closed: boolean; location: { href: string }; close: () => void }> = [];
    vi.spyOn(window, "open").mockImplementation(() => {
      const p = { opener: window, closed: false, location: { href: "" }, close: vi.fn() };
      popups.push(p);
      return p as unknown as Window;
    });

    const inc = { type: "commit_diff" as const, repo: "/r", base: "aaa", head: "bbb", label: "Since Last Round" };
    const full = { type: "commit_diff" as const, repo: "/r", base: "000", head: "bbb", label: "Full Diff" };
    const wait = { wait_id: "w-code", session_name: "coder", node: "human_code_review", opened_at: "2026-01-01T00:00:00Z" };
    renderDock({
      ...baseWaitJob,
      pending_waits: [{ ...wait, wait: { type: "code_review", question: "R2", diff: inc, alternate_diff: full } }],
    });

    expect(screen.queryByText("Question")).toBeNull();
    const incBtn = screen.getByRole("button", { name: "Review Since Last Round" });
    const fullBtn = screen.getByRole("button", { name: "Review Full Diff" });
    expect(incBtn.getAttribute("aria-pressed")).toBeNull();
    expect(screen.queryByText(/Both open/)).toBeNull();

    fireEvent.click(incBtn);
    await waitFor(() => expect(incBtn.getAttribute("aria-pressed")).toBe("true"));
    expect(popups[0].location.href).toBe("https://host/inc/");
    expect(screen.queryByRole("link", { name: "Open active review" })).toBeNull();

    fireEvent.click(fullBtn);
    await waitFor(() => expect(fullBtn.getAttribute("aria-pressed")).toBe("true"));
    expect(popups[1].location.href).toBe("https://host/full/");
    expect(screen.getByText("Both open — only the tab you submit is sent")).toBeTruthy();
    expect(fetchMock.mock.calls.map((c) => JSON.parse(String(c[1]?.body)))).toEqual([
      { alternate: false },
      { alternate: true },
    ]);

    // Blocked popups keep independent per-slot fallback links and clear only the opened slot.
    vi.spyOn(window, "open").mockReturnValue(null);
    fireEvent.click(incBtn);
    await waitFor(() => expect(screen.getByRole("link", { name: "Open Since Last Round" })).toBeTruthy());
    fireEvent.click(fullBtn);
    await waitFor(() => expect(screen.getByRole("link", { name: "Open Full Diff" })).toBeTruthy());
    expect(screen.getByRole("link", { name: "Open Since Last Round" })).toBeTruthy();
    vi.spyOn(window, "open").mockReturnValue({
      opener: window,
      closed: false,
      location: { href: "" },
      close: vi.fn(),
    } as unknown as Window);
    fireEvent.click(fullBtn);
    await waitFor(() => expect(screen.queryByRole("link", { name: "Open Full Diff" })).toBeNull());
    expect(screen.getByRole("link", { name: "Open Since Last Round" })).toBeTruthy();

    cleanup();
    renderDock({
      ...baseWaitJob,
      pending_waits: [{ ...wait, wait: { type: "code_review", question: "R1", diff: full } }],
    });
    expect(screen.getByRole("button", { name: "Review Full Diff" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Since Last Round/ })).toBeNull();
  });
});

function installMockEventSource(opts: { offlinePrefixes?: string[]; omitReconnectReady?: boolean } = {}) {
  const openedUrls: string[] = [];
  const instances: FakeEventSource[] = [];
  class FakeEventSource {
    static CLOSED = 2;
    readyState = 1;
    url: string;
    onopen: (() => void) | null = null;
    onerror: (() => void) | null = null;
    listeners = new Map<string, ((ev: Event) => void)[]>();
    constructor(url: string) {
      this.url = url;
      const reconnect = openedUrls.includes(url);
      openedUrls.push(url);
      instances.push(this);
      const offline = (opts.offlinePrefixes || []).some((p) => url.startsWith(p));
      queueMicrotask(() => {
        if (this.readyState === FakeEventSource.CLOSED) return;
        if (offline) {
          this.readyState = FakeEventSource.CLOSED;
          this.onerror?.();
        } else {
          this.onopen?.();
          if (!reconnect || !opts.omitReconnectReady) this.emit("ready");
        }
      });
    }
    addEventListener(type: string, fn: (ev: Event) => void) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    emit(type: string, data = "{}") {
      for (const fn of this.listeners.get(type) || []) {
        fn(new MessageEvent(type, { data }));
      }
    }
    close() {
      this.readyState = FakeEventSource.CLOSED;
    }
  }
  vi.stubGlobal("EventSource", FakeEventSource);
  return { openedUrls, instances };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("App lifecycle", () => {
  it.each<[Phase, Partial<JobStatus>, string[]]>([
    ["failed", { last_error: "runner failed" }, ["Stopped ship"]],
    ["abandoning", { desired_state: "abandoned" }, []],
  ])("excludes %s jobs from open-wait badges and hides reply controls", async (phase, fields, attentionTitles) => {
    installMockEventSource();
    const wait = { wait_id: "w1", node: "ask_ok", opened_at: "2026-01-01T00:00:05Z", wait: { ...textWait("Proceed?"), is_escalation: true } };
    const mkJob = (n: number, title: string, phase: Phase): JobStatus => ({
      ...jobDefaults, job_id: `11111111-1111-4111-8111-11111111111${n}`, workflow: "ship", group: "repo",
      title, phase, created_at: "2026-01-01T00:00:00Z", updated_at: wait.opened_at, warning_count: 0, pending_waits: [wait],
    });
    const closedJob = { ...mkJob(1, "Stopped ship", phase), ...fields };
    const jobs = [closedJob, mkJob(2, "Paused ship", "paused")];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
      if (url === "/api/workflows") return jsonResponse({ workflows: [] });
      if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs });
      if (url === "/api/waits") return jsonResponse({ waits: jobs.map((j) => ({ ...wait, job_id: j.job_id })) });
      if (url.includes("/events?")) return jsonResponse({ events: [] });
      return jsonResponse(jobs.find((j) => url === `/api/jobs/${j.job_id}`) ?? {});
    }));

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

  it("toggles desktop sidebar directly and opens drawer on narrow viewports", async () => {
    installMockEventSource();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
      if (url === "/api/workflows") return jsonResponse({ workflows: [] });
      if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [] });
      if (url === "/api/waits") return jsonResponse({ waits: [] });
      return jsonResponse({});
    }));

    const origWidth = window.innerWidth;
    try {
      Object.defineProperty(window, "innerWidth", { value: 1440, configurable: true });
      const { unmount } = render(<App />);
      const shell = document.querySelector(".shell")!;
      fireEvent.click(screen.getByRole("button", { name: "Hide sidebar" }));
      expect(shell.className).toContain("rail-collapsed");
      expect(localStorage.getItem("stew.railPinned")).toBe("0");
      fireEvent.click(screen.getByRole("button", { name: "Show sidebar" }));
      expect(shell.className).not.toContain("rail-collapsed");
      expect(localStorage.getItem("stew.railPinned")).toBe("1");
      unmount();

      Object.defineProperty(window, "innerWidth", { value: 900, configurable: true });
      render(<App />);
      const narrowShell = document.querySelector(".shell")!;
      fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));
      expect(narrowShell.className).toContain("rail-open");
      fireEvent.click(screen.getByRole("button", { name: "Close navigation" }));
      expect(narrowShell.className).not.toContain("rail-open");
    } finally {
      Object.defineProperty(window, "innerWidth", { value: origWidth, configurable: true });
    }
  });

  it("opens SSE and fetches jobs once on ready, including after adding a remote device", async () => {
    const { openedUrls: openedSse, instances } = installMockEventSource();
    const remoteUrl = "https://laptop.example.ts.net";
    const fetchedUrls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        fetchedUrls.push(`${init?.method || "GET"} ${url}`);
        if (url === "/api/devices" && init?.method === "POST") {
          return jsonResponse({ device_id: "dev-2", name: "Laptop", url: remoteUrl }, 201);
        }
        if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
        if (url === "/api/devices/discover") return jsonResponse({ peers: [] });
        if (url.endsWith("/api/workflows")) return jsonResponse({ workflows: [] });
        if (url.includes("/api/jobs?")) return jsonResponse({ jobs: [] });
        if (url.endsWith("/api/waits")) return jsonResponse({ waits: [] });
        return jsonResponse({}, 404);
      }),
    );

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

  it("falls back to Active and auto-selects when a remote device is offline", async () => {
    const remoteUrl = "https://offline.example.ts.net";
    installMockEventSource({ offlinePrefixes: [remoteUrl] });
    const jobId = "44444444-4444-4444-8444-444444444444";
    const job = {
      job_id: jobId,
      workflow: "code",
      group: "repo",
      title: "Build dashboard",
      phase: "running",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
      pending_waits: [],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.startsWith(remoteUrl)) throw new Error("network down");
        if (url === "/api/devices") {
          return jsonResponse({
            self: { name: "Local" },
            devices: [{ device_id: "rem-1", name: "Offline", url: remoteUrl }],
          });
        }
        if (url === "/api/workflows") return jsonResponse({ workflows: [] });
        if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [job] });
        if (url === "/api/waits") return jsonResponse({ waits: [] });
        if (url === `/api/jobs/${jobId}`) return jsonResponse(job);
        if (url.startsWith(`/api/jobs/${jobId}/events`)) return jsonResponse({ events: [] });
        return jsonResponse({}, 404);
      }),
    );

    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("heading", { name: "Build dashboard" })).toBeTruthy(),
    );
    expect(screen.getByText("All Active Jobs", { selector: ".list-heading" })).toBeTruthy();
  });

  it("lets only a waiting job claim the detail pane while other devices are still loading", async () => {
    const remoteUrl = "https://slow.example.ts.net";
    installMockEventSource();
    const mk = (id: string, title: string, phase: Phase, updated: string) => ({
      ...jobDefaults, job_id: id, workflow: "code", group: "repo", title, phase,
      created_at: "2026-01-01T00:00:00Z", updated_at: updated, warning_count: 0, pending_waits: [],
    });
    const failed = mk("77777777-7777-4777-8777-777777777771", "Broken run", "failed", "2026-01-01T00:00:01Z");
    const waiting = mk("77777777-7777-4777-8777-777777777772", "Needs reply", "waiting", "2026-01-01T00:00:02Z");
    let releaseRemote!: () => void;
    const remoteReady = new Promise<void>((resolve) => (releaseRemote = resolve));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const parsed = new URL(String(input), window.location.origin);
      const base = parsed.origin === remoteUrl ? remoteUrl : "";
      const path = parsed.pathname + parsed.search;
      const job = base ? waiting : failed;
      if (path === "/api/devices") {
        return jsonResponse({ self: { name: "Local" }, devices: [{ device_id: "rem-1", name: "Slow", url: remoteUrl }] });
      }
      if (path === "/api/workflows") return jsonResponse({ workflows: [] });
      if (path.startsWith("/api/jobs?")) {
        if (base) await remoteReady;
        return jsonResponse({ jobs: [job] });
      }
      if (path === "/api/waits") return jsonResponse({ waits: [] });
      if (path === `/api/jobs/${job.job_id}`) return jsonResponse(job);
      if (path.startsWith(`/api/jobs/${job.job_id}/events`)) return jsonResponse({ events: [] });
      return jsonResponse({}, 404);
    }));

    render(<App />);
    const list = within(screen.getByRole("region", { name: "Job list" }));
    await list.findByRole("link", { name: /Broken run/ });
    expect(screen.queryByRole("heading", { name: "Broken run" })).toBeNull();
    releaseRemote();
    await screen.findByRole("heading", { name: "Needs reply" });
    const link = list.getByRole<HTMLAnchorElement>("link", { name: /Needs reply/ });
    expect(link.hash).toBe(`#device=rem-1&job=${waiting.job_id}`);
  });

  it("shows Job not found for invalid/missing hash and recovers via Back to dashboard", async () => {
    installMockEventSource();
    const missingId = "99999999-9999-4999-8999-999999999999";
    const liveId = "55555555-5555-4555-8555-555555555555";
    const liveJob = {
      job_id: liveId,
      workflow: "code",
      group: "repo",
      title: "Fix header",
      target_path: "/tmp/worktrees/feat-header",
      phase: "running",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
      pending_waits: [],
    };
    window.history.replaceState(null, "", `/#job=${missingId}`);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
        if (url === "/api/workflows") return jsonResponse({ workflows: [] });
        if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [liveJob] });
        if (url === "/api/waits") return jsonResponse({ waits: [] });
        if (url === `/api/jobs/${missingId}`) return jsonResponse({ message: "Not found" }, 404);
        if (url === `/api/jobs/${liveId}`) return jsonResponse(liveJob);
        if (url.startsWith(`/api/jobs/${liveId}/events`)) return jsonResponse({ events: [] });
        return jsonResponse({}, 404);
      }),
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("Job not found")).toBeTruthy());
    expect(screen.getByText(missingId)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Back to dashboard" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Fix header" })).toBeTruthy());
    expect(screen.getByText("feat-header")).toBeTruthy();
  });

  it("applies incremental SSE and mutation updates without full device refetches", async () => {
    const { instances } = installMockEventSource();
    const mkJob = (n: number, title: string, phase: Phase): JobStatus => ({
      ...jobDefaults,
      job_id: `22222222-2222-4222-8222-22222222222${n}`,
      workflow: "code",
      group: "repo",
      title,
      phase,
      created_at: `2026-01-01T00:00:0${n}Z`,
      updated_at: `2026-01-01T00:00:0${n}Z`,
      warning_count: 0,
    });
    const wait = { wait_id: "w1", node: "ask_ok", opened_at: "2026-01-01T00:00:05Z", wait: textWait("Proceed?") };
    const jobs = new Map<string, JobStatus>([
      [mkJob(1, "Selected job", "waiting").job_id, { ...mkJob(1, "Selected job", "waiting"), pending_waits: [wait] }],
      [mkJob(2, "Background job", "running").job_id, mkJob(2, "Background job", "running")],
    ]);
    const [selId, bgId] = [...jobs.keys()];
    const eventsByJob = new Map<string, RunEvent[]>([
      [selId, [{ seq: 1, job_id: selId, ts: "2026-01-01T00:00:01Z", type: "step_started", node: "setup" }]],
    ]);
    const fetched: string[] = [];

    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method || "GET";
      fetched.push(`${method} ${url}`);
      if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
      if (url === "/api/workflows") return jsonResponse({ workflows: [] });
      if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [...jobs.values()] });
      if (url === "/api/waits") {
        return jsonResponse({
          waits: [...jobs.values()].flatMap((j) =>
            j.pending_waits.map((w) => ({ ...w, job_id: j.job_id, workflow: j.workflow, group: j.group })),
          ),
        });
      }
      if (url === "/api/health") {
        return jsonResponse({ status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null });
      }
      const evMatch = url.match(/^\/api\/jobs\/([^/]+)\/events\?after_seq=(\d+)/);
      if (evMatch) {
        const after = Number(evMatch[2]);
        return jsonResponse({ events: (eventsByJob.get(evMatch[1]) || []).filter((e) => e.seq > after) });
      }
      if (method === "POST" && url === `/api/jobs/${selId}/pause`) {
        const next = { ...jobs.get(selId)!, phase: "paused" as const, desired_state: "paused" as const };
        jobs.set(selId, next);
        return jsonResponse(next);
      }
      if (method === "POST" && url === `/api/jobs/${selId}/waits/w1/reply`) {
        const next = { ...jobs.get(selId)!, phase: "running" as const, pending_waits: [] };
        jobs.set(selId, next);
        eventsByJob.get(selId)!.push({
          seq: 3, job_id: selId, ts: "2026-01-01T00:00:09Z", type: "reply_recorded",
          wait_id: "w1", node: "ask_ok", reply: { type: "questions", answers: [{ text: "Go" }] },
        });
        return jsonResponse(next);
      }
      const job = jobs.get(url.replace("/api/jobs/", ""));
      return job ? jsonResponse(job) : jsonResponse({}, 404);
    }));

    render(<App />);
    await screen.findByRole("heading", { name: "Selected job" });
    fetched.length = 0;

    // 1. Silent non-selected events and selected step_started trigger zero HTTP calls.
    const es = instances[0];
    const emit = (ev: Record<string, unknown>) => act(() => es.emit(String(ev.type), JSON.stringify(ev)));
    const baseTs = "2026-01-01T00:00:08Z";
    emit({ seq: 1, job_id: bgId, ts: baseTs, type: "step_started", node: "build" });
    emit({ seq: 2, job_id: bgId, ts: baseTs, type: "step_completed", node: "build" });
    emit({
      seq: 3, job_id: bgId, ts: baseTs, type: "turn_started", node: "code",
      session_name: "coder", turn_key: "t1", turn_index: 0, attempt: 1, agent: { agent: "codex" },
    });
    emit({
      seq: 4, job_id: bgId, ts: baseTs, type: "turn_completed", node: "code",
      session_name: "coder", turn_key: "t1", turn_index: 0, attempt: 1,
      agent: { agent: "codex" }, status: "completed", outcome: "submission",
    });
    emit({ seq: 2, job_id: selId, ts: baseTs, type: "step_started", node: "lint_code" });
    await new Promise((r) => setTimeout(r, 180));
    expect(fetched).toEqual([]);
    expect(screen.getByText("Lint code")).toBeTruthy();

    // 2. Lifecycle + wait events on a background job coalesce into one single-job fetch.
    const bgWait = { wait_id: "w-bg", node: "ask_bg", opened_at: baseTs, wait: textWait("Bg?") };
    jobs.set(bgId, { ...jobs.get(bgId)!, phase: "waiting", pending_waits: [bgWait] });
    emit({ seq: 5, job_id: bgId, ts: baseTs, type: "wait_opened", wait_id: "w-bg", node: "ask_bg", wait: bgWait.wait });
    emit({ seq: 6, job_id: bgId, ts: baseTs, type: "job_waiting" });
    await waitFor(() =>
      expect(within(screen.getByRole("region", { name: "Job list" })).getByRole("link", { name: /Background job/ })).toBeTruthy(),
    );
    expect(fetched).toEqual([`GET /api/jobs/${bgId}`]);
    fetched.length = 0;

    // 3. Control action applies returned JobStatus directly with zero follow-up refetches.
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    await screen.findByRole("button", { name: "Resume" });
    expect(fetched).toEqual([`POST /api/jobs/${selId}/pause`]);
    fetched.length = 0;

    // 4. Wait reply applies returned JobStatus directly and fetches only incremental events.
    fireEvent.change(screen.getByLabelText("Reply"), { target: { value: "Go" } });
    fireEvent.click(screen.getByRole("button", { name: "Send Reply" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Reply to open wait" })).toBeNull());
    expect(fetched).toEqual([
      `POST /api/jobs/${selId}/waits/w1/reply`,
      `GET /api/jobs/${selId}/events?after_seq=2&limit=2000`,
    ]);
    fetched.length = 0;

    // 5. A burst of >5 distinct dirty jobs coalesces into one full device refresh.
    for (let i = 3; i <= 8; i++) {
      const extra = mkJob(i, `Burst ${i}`, "running");
      jobs.set(extra.job_id, extra);
      emit({ seq: 1, job_id: extra.job_id, ts: baseTs, type: "job_created", workflow: "code", group: "repo", title: extra.title });
    }
    await waitFor(() => expect(fetched.some((u) => u.startsWith("GET /api/jobs?"))).toBe(true));
    expect(fetched.filter((u) => u.startsWith("GET /api/jobs/"))).toEqual([]);
  });

  it("recovers missed and failed events, guards full/per-job/detail races, retries failed boot sync, and resets step filter", async () => {
    const { instances } = installMockEventSource();
    const mkJob = (n: number, title: string, phase: Phase): JobStatus => ({
      ...jobDefaults,
      job_id: `33333333-3333-4333-8333-33333333333${n}`,
      workflow: "code",
      group: "repo",
      title,
      phase,
      created_at: `2026-01-01T00:00:0${n}Z`,
      updated_at: `2026-01-01T00:00:0${n}Z`,
      warning_count: 0,
    });
    const wf: WorkflowDescription = {
      ...workflowDefaults,
      name: "code",
      entry_node: "build",
      nodes: [
        { name: "build", kind: "step" },
        { name: "test", kind: "step" },
      ],
      edges: [["build", "test"]],
    };
    const j1 = mkJob(1, "Job A", "running");
    const j2 = mkJob(2, "Job B", "running");
    const j3 = mkJob(3, "Job C", "running");
    const jobs = new Map<string, JobStatus>([
      [j1.job_id, j1],
      [j2.job_id, j2],
      [j3.job_id, j3],
    ]);
    const wait1 = { wait_id: "w1", node: "ask", opened_at: "2026-01-01T00:00:10Z", wait: textWait("Approve?") };
    const wait2 = { wait_id: "w2", node: "ask", opened_at: "2026-01-01T00:00:11Z", wait: textWait("Bg?") };
    const eventsByJob = new Map<string, RunEvent[]>([
      [j1.job_id, [
        { seq: 1, job_id: j1.job_id, ts: "2026-01-01T00:00:01Z", type: "step_started", node: "build" },
        { seq: 2, job_id: j1.job_id, ts: "2026-01-01T00:00:02Z", type: "step_started", node: "test" },
      ]],
      [j2.job_id, [
        { seq: 1, job_id: j2.job_id, ts: "2026-01-01T00:00:01Z", type: "step_started", node: "build" },
      ]],
    ]);
    let failWaitsOnce = true;
    let failJ1EventsOnce = true;
    const held = new Map<string, { promise: Promise<Response>; resolve: (r: Response) => void }>();
    const hold = (key: string) => {
      let resolve!: (r: Response) => void;
      const promise = new Promise<Response>((res) => { resolve = res; });
      held.set(key, { promise, resolve });
      return resolve;
    };

    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const pending = held.get(url);
      if (pending) {
        held.delete(url);
        return pending.promise;
      }
      if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
      if (url === "/api/workflows") return jsonResponse({ workflows: [wf] });
      if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [...jobs.values()] });
      if (url === "/api/waits") {
        if (failWaitsOnce) {
          failWaitsOnce = false;
          return jsonResponse({ message: "db busy" }, 500);
        }
        return jsonResponse({
          waits: [...jobs.values()].flatMap((j) =>
            j.pending_waits.map((w) => ({ ...w, job_id: j.job_id, workflow: j.workflow, group: j.group })),
          ),
        });
      }
      if (url === "/api/health") {
        return jsonResponse({ status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null });
      }
      const evMatch = url.match(/^\/api\/jobs\/([^/]+)\/events\?after_seq=(\d+)/);
      if (evMatch) {
        if (evMatch[1] === j1.job_id && failJ1EventsOnce) {
          failJ1EventsOnce = false;
          return jsonResponse({ message: "events fail" }, 500);
        }
        const after = Number(evMatch[2]);
        return jsonResponse({ events: (eventsByJob.get(evMatch[1]) || []).filter((e) => e.seq > after) });
      }
      const job = jobs.get(url.replace("/api/jobs/", ""));
      return job ? jsonResponse(job) : jsonResponse({}, 404);
    }));

    render(<App />);
    const es = await waitFor(() => {
      expect(instances[0]).toBeTruthy();
      return instances[0];
    });
    const emit = (ev: Record<string, unknown>) => act(() => es.emit(String(ev.type), JSON.stringify(ev)));

    // 1. Boot /api/waits 500 keeps full refresh pending; next SSE event recovers all 3 jobs & clears error.
    await screen.findByText(/Refresh failed: db busy/);
    emit({ seq: 1, job_id: j1.job_id, ts: "2026-01-01T00:00:03Z", type: "step_started", node: "build" });
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /All Active Jobs\s*3/i })).toBeTruthy(),
    );
    expect(screen.queryByText(/Refresh failed: db busy/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /All Active Jobs/i }));
    const list = within(screen.getByRole("region", { name: "Job list" }));
    expect(list.getAllByRole("link")).toHaveLength(3);
    fireEvent.click(list.getByRole("link", { name: /Job A/ }));
    await screen.findByRole("heading", { name: "Job A" });

    // 2. Initial events load failed for Job A; live seq 3 arrives; re-clicking Job A reloads from 0.
    await screen.findByText("events fail");
    emit({ seq: 3, job_id: j1.job_id, ts: "2026-01-01T00:00:03Z", type: "step_started", node: "lint" });
    await screen.findByText("Lint");
    expect(screen.queryByText("Build")).toBeNull();
    fireEvent.click(list.getByRole("link", { name: /Job A/ }));
    await screen.findByText("Build");
    expect(screen.getByText("Test")).toBeTruthy();

    // 3. Outage gap: seq 4 missed, ready fires, live seq 5 arrives before debounce -> ready still recovers seq 4.
    eventsByJob.get(j1.job_id)!.push(
      { seq: 3, job_id: j1.job_id, ts: "2026-01-01T00:00:03Z", type: "step_started", node: "lint" },
      { seq: 4, job_id: j1.job_id, ts: "2026-01-01T00:00:04Z", type: "step_started", node: "deploy_app" },
      { seq: 5, job_id: j1.job_id, ts: "2026-01-01T00:00:05Z", type: "step_started", node: "verify_app" },
    );
    act(() => es.emit("ready"));
    emit({ seq: 5, job_id: j1.job_id, ts: "2026-01-01T00:00:05Z", type: "step_started", node: "verify_app" });
    await screen.findByText("Deploy app");
    expect(screen.getByText("Verify app")).toBeTruthy();

    // 4. Step filter resets when leaving Job A and returning to Job A.
    fireEvent.click(screen.getByRole("button", { name: "DAG" }));
    fireEvent.click(screen.getByRole("button", { name: /^Build \(step\)/ }));
    expect(screen.getByText(/Filtered to step:/)).toBeTruthy();
    fireEvent.click(list.getByRole("link", { name: /Job B/ }));
    await screen.findByRole("heading", { name: "Job B" });
    fireEvent.click(list.getByRole("link", { name: /Job A/ }));
    await screen.findByRole("heading", { name: "Job A" });
    expect(screen.queryByText(/Filtered to step:/)).toBeNull();
    expect(screen.getByText("Test")).toBeTruthy();

    // 5. Slow detail load cannot overwrite a newer SSE job_waiting update.
    const releaseSlowDetail = hold(`/api/jobs/${j2.job_id}`);
    fireEvent.click(list.getByRole("link", { name: /Job B/ }));
    const waitingJ2: JobStatus = { ...j2, phase: "waiting", pending_waits: [wait1] };
    jobs.set(j2.job_id, waitingJ2);
    emit({ seq: 2, job_id: j2.job_id, ts: "2026-01-01T00:00:10Z", type: "job_waiting" });
    await screen.findByRole("region", { name: "Reply to open wait" });
    await act(async () => releaseSlowDetail(jsonResponse(j2)));
    expect(screen.getByRole("region", { name: "Reply to open wait" })).toBeTruthy();

    // 6. Full refresh started before a newer dirty-job update cannot revert that job back to running.
    const releaseHealth = hold("/api/health");
    act(() => es.emit("ready"));
    await new Promise((r) => setTimeout(r, 160));
    const waitingJ3: JobStatus = { ...j3, phase: "waiting", pending_waits: [wait2] };
    jobs.set(j3.job_id, waitingJ3);
    emit({ seq: 1, job_id: j3.job_id, ts: "2026-01-01T00:00:11Z", type: "job_waiting" });
    await waitFor(() =>
      expect(list.getByRole("link", { name: /Job C/ }).querySelector(".phase-pill.waiting")).not.toBeNull(),
    );
    await act(async () =>
      releaseHealth(jsonResponse({ status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null })),
    );
    const jobCRow = list.getByRole("link", { name: /Job C/ });
    expect(jobCRow.querySelector(".phase-pill.waiting")).not.toBeNull();
    expect(jobCRow.querySelector(".row-age.urgent")).not.toBeNull();

    // 7. Reverse race: slow dirty-job fetch started before a full refresh cannot overwrite the newer full snapshot.
    const releaseStaleDirty = hold(`/api/jobs/${j1.job_id}`);
    emit({ seq: 6, job_id: j1.job_id, ts: "2026-01-01T00:00:12Z", type: "job_started" });
    await new Promise((r) => setTimeout(r, 160));
    jobs.set(j1.job_id, { ...j1, phase: "completed", ended_at: "2026-01-01T00:00:13Z" });
    act(() => es.emit("ready"));
    await waitFor(() => expect(list.queryByRole("link", { name: /Job A/ })).toBeNull());
    await act(async () => releaseStaleDirty(jsonResponse(j1)));
    expect(list.queryByRole("link", { name: /Job A/ })).toBeNull();

    // 8. Background burst (>5 jobs) full refresh must not drop an in-flight selection or selected-job detail.
    const burstJobs = Array.from({ length: 6 }, (_, i) => mkJob(i + 4, `Burst ${i + 4}`, "running"));
    for (const bj of burstJobs) jobs.set(bj.job_id, bj);
    // 8a: 6 background jobs emit events; user clicks Job C before debounce; full refresh lands before detail.
    const releaseJ3Select = hold(`/api/jobs/${j3.job_id}`);
    for (const bj of burstJobs) {
      emit({ seq: 1, job_id: bj.job_id, ts: "2026-01-01T00:00:14Z", type: "job_created", workflow: "code", group: "repo", title: bj.title });
    }
    fireEvent.click(list.getByRole("link", { name: /Job C/ }));
    await waitFor(() => expect(list.getByRole("link", { name: /Burst 9/ })).toBeTruthy());
    await act(async () => releaseJ3Select(jsonResponse(waitingJ3)));
    await screen.findByRole("heading", { name: "Job C" });
    expect(screen.getByRole("region", { name: "Reply to open wait" })).toBeTruthy();

    // 8b: Selected Job C (running) emits job_waiting with slow detail fetch; background burst full refresh lands first.
    const runningJ3: JobStatus = { ...j3, phase: "running", pending_waits: [] };
    jobs.set(j3.job_id, runningJ3);
    fireEvent.click(list.getByRole("link", { name: /Job B/ }));
    await screen.findByRole("heading", { name: "Job B" });
    fireEvent.click(list.getByRole("link", { name: /Job C/ }));
    await screen.findByRole("heading", { name: "Job C" });
    expect(screen.queryByRole("region", { name: "Reply to open wait" })).toBeNull();
    const releaseSlowWait = hold(`/api/jobs/${j3.job_id}`);
    jobs.set(j3.job_id, waitingJ3);
    emit({ seq: 2, job_id: j3.job_id, ts: "2026-01-01T00:00:15Z", type: "job_waiting" });
    await new Promise((r) => setTimeout(r, 160));
    for (const bj of burstJobs) {
      jobs.set(bj.job_id, { ...bj, phase: "paused", desired_state: "paused" });
      emit({ seq: 2, job_id: bj.job_id, ts: "2026-01-01T00:00:16Z", type: "job_paused" });
    }
    await waitFor(() =>
      expect(list.getByRole("link", { name: /Burst 9/ }).querySelector(".phase-pill.paused")).not.toBeNull(),
    );
    await act(async () => releaseSlowWait(jsonResponse(waitingJ3)));
    expect(screen.getByRole("region", { name: "Reply to open wait" })).toBeTruthy();
  });
});

describe("Markdown and active-wait thread filtering", () => {
  it("renders Markdown safely, preserves angle-bracket prose, and opens links in new tabs", () => {
    const { container } = render(
      <Markdown text="**Bold** `code` git checkout <branch> [ok](https://example.com) [bad](javascript:alert(1)) <script>evil()</script> ![alt text](https://example.com/x.png)" />,
    );
    expect(container.querySelector("strong")?.textContent).toBe("Bold");
    const inlineCode = container.querySelector("code")!;
    expect(inlineCode.textContent).toBe("code");
    expect(inlineCode.hasAttribute("node")).toBe(false);
    expect(container.textContent).toContain("git checkout <branch>");
    expect(container.textContent).toContain("alt text");
    const link = container.querySelector("a");
    expect(link?.getAttribute("href")).toBe("https://example.com/");
    expect(link?.getAttribute("target")).toBe("_blank");
    expect(link?.getAttribute("rel")).toBe("noopener noreferrer");
    expect(container.querySelectorAll("a")).toHaveLength(1);
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();

    const longTok = "castle_steward_coding.github.collect_required_check_reasons";
    const { container: c2 } = render(<Markdown text={`Check \`${longTok}\``} />);
    const longCode = c2.querySelector("code")!;
    expect(longCode.textContent).toBe(longTok);
    expect(longCode.hasAttribute("node")).toBe(false);
    expect(longCode.querySelectorAll("wbr").length).toBeGreaterThan(0);
  });

  it("hides active waits while rendering answered multi-question bubbles and label fallbacks", () => {
    const job: JobStatus = {
      ...baseWaitJob,
      pending_waits: [
        {
          wait_id: "w-live",
          node: "escalate_pr_stuck",
          opened_at: "2026-01-01T00:01:00Z",
          answered: false,
          wait: textWait("Live wait question"),
        },
      ],
    };
    const base = { job_id: job.job_id, ts: "2026-01-01T00:00:10Z", node: "ask_pr_approval" };
    const events: RunEvent[] = [
      {
        ...base,
        seq: 1,
        type: "wait_opened",
        wait_id: "w-old",
        wait: {
          type: "questions",
          questions: [
            {
              prompt: "Answered wait question",
              context: "Round limit",
              options: [{ id: "inst", label: "Apply instructions" }],
            },
            { prompt: "Fallback?", options: [{ id: "pg", label: "PostgreSQL" }] },
          ],
        },
      },
      {
        ...base,
        seq: 2,
        type: "reply_recorded",
        wait_id: "w-old",
        reply: { type: "questions", answers: [{ choice: "inst", text: "Keep" }, { text: "DuckDB" }] },
      },
      {
        ...base,
        seq: 3,
        type: "reply_recorded",
        wait_id: "w-missing",
        reply: { type: "questions", answers: [{ choice: "raw_id" }] },
      },
      {
        ...base,
        seq: 4,
        ts: "2026-01-01T00:01:00Z",
        type: "wait_opened",
        node: "escalate_pr_stuck",
        wait_id: "w-live",
        wait: textWait("Live wait question"),
      },
    ];
    const thread = (evs: RunEvent[], j: JobStatus, nodeFilter: string | null = null) => (
      <TimelineThread
        events={evs}
        job={j}
        nodeFilter={nodeFilter}
        eventsTruncated={false}
        onViewArtifact={vi.fn()}
      />
    );
    const { rerender } = render(thread(events, job));
    for (const s of [
      "Answered wait question",
      "Round limit",
      "Apply instructions",
      "Keep",
      "Other",
      "DuckDB",
      "raw_id",
    ]) {
      expect(screen.getByText(s)).toBeTruthy();
    }
    expect(screen.queryByText("inst")).toBeNull();
    expect(screen.queryByText("Live wait question")).toBeNull();
    rerender(thread(events, { ...job, phase: "abandoning", desired_state: "abandoned" }, "escalate_pr_stuck"));
    expect(screen.getByText("Live wait question")).toBeTruthy();
    rerender(thread([], { ...job, phase: "completed", ended_at: job.updated_at }, "escalate_pr_stuck"));
    expect(screen.queryByText(/is shown in the reply dock below/)).toBeNull();
  });

  it("collapses consecutive completed steps into an expandable group while keeping running steps visible", () => {
    const job: JobStatus = {
      ...jobDefaults,
      job_id: "00000000-0000-4000-8000-000000000005",
      workflow: "ship",
      group: "repo",
      title: "Ship PR",
      phase: "running",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:01:00Z",
      warning_count: 0,
    };
    const events: RunEvent[] = [
      { seq: 1, job_id: job.job_id, ts: "2026-01-01T00:00:01Z", type: "step_started", node: "post_pr_replies" },
      { seq: 2, job_id: job.job_id, ts: "2026-01-01T00:00:02Z", type: "step_completed", node: "post_pr_replies" },
      { seq: 3, job_id: job.job_id, ts: "2026-01-01T00:00:03Z", type: "step_started", node: "post_pr_replies" },
      { seq: 4, job_id: job.job_id, ts: "2026-01-01T00:00:04Z", type: "step_completed", node: "post_pr_replies" },
      { seq: 5, job_id: job.job_id, ts: "2026-01-01T00:00:05Z", type: "step_started", node: "post_pr_replies" },
      { seq: 6, job_id: job.job_id, ts: "2026-01-01T00:00:06Z", type: "step_completed", node: "post_pr_replies" },
      { seq: 7, job_id: job.job_id, ts: "2026-01-01T00:00:07Z", type: "step_started", node: "post_pr_replies" },
    ];
    render(
      <TimelineThread
        events={events}
        job={job}
        nodeFilter={null}
        eventsTruncated={false}
        onViewArtifact={vi.fn()}
      />,
    );
    const toggle = screen.getByRole("button", { name: /Post PR replies.*×3/i });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByText("running")).toBeTruthy();
    expect(screen.queryByText("Round 2")).toBeNull();
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Round 2")).toBeTruthy();
  });

  it("renders both transient error banner and job last_error without hiding last_error", async () => {
    installMockEventSource();
    const jobId = "66666666-6666-4666-8666-666666666666";
    const failedJob = {
      job_id: jobId,
      workflow: "code",
      group: "repo",
      title: "Broken run",
      phase: "failed",
      last_error: "Worker crashed with exit code 2",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
      pending_waits: [],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
        if (url === "/api/workflows") return jsonResponse({ workflows: [] });
        if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [failedJob] });
        if (url === "/api/waits") return jsonResponse({ waits: [] });
        if (url === `/api/jobs/${jobId}` && init?.method !== "POST") return jsonResponse(failedJob);
        if (url === `/api/jobs/${jobId}/resume`) return jsonResponse({ message: "Resume failed" }, 500);
        if (url.startsWith(`/api/jobs/${jobId}/events`)) return jsonResponse({ events: [] });
        return jsonResponse({}, 404);
      }),
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("Worker crashed with exit code 2")).toBeTruthy());
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    expect(screen.getByRole("button", { name: "Abandon" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.getByText("Resume failed")).toBeTruthy());
    expect(screen.getByText("Worker crashed with exit code 2")).toBeTruthy();
  });

  it("marks failed and cancelled DAG turns accurately even with checkpointed next_nodes", () => {
    const wf: WorkflowDescription = {
      ...workflowDefaults,
      name: "code",
      entry_node: "implement",
      nodes: [
        { name: "implement", kind: "agent", role: "coder" },
        { name: "review_code", kind: "agent", role: "reviewer" },
      ],
      edges: [["implement", "review_code"]],
    };
    const job: JobStatus = {
      ...jobDefaults,
      job_id: "j-fail",
      workflow: "code",
      group: "repo",
      phase: "failed",
      next_nodes: ["implement"],
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:10Z",
      warning_count: 0,
    };
    const agent = { agent: "codex", model: "gpt-6.2-sol" };
    const turnDefaults = {
      type: "turn_completed",
      attempt: 1,
      turn_index: 0,
      agent,
      error: null,
      error_kind: null,
      al_invocation_id: null,
    } satisfies Partial<TurnCompletedEvent>;
    const events: RunEvent[] = [
      {
        ...turnDefaults,
        seq: 1,
        job_id: "j-fail",
        ts: "2026-01-01T00:00:01Z",
        node: "implement",
        session_name: "coder",
        turn_key: "t1",
        status: "failed",
        outcome: "failed",
        error: "boom",
      },
      {
        ...turnDefaults,
        seq: 2,
        job_id: "j-fail",
        ts: "2026-01-01T00:00:02Z",
        node: "review_code",
        session_name: "rev",
        turn_key: "t2",
        status: "cancelled",
        outcome: "cancelled",
      },
    ];
    const layout = computeDagLayout(wf, job, events, "review_code")!;
    expect(layout.nodes.find((n) => n.name === "implement")!.className).toContain("failed");
    expect(layout.nodes.find((n) => n.name === "implement")!.className).not.toContain("done");
    expect(layout.nodes.find((n) => n.name === "implement")!.className).not.toContain("current");
    expect(layout.nodes.find((n) => n.name === "review_code")!.className).toContain("cancelled");
    expect(layout.focusNode?.name).toBe("implement");
  });

  it("traps and restores modal focus safely and focuses Display name on Manage Devices", async () => {
    installMockEventSource();
    const jobId = "77777777-7777-4777-8777-777777777777";
    const remoteUrl = "https://remote.example.ts.net";
    const job = {
      job_id: jobId,
      workflow: "code",
      group: "repo-a",
      title: "Active task",
      phase: "running",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
      pending_waits: [],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/devices") {
          return jsonResponse({
            self: { name: "Local" },
            devices: [{ device_id: "rem-1", name: "Remote", url: remoteUrl }],
          });
        }
        if (url === "/api/devices/discover") return jsonResponse({ peers: [] });
        if (url.endsWith("/api/workflows")) return jsonResponse({ workflows: [] });
        if (url.includes("/api/jobs?")) {
          return jsonResponse({ jobs: url.startsWith(`${remoteUrl}/`) ? [] : [job] });
        }
        if (url.endsWith("/api/waits")) return jsonResponse({ waits: [] });
        if (url === `/api/jobs/${jobId}`) return jsonResponse(job);
        if (url.startsWith(`/api/jobs/${jobId}/events`)) return jsonResponse({ events: [] });
        return jsonResponse({}, 404);
      }),
    );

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
    const { instances } = installMockEventSource();
    const jobId = "88888888-8888-4888-8888-888888888888";
    const job = {
      job_id: jobId,
      workflow: "code",
      group: "repo-a",
      title: "Running task",
      phase: "running",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
      pending_waits: [],
    };
    const job2 = {
      ...job,
      job_id: "88888888-8888-4888-8888-888888888889",
      title: "Second running task",
    };
    let jobsFetchCount = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
        if (url === "/api/workflows") return jsonResponse({ workflows: [] });
        if (url.startsWith("/api/jobs?")) {
          jobsFetchCount += 1;
          return jsonResponse({ jobs: jobsFetchCount > 1 ? [job, job2] : [job] });
        }
        if (url === "/api/waits") return jsonResponse({ waits: [] });
        if (url === `/api/jobs/${jobId}`) return jsonResponse(job);
        if (url.startsWith(`/api/jobs/${jobId}/events`)) return jsonResponse({ events: [] });
        return jsonResponse({}, 404);
      }),
    );

    render(<App />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Running task" })).toBeTruthy());

    // Explicitly choose empty Needs Attention -> clears detail and stays on Needs Attention after SSE refresh renders new active count.
    fireEvent.click(screen.getByRole("button", { name: /Needs Attention/i }));
    await waitFor(() =>
      expect(screen.getByText(/Select a job to inspect its graph/i)).toBeTruthy(),
    );
    instances[0].emit("ready");
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /All Active Jobs\s*2/i })).toBeTruthy(),
    );
    expect(screen.getByText("Needs Attention", { selector: ".list-heading" })).toBeTruthy();
    expect(screen.getByText(/Select a job to inspect its graph/i)).toBeTruthy();
  });

  function setupHealthRefresh({ waitRequest = textWait("Proceed?"), omitReconnectReady = false } = {}) {
    const { instances } = installMockEventSource({ omitReconnectReady });
    const remoteUrl = "https://remote.example.ts.net";
    const localHealth: HealthResponse = { status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null };
    const remoteHealth = { ...localHealth, version: "0.1.8" };
    const browserLocation = window.location;
    const reload = vi.fn(() => browserLocation.hash);
    vi.stubGlobal("location", { ...browserLocation, get hash() { return browserLocation.hash; }, reload });
    const wait = { wait_id: "w1", node: "ask", opened_at: baseWaitJob.updated_at, wait: waitRequest };
    const job = { ...baseWaitJob, title: "Waiting task", pending_waits: [wait] };
    const heldRequests = new Map<string, Promise<Response>>();
    function holdRequest(key: string) {
      let resolve!: (response: Response) => void;
      heldRequests.set(key, new Promise((done) => { resolve = done; }));
      return resolve;
    }
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const key = `${init?.method ?? "GET"} ${url}`;
      const held = heldRequests.get(key);
      if (held) {
        heldRequests.delete(key);
        return held;
      }
      if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [{ device_id: "dev-1", name: "Remote", url: remoteUrl }] });
      if (url === "/api/devices/discover") return jsonResponse({ peers: [] });
      if (url === "/api/health") return jsonResponse(localHealth);
      if (url === `${remoteUrl}/api/health`) return jsonResponse(remoteHealth);
      if (url.endsWith("/api/workflows")) return jsonResponse({ workflows: [
        { ...workflowDefaults, name: job.workflow, entry_node: "ask", nodes: [{ name: "ask", kind: "wait" }], edges: [] },
      ] });
      if (url.includes("/api/jobs?")) return jsonResponse({ jobs: url.startsWith("/") ? [job] : [] });
      if (url.endsWith("/api/waits")) return jsonResponse({
        waits: url.startsWith("/") ? job.pending_waits.map((w) => ({ ...w, job_id: job.job_id })) : [],
      });
      if (url === `/api/jobs/${job.job_id}`) return jsonResponse(job);
      if (url.startsWith(`/api/jobs/${job.job_id}/events`)) return jsonResponse({ events: [] });
      if (url === `/api/jobs/${job.job_id}/waits/w1/reply`) {
        return jsonResponse(Object.assign(job, { phase: "running", pending_waits: [] }));
      }
      return jsonResponse({}, 404);
    }));
    const bumpLocal = (version: string) => act(async () => {
      localHealth.version = version;
      instances.findLast((es) => es.url === "/api/events")?.onopen?.();
    });
    return { instances, localHealth, remoteHealth, reload, job, bumpLocal, holdRequest };
  }

  it("hides the DAG by default on desktop and remembers both toggle states", async () => {
    vi.stubGlobal("innerWidth", 1440);
    setupHealthRefresh();
    const first = render(<App />);
    const toggle = await screen.findByRole("button", { name: "DAG" });
    expect(screen.queryByText(/Workflow graph/)).toBeNull();
    fireEvent.click(toggle);
    expect(screen.getByText(/Workflow graph/)).toBeTruthy();
    first.unmount();

    const second = render(<App />);
    expect(await screen.findByText(/Workflow graph/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "DAG" }));
    expect(screen.queryByText(/Workflow graph/)).toBeNull();
    second.unmount();

    render(<App />);
    await screen.findByRole("button", { name: "DAG" });
    expect(screen.queryByText(/Workflow graph/)).toBeNull();
  });

  it("renders a subtle draining banner from /api/health with open job count", async () => {
    const { instances, localHealth } = setupHealthRefresh();
    localHealth.draining_for = "0.2.0";
    render(<App />);
    expect((await screen.findByText(/Draining for v0\.2\.0 — 1 open job blocking cutover/)).closest("[role='status']")).not.toBeNull();
    localHealth.draining_for = null;
    instances[0].emit("ready");
    await waitFor(() => expect(screen.queryByText(/Draining for v0\.2\.0/)).toBeNull());
  });

  it("reloads idle tabs on local version changes across visibility and SSE, ignores peers, and guards loops", async () => {
    const { instances, localHealth, remoteHealth, reload, job, bumpLocal } = setupHealthRefresh();
    const hash = `#device=local&job=${job.job_id}`;
    history.replaceState(null, "", hash);
    const first = render(<App />);
    await screen.findByRole("heading", { name: job.title });

    remoteHealth.version = "0.2.0";
    remoteHealth.draining_for = "0.3.0";
    instances[1].emit("ready");
    await screen.findByText(/Remote: Draining for v0\.3\.0/);
    expect(reload).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Reload" })).toBeNull();

    localHealth.version = "0.2.0";
    const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
    await act(async () => fireEvent(document, new Event("visibilitychange")));
    expect(reload).not.toHaveBeenCalled();
    visibility.mockReturnValue("visible");
    await act(async () => fireEvent(document, new Event("visibilitychange")));
    expect(reload).toHaveBeenCalledTimes(1);
    expect(reload.mock.results[0].value).toBe(hash);
    first.unmount();

    localHealth.version = "0.1.9";
    const failedReload = render(<App />);
    await screen.findByRole("heading", { name: job.title });
    await bumpLocal("0.2.0");
    expect(reload).toHaveBeenCalledTimes(1);
    failedReload.unmount();

    const updated = render(<App />);
    await screen.findByRole("heading", { name: job.title });
    await bumpLocal("0.1.9");
    expect(reload).toHaveBeenCalledTimes(2);
    updated.unmount();

    render(<App />);
    await screen.findByRole("heading", { name: job.title });
    await bumpLocal("0.2.0");
    expect(reload).toHaveBeenCalledTimes(3);
  });

  it("defers reload and shows an update banner while modal or wait drafts exist", async () => {
    const { reload, job, bumpLocal } = setupHealthRefresh();
    render(<App />);
    await screen.findByRole("heading", { name: job.title });

    fireEvent.click(screen.getByTitle("Manage devices"));
    const nameInput = screen.getByLabelText<HTMLInputElement>("Display name");
    fireEvent.change(nameInput, { target: { value: "Laptop" } });
    await bumpLocal("0.2.0");
    const modalBanner = screen.getByText("Updated to v0.2.0").closest<HTMLElement>("[role='status']")!;
    expect(screen.getByRole("dialog").contains(modalBanner)).toBe(true);
    expect(nameInput.value).toBe("Laptop");
    expect(reload).not.toHaveBeenCalled();
    fireEvent.click(within(modalBanner).getByRole("button", { name: "Reload" }));
    expect(reload).toHaveBeenCalledTimes(1);

    await bumpLocal("0.2.1");
    expect(screen.getByText("Updated to v0.2.1")).toBeTruthy();
    fireEvent.change(nameInput, { target: { value: "" } });
    await waitFor(() => expect(reload).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getByRole("button", { name: "Done" }));

    const replyInput = screen.getByLabelText<HTMLTextAreaElement>("Reply");
    fireEvent.change(replyInput, { target: { value: "Unsaved draft" } });
    await bumpLocal("0.2.2");
    expect(screen.getByText("Updated to v0.2.2").closest("[role='status']")).not.toBeNull();
    expect(replyInput.value).toBe("Unsaved draft");
    expect(reload).toHaveBeenCalledTimes(2);
    fireEvent.click(screen.getByRole("button", { name: "Send Reply" }));
    await waitFor(() => expect(reload).toHaveBeenCalledTimes(3));
  });

  it("keeps an update pending through stale health and Other selection, then reloads after an external reply", async () => {
    const { bumpLocal, instances, job, localHealth, reload, holdRequest } = setupHealthRefresh({
      waitRequest: { type: "questions", questions: [{ prompt: "Proceed?", options: [{ id: "yes", label: "Yes" }] }] },
    });
    localHealth.draining_for = "0.2.0";
    render(<App />);
    fireEvent.click(await screen.findByRole("radio", { name: "Yes" }));
    expect(screen.getByText(/Local: Draining for v0\.2\.0/)).toBeTruthy();

    const releaseOldHealth = holdRequest("GET /api/health");
    const oldPayload = { ...localHealth };
    await act(async () => instances[0].onopen?.());
    localHealth.draining_for = null;
    await bumpLocal("0.2.0");
    await act(async () => releaseOldHealth(jsonResponse(oldPayload)));
    fireEvent.click(screen.getByRole("radio", { name: "Other" }));
    expect(screen.queryByText(/Local: Draining/)).toBeNull();
    expect(screen.getByText("Updated to v0.2.0")).toBeTruthy();
    expect(reload).not.toHaveBeenCalled();

    job.pending_waits = [];
    instances[0].emit("ready");
    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
  });

  it("keeps refreshing with session storage blocked and offers manual reload", async () => {
    const { instances, job, localHealth, reload } = setupHealthRefresh();
    render(<App />);
    await screen.findByRole("heading", { name: job.title });
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("Storage blocked", "SecurityError");
    });
    localHealth.version = "0.2.0";
    job.title = "Refreshed task";
    instances[0].emit("ready");
    await screen.findByRole("heading", { name: job.title });
    expect(reload).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Reload" }));
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("checks health on a recreated SSE stream without a ready event", async () => {
    const { instances, job, localHealth, reload } = setupHealthRefresh({ omitReconnectReady: true });
    render(<App />);
    await screen.findByRole("heading", { name: job.title });
    vi.useFakeTimers();
    try {
      localHealth.version = "0.2.0";
      instances[0].close();
      await act(async () => {
        instances[0].onerror?.();
        await vi.advanceTimersByTimeAsync(5000);
      });
      expect(reload).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("protects device edits and blocks reload while the add request is pending", async () => {
    const { bumpLocal, job, reload, holdRequest } = setupHealthRefresh();
    const releaseAdd = holdRequest("POST /api/devices");
    render(<App />);
    await screen.findByRole("heading", { name: job.title });
    fireEvent.click(screen.getByTitle("Manage devices"));
    const name = screen.getByLabelText<HTMLInputElement>("Display name");
    fireEvent.change(name, { target: { value: "Laptop" } });
    fireEvent.change(screen.getByLabelText("Origin URL"), {
      target: { value: "https://laptop.example.ts.net" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add Device" }));
    await bumpLocal("0.2.0");
    const reloadButton = screen.getByRole<HTMLButtonElement>("button", { name: "Reload" });
    expect(reloadButton.disabled).toBe(true);
    fireEvent.click(reloadButton);
    expect(reload).not.toHaveBeenCalled();

    fireEvent.change(name, { target: { value: "New draft" } });
    await act(async () => releaseAdd(jsonResponse({
      device_id: "added", name: "Laptop", url: "https://laptop.example.ts.net",
    }, 201)));
    expect(name.value).toBe("New draft");
    expect(reloadButton.disabled).toBe(false);
    expect(reload).not.toHaveBeenCalled();
  });

  it("leaves an abandon confirmation open until the user dismisses it", async () => {
    const { bumpLocal, job, reload } = setupHealthRefresh();
    render(<App />);
    await screen.findByRole("heading", { name: job.title });
    fireEvent.click(screen.getByRole("button", { name: "Abandon" }));
    await bumpLocal("0.2.0");
    expect(reload).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Cancel" }));
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("refreshes list, detail and wait ages on the timer and on focus", async () => {
    setupHealthRefresh();
    vi.useFakeTimers({ now: new Date("2026-01-01T00:10:00Z") });
    render(<App />);
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(screen.getAllByText("10m ago")).toHaveLength(3);
    vi.setSystemTime("2026-01-01T08:00:00Z");
    await act(() => vi.advanceTimersByTimeAsync(30_000));
    expect(screen.getAllByText("8h ago")).toHaveLength(3);
    vi.setSystemTime("2026-01-01T09:05:00Z");
    fireEvent(window, new Event("focus"));
    expect(screen.getAllByText("9h ago")).toHaveLength(3);
  });
});

describe("Statistics pane", () => {
  const rating = (model: string, n: number) => ({
    kind: "pr_retrospective", rubric_version: 1, rater: model + "_medium",
    agent: "agent", model, reasoning_effort: "medium", created_at: baseWaitJob.created_at,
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
  ])("isolates malformed peer evaluations ($evaluations) from older peers", async (bad) => {
    const peer = { ...localDevice, id: "remote", name: "Remote", baseUrl: "https://remote" };
    const job = { ...baseWaitJob, title: "Older peer job", workflow_stats: null,
      engine_seconds: 5, human_wait_seconds: 0, planned_wait_count: 0, escalation_wait_count: 0 };
    vi.stubGlobal("fetch", async (url: string) =>
      jsonResponse({ stats: [url.startsWith(peer.baseUrl) ? { ...job, ...bad } : job] }));
    render(<StatsPane devices={[localDevice, peer]} group={null} onSelectJob={vi.fn()} onMobileBack={vi.fn()} />);
    expect((await screen.findByRole("alert")).textContent).toContain("Remote: Malformed /api/stats evaluations");
    expect(screen.getByText("Older peer job")).toBeTruthy();
    expect(screen.getByText("Avg Retro").nextElementSibling?.textContent).toBe("—");
  });

  it("toggles from the list header, scopes /api/stats, derives statuses, and opens a job", async () => {
    installMockEventSource();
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
    });
    // Served oldest-first; the pane must show newest-first.
    const stats = [
      stat(1, "Shipped", "completed", { ...coding }),
      stat(2, "Merged then failed", "failed", { ...coding, pr_url: "javascript:alert(1)" }),
      stat(3, "Broke", "failed", null),
      stat(4, "Dropped", "abandoned", { ...coding, pr_merged: false }),
      stat(5, "In flight", "running", { unexpected: 1 }),
    ];
    stats[0].evaluations = [rating("astra", 8), rating("neon", 10)];
    stats[0].evaluations[0].scores.value = 6;
    stats[1].evaluations = [rating("astra", 6), { ...rating("other", 1), kind: "other" }];
    const listed = { ...stats[4], pending_waits: [], cost_usd: 3.25, workflow_stats: { ...coding } };
    const statsUrls: string[] = [];
    let failStats = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: [] });
        if (url === "/api/workflows") return jsonResponse({ workflows: [] });
        if (url.startsWith("/api/jobs?")) return jsonResponse({ jobs: [listed] });
        if (url === "/api/waits") return jsonResponse({ waits: [] });
        if (url.startsWith("/api/stats")) {
          statsUrls.push(url);
          if (!failStats && url.includes("since=")) {
            return jsonResponse({ stats: stats.map((job) => ({ ...job, evaluations: undefined })) });
          }
          return failStats ? jsonResponse({ error: "boom" }, 500) : jsonResponse({ stats });
        }
        if (url.endsWith("/events?after_seq=0&limit=2000")) return jsonResponse({ events: [] });
        const job = [listed, ...stats].find((s) => url === `/api/jobs/${s.job_id}`);
        return job ? jsonResponse({ ...job, pending_waits: [] }) : jsonResponse({}, 404);
      }),
    );

    render(<App />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "In flight" })).toBeTruthy());
    const list = within(screen.getByRole("region", { name: "Job list" }));
    expect(list.getByText("code · 00000005")).toBeTruthy();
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
    expect(statsUrls).toEqual(["/api/stats"]);

    const rows = screen.getAllByRole("row").slice(1);
    expect(rows.map((r) => within(r).getByRole("img").getAttribute("aria-label"))).toEqual([
      "Ongoing", "Abandoned", "Failed", "Merged with issue", "Completed",
    ]);
    expect(screen.getByText("Failed", { selector: ".stats-count" }).textContent).toBe("Failed1");

    const shipped = rows[4];
    const title = within(shipped).getByRole("link", { name: "Shipped" });
    expect(title).toMatchObject({ title: "Shipped", hash: `#job=${stats[0].job_id}` });
    expect(within(shipped).getByText("code")).toBeTruthy();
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
    expect(screen.getByText("7.4 (N=2)")).toBeTruthy();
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
    await waitFor(() => expect(statsUrls.at(-1)).toBe("/api/stats?group=repo-a"));
    fireEvent.click(await screen.findByRole("button", { name: "24h" }));
    await waitFor(() => expect(statsUrls.at(-1)).toContain("since="));
    const params = new URL(statsUrls.at(-1)!, "http://x").searchParams;
    expect(params.get("group")).toBe("repo-a");
    expect(params.get("since")).toMatch(/Z$/);
    expect(Math.abs(Date.now() - 24 * 3_600_000 - Date.parse(params.get("since")!))).toBeLessThan(60_000);

    await waitFor(() => expect(screen.getByText("Avg Retro").nextElementSibling?.textContent).toBe("—"));
    failStats = true;
    fireEvent.click(screen.getByRole("button", { name: "7d" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Could not load statistics");
    expect(screen.queryByText(/No jobs in this scope/)).toBeNull();
    expect(screen.queryByText("Engine time")).toBeNull();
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

describe("Rail counts", () => {
  it("shows active job counts and failure-first attention indicators", () => {
    const job = (id: string, group: string, phase: Phase): JobSummary => ({
      ...jobSummaryDefaults,
      job_id: id,
      workflow: "code",
      group,
      phase,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      warning_count: 0,
    });
    const baseDev: DeviceInfo = {
      id: "local",
      isLocal: false,
      name: "",
      baseUrl: "",
      status: "live",
      loaded: true,
      jobs: [],
      openWaits: [],
      workflowMap: new Map(),
      jobsTruncated: false,
      drainingFor: null,
    };
    const devices: DeviceInfo[] = [
      {
        ...baseDev,
        id: "local",
        isLocal: true,
        name: "Primary",
        jobs: [job("j1", "alpha", "waiting"), job("j2", "alpha", "running"), job("j3", "alpha", "completed")],
      },
      {
        ...baseDev,
        id: "rem-1",
        name: "Archive",
        jobs: [
          job("j4", "beta", "completed"),
          job("j5", "beta", "abandoned"),
          job("j7", "beta", "failed"),
          job("j8", "beta", "waiting"),
        ],
      },
      { ...baseDev, id: "rem-2", name: "Loading", status: "connecting", loaded: false },
      { ...baseDev, id: "rem-3", name: "OfflineHost", status: "offline", jobs: [job("j6", "gamma", "running")] },
    ];
    const poolOf = (devs: DeviceInfo[]) => devs.flatMap((d) => d.jobs.map((j) => ({ ...j, _device: d })));

    const renderRail = (devs: DeviceInfo[]) => (
      <Rail
        devices={devs}
        pool={poolOf(devs)}
        scope="active"
        deviceFilter={null}
        family="swiss"
        mode="light"
        onSetFamily={vi.fn()}
        onSetMode={vi.fn()}
        onSelectScope={vi.fn()}
        onToggleDeviceFilter={vi.fn()}
      />
    );
    const { rerender } = render(renderRail(devices));

    const navBtn = (label: string) => screen.getByText(label).closest("button")!;
    const countOf = (label: string) => navBtn(label).querySelector(".nav-count")?.textContent;

    const dotOf = (label: string) => within(navBtn(label)).queryByRole("img")?.getAttribute("aria-label") ?? null;
    const failOf = (label: string) => navBtn(label).querySelector(".nav-fail")?.textContent ?? null;

    expect([countOf("Primary"), countOf("Archive"), countOf("Loading"), countOf("OfflineHost")]).toEqual([
      "2",
      "2",
      "—",
      "off",
    ]);
    expect([failOf("Primary"), failOf("Archive")]).toEqual([null, "1 failed"]);
    expect(navBtn("Archive").querySelector(".dev-dot.live")).not.toBeNull();
    expect([countOf("Needs Attention"), dotOf("Needs Attention")]).toEqual(["3", "Has failed jobs"]);
    expect([countOf("alpha"), dotOf("alpha")]).toEqual(["2", "Has waiting jobs"]);
    // A failure outranks a waiting job in the same group.
    expect([countOf("beta"), dotOf("beta")]).toEqual(["2", "Has failed jobs"]);
    expect([countOf("gamma"), dotOf("gamma")]).toEqual(["1", null]);

    // Without failures, Needs Attention falls back to the wait dot.
    rerender(renderRail(devices.map((d) => ({ ...d, jobs: d.jobs.filter((j) => j.phase !== "failed") }))));
    expect([countOf("Needs Attention"), dotOf("Needs Attention")]).toEqual(["2", "Has waiting jobs"]);
    expect([failOf("Archive"), dotOf("beta")]).toEqual([null, "Has waiting jobs"]);
  });
});

describe("Timeline richness", () => {
  it("formats turn token totals, cost tooltips, and code comment locations", () => {
    const tokens = formatTurnTokens({
      model: "opus",
      input_tokens: 1_000,
      cached_input_tokens: 8_000,
      cache_creation_tokens: 1_000,
      output_tokens: 500,
    });
    expect(tokens).toEqual({
      label: "10k in (80% cached) · 500 out",
      title: "Input: 10,000 (1,000 uncached, 8,000 cached, 1,000 cache write) · Output: 500 · Model: opus",
    });
    expect(
      formatTurnTokens({ model: "m", input_tokens: 999, cached_input_tokens: 1, output_tokens: 10 })?.label,
    ).toBe("1k in (<1% cached) · 10 out");
    expect(
      formatTurnCost({
        model: "opus",
        input_tokens: 1,
        output_tokens: 1,
        cost_usd: 0.0042,
        cost_kind: "estimated_api_equivalent",
      }),
    ).toEqual({
      label: "$0.00",
      title: "Estimated API-equivalent cost ($0.0042)",
    });
    expect(formatCodeCommentLocation({ path: "src/a.ts", start_line: 10, end_line: 12, side: "new", body: "x" })).toBe(
      "src/a.ts:10-12 (new)",
    );
  });

  it("renders node summaries, turn usage, and review reply comments", () => {
    const onViewArtifact = vi.fn();
    const job: JobStatus = {
      ...jobDefaults,
      job_id: "00000000-0000-4000-8000-000000000099",
      workflow: "code-and-ship",
      group: "repo",
      phase: "completed",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:01:00Z",
      warning_count: 0,
    };
    const base = { job_id: job.job_id, ts: "2026-01-01T00:00:00Z" };
    const events: RunEvent[] = [];
    const push = (ev: Record<string, unknown>) => events.push({ ...base, seq: events.length + 1, ...ev } as RunEvent);
    const step = (node: string, summary?: NodeSummary) => {
      push({ type: "step_started", node });
      push({ type: "step_completed", node, summary });
    };

    step("implement", { summary: "`abc1234` · `2 files, +12 / -4`" });
    step("check_readiness", {
      summary: "**Not ready** · 2 open comments",
      body: "- check `ci` failed",
      links: [
        { type: "link", url: "https://github.com/o/r/pull/7", label: "PR #7" },
        { type: "link", url: "javascript:alert(1)", label: "unsafe" },
      ],
    });
    push({
      type: "turn_completed",
      node: "merge_gate",
      session_name: "s:merge_gate",
      turn_key: "merge_gate:0",
      turn_index: 0,
      attempt: 1,
      agent: { agent: "claude", model: "opus", reasoning_effort: "high" },
      status: "completed",
      outcome: "submission",
      usage: { model: "opus", input_tokens: 200, cached_input_tokens: 800, output_tokens: 100, cost_usd: 0.12, cost_kind: "provider_reported" },
      summary: {
        summary: "**request changes**",
        body: "Fix `head` first.",
        details: {
          label: "PR comment dispositions (2)",
          body: "- [thread-1](https://github.com/o/r/pull/7#r1) @alice `src/b.ts:9` **fixed**\n- [review-2](javascript:alert(1)) @bob **disagreed** — No",
        },
        links: [{ type: "artifact", name: "merge-context-a1.md", label: "Merge gate context" }],
      } satisfies NodeSummary,
    });
    step("cleanup");
    for (const id of ["thread-8", "thread-9"]) step("post_pr_replies", { summary: `\`${id}\`` });
    push({
      type: "reply_recorded",
      wait_id: "w-code",
      node: "human_code_review",
      reply: {
        type: "code_review",
        approved: false,
        comments: [{ path: "a.ts", start_line: 3, selected_text: "const x = 1", body: "Rename `x`" }],
      },
    });
    push({
      type: "reply_recorded",
      wait_id: "w-html",
      node: "html_review",
      reply: {
        type: "html_review",
        approved: false,
        comments: [
          { selector: "#a", page_url: "javascript:alert(1)", body: "c1" },
          { selector: "#b", page_url: "https://example.com/p", body: "c2" },
          { selector: "#c", body: "c3" },
          { selector: "#d", body: "c4" },
        ],
      },
    });

    const { container } = render(
      <TimelineThread events={events} job={job} nodeFilter={null} eventsTruncated={false} onViewArtifact={onViewArtifact} />,
    );
    const row = (label: string) => screen.getByText(label).closest<HTMLElement>(".tl-step, .tl-card")!;

    // Step: inline Markdown headline, sanitized links beside it, and a Markdown body below.
    expect(within(row("Implement")).getByText("2 files, +12 / -4")).toBeTruthy();
    const readiness = row("Check readiness");
    expect(readiness.querySelector(".tl-inline-md strong")?.textContent).toBe("Not ready");
    expect(within(readiness).getByRole("link", { name: "PR #7" }).getAttribute("href")).toBe("https://github.com/o/r/pull/7");
    expect(within(readiness).getByText("unsafe").closest("a")).toBeNull();
    expect(readiness.querySelector(".tl-node-body .tl-node-text code")?.textContent).toBe("ci");
    // Turn: cost and tokens, headline, body, artifact link, and a collapsible Markdown section.
    const gate = row("Merge gate");
    const cost = within(gate).getByText("$0.12");
    expect(cost.title).toContain("1k in (80% cached) · 100 out");
    expect(cost.title.match(/opus/g)).toHaveLength(1);
    const disclosure = cost.closest("details")!;
    expect(disclosure.open).toBe(false);
    fireEvent.click(cost);
    expect(disclosure.open).toBe(true);
    expect(disclosure.textContent).toContain("800 cached");
    expect(gate.querySelector(".tl-card-meta .tl-inline-md strong")?.textContent).toBe("request changes");
    expect(gate.querySelector(".tl-node-text code")?.textContent).toBe("head");
    fireEvent.click(within(gate).getByRole("button", { name: "Merge gate context" }));
    expect(onViewArtifact).toHaveBeenCalledWith("merge-context-a1.md", "Merge gate context");
    const section = within(gate).getByText("PR comment dispositions (2)").closest("details")!;
    expect(section.querySelector("summary")?.textContent).toBe("PR comment dispositions (2)");
    expect(section.querySelectorAll(".tl-details-body li")).toHaveLength(2);
    expect(within(section).getByRole("link", { name: "thread-1" }).getAttribute("href")).toBe("https://github.com/o/r/pull/7#r1");
    expect(section.querySelectorAll("a")).toHaveLength(1);
    expect(section.textContent).toContain("review-2 @bob disagreed — No");
    // A step without a summary renders as a bare row.
    expect(row("Cleanup").querySelector(".md-content, .tl-node-body")).toBeNull();
    // Consecutive steps group under a button of spans and reveal their summaries when expanded.
    const groupBtn = screen.getByRole("button", { name: /Post PR replies.*×2/i });
    expect(groupBtn.querySelector("div")).toBeNull();
    fireEvent.click(groupBtn);
    expect(screen.getByText("thread-9")).toBeTruthy();
    // Code review <=3 inline; HTML review >3 collapsible with sanitized page_url.
    expect(screen.getByText("a.ts:3")).toBeTruthy();
    expect(screen.getByText("const x = 1")).toBeTruthy();
    expect(screen.getByText("Show 4 comments")).toBeTruthy();
    expect(screen.getByText("javascript:alert(1)").closest("a")).toBeNull();
    expect(screen.getByRole("link", { name: "https://example.com/p" })).toBeTruthy();
    expect(container.textContent).not.toContain("`");
  });
});
