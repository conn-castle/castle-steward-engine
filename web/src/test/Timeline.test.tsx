import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TimelineThread, WarningsPanel } from "../components/Timeline";
import { formatClock, humanizeName } from "../format";
import type { JobStatus, JobWarningEvent, NodeSummary, RunEvent } from "../types";
import { makeWaitJob, makeJob, textWait } from "./fixtures";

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
      expect(within(occurrences[i]).getByText(humanizeName(warning.node))).toBeTruthy();
      expect(within(occurrences[i]).getByText(formatClock(warning.ts)).getAttribute("datetime")).toBe(warning.ts);
    }
  });
});

describe("TimelineThread", () => {
  const thread = (events: RunEvent[], job: JobStatus, nodeFilter: string | null = null) => (
    <TimelineThread events={events} job={job} nodeFilter={nodeFilter} eventsTruncated={false} onViewArtifact={vi.fn()} />
  );

  const task = "First line\n" + "Long task ".repeat(100) + "\nLast line";
  it.each<[unknown, string]>([
    [{ task }, task],
    [["one", "two"], '[\n  "one",\n  "two"\n]'],
    ["hello", "hello"], [false, "false"], [0, "0"], [null, "null"], [{}, "{}"],
  ])("expands the complete input at job creation (case %#)", (input, expected) => {
    const job = makeJob("j", "Short title", { input });
    const base = { job_id: "j", ts: job.created_at };
    const { container } = render(thread([
      { ...base, type: "job_created", seq: 1, workflow: "code", group: "repo" },
      { ...base, type: "job_started", seq: 2 },
    ], job));
    const first = container.querySelector<HTMLDetailsElement>(".thread > :first-child")!;
    const toggle = within(first).getByText("Job input");
    expect(first.textContent).toContain("Job created");
    fireEvent.click(toggle);
    expect(first.open).toBe(true);
    expect(within(first).getByText(expected, { normalizer: (text) => text })).toBeTruthy();
  });

  it("hides active waits while rendering answered multi-question bubbles and label fallbacks", () => {
    const live = { wait_id: "w-live", node: "escalate_pr_stuck", wait: textWait("Live wait question") };
    const opened_at = "2026-01-01T00:01:00Z";
    const job = { ...makeWaitJob(), pending_waits: [{ ...live, opened_at, answered: false }] };
    const base = { job_id: job.job_id, ts: "2026-01-01T00:00:10Z", node: "ask_pr_approval" };
    const events: RunEvent[] = [
      {
        ...base, seq: 1, type: "wait_opened", wait_id: "w-old",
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
        ...base, seq: 2, type: "reply_recorded", wait_id: "w-old",
        reply: { type: "questions", answers: [{ choice: "inst", text: "Keep" }, { text: "DuckDB" }] },
      },
      {
        ...base, seq: 3, type: "reply_recorded", wait_id: "w-missing",
        reply: { type: "questions", answers: [{ choice: "raw_id" }] },
      },
      { ...base, ...live, seq: 4, ts: opened_at, type: "wait_opened" },
    ];
    const { rerender } = render(thread(events, job));
    for (const s of ["Answered wait question", "Round limit", "Apply instructions", "Keep", "Other", "DuckDB", "raw_id"]) {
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
    const job = makeJob("00000000-0000-4000-8000-000000000005", "Ship PR", {
      workflow: "ship", updated_at: "2026-01-01T00:01:00Z",
    });
    const events = Array.from({ length: 7 }, (_, i): RunEvent => ({
      seq: i + 1, job_id: job.job_id, ts: `2026-01-01T00:00:0${i + 1}Z`,
      type: i % 2 === 0 ? "step_started" : "step_completed", node: "post_pr_replies",
    }));
    render(thread(events, job));
    const toggle = screen.getByRole("button", { name: /Post PR replies.*×3/i });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByText("running")).toBeTruthy();
    expect(screen.queryByText("Round 2")).toBeNull();
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Round 2")).toBeTruthy();
  });

  it("renders node summaries, turn usage, and review reply comments", () => {
    const onViewArtifact = vi.fn();
    const job = makeJob("00000000-0000-4000-8000-000000000099", null, {
      workflow: "code-and-ship", phase: "completed", updated_at: "2026-01-01T00:01:00Z",
    });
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
    step("plan_condense", {
      groups: [{ label: "Wave 1 · 1 job", items: [{ id: "a1", title: "Trim `store` per [#7](https://example.com/7)", body: "Delete **dead** code." }] }],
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
    const plan = within(row("Plan condense"));
    expect(plan.getByRole("heading", { name: "Wave 1 · 1 job" })).toBeTruthy();
    const id = plan.getByText("a1");
    const item = id.closest("details")!;
    const title = id.closest("summary")!;
    expect(title.textContent).toContain("Trim store per #7");
    expect(title.querySelector("code")?.textContent).toBe("store");
    // Links would open a tab instead of expanding the job; blocks are invalid in a summary.
    expect(title.querySelector("a, p, div")).toBeNull();
    expect(item.open).toBe(false);
    fireEvent.click(id);
    expect(item.open).toBe(true);
    expect(item.querySelector(".tl-details-body strong")?.textContent).toBe("dead");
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
