import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TimelineThread } from "../components/Timeline";
import { WaitDock } from "../components/WaitDock";
import type { PendingWait, QuestionsWait, RunEvent } from "../types";
import type { WaitDraft } from "../view-types";
import styles from "../styles.css?raw";
import { makeWaitJob, makeLocalDevice } from "./fixtures";

function renderDock(
  pending: Omit<PendingWait, "opened_at">,
  initial: WaitDraft = { answers: [], summary: "" },
  target_path: string | null = null,
  otherWaitIds: string[] = [],
) {
  const localDevice = makeLocalDevice();
  const baseWaitJob = makeWaitJob();
  const waits = [pending.wait_id, ...otherWaitIds].map((wait_id) => ({
    ...pending, wait_id, opened_at: baseWaitJob.created_at,
  }));
  const job = { ...baseWaitJob, target_path, pending_waits: waits };
  const onSetDockError = vi.fn();
  const onSubmitReply = vi.fn().mockResolvedValue(undefined);
  const onViewArtifact = vi.fn();
  function Harness() {
    const [draft, setDraft] = useState<WaitDraft>(initial);
    const [selectedWaitId, setSelectedWaitId] = useState(pending.wait_id);
    return (
      <WaitDock
        device={localDevice}
        job={job}
        events={[]}
        waits={waits}
        selectedWaitId={selectedWaitId}
        draft={draft}
        submittingWait={false}
        dockError=""
        onSelectWait={setSelectedWaitId}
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
  it.each<PendingWait["wait"]>([
    { type: "questions", questions: [{ prompt: "Why?" }] },
    { type: "html_review", question: "Looks right?", page: { type: "link", url: "https://example.test/" } },
  ])("lets a dragged height size only the current $type textarea", (wait) => {
    render(<style>{styles}</style>);
    renderDock({ wait_id: "w", node: "ask", session_name: "coder", wait }, undefined, null, ["w2"]);
    const textarea = screen.getByRole("textbox");
    // The resize handle sets an inline height, which a non-auto flex-basis would override.
    const { flexBasis, resize } = getComputedStyle(textarea);
    expect({ flexBasis, resize }).toEqual({ flexBasis: "auto", resize: "vertical" });
    textarea.style.height = "500px";
    fireEvent.change(textarea, { target: { value: "draft" } });
    expect(screen.getByRole("textbox").style.height).toBe("500px");
    fireEvent.click(screen.getByRole("button", { name: "2. Ask" }));
    expect(screen.getByRole("textbox").style.height).toBe("");
  });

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
    const baseWaitJob = makeWaitJob();
    const event = { job_id: baseWaitJob.job_id, wait_id: "w", node: "implement", ts: baseWaitJob.created_at };
    renderDock({ ...event, session_name: "coder", wait });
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
    const wait: QuestionsWait = {
      type: "questions",
      is_escalation: true,
      links: [
        { type: "artifact", name: "merge-context-a3.md", label: "Merge context" },
        { type: "link", url: "https://example.test/pr/4", label: "PR #4" },
      ],
      questions: [{
        prompt: "PR #4 is stuck",
        allow_other: false,
        options: [{ id: "guide", label: "Retry with guidance", note: "required" }],
      }],
    };
    const { onSetDockError, onSubmitReply, onViewArtifact } = renderDock(
      { wait_id: "w1", node: "escalate_pr_stuck", session_name: "orchestrator:ship_pr", wait },
      { answers: [{ mode: "option", choice: "guide", text: "" }], summary: "" },
      "/work/repos/demo",
    );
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

  it("sends an option with a confirm message only after the human confirms it", () => {
    const wait: QuestionsWait = { type: "questions", questions: [{
      prompt: "Proceed?",
      options: [{ id: "keep", label: "Keep" }, { id: "wipe", label: "Wipe data", confirm: "Deletes **all** rows" }],
    }] };
    const { onSubmitReply } = renderDock({ wait_id: "w", node: "ask", wait });
    fireEvent.click(screen.getByLabelText("Wipe data"));
    fireEvent.change(screen.getByLabelText("Note (optional)"), { target: { value: "approved" } });
    const send = screen.getByRole("button", { name: "Send Reply" });
    send.focus();
    fireEvent.click(send);
    const dialog = within(screen.getByRole("dialog", { name: "Confirm your reply" }));
    expect(dialog.getByText("all")).toBeTruthy();
    expect(document.activeElement).toBe(dialog.getByRole("button", { name: "Cancel" }));
    fireEvent.click(dialog.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(send);
    expect(onSubmitReply).not.toHaveBeenCalled();

    fireEvent.click(send);
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    const answers = [{ choice: "wipe", text: "approved" }];
    expect(onSubmitReply.mock.calls).toEqual([["w", { type: "questions", answers }]]);
  });

  it("renders D1 tone badge, status metrics, left-icon subject link, and inline details", () => {
    const longMeta = "feat/very-long-branch-name-that-truncates-cleanly → main";
    const waitWithLongBranch: QuestionsWait = {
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
      meta: [longMeta, "511a9c28678d"],
      details: [{ label: "Checks", body: "- `Analyze (swift)` — in progress" }],
      context: "**Why it paused:** `Analyze (swift)` was still running.",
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
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(20);
    vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(40);
    renderDock({ wait_id: "w-ci", node: "ask_ci_wait", wait: waitWithLongBranch });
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
      <TimelineThread events={events} job={makeWaitJob()} nodeFilter={null} eventsTruncated={false} onViewArtifact={vi.fn()} />,
    );
    expect(container.textContent).toContain("Answered · CI Timeout · CI wait");
    expect(container.querySelector(".bubble-foot")).toBeNull();
    expect(container.querySelector(".bubble-answered")?.textContent).toContain("Recheck PR status");
    expect(within(container).getByRole("link", { name: "PR #6: Allow unknown Protobuf fields" })).toBeTruthy();
    expect(within(container).getByText("Checks").closest("details")).toBeTruthy();
  });

  it("validates multi-question forms, clears text on Other toggle, and submits", () => {
    const wait: QuestionsWait = {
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
    };
    const { onSetDockError, onSubmitReply } = renderDock({ wait_id: "w-multi", node: "implement", wait });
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
    const popup = () => ({ opener: window, closed: false, location: { href: "" }, close: vi.fn() });
    const popups: ReturnType<typeof popup>[] = [];
    vi.spyOn(window, "open").mockImplementation(() => {
      const p = popup();
      popups.push(p);
      return p as unknown as Window;
    });

    const inc = { type: "commit_diff" as const, repo: "/r", base: "aaa", head: "bbb", label: "Since Last Round" };
    const full = { type: "commit_diff" as const, repo: "/r", base: "000", head: "bbb", label: "Full Diff" };
    const wait = { wait_id: "w-code", session_name: "coder", node: "human_code_review" };
    renderDock({ ...wait, wait: { type: "code_review", question: "R2", diff: inc, alternate_diff: full } });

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
    vi.spyOn(window, "open").mockReturnValue(popup() as unknown as Window);
    fireEvent.click(fullBtn);
    await waitFor(() => expect(screen.queryByRole("link", { name: "Open Full Diff" })).toBeNull());
    expect(screen.getByRole("link", { name: "Open Since Last Round" })).toBeTruthy();

    cleanup();
    renderDock({ ...wait, node: "ask_pr_decision", wait: {
      type: "questions", badge: { label: "Ready to Merge", tone: "ready" },
      questions: [{ prompt: "Merge?" }], diff: full, alternate_diff: { ...inc, label: "Since Last Review" },
      details: [{ label: "Fixed (2)", body: "Bounds check and retry comment" }],
    } });
    fireEvent.click(screen.getByText("Fixed (2)"));
    expect(screen.getByText("Bounds check and retry comment")).toBeTruthy();
    expect(screen.queryByText("Quick Approve")).toBeNull();
    for (const name of ["View Full Diff", "View Since Last Review"]) {
      fireEvent.click(screen.getByRole("button", { name }));
      await waitFor(() => expect(screen.getByRole("button", { name }).getAttribute("aria-pressed")).toBe("true"));
    }
    expect(fetchMock.mock.calls.slice(-2).map(c => JSON.parse(String(c[1]?.body)))).toEqual([
      { alternate: false }, { alternate: true },
    ]);
    cleanup();
    renderDock({ ...wait, node: "ask_pr_decision", wait: {
      type: "questions", questions: [{ prompt: "Merge?" }],
      diff: { ...inc, label: "Since Last Review" },
    } });
    expect(screen.queryByText("View Full Diff")).toBeNull();
    vi.spyOn(window, "open").mockReturnValue(null);
    fireEvent.click(screen.getByRole("button", { name: "View Since Last Review" }));
    await screen.findByRole("link", { name: "Open Since Last Review" });
    expect(JSON.parse(String(fetchMock.mock.calls.at(-1)?.[1]?.body))).toEqual({ alternate: false });
    cleanup();
    renderDock({ ...wait, wait: { type: "code_review", question: "R1", diff: full } });
    expect(screen.getByRole("button", { name: "Review Full Diff" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Since Last Round/ })).toBeNull();
  });
});
