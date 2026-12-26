import { describe, expect, it } from "vitest";
import { computeDagLayout } from "../dag";
import { buildTimelineItems } from "../format";
import type { JobStatus, Phase, RunEvent, TurnCompletedEvent, WorkflowDescription } from "../types";
import { makeJob, textWait, workflowDefaults } from "./fixtures";

describe("DAG layout", () => {
  it("computes DAG node states, back-edge lanes, and timeline pairings", () => {
    const wf: WorkflowDescription = {
      ...workflowDefaults(),
      name: "ship",
      entry_node: "check",
      nodes: [
        { name: "check", kind: "step" },
        { name: "escalate_pr_stuck", kind: "wait" },
      ],
      edges: [["check", "escalate_pr_stuck"], ["escalate_pr_stuck", "check"]],
    };
    const job = makeJob("j1", null, {
      workflow: "ship", phase: "waiting", updated_at: "2026-01-01T00:00:05Z",
      pending_waits: [{
        wait_id: "w1", node: "escalate_pr_stuck", opened_at: "2026-01-01T00:00:05Z", wait: textWait("Continue?"),
      }],
    });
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

  it("marks failed and cancelled DAG turns accurately even with checkpointed next_nodes", () => {
    const wf: WorkflowDescription = {
      ...workflowDefaults(),
      name: "code",
      entry_node: "implement",
      nodes: [
        { name: "implement", kind: "agent", role: "coder" },
        { name: "review_code", kind: "agent", role: "reviewer" },
      ],
      edges: [["implement", "review_code"]],
    };
    const job = makeJob("j-fail", null, {
      phase: "failed", next_nodes: ["implement"], updated_at: "2026-01-01T00:00:10Z",
    });
    const turn = {
      type: "turn_completed", job_id: job.job_id, attempt: 1, turn_index: 0,
      agent: { agent: "codex", model: "gpt-6.2-sol" },
      error: null, error_kind: null, al_invocation_id: null,
    } satisfies Partial<TurnCompletedEvent>;
    const events: RunEvent[] = [
      {
        ...turn, seq: 1, ts: "2026-01-01T00:00:01Z", node: "implement", session_name: "coder",
        turn_key: "t1", status: "failed", outcome: "failed", error: "boom",
      },
      {
        ...turn, seq: 2, ts: "2026-01-01T00:00:02Z", node: "review_code", session_name: "rev",
        turn_key: "t2", status: "cancelled", outcome: "cancelled",
      },
    ];
    const layout = computeDagLayout(wf, job, events, "review_code")!;
    expect(layout.nodes.find((n) => n.name === "implement")!.className).toContain("failed");
    expect(layout.nodes.find((n) => n.name === "implement")!.className).not.toContain("done");
    expect(layout.nodes.find((n) => n.name === "implement")!.className).not.toContain("current");
    expect(layout.nodes.find((n) => n.name === "review_code")!.className).toContain("cancelled");
    expect(layout.focusNode?.name).toBe("implement");
  });

  it("marks a jobs node failed when its second wave fails after the sleep, and done once retried", () => {
    const wf: WorkflowDescription = {
      ...workflowDefaults(), name: "sweep", entry_node: "spawn",
      nodes: [{ name: "spawn", kind: "jobs" }, { name: "report", kind: "step" }], edges: [["spawn", "report"]],
    };
    const wave = ["step_started spawn", "job_queued", "job_started"];
    const failedWave = ["job_started", ...wave, "step_completed spawn", ...wave, "job_failed"];
    const spawnNode = (phase: Phase, log: string[]) => {
      const events = log.map((entry, seq) => {
        const [type, node] = entry.split(" ");
        return { seq, job_id: "j1", ts: "2026-01-01T00:00:00Z", type, node } as RunEvent;
      });
      return computeDagLayout(wf, makeJob("j1", null, { phase }), events, null)!.nodes[0];
    };
    expect(spawnNode("failed", failedWave)).toMatchObject({ className: "dag-node failed", rounds: 2 });
    const reportFailed = ["job_resumed", "job_started", "step_completed spawn", "step_started report", "job_failed"];
    expect(spawnNode("failed", [...failedWave, ...reportFailed]).className).toBe("dag-node done");
    const askRetried = ["job_started", "step_started spawn", "job_failed", "job_resumed", ...wave];
    expect(spawnNode("failed", [...askRetried, ...reportFailed.slice(2)]).className).toBe("dag-node done");
  });
});
