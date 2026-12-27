import { describe, expect, it } from "vitest";
import { buildTimelineItems, computeNodeRounds, formatCodeCommentLocation, formatTurnCost, formatTurnTokens, humanizeName, jobHash, jobTitle, waitStepLabel } from "../format";
import type { RunEvent } from "../types";

describe("Formatting and timeline helpers", () => {
  it("humanizes acronyms, hashes, and strips wait step prefixes", () => {
    expect(humanizeName("check_pr_ci")).toBe("Check PR CI");
    expect(waitStepLabel("escalate_pr_stuck")).toBe("PR stuck");
    expect(waitStepLabel("ask_html_review")).toBe("HTML review");
    expect(humanizeName("constructor-check")).toBe("Constructor check");
    expect(jobTitle({ title: null, workflow: "code-and-ship" })).toBe("Code and ship");
    expect(jobTitle({ title: "Fix login", workflow: "code" })).toBe("Fix login");
    expect(jobHash("local", "a&b")).toBe("#job=a%26b");
    expect(jobHash("rem&1", "a&b")).toBe("#device=rem%261&job=a%26b");
  });

  it("groups parallel wave turns into one round and counts revisits", () => {
    const turn = {
      type: "turn_started", job_id: "j1", node: "review", attempt: 1, turn_index: 0,
      session_name: "r1", agent: { agent: "claude", model: "opus" },
    } as const;
    const events: RunEvent[] = [
      { ...turn, seq: 1, ts: "2026-01-01T00:00:00Z", turn_key: "t1:0" },
      { ...turn, seq: 2, ts: "2026-01-01T00:00:01Z", turn_key: "t2:0", session_name: "r2" },
      { ...turn, seq: 3, ts: "2026-01-01T00:00:02Z", turn_key: "opaque", turn_index: 1 },
      { ...turn, seq: 4, ts: "2026-01-01T00:00:03Z", turn_key: "t3:0" },
    ];
    const { counts, roundBySeq } = computeNodeRounds(events);
    expect(counts.get("review")).toBe(2);
    expect(roundBySeq.get(2)).toBe(1);
    expect(roundBySeq.get(3)).toBe(1);
    expect(roundBySeq.get(4)).toBe(2);
    const turns = buildTimelineItems(events).filter((it) => it.kind === "turn");
    expect(turns.map((t) => t.isFollowUp)).toEqual([false, false, true, false]);
  });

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
});
