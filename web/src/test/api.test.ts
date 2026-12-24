import { describe, expect, expectTypeOf, it, vi } from "vitest";
import { fetchAllJobEvents, fetchDevices, fetchJobArtifact } from "../api";
import { SSE_TYPES } from "../format";
import type { JobEventsResponse, RunEvent } from "../types";
import { jsonResponse } from "./dashboard";

describe("Dashboard API", () => {
  it("keeps older turns and later known events across an unknown replay type", async () => {
    const base = { job_id: "j1", ts: "2026-01-01T00:00:00Z" };
    const page: JobEventsResponse = { after_seq: 0, limit: 2000, events: [
      { ...base, seq: 1, type: "turn_started", node: "ask", session_name: "lead", turn_key: "t1",
        attempt: 1, agent: { agent: "codex" }, extra_legacy: true },
      { ...base, seq: 2, type: "future_event" },
      { ...base, seq: 3, type: "job_completed" },
    ] };
    vi.stubGlobal("fetch", async () => jsonResponse(page));
    const { events } = await fetchAllJobEvents("", "j1");
    expect(events).toMatchObject([page.events[0], { originalType: "future_event" }, page.events[2]]);
  });

  it("labels a device with an empty hostname", async () => {
    vi.stubGlobal("fetch", async () => jsonResponse({ self: { name: "" }, devices: [] }));
    expect((await fetchDevices()).selfName).toBe("This device");
  });

  it("subscribes to every run event type", () => {
    expectTypeOf<(typeof SSE_TYPES)[number]>().toEqualTypeOf<RunEvent["type"]>();
  });

  it("returns artifact text and surfaces the server error message", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input) === "/api/jobs/j-1/artifacts/report.md"
        ? new Response("# Report")
        : jsonResponse({ message: "Artifact not found" }, 404),
    ));
    expect(await fetchJobArtifact("", "j-1", "report.md")).toBe("# Report");
    await expect(fetchJobArtifact("", "j-1", "missing.md")).rejects.toThrow("Artifact not found");
  });
});
