import { act } from "@testing-library/react";
import { vi } from "vitest";
import { TERMINAL } from "../format";
import type { DeviceSummary, JobStatus } from "../types";

export function jsonResponse(body: unknown, status = 200) {
  return Response.json(body, { status });
}

function installMockEventSource(opts: DashboardOptions) {
  const openedUrls: string[] = [];
  const instances: FakeEventSource[] = [];
  class FakeEventSource extends EventTarget {
    static CLOSED = 2;
    readyState = 1;
    url: string;
    onopen: (() => void) | null = null;
    onerror: (() => void) | null = null;
    constructor(url: string) {
      super();
      this.url = url;
      const reconnect = openedUrls.includes(url);
      openedUrls.push(url);
      instances.push(this);
      const offline = new URL(url, location.origin).origin === opts.offlineOrigin;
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
    emit(type: string, data = "{}") {
      this.dispatchEvent(new MessageEvent(type, { data }));
    }
    close() {
      this.readyState = FakeEventSource.CLOSED;
    }
  }
  vi.stubGlobal("EventSource", FakeEventSource);
  return { openedUrls, instances };
}

interface DashboardOptions {
  devices?: Pick<DeviceSummary, "device_id" | "name" | "url">[];
  /** Served newest first, as listed. */
  jobs?: Pick<JobStatus, "job_id" | "title" | "pending_waits" | "phase" | "group" | "parent_job_id" | "created_at" | "updated_at">[];
  offlineOrigin?: string;
  omitReconnectReady?: boolean;
  respond?: (url: string, method: string) => Response | Promise<Response> | undefined;
}

const JOB_PARAMS = new Set([
  "group", "search", "ended", "related_to", "sort", "descending", "as_of", "offset", "limit",
]);

export function mockDashboard(options: DashboardOptions = {}) {
  const streams = installMockEventSource(options);
  const fetched: string[] = [];
  const held = new Map<string, Promise<Response>>();
  function hold(key: string) {
    if (held.has(key)) throw new Error(`Already holding ${key}`);
    let release!: (response: Response) => void;
    held.set(key, new Promise((resolve) => { release = resolve; }));
    return (body: unknown, status = 200) => act(async () => release(jsonResponse(body, status)));
  }

  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const parsed = new URL(url, location.origin);
    if (parsed.origin === options.offlineOrigin) throw new Error("network down");
    const method = init?.method ?? "GET";
    const key = `${method} ${url}`;
    fetched.push(key);
    const pending = held.get(key);
    if (pending) {
      held.delete(key);
      return pending;
    }
    const response = options.respond?.(url, method);
    if (response) return response;
    if (method !== "GET") return jsonResponse({}, 404);
    if (url === "/api/devices") return jsonResponse({ self: { name: "Local" }, devices: options.devices ?? [] });
    if (url === "/api/devices/discover") return jsonResponse({ peers: [] });
    if (url.endsWith("/api/workflows")) return jsonResponse({ workflows: [] });

    // Peers have empty lists unless the test supplies their responses.
    const jobs = url.startsWith("/") ? options.jobs ?? [] : [];
    if (parsed.pathname === "/api/jobs") {
      const query = Object.fromEntries(parsed.searchParams);
      const unknown = Object.keys(query).filter((name) => !JOB_PARAMS.has(name));
      if (unknown.length > 0) return jsonResponse({ message: `Unknown parameters: ${unknown.join()}` }, 422);
      // The newest change stands in for the server's clock.
      const asOf = query.as_of ?? jobs.map((j) => j.updated_at).sort().at(-1) ?? "2026-01-01T00:00:00Z";
      const hasEnded = (j: (typeof jobs)[number]) => TERMINAL.has(j.phase) && j.updated_at <= asOf;
      const parentId = jobs.find((j) => j.job_id === query.related_to)?.parent_job_id;
      const matching = jobs.filter((j) =>
        j.created_at <= asOf &&
        (!query.ended || hasEnded(j) === (query.ended === "true")) &&
        (!query.group || j.group === query.group) &&
        (!query.search || Boolean(j.title?.includes(query.search))) &&
        (!query.related_to || j.parent_job_id === query.related_to || j.job_id === parentId));
      if (query.descending === "false") matching.reverse();
      const offset = Number(query.offset ?? 0);
      return jsonResponse({
        jobs: matching.slice(offset, offset + Number(query.limit)),
        total: matching.length,
        as_of: asOf,
      });
    }
    if (parsed.pathname === "/api/groups") {
      const names = [...new Set(jobs.map((j) => j.group))];
      const ended = jobs.filter((j) => TERMINAL.has(j.phase));
      return jsonResponse({
        groups: names.map((name) => ({ name, ended_jobs: ended.filter((j) => j.group === name).length })),
      });
    }
    if (url.endsWith("/api/waits")) {
      return jsonResponse({ waits: jobs.flatMap(j => j.pending_waits.map(w => ({ ...w, job_id: j.job_id }))) });
    }
    if (/^\/api\/jobs\/[^/]+\/events$/.test(parsed.pathname)) return jsonResponse({ events: [] });
    const job = jobs.find(j => url === `/api/jobs/${j.job_id}`);
    return job ? jsonResponse(job) : jsonResponse({ message: "Not found" }, 404);
  });
  return { ...streams, fetched, hold };
}
