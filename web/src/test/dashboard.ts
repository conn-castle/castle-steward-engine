import { act } from "@testing-library/react";
import { vi } from "vitest";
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
      const offline = opts.offlinePrefixes?.some((p) => url.startsWith(p));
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
  jobs?: Pick<JobStatus, "job_id" | "pending_waits">[];
  offlinePrefixes?: string[];
  omitReconnectReady?: boolean;
  respond?: (url: string, method: string) => Response | Promise<Response> | undefined;
}

export function mockDashboard(options: DashboardOptions = {}) {
  const streams = installMockEventSource(options);
  const fetched: string[] = [];
  const held = new Map<string, Promise<Response>>();
  function hold(key: string) {
    let release!: (response: Response) => void;
    held.set(key, new Promise((resolve) => { release = resolve; }));
    return (body: unknown, status = 200) => act(async () => release(jsonResponse(body, status)));
  }

  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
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
    if (url.includes("/api/jobs?")) return jsonResponse({ jobs });
    if (url.endsWith("/api/waits")) {
      return jsonResponse({ waits: jobs.flatMap(j => j.pending_waits.map(w => ({ ...w, job_id: j.job_id }))) });
    }
    if (url.endsWith("/events?after_seq=0&limit=2000")) return jsonResponse({ events: [] });
    const job = jobs.find(j => url === `/api/jobs/${j.job_id}`);
    return job ? jsonResponse(job) : jsonResponse({ message: "Not found" }, 404);
  });
  return { ...streams, fetched, hold };
}
