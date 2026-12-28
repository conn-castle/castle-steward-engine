import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import * as api from "../api";
import { App } from "../App";
import type { HealthResponse } from "../types";
import { makeWaitJob, textWait, workflowDefaults } from "./fixtures";
import { jsonResponse, mockDashboard } from "./dashboard";

describe("App health and refresh", () => {
  function setupHealthRefresh({ waitRequest = textWait("Proceed?"), omitReconnectReady = false } = {}) {
    const remoteUrl = "https://remote.example.ts.net";
    const localHealth: HealthResponse = { status: "ok", latest_event_id: 1, version: "0.1.9", draining_for: null };
    const remoteHealth = { ...localHealth, version: "0.1.8" };
    const browserLocation = window.location;
    const reload = vi.fn(() => browserLocation.hash);
    vi.stubGlobal("location", { ...browserLocation, get hash() { return browserLocation.hash; }, reload });
    const baseWaitJob = makeWaitJob();
    const wait = { wait_id: "w1", node: "ask", opened_at: baseWaitJob.updated_at, wait: waitRequest };
    const job = { ...baseWaitJob, title: "Waiting task", pending_waits: [wait] };
    const { instances, hold: holdRequest } = mockDashboard({
      omitReconnectReady,
      devices: [{ device_id: "dev-1", name: "Remote", url: remoteUrl }],
      jobs: [job],
      respond(url) {
        if (url === "/api/health") return jsonResponse(localHealth);
        if (url === `${remoteUrl}/api/health`) return jsonResponse(remoteHealth);
        if (url.endsWith("/api/workflows")) return jsonResponse({ workflows: [
          { ...workflowDefaults(), name: job.workflow, entry_node: "ask", nodes: [{ name: "ask", kind: "wait" }], edges: [] },
        ] });
        if (url === `/api/jobs/${job.job_id}/waits/w1/reply`) {
          return jsonResponse(Object.assign(job, { phase: "running", pending_waits: [] }));
        }
      },
    });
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

  it("preserves a draft on cancel and only submits the reply after confirmation", async () => {
    const options = [{ id: "wipe", label: "Wipe", confirm: "Deletes **all** rows" }];
    const submit = vi.spyOn(api, "replyToWait");
    const { job } = setupHealthRefresh({
      waitRequest: { type: "questions", questions: [{ prompt: "Proceed?", options }] },
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("radio", { name: "Wipe" }));
    fireEvent.change(screen.getByLabelText("Note (optional)"), { target: { value: "approved" } });
    const send = screen.getByRole("button", { name: "Send Reply" });
    send.focus();
    fireEvent.click(send);
    const dialog = within(screen.getByRole("dialog", { name: "Confirm your reply" }));
    expect(dialog.getByText("all")).toBeTruthy();
    const cancel = dialog.getByRole("button", { name: "Cancel" });
    expect(document.activeElement).toBe(cancel);
    fireEvent.click(cancel);
    expect(document.activeElement).toBe(send);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(submit).not.toHaveBeenCalled();
    fireEvent.click(send);
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    const value = { type: "questions", answers: [{ choice: "wipe", text: "approved" }] };
    expect(submit.mock.calls).toEqual([["", job.job_id, "w1", { value }]]);
    await waitFor(() => expect(screen.queryByRole("button", { name: "Send Reply" })).toBeNull());
    expect(screen.queryByRole("dialog")).toBeNull();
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
    await releaseOldHealth(oldPayload);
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
    localHealth.version = "0.2.0";
    instances[0].close();
    await act(async () => {
      instances[0].onerror?.();
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(reload).toHaveBeenCalledTimes(1);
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
    await releaseAdd({ device_id: "added", name: "Laptop", url: "https://laptop.example.ts.net" }, 201);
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
