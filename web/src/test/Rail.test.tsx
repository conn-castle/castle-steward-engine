import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Rail } from "../components/Rail";
import type { Phase } from "../types";
import type { DeviceInfo } from "../view-types";
import { makeLocalDevice, makeJob } from "./fixtures";

describe("Rail counts", () => {
  it("shows active job counts and failure-first attention indicators", () => {
    const job = (id: string, group: string, phase: Phase) => makeJob(id, null, { group, phase });
    const baseDev = { ...makeLocalDevice(), isLocal: false };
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
        activeDevices={devs}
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
