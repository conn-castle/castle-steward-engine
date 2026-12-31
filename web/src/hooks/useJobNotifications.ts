import { useEffect, useState } from "react";
import { distinctJobTitle, shortId } from "../format";
import type { JobSummary } from "../types";
import { type DeviceInfo, readPreference, type RunEvent, savePreference } from "../view-types";
import { FRESH_ALERT_MS, type useDevices } from "./useDevices";

const PREFERENCE = "stew.notifications";
const readEnabled = () => ({ enabled: readPreference(PREFERENCE) === "1" });

const FOCUS_LOCK = "stew.notifications.focused";
const isFocused = () => document.visibilityState === "visible" && document.hasFocus();

// Only one tab may alert for a transition, and only while no tab is focused.
function claimAlert(key: string, show: () => void) {
  if (!navigator.locks) return show();
  navigator.locks.request(key, { ifAvailable: true }, async (lock) => {
    if (!lock) return;
    const { held } = await navigator.locks.query();
    if (!held?.some((entry) => entry.name === FOCUS_LOCK)) show();
    // Keep the claim until even a delayed sibling would discard the event as stale.
    await new Promise((done) => setTimeout(done, FRESH_ALERT_MS));
  }).catch(show);
}

export function useJobNotifications(
  devices: ReturnType<typeof useDevices>,
  openJob: (deviceId: string, jobId: string) => void,
) {
  const [supported, setSupported] = useState(() => typeof Notification !== "undefined");
  const [{ enabled }, setPreference] = useState(readEnabled);
  const permission = supported ? Notification.permission : "unsupported";
  const on = enabled && permission === "granted";
  const disabled = permission === "unsupported" || permission === "denied";
  const [shown] = useState(() => new Map<string, { deviceId: string; jobId: string; notification: Notification }>());

  useEffect(() => {
    const sync = () => setPreference(readEnabled());
    window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, []);

  useEffect(() => {
    const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("stew.notifications.seen");
    let releaseFocus: (() => void) | null = null;
    const closeAll = () => {
      for (const { notification } of shown.values()) notification.close();
      shown.clear();
    };
    const blur = () => {
      releaseFocus?.();
      releaseFocus = null;
    };
    const sync = () => {
      if (!isFocused()) return blur();
      closeAll();
      channel?.postMessage(null);
      if (releaseFocus) return;
      const blurred = new Promise<void>((resolve) => { releaseFocus = resolve; });
      // Without the lock, other tabs only lose the focus check.
      navigator.locks?.request(FOCUS_LOCK, { mode: "shared" }, () => blurred).catch(() => {});
    };
    if (channel) channel.onmessage = closeAll;
    sync();
    window.addEventListener("focus", sync);
    window.addEventListener("blur", blur);
    document.addEventListener("visibilitychange", sync);
    return () => {
      window.removeEventListener("focus", sync);
      window.removeEventListener("blur", blur);
      document.removeEventListener("visibilitychange", sync);
      blur();
      channel?.close();
    };
  }, [shown]);

  const toggle = async () => {
    const result = permission === "default" ? await Notification.requestPermission() : permission;
    const enabled = !on && result === "granted";
    savePreference(PREFERENCE, enabled ? "1" : "0");
    // Re-read permission even when a denial leaves the preference off.
    setPreference({ enabled });
  };

  const show = (dev: DeviceInfo, { type, job_id }: RunEvent, job?: JobSummary) => {
    const tag = `${dev.id}:${job_id}`;
    const heading = type === "job_waiting" ? "Waiting" : "Failed";
    const title = job ? distinctJobTitle(job) : `Job ${shortId(job_id)}`;
    const body = job ? `${job.group} · ${dev.name}` : dev.name;
    // A replaced notification alerts again only with `renotify`, which TypeScript's DOM types omit.
    const options = { body, tag, renotify: true };
    let notification: Notification;
    try {
      notification = new Notification(`${heading}: ${title}`, options);
    } catch {
      // Some browsers expose the API but cannot construct page notifications.
      setSupported(false);
      return;
    }
    // The shared tag already replaced any earlier notification for this job.
    shown.set(tag, { deviceId: dev.id, jobId: job_id, notification });
    notification.onclick = () => {
      window.focus();
      openJob(dev.id, job_id);
      notification.close();
    };
  };

  devices.notifyRef.current = {
    show: on ? (dev, ev, job, isCurrent) => {
      const canShow = () => !isFocused() && isCurrent();
      if (!canShow()) return;
      claimAlert(`stew.notifications.alert:${dev.id}:${ev.job_id}:${ev.seq}:${ev.ts}`, () => {
        if (canShow()) show(dev, ev, job);
      });
    } : undefined,
    dismiss: (deviceId, matches) => {
      for (const [tag, alert] of shown) {
        if (alert.deviceId !== deviceId || !matches(alert.jobId)) continue;
        alert.notification.close();
        shown.delete(tag);
      }
    },
  };

  return { status: disabled ? permission : on ? "on" : "off", on, disabled, toggle } as const;
}
