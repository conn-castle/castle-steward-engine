import { useEffect, useRef, useState } from "react";
import { distinctJobTitle, shortId } from "../format";
import type { JobSummary } from "../types";
import { type DeviceInfo, readPreference, type RunEvent, savePreference } from "../view-types";
import { FRESH_ALERT_MS, type useDevices } from "./useDevices";

const PREFERENCE = "stew.notifications";
const readEnabled = () => ({ enabled: readPreference(PREFERENCE) === "1" });

// Names shared by every dashboard tab on this origin.
const SEEN_CHANNEL = "stew.notifications.seen";
const FOCUS_LOCK = "stew.notifications.focused";

const isFocused = () => document.visibilityState === "visible" && document.hasFocus();

/** Let one tab show an alert, or none while any tab is focused. Without Web Locks, every tab may. */
async function claimAlert(key: string): Promise<boolean> {
  if (!navigator.locks) return true;
  try {
    const { held } = await navigator.locks.query();
    if (held?.some((lock) => lock.name === FOCUS_LOCK)) return false;
    return await new Promise<boolean>((resolve, reject) => {
      navigator.locks
        .request(`stew.notifications.alert:${key}`, { ifAvailable: true }, (lock) => {
          resolve(lock !== null);
          // Hold the claim for as long as another tab could still consider the event fresh.
          return lock && new Promise((done) => setTimeout(done, FRESH_ALERT_MS));
        })
        .catch(reject);
    });
  } catch {
    return true;
  }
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
  const shownRef = useRef(new Map<string, Notification>());

  useEffect(() => {
    const sync = () => setPreference(readEnabled());
    window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, []);

  useEffect(() => {
    const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel(SEEN_CHANNEL);
    let releaseFocus: (() => void) | null = null;
    const closeAll = () => {
      for (const notification of shownRef.current.values()) notification.close();
      shownRef.current.clear();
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
  }, []);

  const toggle = async () => {
    const result = permission === "default" ? await Notification.requestPermission() : permission;
    const enabled = !on && result === "granted";
    savePreference(PREFERENCE, enabled ? "1" : "0");
    // Re-read permission even when a denial leaves the preference off.
    setPreference({ enabled });
  };

  const show = async (
    dev: DeviceInfo,
    { type, job_id, ts }: RunEvent,
    job: JobSummary | undefined,
    isCurrent: () => boolean,
  ) => {
    const tag = `${dev.id}:${job_id}`;
    const canShow = () => !isFocused() && isCurrent();
    if (!canShow() || !(await claimAlert(`${tag}:${ts}`)) || !canShow()) return;
    const heading = type === "job_waiting" ? "Waiting" : "Failed";
    const title = job ? distinctJobTitle(job) : `Job ${shortId(job_id)}`;
    let notification: Notification;
    try {
      notification = new Notification(`${heading}: ${title}`, {
        body: job ? `${job.group} · ${dev.name}` : dev.name,
        tag,
      });
    } catch {
      // Some browsers expose the API but cannot construct page notifications.
      setSupported(false);
      return;
    }
    // The shared tag already replaced any earlier notification for this job.
    shownRef.current.set(tag, notification);
    notification.onclick = () => {
      window.focus();
      openJob(dev.id, job_id);
      notification.close();
    };
  };

  devices.alertsRef.current = {
    show: on ? show : null,
    dismiss: (deviceId, jobId) => {
      const tag = `${deviceId}:${jobId}`;
      shownRef.current.get(tag)?.close();
      shownRef.current.delete(tag);
    },
  };

  return { status: disabled ? permission : on ? "on" : "off", on, disabled, toggle } as const;
}
