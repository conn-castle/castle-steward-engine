import { useEffect, useState } from "react";
import { distinctJobTitle, shortId } from "../format";
import { readPreference, savePreference } from "../view-types";
import type { useDevices } from "./useDevices";

const PREFERENCE = "stew.notifications";

export function useJobNotifications(
  devices: ReturnType<typeof useDevices>,
  openJob: (deviceId: string, jobId: string) => void,
) {
  const [supported, setSupported] = useState(() => typeof Notification !== "undefined");
  const [{ enabled }, setPreference] = useState(() => ({ enabled: readPreference(PREFERENCE) === "1" }));
  const permission = supported ? Notification.permission : "unsupported";
  const on = enabled && permission === "granted";
  const disabled = permission === "unsupported" || permission === "denied";

  useEffect(() => {
    const sync = (e: StorageEvent) => {
      if (e.key === PREFERENCE) setPreference({ enabled: e.newValue === "1" });
    };
    window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, []);

  const toggle = async () => {
    const result = permission === "default" ? await Notification.requestPermission() : permission;
    const enabled = !on && result === "granted";
    savePreference(PREFERENCE, enabled ? "1" : "0");
    // Re-read permission even when a denial leaves the preference off.
    setPreference({ enabled });
  };

  devices.notifyRef.current = on ? (dev, { type, job_id, seq }, job) => {
    if (document.visibilityState === "visible" && document.hasFocus()) return;
    const heading = type === "job_waiting" ? "Waiting" : "Failed";
    const title = job ? distinctJobTitle(job) : `Job ${shortId(job_id)}`;
    let notification: Notification;
    try {
      notification = new Notification(`${heading}: ${title}`, {
        body: job ? `${job.group} · ${dev.name}` : dev.name,
        tag: `${dev.id}:${job_id}:${seq}`,
      });
    } catch {
      // Some browsers expose the API but cannot construct page notifications.
      setSupported(false);
      return;
    }
    notification.onclick = () => {
      window.focus();
      openJob(dev.id, job_id);
      notification.close();
    };
  } : null;

  return { status: disabled ? permission : on ? "on" : "off", on, disabled, toggle } as const;
}
