import { useEffect, useReducer, useRef, useState } from "react";
import { fetchJobDetail } from "../api";
import { distinctJobTitle, shortId } from "../format";
import type { JobSummary } from "../types";
import { readPreference, type RunEvent, savePreference } from "../view-types";
import type { useDevices } from "./useDevices";

const PREFERENCE = "stew.notifications";
// A resumed stream replays missed events in a burst; only a job's last transition is still current.
const SETTLE_MS = 250;
const HEADINGS: Partial<Record<RunEvent["type"], string>> = {
  job_waiting: "Waiting",
  job_failed: "Failed",
};

export type NotificationStatus = "on" | "off" | "denied" | "unsupported";

export function useJobNotifications({
  devices,
  onOpenJob,
}: {
  devices: ReturnType<typeof useDevices>;
  onOpenJob: (deviceId: string, jobId: string) => void;
}) {
  const [enabled, setEnabled] = useState(() => readPreference(PREFERENCE) === "1");
  const [supported, setSupported] = useState(() => "Notification" in window);
  const [, refreshPermission] = useReducer((tick: number) => tick + 1, 0);
  const lastSeqRef = useRef(new Map<string, number>());
  const timersRef = useRef(new Map<string, number>());

  // Read on render: App re-renders on focus, so changes made in browser settings show up.
  const permission = supported ? Notification.permission : null;
  const status: NotificationStatus =
    permission === null
      ? "unsupported"
      : permission === "denied"
        ? "denied"
        : enabled && permission === "granted"
          ? "on"
          : "off";
  const latestRef = useRef({ status, onOpenJob });
  latestRef.current = { status, onOpenJob };

  const shouldNotify = () =>
    latestRef.current.status === "on" &&
    !(document.visibilityState === "visible" && document.hasFocus());

  const notify = async (deviceId: string, jobId: string, heading: string, tag: string) => {
    const dev = devices.getDevices().find((d) => d.id === deviceId);
    if (!dev || !shouldNotify()) return;
    let job: JobSummary | undefined = dev.jobs.find((j) => j.job_id === jobId);
    try {
      job ??= await fetchJobDetail(dev.baseUrl, jobId);
    } catch {
      // The alert matters more than its details, so show it with the job ID alone.
    }
    if (!shouldNotify()) return;
    let notification: Notification;
    try {
      notification = new Notification(
        `${heading}: ${job ? distinctJobTitle(job) : `Job ${shortId(jobId)}`}`,
        { body: job ? `${job.group} · ${dev.name}` : dev.name, tag },
      );
    } catch {
      // Android browsers expose the API but throw when a page constructs a notification.
      setSupported(false);
      return;
    }
    notification.onclick = () => {
      window.focus();
      latestRef.current.onOpenJob(deviceId, jobId);
      notification.close();
    };
  };

  devices.jobEventRef.current = (deviceId, ev) => {
    if (!ev.type.startsWith("job_") || ev.type === "job_warning") return;
    const key = `${deviceId}:${ev.job_id}`;
    if (ev.seq <= (lastSeqRef.current.get(key) ?? 0)) return;
    lastSeqRef.current.set(key, ev.seq);
    window.clearTimeout(timersRef.current.get(key));
    const heading = HEADINGS[ev.type];
    if (!heading) return;
    timersRef.current.set(
      key,
      window.setTimeout(() => void notify(deviceId, ev.job_id, heading, `${key}:${ev.seq}`), SETTLE_MS),
    );
  };

  useEffect(() => {
    const timers = timersRef.current;
    // Turning alerts off in one tab must silence the others.
    const onStorage = (e: StorageEvent) => {
      if (e.key === PREFERENCE) setEnabled(e.newValue === "1");
    };
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener("storage", onStorage);
      for (const timer of timers.values()) window.clearTimeout(timer);
    };
  }, []);

  const toggle = async () => {
    const next =
      status !== "on" &&
      (permission === "default" ? await Notification.requestPermission() : permission) === "granted";
    savePreference(PREFERENCE, next ? "1" : "0");
    setEnabled(next);
    refreshPermission();
  };

  return { status, toggle };
}
