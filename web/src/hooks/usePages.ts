import { useEffect, useRef, useState } from "react";
import { PAGE_SIZE, type PageRequest, type ServerPage } from "../api";
import { errorText } from "../format";
import type { DeviceInfo } from "../view-types";

interface LoadedPage<T> {
  /** Changes whenever different rows replace these, but not when the same page reloads. */
  id: string;
  scope: string | null;
  page: number;
  rows: { device: DeviceInfo; row: T }[];
  total: number;
  errors: string[];
}

export interface Pages<T> extends LoadedPage<T> {
  /** The requested page is not loaded yet, so `rows` can still show the previous one. */
  loading: boolean;
  goTo: (page: number) => void;
}

/** Order by `value`. Like the server, put rows without one last in either direction. */
export const compareBy =
  <T,>(value: (row: T) => number | null, descending: boolean) =>
  (a: T, b: T): number => {
    const [x, y] = [value(a), value(b)];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    return descending ? y - x : x - y;
  };

/** Messages for the devices whose request failed. */
export const loadErrors = (results: PromiseSettledResult<unknown>[], devices: DeviceInfo[]) =>
  results.flatMap((res, n) =>
    res.status === "rejected" ? [`Could not load jobs from ${devices[n].name}: ${errorText(res.reason)}`] : [],
  );

/** `value` once it has stopped changing briefly, so typing does not send a request per key. */
export function useDebounced<T>(value: T): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), 200);
    return () => window.clearTimeout(timer);
  }, [value]);
  return settled;
}

/**
 * Pages through one sorted list that several devices each serve part of. Each page records how many
 * rows it took from each device, which is where the next page starts, so pages open in sequence.
 */
export function usePages<T>({
  devices,
  scope,
  query,
  version = "",
  fetchPage,
  compare,
}: {
  devices: DeviceInfo[];
  /** What the list covers. Changing it clears the rows, and `null` turns paging off. */
  scope: string | null;
  /** Search and sort order. Changing it returns to the first page. */
  query: string;
  /** Changing it reloads the current page. */
  version?: string;
  fetchPage: (device: DeviceInfo, request: PageRequest) => Promise<ServerPage<T>>;
  compare: (a: T, b: T) => number;
}): Pages<T> {
  const scopeKey = scope === null ? null : JSON.stringify([scope, devices.map((d) => d.id)]);
  const listKey = `${scopeKey}:${query}`;
  const [requested, setRequested] = useState({ listKey, page: 0 });
  // Reset now, so returning to an earlier search or order starts at its first page again.
  if (requested.listKey !== listKey) setRequested({ listKey, page: 0 });
  const page = requested.listKey === listKey ? requested.page : 0;
  const id = `${listKey}:${page}`;
  const [loaded, setLoaded] = useState<LoadedPage<T> | null>(null);
  const startsRef = useRef<{ listKey: string; pages: Map<string, number>[] }>({ listKey, pages: [] });
  const latestRef = useRef({ devices, fetchPage, compare });
  latestRef.current = { devices, fetchPage, compare };

  useEffect(() => {
    if (scopeKey === null) return;
    if (startsRef.current.listKey !== listKey) startsRef.current = { listKey, pages: [] };
    const { pages } = startsRef.current;
    const start = pages[page] ?? new Map<string, number>();
    const controller = new AbortController();
    const { devices, fetchPage, compare } = latestRef.current;
    const offsetOf = (device: DeviceInfo) => start.get(device.id) ?? 0;
    void Promise.allSettled(
      devices.map((device) =>
        fetchPage(device, { offset: offsetOf(device), limit: PAGE_SIZE, signal: controller.signal }),
      ),
    ).then((results) => {
      if (controller.signal.aborted) return;
      const queues = results.flatMap((res, n) =>
        res.status === "fulfilled" ? [{ device: devices[n], rows: res.value.rows, taken: 0 }] : [],
      );
      const rows: LoadedPage<T>["rows"] = [];
      while (rows.length < PAGE_SIZE) {
        const ready = queues.filter((q) => q.taken < q.rows.length);
        if (ready.length === 0) break;
        const next = ready.reduce((a, b) => (compare(b.rows[b.taken], a.rows[a.taken]) < 0 ? b : a));
        rows.push({ device: next.device, row: next.rows[next.taken++] });
      }
      const taken = new Map(queues.map((q) => [q.device.id, q.taken]));
      pages[page + 1] = new Map(devices.map((d) => [d.id, offsetOf(d) + (taken.get(d.id) ?? 0)]));
      setLoaded({
        id,
        scope: scopeKey,
        page,
        rows,
        total: results.reduce((sum, r) => sum + (r.status === "fulfilled" ? r.value.total : 0), 0),
        errors: loadErrors(results, devices),
      });
    });
    return () => controller.abort();
  }, [scopeKey, listKey, id, page, version]);

  const shown =
    loaded?.scope === scopeKey ? loaded : { id, scope: scopeKey, page, rows: [], total: 0, errors: [] };
  return {
    ...shown,
    loading: scopeKey !== null && loaded?.id !== id,
    goTo: (next) => setRequested({ listKey, page: next }),
  };
}
