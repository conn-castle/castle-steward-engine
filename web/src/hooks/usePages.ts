import { useEffect, useRef, useState } from "react";
import { PAGE_SIZE, type PageRequest, type ServerPage } from "../api";
import { errorText } from "../format";
import type { DeviceInfo } from "../view-types";

interface LoadedPage<T> {
  /** Changes whenever different rows replace these, but not when the same page reloads. */
  id: string;
  page: number;
  rows: T[];
  total: number;
  hasMore: boolean;
  errors: string[];
}

export interface Pages<T> extends LoadedPage<T> {
  /** The requested page is not loaded yet, so `rows` can still show the previous one. */
  loading: boolean;
  goTo: (page: number) => void;
}

export type DeviceRow<T> = { device: DeviceInfo; row: T };

/** Where a later page starts on each device, leaving out any device an earlier page is missing. */
interface PageStart {
  devices: Map<string, { offset: number; asOf: string }>;
  /** The number of `local` rows on earlier pages. */
  local: number;
  errors: string[];
}

/**
 * Order by `value`. Like the server, compare timestamps as text, which keeps their microseconds,
 * and put rows without a value last in either direction.
 */
export const compareBy =
  <T,>(value: (row: T) => number | string | null, descending: boolean) =>
  (a: T, b: T): number => {
    const [x, y] = [value(a), value(b)];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    if (x === y) return 0;
    return x < y === descending ? 1 : -1;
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

/** Pages through rows that are already in memory. Changing `query` returns to the first page. */
export function useLocalPages<T>(rows: T[], query: string): Pages<T> {
  const [requested, setRequested] = useState({ query, page: 0 });
  if (requested.query !== query) setRequested({ query, page: 0 });
  // The list can shrink while a later page is open.
  const last = Math.max(0, Math.ceil(rows.length / PAGE_SIZE) - 1);
  const page = requested.query === query ? Math.min(requested.page, last) : 0;
  return {
    id: `${query}:${page}`,
    page,
    rows: rows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE),
    total: rows.length,
    hasMore: page < last,
    errors: [],
    loading: false,
    goTo: (next) => setRequested({ query, page: next }),
  };
}

/**
 * Pages through one sorted list that several devices each serve part of. Each page records how many
 * rows it took from each device, which is where the next page starts, so pages open in sequence.
 * Later pages show the list as it was when the first one loaded.
 */
export function usePages<T>({
  devices,
  scope,
  query,
  version = "",
  local = [],
  fetchPage,
  compare,
}: {
  devices: DeviceInfo[];
  /** What the list covers. Changing it clears the rows, and `null` turns paging off. */
  scope: string | null;
  /** Search and sort order. Changing it returns to the first page. */
  query: string;
  /** Changing it reloads the first page if that is open. */
  version?: string;
  /** Rows already in memory to merge in, filtered and sorted for `query`. */
  local?: DeviceRow<T>[];
  fetchPage: (device: DeviceInfo, request: PageRequest) => Promise<ServerPage<T>>;
  compare: (a: T, b: T) => number;
}): Pages<DeviceRow<T>> {
  const scopeKey = scope === null ? null : JSON.stringify([scope, devices.map((d) => d.id)]);
  const listKey = `${scopeKey}:${query}`;
  const [requested, setRequested] = useState({ listKey, page: 0 });
  // Reset now, so returning to an earlier search or order starts at its first page again.
  if (requested.listKey !== listKey) setRequested({ listKey, page: 0 });
  const page = requested.listKey === listKey ? requested.page : 0;
  const id = `${listKey}:${page}`;
  const [loaded, setLoaded] = useState<(LoadedPage<DeviceRow<T>> & { scope: string }) | null>(null);
  const startsRef = useRef<{ listKey: string; pages: PageStart[] }>({ listKey, pages: [] });
  const reloadKey = page === 0 ? version : "";
  const latestRef = useRef({ devices, local, fetchPage, compare });
  latestRef.current = { devices, local, fetchPage, compare };

  useEffect(() => {
    if (scopeKey === null) return;
    if (startsRef.current.listKey !== listKey) startsRef.current = { listKey, pages: [] };
    const { pages } = startsRef.current;
    const start = page > 0 ? pages[page] : null;
    const controller = new AbortController();
    const { local, fetchPage, compare } = latestRef.current;
    const devices = latestRef.current.devices.filter((d) => !start || start.devices.has(d.id));
    const startOf = (device: DeviceInfo) => start?.devices.get(device.id) ?? { offset: 0, asOf: null };
    const localStart = start?.local ?? 0;
    void Promise.allSettled(
      devices.map((device) =>
        fetchPage(device, { ...startOf(device), limit: PAGE_SIZE, signal: controller.signal }),
      ),
    ).then((results) => {
      if (controller.signal.aborted) return;
      const served = results.flatMap((res, n) => {
        if (res.status === "rejected") return [];
        const device = devices[n];
        return [{ ...res.value, device, rows: res.value.rows.map((row) => ({ device, row })), taken: 0 }];
      });
      const held = { rows: local.slice(localStart, localStart + PAGE_SIZE), taken: 0 };
      const rows: DeviceRow<T>[] = [];
      while (rows.length < PAGE_SIZE) {
        const ready = [held, ...served].filter((q) => q.taken < q.rows.length);
        if (ready.length === 0) break;
        const next = ready.reduce((a, b) =>
          compare(b.rows[b.taken].row, a.rows[a.taken].row) < 0 ? b : a,
        );
        rows.push(next.rows[next.taken++]);
      }
      const errors = [...(start?.errors ?? []), ...loadErrors(results, devices)];
      const next = served.map(({ device, taken, asOf, total }) => (
        { id: device.id, offset: startOf(device).offset + taken, asOf, total }
      ));
      const nextLocal = localStart + held.taken;
      pages[page + 1] = { devices: new Map(next.map((d) => [d.id, d])), local: nextLocal, errors };
      setLoaded({
        id,
        scope: scopeKey,
        page,
        rows,
        total: next.reduce((sum, d) => sum + d.total, local.length),
        hasMore: nextLocal < local.length || next.some((d) => d.offset < d.total),
        errors,
      });
    });
    return () => controller.abort();
  }, [scopeKey, listKey, id, page, reloadKey]);

  const shown =
    loaded?.scope === scopeKey ? loaded : { id, page, rows: [], total: 0, hasMore: false, errors: [] };
  return {
    ...shown,
    loading: scopeKey !== null && loaded?.id !== id,
    goTo: (next) => setRequested({ listKey, page: next }),
  };
}
