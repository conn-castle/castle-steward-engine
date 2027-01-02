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

type DeviceRow<T> = T & { _device: DeviceInfo };

/** One sorted list that pages take rows from. */
export interface PageSource<T> {
  device: DeviceInfo;
  fetchPage: (request: PageRequest) => Promise<ServerPage<T>>;
}

/** Where a later page starts in each source, leaving out any source an earlier page is missing. */
interface PageStart<T> {
  sources: (PageSource<T> & { offset: number; asOf: string; total: number })[];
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
    return (x < y) === descending ? 1 : -1;
  };

/** Messages for the devices whose request failed. */
export const loadErrors = (results: PromiseSettledResult<unknown>[], sources: { device: DeviceInfo }[]) =>
  results.flatMap((res, n) =>
    res.status === "rejected" ? [`Could not load jobs from ${sources[n].device.name}: ${errorText(res.reason)}`] : [],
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

function usePage(query: string) {
  const [requested, setRequested] = useState({ query, page: 0 });
  const goTo = (page: number) => setRequested({ query, page });
  if (requested.query !== query) goTo(0);
  return { page: requested.page, goTo };
}

/** Pages through rows that are already in memory. */
export function useLocalPages<T>(rows: T[], query: string): Pages<T> {
  const { page: requested, goTo } = usePage(query);
  // The list can shrink while a later page is open.
  const last = Math.max(0, Math.ceil(rows.length / PAGE_SIZE) - 1);
  const page = Math.min(requested, last);
  return {
    id: `${query}:${page}`,
    page,
    rows: rows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE),
    total: rows.length,
    hasMore: page < last,
    errors: [],
    loading: false,
    goTo,
  };
}

/**
 * Pages through one sorted list that several sources each hold part of. Each page records how many
 * rows it took from each source, which is where the next page starts, so pages open in sequence.
 * Later pages show the list as it was when the first one loaded.
 */
export function usePages<T>({
  sources,
  scope,
  query,
  version = "",
  compare,
}: {
  sources: PageSource<T>[];
  /** What the list covers. Changing it clears the rows, and `null` turns paging off. */
  scope: string | null;
  /** Search and sort order. Changing it returns to the first page. */
  query: object;
  /** Changing it reloads the first page if that is open. */
  version?: string;
  compare: (a: T, b: T) => number;
}): Pages<DeviceRow<T>> {
  const scopeKey = scope === null ? null : JSON.stringify([scope, sources.map((s) => s.device.id)]);
  const key = JSON.stringify([scopeKey, query]);
  const { page, goTo } = usePage(key);
  const id = `${key}:${page}`;
  const [loaded, setLoaded] = useState<(LoadedPage<DeviceRow<T>> & { scope: string }) | null>(null);
  const continuations = useRef<PageStart<T>[]>([]);
  const reloadKey = page === 0 ? version : "";

  // The keys describe the sources and ordering. Live updates replace device objects.
  useEffect(() => {
    if (scopeKey === null) return;
    const controller = new AbortController();
    const start = continuations.current[page - 1];
    // A source with no rows left is not asked again, so it cannot fail a page it has no part in.
    const done = start?.sources.filter((s) => s.offset >= s.total) ?? [];
    const active = start
      ? start.sources.filter((s) => s.offset < s.total)
      : sources.map((source) => ({ ...source, offset: 0, asOf: null }));
    void Promise.allSettled(
      active.map(({ fetchPage, offset, asOf }) =>
        fetchPage({ offset, asOf, limit: PAGE_SIZE, signal: controller.signal }),
      ),
    ).then((results) => {
      if (controller.signal.aborted) return;
      const errors = [...(start?.errors ?? []), ...loadErrors(results, active)];
      const queues = results.flatMap((result, i) => {
        if (result.status === "rejected") return [];
        const { total, asOf, rows } = result.value;
        return [{ source: { ...active[i], total, asOf }, rows: [...rows] }];
      });
      // Keep each source's own order, so the rows it has left are exactly those after its offset.
      const rows: DeviceRow<T>[] = [];
      while (rows.length < PAGE_SIZE) {
        const ready = queues.filter((q) => q.rows.length > 0);
        if (ready.length === 0) break;
        const first = ready.reduce((a, b) => (compare(b.rows[0], a.rows[0]) < 0 ? b : a));
        rows.push({ ...first.rows.shift()!, _device: first.source.device });
        first.source.offset++;
      }
      const next = [...done, ...queues.map((q) => q.source)];
      continuations.current.length = page;
      continuations.current.push({ sources: next, errors });
      setLoaded({
        id, scope: scopeKey, page, rows, errors,
        total: next.reduce((sum, s) => sum + s.total, 0),
        hasMore: next.some((s) => s.offset < s.total),
      });
    });
    return () => controller.abort();
  }, [scopeKey, id, page, reloadKey]);

  const shown =
    loaded?.scope === scopeKey ? loaded : { id, page, rows: [], total: 0, hasMore: false, errors: [] };
  return { ...shown, loading: scopeKey !== null && loaded?.id !== id, goTo };
}
