import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

function reloadAttemptKey(version: string): string {
  return `stew.reloadAttempt:${version}`;
}

export function useAutoReload(
  localHealth: { version: string; seq: number } | null,
  { deferAutoReload, reloadBlocked }: { deferAutoReload: boolean; reloadBlocked: boolean },
) {
  const [updateVersion, setUpdateVersion] = useState<string | null>(null);
  const loadedVersionRef = useRef<string | null>(null);

  // Layout effect: the update banner must not lag the health response by a frame.
  useLayoutEffect(() => {
    const version = localHealth?.version;
    if (!version) return;
    const firstVersion = loadedVersionRef.current === null;
    loadedVersionRef.current ??= version;
    let pendingVersion = version === loadedVersionRef.current ? null : version;
    try {
      const key = reloadAttemptKey(version);
      if (firstVersion) sessionStorage.removeItem(key);
      else if (pendingVersion && sessionStorage.getItem(key) !== null) pendingVersion = null;
    } catch {
      // Keep health refreshes working and offer manual reload when storage is blocked.
    }
    setUpdateVersion(pendingVersion);
  }, [localHealth]);

  const reloadForUpdate = useCallback(
    (automatic: boolean) => {
      if (!updateVersion || reloadBlocked) return;
      try {
        const key = reloadAttemptKey(updateVersion);
        if (sessionStorage.getItem(key) !== null) return;
        sessionStorage.setItem(key, "1");
      } catch {
        // Automatic reload needs a persistent loop guard.
        if (automatic) return;
      }
      setUpdateVersion(null);
      window.location.reload();
    },
    [reloadBlocked, updateVersion],
  );

  useEffect(() => {
    if (!deferAutoReload) reloadForUpdate(true);
  }, [deferAutoReload, reloadForUpdate]);

  return { updateVersion, reloadForUpdate };
}
