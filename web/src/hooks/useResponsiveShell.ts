import { useEffect, useLayoutEffect, useReducer, useRef, useState } from "react";
import {
  type ColorMode,
  readPreference,
  savePreference,
  type ThemeFamily,
} from "../view-types";

function queryNarrowViewport(): boolean {
  return typeof window.matchMedia === "function"
    ? window.matchMedia("(max-width: 1180px)").matches
    : window.innerWidth <= 1180;
}

export function useResponsiveShell({
  modalOpen,
  onEscape,
  onVisible,
}: {
  modalOpen: boolean;
  onEscape: () => void;
  onVisible: () => void;
}) {
  const [family, setFamily] = useState<ThemeFamily>(() =>
    readPreference("stew.family") === "classic" ? "classic" : "swiss",
  );
  const [mode, setMode] = useState<ColorMode>(() =>
    readPreference("stew.mode") === "dark" ? "dark" : "light",
  );
  const [railOpen, setRailOpen] = useState(false);
  const [isNarrowViewport, setIsNarrowViewport] = useState<boolean>(queryNarrowViewport);
  const [railPinned, setRailPinned] = useState(() => readPreference("stew.railPinned") !== "0");
  const [showMobileDetail, setShowMobileDetail] = useState(false);
  const [statsOpen, setStatsOpen] = useState(false);
  // formatAge reads the current time on render, even when no job events arrive.
  const [, refreshAges] = useReducer((tick: number) => tick + 1, 0);

  const menuBtnRef = useRef<HTMLButtonElement>(null);
  const shellRef = useRef<HTMLDivElement>(null);
  const wasRailOpenRef = useRef(false);
  const callbacksRef = useRef({ onEscape, onVisible });
  callbacksRef.current = { onEscape, onVisible };

  useLayoutEffect(() => {
    document.documentElement.dataset.family = family;
    document.documentElement.dataset.mode = mode;
    savePreference("stew.family", family);
    savePreference("stew.mode", mode);
  }, [family, mode]);

  useEffect(() => {
    savePreference("stew.railPinned", railPinned ? "1" : "0");
  }, [railPinned]);

  useEffect(() => {
    if (typeof window.matchMedia === "function") {
      const mq = window.matchMedia("(max-width: 1180px)");
      const onChange = (e: MediaQueryListEvent) => {
        setIsNarrowViewport(e.matches);
        if (!e.matches) setRailOpen(false);
      };
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    const onResize = () => {
      const narrow = window.innerWidth <= 1180;
      setIsNarrowViewport(narrow);
      if (!narrow) setRailOpen(false);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const overlayOpen = modalOpen || (railOpen && isNarrowViewport);
  useLayoutEffect(() => {
    if (!overlayOpen) return;
    const docEl = document.documentElement;
    const scrollY = window.scrollY || docEl.scrollTop;
    docEl.dataset.scrollLocked = "1";
    docEl.style.setProperty("--locked-scroll-y", `${scrollY}px`);
    return () => {
      delete docEl.dataset.scrollLocked;
      docEl.style.removeProperty("--locked-scroll-y");
      if (scrollY > 0 && document.querySelector(".shell.show-detail .detail-scroll")) {
        window.scrollTo(0, scrollY);
      }
    };
  }, [overlayOpen]);

  useEffect(() => {
    const shell = shellRef.current;
    if (!shell) return;
    const backgroundPanes = shell.querySelectorAll<HTMLElement>(
      "section.list-pane, section.detail-pane",
    );
    const activeDrawer = railOpen && isNarrowViewport;
    for (const pane of backgroundPanes) {
      pane.inert = activeDrawer;
    }
    if (activeDrawer) {
      const rail = shell.querySelector<HTMLElement>("#nav-rail");
      const firstFocusable = rail?.querySelector<HTMLElement>(
        'button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
      );
      firstFocusable?.focus();
    } else if (wasRailOpenRef.current) {
      const rail = shell.querySelector<HTMLElement>("#nav-rail");
      if (
        !document.activeElement ||
        document.activeElement === document.body ||
        rail?.contains(document.activeElement)
      ) {
        menuBtnRef.current?.focus();
      }
    }
    wasRailOpenRef.current = activeDrawer;
    return () => {
      for (const pane of backgroundPanes) {
        pane.inert = false;
      }
    };
  }, [railOpen, isNarrowViewport, statsOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setRailOpen(false);
        callbacksRef.current.onEscape();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      refreshAges();
      callbacksRef.current.onVisible();
    };
    const timer = window.setInterval(() => {
      if (!document.hidden) refreshAges();
    }, 30_000);
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("focus", refreshAges);
    window.addEventListener("pageshow", refreshAges);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("focus", refreshAges);
      window.removeEventListener("pageshow", refreshAges);
    };
  }, []);

  const toggleNav = () => {
    if (isNarrowViewport) {
      setRailOpen((v) => !v);
    } else {
      setRailPinned((v) => !v);
      setRailOpen(false);
    }
  };

  const navToggleLabel = isNarrowViewport
    ? railOpen
      ? "Close navigation"
      : "Open navigation"
    : railPinned
      ? "Hide sidebar"
      : "Show sidebar";

  return {
    family,
    mode,
    setFamily,
    setMode,
    railOpen,
    setRailOpen,
    railPinned,
    isNarrowViewport,
    showMobileDetail,
    setShowMobileDetail,
    statsOpen,
    setStatsOpen,
    toggleNav,
    navToggleLabel,
    menuBtnRef,
    shellRef,
  };
}
