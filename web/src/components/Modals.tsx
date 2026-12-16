import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import { fetchDiscoverPeers } from "../api";
import { jobTitle, shortId } from "../format";
import type { DiscoveredPeer } from "../types";
import type { DeviceInfo, ModalState } from "../view-types";
import { Markdown } from "./Markdown";

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function isMarkdownFilename(name: string): boolean {
  return /\.(md|markdown)$/i.test(name.trim());
}

export function ModalHost({
  modal,
  devices,
  modalError,
  submittingModal,
  updateBanner,
  onClose,
  onEditDevice,
  onAddDevice,
  onRemoveDevice,
  onConfirmAbandon,
  onConfirmFreshRetry,
}: {
  modal: ModalState | null;
  devices: DeviceInfo[];
  modalError: string;
  submittingModal: boolean;
  updateBanner: ReactNode;
  onClose: () => void;
  onEditDevice: (name: string, url: string) => void;
  onAddDevice: (name: string, url: string) => Promise<void>;
  onRemoveDevice: (deviceId: string) => Promise<void>;
  onConfirmAbandon: (deviceId: string, jobId: string) => Promise<void>;
  onConfirmFreshRetry: (deviceId: string, jobId: string) => Promise<void>;
}) {
  const [peers, setPeers] = useState<DiscoveredPeer[] | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const cancelBtnRef = useRef<HTMLButtonElement>(null);
  const deviceNameRef = useRef<HTMLInputElement>(null);
  const artifactBodyRef = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  const deviceNameId = useId();
  const deviceUrlId = useId();

  const isManageDevices = modal?.kind === "manage_devices";
  const modalKind = modal?.kind || null;
  const deviceIdsKey = devices.map((d) => d.id).join(",");

  useEffect(() => {
    if (!modalKind) return;
    const prev = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const dialog = dialogRef.current;
    if (dialog) {
      if ((modalKind === "abandon" || modalKind === "fresh_retry") && cancelBtnRef.current) {
        cancelBtnRef.current.focus();
      } else if (modalKind === "manage_devices" && deviceNameRef.current) {
        deviceNameRef.current.focus();
      } else if (modalKind === "view_artifact" && artifactBodyRef.current) {
        artifactBodyRef.current.focus();
      } else {
        const focusables = dialog.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
        if (focusables.length > 0) focusables[0].focus();
        else dialog.focus();
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Tab" || !dialogRef.current) return;
      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
      ).filter((el) => {
        if (el.hasAttribute("hidden") || el.closest("[hidden]")) return false;
        const style = window.getComputedStyle(el);
        return style.display !== "none" && style.visibility !== "hidden";
      });
      if (focusables.length === 0) {
        e.preventDefault();
        dialogRef.current.focus();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement;
      if (e.shiftKey) {
        if (active === first || !dialogRef.current.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else if (active === last || !dialogRef.current.contains(active)) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      if (prev && prev.isConnected) {
        prev.focus();
      }
      if (!prev || !prev.isConnected || document.activeElement !== prev) {
        const candidates: HTMLElement[] = [
          ...Array.from(
            document.querySelectorAll<HTMLElement>(".detail-actions button:not([disabled])"),
          ),
          ...Array.from(document.querySelectorAll<HTMLElement>(".live-pill")),
        ];
        for (const el of candidates) {
          el.focus();
          if (document.activeElement === el) break;
        }
      }
    };
  }, [modalKind]);

  useEffect(() => {
    if (!isManageDevices) {
      setPeers(null);
      return;
    }
    let cancelled = false;
    fetchDiscoverPeers()
      .then((list) => {
        if (!cancelled) setPeers(list);
      })
      .catch(() => {
        if (!cancelled) setPeers([]);
      });
    return () => {
      cancelled = true;
    };
  }, [isManageDevices, deviceIdsKey]);

  if (!modal) return null;
  const isWide = modal.kind === "view_artifact";

  return (
    <div
      className="modal-bg open"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className={`modal ${isWide ? "wide" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        {updateBanner}
        {modal.kind === "view_artifact" && (
          <>
            <h3 id={titleId}>{modal.label || modal.name}</h3>
            <div className="file-modal-path">{modal.name}</div>
            <div
              ref={artifactBodyRef}
              className={`file-modal-body ${!modal.loading && isMarkdownFilename(modal.name) ? "file-modal-markdown" : ""}`.trim()}
              role="region"
              aria-label="Artifact content"
              tabIndex={0}
            >
              {modal.loading ? (
                <pre className="file-modal-pre">Loading...</pre>
              ) : isMarkdownFilename(modal.name) ? (
                <Markdown text={modal.content} />
              ) : (
                <pre className="file-modal-pre">{modal.content}</pre>
              )}
            </div>
            <div className="modal-foot">
              <button type="button" className="secondary" onClick={onClose}>
                Close
              </button>
            </div>
          </>
        )}

        {modal.kind === "abandon" && (
          <>
            <h3 id={titleId}>Abandon job?</h3>
            <p>
              This requests terminal abandonment for <strong>{jobTitle(modal.job)}</strong> (
              {shortId(modal.job.job_id)}). Active turns will be cancelled and the job cannot be
              resumed.
            </p>
            <div className="dock-error" role="alert">
              {modalError}
            </div>
            <div className="modal-foot">
              <button ref={cancelBtnRef} type="button" className="secondary" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="primary danger-fill"
                disabled={submittingModal}
                onClick={() => void onConfirmAbandon(modal.deviceId, modal.job.job_id)}
              >
                Abandon Job
              </button>
            </div>
          </>
        )}

        {modal.kind === "fresh_retry" && (
          <>
            <h3 id={titleId}>Start a fresh session?</h3>
            <p>
              This discards the unconfirmed initial session handle for{" "}
              <strong>{jobTitle(modal.job)}</strong> ({shortId(modal.job.job_id)}) and retries the
              first turn once in a new session. Verify that no partial work ran during the failed
              attempt before continuing.
            </p>
            <div className="dock-error" role="alert">
              {modalError}
            </div>
            <div className="modal-foot">
              <button ref={cancelBtnRef} type="button" className="secondary" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="primary"
                disabled={submittingModal}
                onClick={() => void onConfirmFreshRetry(modal.deviceId, modal.job.job_id)}
              >
                Retry Fresh Session
              </button>
            </div>
          </>
        )}

        {modal.kind === "manage_devices" && (
          <>
            <h3 id={titleId}>Manage Devices</h3>
            <p>
              Stream jobs directly from multiple <code>stew-engine serve</code> hosts over Tailscale
              HTTPS.
            </p>
            <div className="rail-section-title" style={{ padding: "0 0 6px" }}>
              Connected Devices
            </div>
            <div className="manage-dev-list">
              {devices.map((dev) => {
                const dotClass =
                  dev.status === "live"
                    ? "live"
                    : dev.status === "offline"
                      ? "offline"
                      : "reconnecting";
                return (
                  <div key={dev.id} className="manage-dev-row">
                    <div className="manage-dev-info">
                      <span className="manage-dev-name">
                        <span className={`dev-dot ${dotClass}`} />
                        {dev.name}
                      </span>
                      <span className="manage-dev-url">
                        {dev.isLocal ? window.location.origin : dev.baseUrl} · {dev.status}
                      </span>
                    </div>
                    {dev.isLocal ? (
                      <span className="manage-dev-badge">This host</span>
                    ) : (
                      <button
                        type="button"
                        className="text-btn danger"
                        aria-label={`Remove ${dev.name}`}
                        disabled={submittingModal}
                        onClick={() => void onRemoveDevice(dev.id)}
                      >
                        Remove
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="discover-list">
              {peers === null ? (
                <span className="sys-note">Checking Tailscale peers...</span>
              ) : peers.length > 0 ? (
                <>
                  <div className="rail-section-title" style={{ padding: "0 0 4px" }}>
                    Tailscale Peers (1-tap add)
                  </div>
                  {peers.map((p) => (
                    <button
                      key={p.url}
                      type="button"
                      className="discover-btn"
                      disabled={submittingModal}
                      onClick={() => void onAddDevice(p.name, p.url)}
                    >
                      <span className="nav-label">
                        <span className={`dev-dot ${p.online ? "live" : "offline"}`} />
                        <strong>{p.name}</strong>
                      </span>
                      <span className="discover-url">{p.url}</span>
                    </button>
                  ))}
                </>
              ) : null}
            </div>
            <div className="rail-section-title" style={{ padding: "0 0 6px" }}>
              Add Device
            </div>
            <form
              className="wait-form-col"
              onSubmit={(e) => {
                e.preventDefault();
                const name = modal.name.trim();
                const url = modal.url.trim();
                if (!name || !url) return;
                void onAddDevice(name, url);
              }}
            >
              <div className="field-group">
                <label className="field-label" htmlFor={deviceNameId}>
                  Display name
                </label>
                <input
                  ref={deviceNameRef}
                  id={deviceNameId}
                  type="text"
                  placeholder="Display name (e.g. MacBook)"
                  autoComplete="off"
                  required
                  value={modal.name}
                  onChange={(e) => onEditDevice(e.target.value, modal.url)}
                />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor={deviceUrlId}>
                  Origin URL
                </label>
                <input
                  id={deviceUrlId}
                  type="text"
                  placeholder="Origin URL (e.g. https://laptop.example.ts.net)"
                  autoComplete="off"
                  required
                  value={modal.url}
                  onChange={(e) => onEditDevice(modal.name, e.target.value)}
                />
              </div>
              <div className="dock-error" role="alert">
                {modalError}
              </div>
              <div className="modal-foot">
                <button type="button" className="secondary" onClick={onClose}>
                  Done
                </button>
                <button type="submit" className="primary" disabled={submittingModal}>
                  Add Device
                </button>
              </div>
            </form>
          </>
        )}
      </div>
    </div>
  );
}
