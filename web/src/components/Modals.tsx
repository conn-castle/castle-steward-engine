import { useEffect, useState } from "react";
import { fetchDiscoverPeers } from "../api";
import { jobTitle, shortId } from "../format";
import type { DeviceInfo, DiscoveredPeer, ModalState } from "../types";

export function ModalHost({
  modal,
  devices,
  modalError,
  submittingModal,
  onClose,
  onAddDevice,
  onRemoveDevice,
  onConfirmAbandon,
}: {
  modal: ModalState | null;
  devices: DeviceInfo[];
  modalError: string;
  submittingModal: boolean;
  onClose: () => void;
  onAddDevice: (name: string, url: string) => Promise<boolean>;
  onRemoveDevice: (deviceId: string) => Promise<void>;
  onConfirmAbandon: (deviceId: string, jobId: string) => Promise<void>;
}) {
  const [deviceName, setDeviceName] = useState("");
  const [deviceUrl, setDeviceUrl] = useState("");
  const [peers, setPeers] = useState<DiscoveredPeer[] | null>(null);

  const isManageDevices = modal?.kind === "manage_devices";
  const deviceIdsKey = devices.map((d) => d.id).join(",");

  useEffect(() => {
    if (!isManageDevices) {
      setPeers(null);
      setDeviceName("");
      setDeviceUrl("");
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

  const isOpen = modal !== null;
  const isWide = modal?.kind === "view_artifact";

  return (
    <div
      className={`modal-bg ${isOpen ? "open" : ""}`}
      id="modalBg"
      role="dialog"
      aria-modal="true"
      aria-hidden={!isOpen}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`modal ${isWide ? "wide" : ""}`} id="modalBody">
        {modal?.kind === "view_artifact" && (
          <>
            <h3>{modal.label || modal.name}</h3>
            <div className="file-modal-path">{modal.name}</div>
            <pre className="file-modal-body" id="fileModalBody">
              {modal.loading ? "Loading..." : modal.content}
            </pre>
            <div className="modal-foot">
              <button type="button" className="secondary" id="modalCancelBtn" onClick={onClose}>
                Close
              </button>
            </div>
          </>
        )}

        {modal?.kind === "abandon" && (
          <>
            <h3>Abandon job?</h3>
            <p>
              This requests terminal abandonment for <strong>{jobTitle(modal.job)}</strong> (
              {shortId(modal.job.job_id)}). Active turns will be cancelled and the job cannot be
              resumed.
            </p>
            <div className="dock-error" id="modalError" role="alert">
              {modalError}
            </div>
            <div className="modal-foot">
              <button type="button" className="secondary" id="modalCancelBtn" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="primary danger-fill"
                id="confirmAbandonBtn"
                disabled={submittingModal}
                onClick={() => void onConfirmAbandon(modal.deviceId, modal.job.job_id)}
              >
                Abandon Job
              </button>
            </div>
          </>
        )}

        {modal?.kind === "manage_devices" && (
          <>
            <h3>Manage Devices</h3>
            <p>
              Stream jobs directly from multiple <code>stew-engine serve</code> hosts over Tailscale
              HTTPS.
            </p>
            <div className="rail-section-title" style={{ padding: "0 0 6px" }}>
              Connected Devices
            </div>
            <div id="manageDevicesList" className="manage-dev-list">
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
                        data-remove-device={dev.id}
                        aria-label={`Remove ${dev.name}`}
                        onClick={() => void onRemoveDevice(dev.id)}
                      >
                        Remove
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
            <div id="discoverPeers" className="discover-list">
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
                      data-add-peer-name={p.name}
                      data-add-peer-url={p.url}
                      onClick={() =>
                        void onAddDevice(p.name, p.url).then((ok) => {
                          if (ok) {
                            setDeviceName("");
                            setDeviceUrl("");
                          }
                        })
                      }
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
              id="addDeviceForm"
              className="wait-form-col"
              onSubmit={(e) => {
                e.preventDefault();
                const name = deviceName.trim();
                const url = deviceUrl.trim();
                if (!name || !url) return;
                void onAddDevice(name, url).then((ok) => {
                  if (ok) {
                    setDeviceName("");
                    setDeviceUrl("");
                  }
                });
              }}
            >
              <input
                type="text"
                id="deviceNameInput"
                placeholder="Display name (e.g. MacBook)"
                autoComplete="off"
                required
                value={deviceName}
                onChange={(e) => setDeviceName(e.target.value)}
              />
              <input
                type="text"
                id="deviceUrlInput"
                placeholder="Origin URL (e.g. https://laptop.example.ts.net)"
                autoComplete="off"
                required
                value={deviceUrl}
                onChange={(e) => setDeviceUrl(e.target.value)}
              />
              <div className="dock-error" id="modalError" role="alert">
                {modalError}
              </div>
              <div className="modal-foot">
                <button type="button" className="secondary" id="modalCancelBtn" onClick={onClose}>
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
