import { useRef, useState } from "react";
import { api, safeHref } from "../api";
import { findWaitAgentLabel, formatAge, waitStepLabel } from "../format";
import type { DeviceInfo, JobDetail, PendingWait, RunEvent, WaitDraft } from "../types";
import { ExtLinkIcon, RefItem, RefList } from "./Shared";
import { Markdown } from "./Markdown";

export function WaitDock({
  device,
  job,
  events,
  waits,
  selectedWaitId,
  draft,
  submittingWait,
  dockError,
  onSelectWait,
  onUpdateDraft,
  onSetDockError,
  onSubmitReply,
  onViewArtifact,
}: {
  device: DeviceInfo;
  job: JobDetail;
  events: RunEvent[];
  waits: PendingWait[];
  selectedWaitId: string | null;
  draft: WaitDraft;
  submittingWait: boolean;
  dockError: string;
  onSelectWait: (waitId: string) => void;
  onUpdateDraft: (waitId: string, patch: Partial<WaitDraft>) => void;
  onSetDockError: (msg: string) => void;
  onSubmitReply: (waitId: string, value: Record<string, unknown>) => Promise<void>;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const [openingReview, setOpeningReview] = useState(false);
  const [reviewLinks, setReviewLinks] = useState<Record<string, string>>({});
  const activeWaitKeyRef = useRef<string>("");

  if (waits.length === 0) return null;
  const active = waits.find((w) => w.wait_id === selectedWaitId) || waits[0];
  const w = active.wait;
  const waitKey = `${device.id}:${job.job_id}:${active.wait_id}`;
  activeWaitKeyRef.current = waitKey;
  const activeReviewHref = reviewLinks[waitKey] || null;

  const stepLabel = waitStepLabel(active.node);
  const agentLabel = findWaitAgentLabel(events, active.wait_id);
  const headingText = agentLabel ? `${agentLabel} · ${stepLabel}` : stepLabel;

  const selectedChoice =
    w.type === "choice"
      ? w.options.some((o) => o.id === draft.choice)
        ? draft.choice
        : w.options[0]?.id || ""
      : "";
  const notePolicy =
    w.type === "choice"
      ? w.options.find((o) => o.id === selectedChoice)?.note || "none"
      : "none";

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (w.type === "text") {
      const text = draft.text.trim();
      if (!text) {
        onSetDockError("Reply text cannot be empty.");
        return;
      }
      void onSubmitReply(active.wait_id, { type: "text", text });
    } else if (w.type === "choice") {
      const opt = w.options.find((o) => o.id === selectedChoice);
      const note = draft.note.trim();
      if (!opt) {
        onSetDockError("Please choose an option.");
        return;
      }
      if (opt.note === "required" && !note) {
        onSetDockError("Selected option requires a note.");
        return;
      }
      void onSubmitReply(active.wait_id, {
        type: "choice",
        choice: selectedChoice,
        ...(opt.note !== "none" && note ? { note } : {}),
      });
    }
  };

  const handleOpenReview = () => {
    const waitId = active.wait_id;
    const jobId = job.job_id;
    setOpeningReview(true);
    onSetDockError("");
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    api<{ url?: string }>(
      "POST",
      `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`,
      undefined,
      device.baseUrl,
    )
      .then((res) => {
        const href = safeHref(res.url);
        if (!href) throw new Error("Review launcher returned an invalid URL");
        if (popup && !popup.closed) popup.location.href = href;
        setReviewLinks((prev) => ({ ...prev, [waitKey]: href }));
      })
      .catch((err: unknown) => {
        if (popup && !popup.closed) popup.close();
        if (activeWaitKeyRef.current === waitKey) {
          onSetDockError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        setOpeningReview(false);
      });
  };

  const handleQuickReview = (approved: boolean) => {
    const summary = draft.summary.trim();
    if (!approved && !summary) {
      onSetDockError("Please provide a summary when requesting changes.");
      return;
    }
    void onSubmitReply(active.wait_id, {
      type: w.type,
      approved,
      comments: [],
      ...(summary ? { summary } : {}),
    });
  };

  return (
    <div className="wait-dock">
      {waits.length > 1 && (
        <div className="wait-tabs">
          {waits.map((it, i) => (
            <button
              key={it.wait_id}
              type="button"
              className={`wait-tab ${it.wait_id === active.wait_id ? "active" : ""}`}
              data-wait-tab={it.wait_id}
              onClick={() => onSelectWait(it.wait_id)}
            >
              {i + 1}. {waitStepLabel(it.node)}
            </button>
          ))}
        </div>
      )}
      <div className="wait-dock-head">
        <span className="wait-dock-title">
          {w.is_escalation ? (
            <span className="wait-badge">Escalation</span>
          ) : agentLabel ? (
            <span className="wait-badge agent-ask">Question</span>
          ) : null}
          <span className="wait-step-label">{headingText}</span>
        </span>
        <span className="wait-age">{formatAge(active.opened_at)}</span>
      </div>
      <Markdown text={w.question} className="wait-dock-prompt" />
      {w.context && <Markdown text={w.context} className="wait-dock-ctx" />}
      {w.links && w.links.length > 0 && (
        <div className="wait-links">
          <RefList refs={w.links} job={job} onViewArtifact={onViewArtifact} />
        </div>
      )}

      {w.type === "text" && (
        <form
          className="compose-row"
          id="waitReplyForm"
          data-wait-id={active.wait_id}
          onSubmit={handleSubmit}
        >
          <input
            type="text"
            id="waitTextInput"
            placeholder="Type your reply..."
            value={draft.text}
            autoComplete="off"
            onChange={(e) => onUpdateDraft(active.wait_id, { text: e.target.value })}
          />
          <button type="submit" className="primary" disabled={submittingWait}>
            Send Reply
          </button>
        </form>
      )}

      {w.type === "choice" && (
        <form
          id="waitReplyForm"
          className="wait-form-col"
          data-wait-id={active.wait_id}
          onSubmit={handleSubmit}
        >
          <div className="opt-row">
            {w.options.map((o) => (
              <label key={o.id} className="opt-label">
                <input
                  type="radio"
                  name="waitChoice"
                  value={o.id}
                  checked={o.id === selectedChoice}
                  onChange={() => onUpdateDraft(active.wait_id, { choice: o.id })}
                />
                <span>
                  {o.label}
                  {o.note === "required"
                    ? " (note required)"
                    : o.note === "optional"
                      ? " (optional note)"
                      : ""}
                </span>
              </label>
            ))}
          </div>
          <div className="compose-row">
            {notePolicy !== "none" && (
              <input
                type="text"
                id="waitNoteInput"
                placeholder={notePolicy === "required" ? "Required note..." : "Optional note..."}
                value={draft.note}
                autoComplete="off"
                onChange={(e) => onUpdateDraft(active.wait_id, { note: e.target.value })}
              />
            )}
            <button type="submit" className="primary" disabled={submittingWait}>
              Submit Choice
            </button>
          </div>
        </form>
      )}

      {(w.type === "code_review" || w.type === "html_review") && (
        <>
          <div className="wait-dock-ctx">
            Target:{" "}
            <RefItem
              refObj={w.type === "code_review" ? w.diff : w.page}
              job={job}
              onViewArtifact={onViewArtifact}
            />
          </div>
          <form
            id="waitReplyForm"
            className="wait-form-col"
            data-wait-id={active.wait_id}
            onSubmit={(e) => e.preventDefault()}
          >
            <div className="compose-row">
              <button
                type="button"
                className="primary ext-link"
                data-open-review={active.wait_id}
                disabled={submittingWait || openingReview}
                onClick={handleOpenReview}
              >
                <span>{w.type === "code_review" ? "Open Code Review" : "Open HTML Review"}</span>
                <ExtLinkIcon />
              </button>
              <button
                type="button"
                className="secondary"
                data-review-approve="true"
                disabled={submittingWait}
                onClick={() => handleQuickReview(true)}
              >
                Quick Approve
              </button>
              <button
                type="button"
                className="secondary"
                data-review-approve="false"
                disabled={submittingWait}
                onClick={() => handleQuickReview(false)}
              >
                Request Changes
              </button>
              <span className="wait-links" id="openReviewLink">
                {activeReviewHref && (
                  <a
                    className="ext-link"
                    href={activeReviewHref}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <span>Open active review</span>
                    <ExtLinkIcon />
                  </a>
                )}
              </span>
            </div>
            <textarea
              id="waitSummaryInput"
              rows={2}
              placeholder="Optional summary for quick approve/request changes, or click Open Review above for inline comments..."
              value={draft.summary}
              onChange={(e) => onUpdateDraft(active.wait_id, { summary: e.target.value })}
            />
          </form>
        </>
      )}

      <div className="dock-error" id="dockError" role="alert">
        {dockError}
      </div>
    </div>
  );
}
