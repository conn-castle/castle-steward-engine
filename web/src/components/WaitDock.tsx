import { useId, useRef, useState } from "react";
import { api, safeHref } from "../api";
import { findWaitAgentLabel, formatAge, formatSessionLabel, waitStepLabel } from "../format";
import type {
  Answer,
  JobStatus,
  OpenReviewRequest,
  PendingWait,
  Question,
  ReplyRequest,
  RunEvent,
} from "../types";
import type { DeviceInfo, QuestionDraft, WaitDraft } from "../view-types";
import { Markdown } from "./Markdown";
import { ExtLinkIcon, RefItem, RefList } from "./Shared";

const EMPTY_QUESTION_DRAFT: QuestionDraft = { mode: null, choice: "", text: "" };

function getAnswerDraft(draft: WaitDraft, index: number): QuestionDraft {
  return draft.answers[index] ?? EMPTY_QUESTION_DRAFT;
}

function evaluateQuestion(
  q: Question,
  ans: QuestionDraft,
): { valid: boolean; error: string | null; answer: Answer | null } {
  const options = q.options ?? [];
  if (options.length === 0) {
    const text = ans.text.trim();
    if (!text) return { valid: false, error: "Reply text cannot be empty.", answer: null };
    return { valid: true, error: null, answer: { text } };
  }
  if (ans.mode === "other") {
    const text = ans.text.trim();
    if (!text) return { valid: false, error: "Please enter your answer.", answer: null };
    return { valid: true, error: null, answer: { text } };
  }
  if (ans.mode === "option") {
    const opt = options.find((o) => o.id === ans.choice);
    if (!opt) return { valid: false, error: "Please choose an option.", answer: null };
    const policy = opt.note ?? "optional";
    const note = ans.text.trim();
    if (policy === "required" && !note) {
      return { valid: false, error: "Selected option requires a note.", answer: null };
    }
    return {
      valid: true,
      error: null,
      answer: policy !== "none" && note ? { choice: opt.id, text: note } : { choice: opt.id },
    };
  }
  return { valid: false, error: "Please choose an option.", answer: null };
}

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
  job: JobStatus;
  events: RunEvent[];
  waits: PendingWait[];
  selectedWaitId: string | null;
  draft: WaitDraft;
  submittingWait: boolean;
  dockError: string;
  onSelectWait: (waitId: string) => void;
  onUpdateDraft: (waitId: string, patch: Partial<WaitDraft>) => void;
  onSetDockError: (msg: string) => void;
  onSubmitReply: (waitId: string, value: ReplyRequest["value"]) => Promise<void>;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const [openingReview, setOpeningReview] = useState(false);
  const [reviewLinks, setReviewLinks] = useState<
    Record<string, { primary?: string; alternate?: string }>
  >({});
  const [blockedLinks, setBlockedLinks] = useState<
    Record<string, { primary?: string; alternate?: string }>
  >({});
  const activeWaitKeyRef = useRef<string>("");
  const summaryInputId = useId();
  const questionsFormId = useId();

  if (waits.length === 0) {
    activeWaitKeyRef.current = "";
    return null;
  }
  const active = waits.find((w) => w.wait_id === selectedWaitId) || waits[0];
  const w = active.wait;
  const waitKey = `${device.id}:${job.job_id}:${active.wait_id}`;
  activeWaitKeyRef.current = waitKey;
  const openLinks = reviewLinks[waitKey];
  const primaryHref = openLinks?.primary ?? null;
  const alternateHref = openLinks?.alternate ?? null;
  const alternateDiff = w.type === "code_review" ? (w.alternate_diff ?? null) : null;
  const bothOpen = Boolean(alternateDiff && primaryHref && alternateHref);
  const blocked = blockedLinks[waitKey];
  const blockedEntries = [
    blocked?.primary
      ? {
          href: blocked.primary,
          label:
            alternateDiff && w.type === "code_review" && w.diff.label
              ? `Open ${w.diff.label}`
              : "Open active review",
        }
      : null,
    blocked?.alternate && alternateDiff
      ? {
          href: blocked.alternate,
          label: alternateDiff.label ? `Open ${alternateDiff.label}` : "Open alternate review",
        }
      : null,
  ].filter((item): item is { href: string; label: string } => item !== null);

  const stepLabel = waitStepLabel(active.node);
  const agentLabel = findWaitAgentLabel(events, active.wait_id);
  const sessionLabel = formatSessionLabel(active.session_name);
  const headingText = agentLabel ? `${agentLabel} · ${stepLabel}` : stepLabel;

  const evaluations =
    w.type === "questions"
      ? w.questions.map((q, idx) => evaluateQuestion(q, getAnswerDraft(draft, idx)))
      : [];
  const validCount = evaluations.filter((item) => item.valid).length;
  const topPrompt =
    w.type === "questions" ? (w.questions.length === 1 ? w.questions[0].prompt : null) : w.question;

  const updateQuestionDraft = (index: number, patch: Partial<QuestionDraft>) => {
    if (w.type !== "questions") return;
    const count = Math.max(draft.answers.length, w.questions.length);
    const next = Array.from({ length: count }, (_, i) =>
      i === index ? { ...getAnswerDraft(draft, i), ...patch } : getAnswerDraft(draft, i),
    );
    onUpdateDraft(active.wait_id, { answers: next });
  };

  const handleSubmitQuestions = (e: React.FormEvent) => {
    e.preventDefault();
    if (w.type !== "questions") return;
    const invalidIdx = evaluations.findIndex((item) => !item.valid);
    if (invalidIdx !== -1) {
      const msg = evaluations[invalidIdx].error || "Please complete all questions.";
      onSetDockError(w.questions.length > 1 ? `Question ${invalidIdx + 1}: ${msg}` : msg);
      return;
    }
    const answers = evaluations.map((item) => item.answer!) as [Answer, ...Answer[]];
    void onSubmitReply(active.wait_id, { type: "questions", answers });
  };

  const handleOpenReview = (alternate: boolean) => {
    const waitId = active.wait_id;
    const jobId = job.job_id;
    const slot = alternate ? "alternate" : "primary";
    setOpeningReview(true);
    onSetDockError("");
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    api<{ url?: string }>(
      "POST",
      `/api/jobs/${jobId}/waits/${encodeURIComponent(waitId)}/open-review`,
      { alternate } satisfies OpenReviewRequest,
      device.baseUrl,
    )
      .then((res) => {
        const href = safeHref(res.url);
        if (!href) throw new Error("Review launcher returned an invalid URL");
        if (popup && !popup.closed) {
          popup.location.href = href;
          setBlockedLinks((prev) => {
            const cur = prev[waitKey];
            if (!cur?.[slot]) return prev;
            const { [slot]: _, ...rest } = cur;
            return { ...prev, [waitKey]: rest };
          });
        } else {
          setBlockedLinks((prev) => ({ ...prev, [waitKey]: { ...prev[waitKey], [slot]: href } }));
        }
        setReviewLinks((prev) => ({ ...prev, [waitKey]: { ...prev[waitKey], [slot]: href } }));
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

  const handleQuickReview = (type: "code_review" | "html_review", approved: boolean) => {
    const summary = draft.summary.trim();
    if (!approved && !summary) {
      onSetDockError("Please provide a summary when requesting changes.");
      return;
    }
    void onSubmitReply(active.wait_id, {
      type,
      approved,
      comments: [],
      ...(summary ? { summary } : {}),
    });
  };

  const renderQuestionInput = (q: Question, idx: number, multi: boolean) => {
    const ans = getAnswerDraft(draft, idx);
    const options = q.options ?? [];
    const allowOther = q.allow_other !== false;
    const radioName = `${questionsFormId}-q-${idx}`;
    const inputId = `${questionsFormId}-input-${idx}`;
    const selectedOpt =
      ans.mode === "option" ? options.find((o) => o.id === ans.choice) : undefined;
    const notePolicy = selectedOpt ? (selectedOpt.note ?? "optional") : "none";

    const textField =
      options.length === 0
        ? {
            label: multi ? "Answer" : "Reply",
            rows: multi ? 2 : 3,
            placeholder: multi ? "Type your answer..." : "Type your reply...",
          }
        : ans.mode === "other" && allowOther
          ? { label: "Other (required)", rows: 2, placeholder: "Type your answer..." }
          : ans.mode === "option" && notePolicy !== "none"
            ? {
                label: notePolicy === "required" ? "Note (required)" : "Note (optional)",
                rows: 2,
                placeholder:
                  notePolicy === "required" ? "Required note..." : "Optional note...",
              }
            : null;

    return (
      <>
        {options.length > 0 && (
          <div className="opt-row" role="radiogroup" aria-label={q.prompt}>
            {options.map((o) => (
              <label key={o.id} className="opt-label">
                <input
                  type="radio"
                  name={radioName}
                  value={o.id}
                  checked={ans.mode === "option" && ans.choice === o.id}
                  onChange={() =>
                    updateQuestionDraft(idx, {
                      mode: "option",
                      choice: o.id,
                      ...(ans.mode === "other" ? { text: "" } : {}),
                    })
                  }
                />
                <span>
                  {o.label}
                  {o.note === "required" ? " (note required)" : ""}
                </span>
              </label>
            ))}
            {allowOther && (
              <label className="opt-label">
                <input
                  type="radio"
                  name={radioName}
                  value="__other__"
                  checked={ans.mode === "other"}
                  onChange={() =>
                    updateQuestionDraft(idx, { mode: "other", choice: "", text: "" })
                  }
                />
                <span>Other</span>
              </label>
            )}
          </div>
        )}
        {textField && (
          <div className="field-group">
            <label className="field-label" htmlFor={inputId}>
              {textField.label}
            </label>
            <textarea
              id={inputId}
              rows={textField.rows}
              placeholder={textField.placeholder}
              value={ans.text}
              onChange={(e) => updateQuestionDraft(idx, { text: e.target.value })}
            />
          </div>
        )}
      </>
    );
  };

  return (
    <section id="wait-dock" className="wait-dock" tabIndex={-1} aria-label="Reply to open wait">
      <div className="wait-dock-body">
        {waits.length > 1 && (
          <div className="wait-tabs">
            {waits.map((it, i) => (
              <button
                key={it.wait_id}
                type="button"
                className={`wait-tab ${it.wait_id === active.wait_id ? "active" : ""}`}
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
              <span className="wait-badge agent-ask">
                {w.type === "questions" && w.questions.length > 1
                  ? `${w.questions.length} Questions`
                  : "Question"}
              </span>
            ) : null}
            <span className="wait-step-label">{headingText}</span>
            {sessionLabel && <span className="tl-chip">{sessionLabel}</span>}
          </span>
          <span className="wait-age">{formatAge(active.opened_at)}</span>
        </div>

        {topPrompt && <Markdown text={topPrompt} className="wait-dock-prompt" />}
        {w.context && <Markdown text={w.context} className="wait-dock-ctx" />}
        {w.links && w.links.length > 0 && (
          <div className="wait-links">
            <RefList refs={w.links} job={job} onViewArtifact={onViewArtifact} />
          </div>
        )}

        {w.type === "questions" && w.questions.length === 1 && (
          <>
            {w.questions[0].context && (
              <Markdown text={w.questions[0].context} className="wait-dock-ctx" />
            )}
            {renderQuestionInput(w.questions[0], 0, false)}
          </>
        )}

        {w.type === "questions" && w.questions.length > 1 && (
          <div className="wait-questions">
            {w.questions.map((q, idx) => (
              <div key={idx} className="wait-question-block">
                <div className="wait-question-head">
                  <span className="wait-question-num">{idx + 1}.</span>
                  <Markdown text={q.prompt} className="wait-dock-prompt" />
                </div>
                {q.context && <Markdown text={q.context} className="wait-dock-ctx" />}
                {renderQuestionInput(q, idx, true)}
              </div>
            ))}
          </div>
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
              {alternateDiff && (
                <>
                  {" or "}
                  <RefItem refObj={alternateDiff} job={job} onViewArtifact={onViewArtifact} />
                </>
              )}
            </div>
            <div className="field-group">
              <label className="field-label" htmlFor={summaryInputId}>
                Review summary (optional for Quick Approve, required for Request Changes)
              </label>
              <textarea
                id={summaryInputId}
                rows={2}
                placeholder="Add a short summary, or open a review below for inline comments..."
                value={draft.summary}
                onChange={(e) => onUpdateDraft(active.wait_id, { summary: e.target.value })}
              />
            </div>
          </>
        )}
      </div>

      <div className="wait-dock-footer">
        {w.type === "questions" && (
          <form className="wait-form-col" onSubmit={handleSubmitQuestions}>
            <div className="compose-row">
              <button type="submit" className="primary" disabled={submittingWait}>
                {w.questions.length > 1 ? "Submit Answers" : "Send Reply"}
              </button>
              {w.questions.length > 1 && (
                <span className="wait-progress">
                  {validCount} of {w.questions.length} answered
                </span>
              )}
            </div>
          </form>
        )}

        {(w.type === "code_review" || w.type === "html_review") && (
          <div className="compose-row">
            <button
              type="button"
              className="primary ext-link"
              aria-pressed={primaryHref ? true : undefined}
              disabled={submittingWait || openingReview}
              onClick={() => handleOpenReview(false)}
            >
              <span>
                {w.type === "code_review"
                  ? w.diff.label
                    ? `Review ${w.diff.label}`
                    : "Open Code Review"
                  : "Open HTML Review"}
              </span>
              <ExtLinkIcon />
            </button>
            {alternateDiff && (
              <button
                type="button"
                className="secondary ext-link"
                aria-pressed={alternateHref ? true : undefined}
                disabled={submittingWait || openingReview}
                onClick={() => handleOpenReview(true)}
              >
                <span>
                  {alternateDiff.label ? `Review ${alternateDiff.label}` : "Review Alternate Diff"}
                </span>
                <ExtLinkIcon />
              </button>
            )}
            <button
              type="button"
              className="secondary"
              disabled={submittingWait}
              onClick={() => handleQuickReview(w.type, true)}
            >
              Quick Approve
            </button>
            <button
              type="button"
              className="secondary"
              disabled={submittingWait}
              onClick={() => handleQuickReview(w.type, false)}
            >
              Request Changes
            </button>
            {bothOpen && (
              <span className="review-both-hint">Both open — only the tab you submit is sent</span>
            )}
            {blockedEntries.length > 0 && (
              <span className="wait-links">
                {blockedEntries.map((item) => (
                  <a
                    key={item.label}
                    className="ext-link"
                    href={item.href}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <span>{item.label}</span>
                    <ExtLinkIcon />
                  </a>
                ))}
              </span>
            )}
          </div>
        )}

        <div className="dock-error" role="alert">
          {dockError}
        </div>
      </div>
    </section>
  );
}
