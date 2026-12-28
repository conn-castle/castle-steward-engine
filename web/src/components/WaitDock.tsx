import { useId, useLayoutEffect, useRef, useState } from "react";
import { openWaitReview, safeHref } from "../api";
import { findWaitAgentLabel, formatAge, formatSessionLabel, waitBadge, waitStepLabel } from "../format";
import type {
  Answer,
  JobStatus,
  PendingWait,
  Question,
  ReplyRequest,
} from "../types";
import type { RunEvent, DeviceInfo, QuestionDraft, WaitDraft } from "../view-types";
import { BreakableText, Markdown } from "./Markdown";
import { Modal } from "./Modals";
import { ExtLinkIcon, hasDecisionDetails, OptionContent, RefItem, RefList, WaitPill } from "./Shared";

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
  const [headerClipped, setHeaderClipped] = useState(false);
  const [confirmingWaitKey, setConfirmingWaitKey] = useState<string | null>(null);
  const cancelConfirmRef = useRef<HTMLButtonElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const subjectTextRef = useRef<HTMLSpanElement>(null);
  const metaRef = useRef<HTMLDivElement>(null);
  const activeWaitKeyRef = useRef<string>("");
  const summaryInputId = useId();
  const questionsFormId = useId();
  const confirmTitleId = useId();
  const activeForMeasure = waits.length > 0 ? waits.find((w) => w.wait_id === selectedWaitId) || waits[0] : null;
  const waitIdentity = activeForMeasure
    ? `${device.id}:${job.job_id}:${activeForMeasure.wait_id}`
    : "";
  const waitSubjectLabel = activeForMeasure?.wait.subject
    ? activeForMeasure.wait.subject.label || activeForMeasure.wait.subject.url
    : "";
  const waitMetaKey = (activeForMeasure?.wait.meta ?? []).join("\0");

  useLayoutEffect(() => {
    const body = bodyRef.current;
    if (!body) return;
    const measure = () => {
      const sub = subjectTextRef.current;
      const isSubClipped = Boolean(
        sub && sub.clientHeight > 0 && sub.scrollHeight > sub.clientHeight + 2,
      );
      let isMetaClipped = false;
      const metaEl = metaRef.current;
      if (metaEl) {
        for (const item of metaEl.querySelectorAll<HTMLElement>(".wait-meta-item")) {
          if (item.clientWidth > 0 && item.scrollWidth > item.clientWidth + 1) {
            isMetaClipped = true;
            break;
          }
        }
      }
      setHeaderClipped(isSubClipped || isMetaClipped);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(body);
    return () => ro.disconnect();
  }, [waitIdentity, waitSubjectLabel, waitMetaKey]);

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
  const alternateDiff = w.type !== "html_review" ? (w.alternate_diff ?? null) : null;
  const reviewVerb = w.type === "questions" ? "View" : "Review";
  const primaryLabel = w.type === "questions" ? w.diff?.label ?? "Diff"
    : w.type === "code_review" ? w.diff.label : null;
  const alternateLabel = alternateDiff?.label ?? "Alternate Diff";
  const bothOpen = Boolean(alternateDiff && primaryHref && alternateHref);
  const blocked = blockedLinks[waitKey];
  const blockedEntries = [
    blocked?.primary
      ? {
          href: blocked.primary,
          label: primaryLabel && (alternateDiff || w.type === "questions")
            ? `Open ${primaryLabel}` : "Open active review",
        }
      : null,
    blocked?.alternate && alternateDiff
      ? { href: blocked.alternate, label: `Open ${alternateLabel}` }
      : null,
  ].filter((item): item is { href: string; label: string } => item !== null);

  const stepLabel = waitStepLabel(active.node);
  const agentLabel = findWaitAgentLabel(events, active.wait_id);
  const sessionLabel = formatSessionLabel(active.session_name);
  const headingText = agentLabel ? `${agentLabel} · ${stepLabel}` : stepLabel;

  const badge = waitBadge(w, Boolean(active.session_name));
  const dockTone = badge?.tone ?? null;
  const subjectHref = w.subject ? safeHref(w.subject.url) : null;
  const subjectLabel = w.subject ? w.subject.label || w.subject.url : null;
  const stats = w.stats ?? [];
  const meta = w.meta ?? [];
  const details = w.details ?? [];
  const links = w.links ?? [];
  const hasStructuredHeader = Boolean(subjectHref || stats.length > 0 || meta.length > 0);
  const singleQuestionContext =
    w.type === "questions" && w.questions.length === 1
      ? [w.context, w.questions[0].context].filter(Boolean).join("\n\n") || null
      : null;

  const evaluations =
    w.type === "questions"
      ? w.questions.map((q, idx) => evaluateQuestion(q, getAnswerDraft(draft, idx)))
      : [];
  const validCount = evaluations.filter((item) => item.valid).length;
  const firstInvalidIdx = evaluations.findIndex((item) => !item.valid);
  const firstInvalidReason =
    firstInvalidIdx === -1
      ? null
      : w.type === "questions" && w.questions.length > 1
        ? `Q${firstInvalidIdx + 1}: ${evaluations[firstInvalidIdx].error}`
        : evaluations[firstInvalidIdx].error;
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

  const confirmations =
    w.type === "questions"
      ? w.questions.flatMap((q, idx) => {
          const choice = evaluations[idx].answer?.choice;
          return (q.options ?? []).filter((o) => o.id === choice && o.confirm);
        })
      : [];

  const submitAnswers = () => {
    setConfirmingWaitKey(null);
    const answers = evaluations.map((item) => item.answer!) as [Answer, ...Answer[]];
    void onSubmitReply(active.wait_id, { type: "questions", answers });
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
    if (confirmations.length > 0) setConfirmingWaitKey(waitKey);
    else submitAnswers();
  };

  const handleOpenReview = (alternate: boolean) => {
    const waitId = active.wait_id;
    const jobId = job.job_id;
    const slot = alternate ? "alternate" : "primary";
    setOpeningReview(true);
    onSetDockError("");
    const popup = window.open("", "_blank");
    if (popup) popup.opener = null;
    openWaitReview(device.baseUrl, jobId, waitId, alternate)
      .then((href) => {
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
          <div className={hasDecisionDetails(q) ? "opt-row decision-options" : "opt-row"} role="radiogroup" aria-label={q.prompt}>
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
                <OptionContent option={o} question={q} interactive />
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
              key={waitKey}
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

  const showStepLabel =
    !subjectHref &&
    (Boolean(agentLabel) || !badge || stepLabel.toLowerCase() !== badge.label.toLowerCase());
  const visibleSubjectLabel = subjectHref && subjectLabel ? subjectLabel : null;
  const showFullDetails = headerClipped && Boolean(visibleSubjectLabel || meta.length > 0);
  const hasMetaRow = meta.length > 0 || showFullDetails;
  const singleQuestion = w.type === "questions" && w.questions.length === 1 ? w.questions[0] : null;
  const topContext = singleQuestion ? singleQuestionContext : w.context || null;

  return (
    <section
      id="wait-dock"
      className={`wait-dock${dockTone ? ` tone-${dockTone}` : ""}`}
      tabIndex={-1}
      aria-label="Reply to open wait"
    >
      <div ref={bodyRef} className="wait-dock-body">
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
        <div
          className={`wait-dock-head${
            hasStructuredHeader
              ? ` has-structured${subjectHref ? "" : " no-line"}${hasMetaRow ? "" : " no-meta"}`
              : ""
          }`}
        >
          <span className="wait-dock-title">
            {badge && <WaitPill badge={badge} />}
            {showStepLabel && <span className="wait-step-label">{headingText}</span>}
            {sessionLabel && <span className="tl-chip">{sessionLabel}</span>}
          </span>
          {stats.length > 0 && (
            <div className="wait-stats">
              {stats.map((st, idx) => {
                const stTone = st.tone ?? "neutral";
                return (
                  <span key={idx} className={`wait-stat tone-${stTone}`}>
                    {stTone !== "neutral" && (
                      <span className={`wait-stat-dot tone-${stTone}`} aria-hidden="true" />
                    )}
                    {st.label}
                  </span>
                );
              })}
            </div>
          )}
          <span className="wait-age">{formatAge(active.opened_at)}</span>
          {subjectHref && subjectLabel && (
            <div className="wait-subject-row">
              <a
                className="wait-subject-link"
                href={subjectHref}
                target="_blank"
                rel="noopener noreferrer"
                title={subjectLabel}
              >
                <ExtLinkIcon />
                <span ref={subjectTextRef} className="wait-subject-text">
                  <BreakableText text={subjectLabel} />
                </span>
              </a>
            </div>
          )}
          {hasMetaRow && (
            <div ref={metaRef} className="wait-meta">
              {meta.map((item, idx) => (
                <span key={idx} className="wait-meta-group">
                  {idx > 0 && (
                    <span className="wait-sep-dot" aria-hidden="true">
                      ·
                    </span>
                  )}
                  <span className="wait-meta-item" title={item}>
                    {item}
                  </span>
                </span>
              ))}
              {showFullDetails && (
                <details key={waitIdentity} className="wait-details wait-full-details">
                  <summary>Full details</summary>
                  <ul className="wait-details-body wait-full-list">
                    {visibleSubjectLabel && <li>{visibleSubjectLabel}</li>}
                    {job.group && <li>Group: <code>{job.group}</code></li>}
                    {meta.map((item, idx) => (
                      <li key={idx}>
                        <code>{item}</code>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          )}
        </div>

        {topPrompt && <Markdown text={topPrompt} className="wait-dock-prompt" />}
        {topContext && <Markdown text={topContext} className="wait-dock-ctx" />}

        {(details.length > 0 || links.length > 0) && (
          <div className="wait-tools">
            {details.map((sec, idx) => (
              <details key={idx} className="wait-details">
                <summary>{sec.label}</summary>
                <Markdown text={sec.body} className="wait-details-body" />
              </details>
            ))}
            {links.length > 0 && (
              <div className="wait-links">
                <RefList refs={links} job={job} onViewArtifact={onViewArtifact} />
              </div>
            )}
          </div>
        )}

        {singleQuestion && renderQuestionInput(singleQuestion, 0, false)}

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
            <div className="wait-target-line">
              Target:{" "}
              <RefItem
                refObj={w.type === "code_review" ? w.diff : w.page}
                job={job}
                onViewArtifact={onViewArtifact}
              />
              {alternateDiff && (
                <>
                  {" · "}
                  <RefItem refObj={alternateDiff} job={job} onViewArtifact={onViewArtifact} />
                </>
              )}
            </div>
            <div className="field-group">
              <label className="field-label" htmlFor={summaryInputId}>
                Review summary (optional for Quick Approve, required for Request Changes)
              </label>
              <textarea
                key={waitKey}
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
              <button
                type="submit"
                className="primary"
                disabled={submittingWait || firstInvalidIdx !== -1}
                title={firstInvalidReason ?? undefined}
              >
                {w.questions.length > 1 ? "Submit Answers" : "Send Reply"}
              </button>
              {w.questions.length > 1 && (
                <span className="wait-progress">
                  {validCount} of {w.questions.length} answered
                </span>
              )}
              {firstInvalidReason && (
                <span className="wait-hint">{firstInvalidReason}</span>
              )}
            </div>
          </form>
        )}

        {(w.type !== "questions" || w.diff) && (
          <div className="compose-row review-actions">
            <button
              type="button"
              className={`${w.type === "questions" ? "secondary" : "primary"} ext-link`}
              aria-pressed={primaryHref ? true : undefined}
              disabled={submittingWait || openingReview}
              onClick={() => handleOpenReview(false)}
            >
              <span>
                {primaryLabel ? `${reviewVerb} ${primaryLabel}`
                  : w.type === "html_review" ? "Open HTML Review" : "Open Code Review"}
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
                <span>{reviewVerb} {alternateLabel}</span>
                <ExtLinkIcon />
              </button>
            )}
            {w.type !== "questions" && (
              <>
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
              </>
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

      {confirmingWaitKey === waitKey && confirmations.length > 0 && (
        <Modal
          titleId={confirmTitleId}
          initialFocus={cancelConfirmRef}
          onClose={() => setConfirmingWaitKey(null)}
        >
          <h3 id={confirmTitleId}>Confirm your reply</h3>
          {confirmations.map((o, idx) => (
            <div key={idx} className="modal-confirm">
              <strong>{o.label}</strong>
              <Markdown text={o.confirm!} />
            </div>
          ))}
          <div className="modal-foot">
            <button
              ref={cancelConfirmRef}
              type="button"
              className="secondary"
              onClick={() => setConfirmingWaitKey(null)}
            >
              Cancel
            </button>
            <button
              type="button"
              className="primary danger-fill"
              disabled={submittingWait}
              onClick={submitAnswers}
            >
              Confirm
            </button>
          </div>
        </Modal>
      )}
    </section>
  );
}
