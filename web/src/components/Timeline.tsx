import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { safeHref } from "../api";
import {
  buildTimelineItems,
  formatAgentModel,
  formatClock,
  formatCodeCommentLocation,
  formatDuration,
  formatOutcomeLabel,
  formatSessionLabel,
  formatTurnCost,
  formatTurnTokens,
  getReplyableWaits,
  humanizeNode,
  type TimelineItem,
  type TimelineStepGroupItem,
  waitStepLabel,
} from "../format";
import type {
  Answer,
  CodeComment,
  HtmlComment,
  JobStatus,
  JobWarningEvent,
  NodeSummary,
  Question,
  RunEvent,
  Wait,
} from "../types";
import { Markdown } from "./Markdown";
import { ExtLinkIcon, RefItem, RefList, WarnIcon } from "./Shared";

const STEP_ICONS: Record<string, string> = {
  done: "\u2713",
  running: "\u25CF",
  failed: "\u2715",
  cancelled: "\u25CB",
};

const TURN_ICONS: Record<string, string> = {
  done: "\u2713",
  running: "\u25CF",
  warn: "\u26A0",
  failed: "\u2715",
  cancelled: "\u25CB",
};

export function WarningsPanel({
  warnings,
  open,
  onToggle,
}: {
  warnings: JobWarningEvent[];
  open: boolean;
  onToggle: () => void;
}) {
  if (!warnings.length) return null;
  const groups = new Map<string, JobWarningEvent[]>();
  if (open) {
    for (const warning of warnings) {
      const key = JSON.stringify([warning.code, warning.provider ?? "", warning.message]);
      const group = groups.get(key);
      if (group) group.push(warning);
      else groups.set(key, [warning]);
    }
  }
  return (
    <div className="warnings-panel">
      <button
        type="button"
        className="warnings-head"
        aria-expanded={open}
        onClick={onToggle}
      >
        <span className="warnings-head-title">
          <WarnIcon /> {warnings.length} warning{warnings.length === 1 ? "" : "s"} (non-fatal)
        </span>
        <span>{open ? "Hide" : "Show"}</span>
      </button>
      {open && (
        <div className="warnings-list">
          {Array.from(groups, ([key, group]) => (
            <WarningRow key={key} warnings={group} />
          ))}
        </div>
      )}
    </div>
  );
}

function WarningRow({ warnings }: { warnings: JobWarningEvent[] }) {
  const first = warnings[0];
  const repeated = warnings.length > 1;
  const firstClock = formatClock(first.ts);
  const lastClock = repeated ? formatClock(warnings[warnings.length - 1].ts) : firstClock;
  const body = (
    <>
      <span className="tl-icon warn"><WarnIcon /></span>
      <span className="warning-item-body">
        <span>{first.message}</span>
        <span className="warning-item-meta">
          {first.provider && <span className="tl-chip warn">{first.provider}</span>}
          {!repeated && first.node && <span className="tl-chip">{humanizeNode(first.node)}</span>}
          <span className="tl-chip">{first.code}</span>
          {repeated && <span className="tl-chip round">×{warnings.length}</span>}
          <span className="tl-time">
            {firstClock === lastClock ? firstClock : `${firstClock} – ${lastClock}`}
          </span>
        </span>
      </span>
    </>
  );
  if (!repeated) return <div className="warning-item">{body}</div>;
  return (
    <details className="warning-group">
      <summary className="warning-item">
        {body}
        <span className="tl-group-caret" aria-hidden="true" />
      </summary>
      <ul className="warning-occurrences">
        {warnings.map((warning) => (
          <li key={warning.seq} className="warning-item-meta">
            {warning.node && <span className="tl-chip">{humanizeNode(warning.node)}</span>}
            <time className="tl-time" dateTime={warning.ts} title={warning.ts}>
              {formatClock(warning.ts)}
            </time>
          </li>
        ))}
      </ul>
    </details>
  );
}

function ReviewReplyComments({
  comments,
  kind,
}: {
  comments: CodeComment[] | HtmlComment[];
  kind: "code_review" | "html_review";
}) {
  if (comments.length === 0) return null;
  const list = (
    <div className="reply-comments">
      {comments.map((comment, idx) => {
        if (kind === "code_review") {
          const c = comment as CodeComment;
          const quote = c.selected_text?.trim();
          return (
            <div key={idx} className="reply-comment">
              <div className="reply-comment-head">
                <span className="reply-comment-loc">{formatCodeCommentLocation(c)}</span>
              </div>
              {quote && <pre className="reply-comment-quote">{quote}</pre>}
              <Markdown text={c.body} className="reply-comment-body" />
            </div>
          );
        }
        const c = comment as HtmlComment;
        const urlHref = c.page_url ? safeHref(c.page_url) : null;
        const quote = c.selected_text?.trim();
        const hasAnchors = Boolean(
          c.selector?.trim() || c.page_url?.trim() || (c.iframe_path && c.iframe_path.length > 0),
        );
        return (
          <div key={idx} className="reply-comment">
            {hasAnchors && (
              <div className="reply-comment-head">
                {c.selector?.trim() && <span className="reply-comment-loc">{c.selector.trim()}</span>}
                {c.page_url?.trim() &&
                  (urlHref ? (
                    <a
                      className="reply-comment-loc ext-link"
                      href={urlHref}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span>{c.page_url.trim()}</span>
                      <ExtLinkIcon />
                    </a>
                  ) : (
                    <span className="reply-comment-loc">{c.page_url.trim()}</span>
                  ))}
                {c.iframe_path && c.iframe_path.length > 0 && (
                  <span className="reply-comment-loc">iframe: {c.iframe_path.join(" > ")}</span>
                )}
              </div>
            )}
            {quote && <pre className="reply-comment-quote">{quote}</pre>}
            <Markdown text={c.body} className="reply-comment-body" />
          </div>
        );
      })}
    </div>
  );
  if (comments.length <= 3) return list;
  return (
    <details className="reply-comments-details">
      <summary className="reply-comments-summary">
        <span className="tl-group-caret" aria-hidden="true" />
        <span>Show {comments.length} comments</span>
      </summary>
      {list}
    </details>
  );
}

/** Renders what a node recorded on its completion event: headline and links, then a body. */
function NodeSummaryView({
  summary,
  job,
  onViewArtifact,
}: {
  summary: NodeSummary | null;
  job: JobStatus | null;
  onViewArtifact: (name: string, label: string) => void;
}) {
  if (!summary) return null;
  const { body, details } = summary;
  return (
    <>
      {summary.summary && <Markdown text={summary.summary} className="tl-inline-md" />}
      <RefList refs={summary.links} job={job} onViewArtifact={onViewArtifact} />
      {(body || details) && (
        <div className="tl-node-body">
          {body && <Markdown text={body} className="tl-node-text" />}
          {details && (
            <details className="tl-details">
              <summary className="tl-details-summary">
                <span className="tl-group-caret" aria-hidden="true" />
                <span>{details.label}</span>
              </summary>
              <Markdown text={details.body} className="tl-details-body" />
            </details>
          )}
        </div>
      )}
    </>
  );
}

function StepGroupRow({
  item,
  job,
  onViewArtifact,
}: {
  item: TimelineStepGroupItem;
  job: JobStatus | null;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const dur = item.endedAt ? formatDuration(item.startedAt, item.endedAt) : "";
  return (
    <div className="tl-step-group">
      <button
        type="button"
        className="tl-step done tl-step-group-toggle"
        aria-expanded={open}
        title={`${item.node} (${item.steps.length} consecutive steps)`}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="tl-icon">{STEP_ICONS.done}</span>
        <span className="tl-group-caret" aria-hidden="true">
          {open ? "\u25BE" : "\u25B8"}
        </span>
        <span className="tl-step-name">{humanizeNode(item.node)}</span>
        <span className="tl-chip round">
          {"\u00D7"}
          {item.steps.length}
        </span>
        <span className="tl-spacer" />
        {dur && <span className="tl-dur">{dur}</span>}
        <span className="tl-time">{formatClock(item.startedAt)}</span>
      </button>
      {open && (
        <div className="tl-step-group-items">
          {item.steps.map((step) => (
            <TimelineRow key={step.key} item={step} job={job} onViewArtifact={onViewArtifact} />
          ))}
        </div>
      )}
    </div>
  );
}

function renderAnswerContent(ans: Answer, question?: Question) {
  if (ans.choice) {
    const label = question?.options?.find((o) => o.id === ans.choice)?.label ?? ans.choice;
    return (
      <>
        <strong>{label}</strong>
        {ans.text && <Markdown text={ans.text} className="bubble-detail" />}
      </>
    );
  }
  const isOther = Boolean(question?.options && question.options.length > 0);
  return (
    <>
      {isOther && <span className="bubble-other-tag">Other</span>}
      {ans.text && <Markdown text={ans.text} />}
    </>
  );
}

function TimelineRow({
  item,
  job,
  waitById,
  onViewArtifact,
}: {
  item: TimelineItem;
  job: JobStatus | null;
  waitById?: ReadonlyMap<string, Wait>;
  onViewArtifact: (name: string, label: string) => void;
}) {
  if (item.kind === "step-group") {
    return <StepGroupRow item={item} job={job} onViewArtifact={onViewArtifact} />;
  }

  if (item.kind === "step") {
    const tone =
      item.status === "completed"
        ? "done"
        : item.status === "failed"
          ? "failed"
          : item.status === "interrupted"
            ? "cancelled"
            : "running";
    const dur = item.endedAt ? formatDuration(item.startedAt, item.endedAt) : "running";
    const statusLabel =
      item.status === "failed" ? "failed" : item.status === "interrupted" ? "stopped" : dur;
    return (
      <div className={`tl-step ${tone}`} title={item.node}>
        <span className="tl-icon">{STEP_ICONS[tone]}</span>
        <span className="tl-step-name">{humanizeNode(item.node)}</span>
        {item.nodeTotal > 1 && <span className="tl-chip round">Round {item.round}</span>}
        <NodeSummaryView summary={item.summary} job={job} onViewArtifact={onViewArtifact} />
        <span className="tl-step-right">
          {statusLabel && <span className="tl-dur">{statusLabel}</span>}
          <span className="tl-time">{formatClock(item.startedAt)}</span>
        </span>
      </div>
    );
  }

  if (item.kind === "turn") {
    const tone =
      item.status === "failed"
        ? "failed"
        : item.status === "cancelled"
          ? "cancelled"
          : item.status === "running"
            ? "running"
            : item.outcome === "missing" || item.outcome === "invalid"
              ? "warn"
              : "done";
    const dur = item.endedAt ? formatDuration(item.startedAt, item.endedAt) : "running\u2026";
    const outcomeText = formatOutcomeLabel(item.status, item.outcome, item.errorKind);
    const showErr = Boolean(item.error && item.status !== "cancelled");
    const costInfo = formatTurnCost(item.usage);
    const tokenInfo = formatTurnTokens(item.usage);
    const usageDetails = tokenInfo && [
      costInfo?.title ?? "Cost unavailable",
      tokenInfo.label,
      tokenInfo.title,
    ].join("\n");
    return (
      <div className={`tl-card ${tone}`} title={item.node}>
        <div className="tl-card-head">
          <div className="tl-card-title">
            <span className={`tl-icon ${tone}`}>
              {tone === "warn" ? <WarnIcon /> : TURN_ICONS[tone]}
            </span>
            <strong>{humanizeNode(item.node)}</strong>
            {item.nodeTotal > 1 && <span className="tl-chip round">Round {item.round}</span>}
            {item.isFollowUp && <span className="tl-chip">Follow-up</span>}
            {item.attempt > 1 && <span className="tl-chip warn">Retry #{item.attempt}</span>}
          </div>
          <div className="tl-card-right">
            <span className="tl-dur">{dur}</span>
            <span className="tl-time">{formatClock(item.startedAt)}</span>
          </div>
        </div>
        <div className="tl-card-meta">
          {item.sessionName && (
            <span className="tl-chip">{formatSessionLabel(item.sessionName)}</span>
          )}
          <span className="tl-chip model">{formatAgentModel(item.agent)}</span>
          <span className={`tl-chip outcome ${tone}`}>{outcomeText}</span>
          {usageDetails && (
            <details className="tl-details">
              <summary className="tl-chip cost" title={usageDetails}>
                {costInfo?.label ?? "Tokens"}
                <span className="tl-group-caret" aria-hidden="true" />
              </summary>
              <div className="tl-details-body usage-details">{usageDetails}</div>
            </details>
          )}
          <NodeSummaryView summary={item.summary} job={job} onViewArtifact={onViewArtifact} />
        </div>
        {showErr && (
          <div className={`tl-err ${tone === "warn" ? "warn" : ""}`}>
            {item.errorKind && (
              <>
                <strong>{item.errorKind.replaceAll("_", " ")}:</strong>{" "}
              </>
            )}
            {item.error}
          </div>
        )}
      </div>
    );
  }

  const ev = item.ev;
  const time = formatClock(ev.ts);

  switch (ev.type) {
    case "job_created":
      return (
        <div className="sys-note">
          Job created · {ev.workflow} · {ev.group} · {time}
        </div>
      );
    case "job_warning":
      return (
        <div className="tl-warn-row">
          <span className="tl-icon warn">
            <WarnIcon />
          </span>
          <span className="tl-warn-msg">{ev.message}</span>
          {ev.provider && <span className="tl-chip warn">{ev.provider}</span>}
          <span className="tl-time">{time}</span>
        </div>
      );
    case "job_failed": {
      const meta = [ev.error_kind?.replaceAll("_", " "), ev.provider].filter(Boolean) as string[];
      const sameAsBanner = Boolean(job?.last_error && ev.error && job.last_error.trim() === ev.error.trim());
      return (
        <div className="error-banner" style={{ margin: 0 }}>
          <div className={`tl-fail-head ${sameAsBanner ? "compact" : ""}`.trim()}>
            <strong>Job failed</strong>
            {meta.map((m, idx) => (
              <span key={idx} className="tl-chip danger">
                {m}
              </span>
            ))}
            <span className="tl-spacer" />
            <span className="tl-time">{time}</span>
          </div>
          {!sameAsBanner && <div className="tl-fail-body">{ev.error}</div>}
        </div>
      );
    }
    case "job_started":
    case "job_queued":
    case "job_waiting":
    case "job_pausing":
    case "job_paused":
    case "job_resumed":
    case "job_abandon_requested":
    case "job_abandoned":
    case "job_completed":
      return (
        <div className="stage-line">
          {ev.type.replaceAll("_", " ")} · {time}
        </div>
      );
    case "wait_withdrawn":
      return (
        <div className="sys-note">
          Wait withdrawn on {waitStepLabel(ev.node)} · {time}
        </div>
      );
    case "wait_opened":
    case "agent_wait_opened": {
      const w = ev.wait;
      const stepName = waitStepLabel(ev.node);
      const nodeLabel = stepName + (item.nodeTotal > 1 ? ` · Round ${item.round}` : "");
      const who =
        ev.type === "agent_wait_opened"
          ? `${nodeLabel} · ${formatAgentModel(ev.agent)}`
          : nodeLabel;
      const targetRef =
        w.type === "code_review" ? w.diff : w.type === "html_review" ? w.page : null;
      const alternateRef = w.type === "code_review" ? (w.alternate_diff ?? null) : null;
      const subjectHref = w.subject ? safeHref(w.subject.url) : null;
      const details = w.details ?? [];
      const hasLinks = Boolean(w.links && w.links.length > 0);
      const prefix = w.badge ? `${w.badge.label} · ` : w.is_escalation ? "Escalation · " : "";
      return (
        <div className="msg agent">
          <div className="msg-by">
            {prefix}
            {who} · {time}
          </div>
          <div className="bubble">
            {subjectHref && w.subject && (
              <div className="bubble-subject">
                <a
                  className="wait-subject-link"
                  href={subjectHref}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <ExtLinkIcon />
                  <span className="wait-subject-text">{w.subject.label || w.subject.url}</span>
                </a>
              </div>
            )}
            {w.type === "questions" ? (
              w.questions.length === 1 ? (
                <>
                  <Markdown text={w.questions[0].prompt} />
                  {w.context && <Markdown text={w.context} className="bubble-detail" />}
                  {w.questions[0].context && (
                    <Markdown text={w.questions[0].context} className="bubble-detail" />
                  )}
                </>
              ) : (
                <>
                  {w.context && <Markdown text={w.context} className="bubble-detail" />}
                  <ol className="bubble-questions">
                    {w.questions.map((q, idx) => (
                      <li key={idx} className="bubble-question-item">
                        <Markdown text={q.prompt} />
                        {q.context && <Markdown text={q.context} className="bubble-detail" />}
                      </li>
                    ))}
                  </ol>
                </>
              )
            ) : (
              <>
                <Markdown text={w.question} />
                {w.context && <Markdown text={w.context} className="bubble-detail" />}
              </>
            )}
            {details.length > 0 && (
              <div className="bubble-details">
                {details.map((sec, idx) => (
                  <details key={idx} className="tl-details">
                    <summary className="tl-details-summary">
                      <span className="tl-group-caret" aria-hidden="true" />
                      <span>{sec.label}</span>
                    </summary>
                    <Markdown text={sec.body} className="tl-details-body" />
                  </details>
                ))}
              </div>
            )}
            {targetRef && (
              <div className="bubble-detail">
                <RefItem refObj={targetRef} job={job} onViewArtifact={onViewArtifact} />
                {alternateRef && (
                  <>
                    {" or "}
                    <RefItem refObj={alternateRef} job={job} onViewArtifact={onViewArtifact} />
                  </>
                )}
              </div>
            )}
            {hasLinks && (
              <div className="bubble-foot">
                <RefList refs={w.links} job={job} onViewArtifact={onViewArtifact} />
              </div>
            )}
          </div>
        </div>
      );
    }
    case "reply_recorded": {
      const r = ev.reply;
      const opened = waitById?.get(ev.wait_id);
      const questions = opened?.type === "questions" ? opened.questions : null;
      return (
        <div className="msg human">
          <div className="msg-by">
            You · {waitStepLabel(ev.node)} · {time}
          </div>
          <div className="bubble">
            {r.type === "questions" &&
              (r.answers.length === 1 ? (
                renderAnswerContent(r.answers[0], questions?.[0])
              ) : (
                <ol className="bubble-answers">
                  {r.answers.map((ans, idx) => (
                    <li key={idx} className="bubble-answer-item">
                      {renderAnswerContent(ans, questions?.[idx])}
                    </li>
                  ))}
                </ol>
              ))}
            {(r.type === "code_review" || r.type === "html_review") && (
              <>
                <strong>{r.approved ? "Approved" : "Changes requested"}</strong>
                {r.comments &&
                  r.comments.length > 0 &&
                  ` · ${r.comments.length} comment${r.comments.length === 1 ? "" : "s"}`}
                {r.summary && <Markdown text={r.summary} className="bubble-detail" />}
                {r.comments && r.comments.length > 0 && (
                  <ReviewReplyComments comments={r.comments} kind={r.type} />
                )}
              </>
            )}
          </div>
        </div>
      );
    }
    default:
      return (
        <div className="sys-note">
          {ev.type} · {time}
        </div>
      );
  }
}

export function TimelineThread({
  events,
  job,
  nodeFilter,
  eventsTruncated,
  scrollForceSeq,
  onViewArtifact,
}: {
  events: RunEvent[];
  job: JobStatus | null;
  nodeFilter: string | null;
  eventsTruncated: boolean;
  scrollForceSeq: number;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const threadRef = useRef<HTMLDivElement>(null);
  const nearBottomRef = useRef(true);
  const lastForceSeqRef = useRef(scrollForceSeq);
  const lastSingleScrollJobRef = useRef<string | null>(null);

  const { activeWaitIds, activeWaitNodes } = useMemo(() => {
    const ids = new Set<string>();
    const nodes = new Set<string>();
    for (const w of getReplyableWaits(job)) {
      ids.add(w.wait_id);
      nodes.add(w.node);
    }
    return { activeWaitIds: ids, activeWaitNodes: nodes };
  }, [job]);
  const waitById = useMemo(() => {
    const map = new Map<string, Wait>();
    for (const ev of events) {
      if (ev.type === "wait_opened" || ev.type === "agent_wait_opened") {
        map.set(ev.wait_id, ev.wait);
      }
    }
    return map;
  }, [events]);
  const items = useMemo(() => {
    const built = buildTimelineItems(events);
    if (activeWaitIds.size === 0) return built;
    return built.filter(
      (it) =>
        !(
          it.kind === "raw" &&
          (it.ev.type === "wait_opened" || it.ev.type === "agent_wait_opened") &&
          activeWaitIds.has(it.ev.wait_id)
        ),
    );
  }, [events, activeWaitIds]);
  const filtered = useMemo(
    () => (nodeFilter ? items.filter((it) => it.node === nodeFilter) : items),
    [items, nodeFilter],
  );

  const getScrollContainer = (el: HTMLDivElement): HTMLElement => {
    if (window.getComputedStyle(el).overflowY === "visible") {
      return el.closest<HTMLElement>(".detail-pane") || el;
    }
    return el;
  };

  useEffect(() => {
    const el = threadRef.current;
    const pane = el?.closest<HTMLElement>(".detail-pane");
    if (!el || !pane) return;
    const onPaneScroll = () => {
      if (window.getComputedStyle(el).overflowY === "visible") {
        nearBottomRef.current = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 64;
      }
    };
    pane.addEventListener("scroll", onPaneScroll, { passive: true });
    return () => pane.removeEventListener("scroll", onPaneScroll);
  }, []);

  useLayoutEffect(() => {
    const el = threadRef.current;
    if (!el) return;
    const isSingleScroll = window.getComputedStyle(el).overflowY === "visible";
    const scroller = getScrollContainer(el);
    const forced = scrollForceSeq !== lastForceSeqRef.current;
    lastForceSeqRef.current = scrollForceSeq;
    const currentJobId = job?.job_id ?? null;
    if (isSingleScroll) {
      if (currentJobId !== lastSingleScrollJobRef.current) {
        // On mobile/tablet single-scroll layout, land at the top when opening a
        // job so the header, back button, and Reply jump remain visible.
        lastSingleScrollJobRef.current = currentJobId;
        scroller.scrollTop = 0;
        nearBottomRef.current = false;
      } else if (nearBottomRef.current) {
        scroller.scrollTop = scroller.scrollHeight;
      }
      return;
    }
    lastSingleScrollJobRef.current = currentJobId;
    if (forced || nearBottomRef.current) {
      scroller.scrollTop = scroller.scrollHeight;
      nearBottomRef.current = true;
    }
  }, [filtered, scrollForceSeq, job?.job_id]);

  return (
    <div
      className="thread"
      ref={threadRef}
      onScroll={() => {
        const el = threadRef.current;
        if (el && window.getComputedStyle(el).overflowY !== "visible") {
          nearBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 64;
        }
      }}
    >
      {filtered.length === 0 ? (
        <div className="sys-note">
          {nodeFilter
            ? activeWaitNodes.has(nodeFilter)
              ? `Active wait for "${humanizeNode(nodeFilter)}" is shown in the reply dock below.`
              : `No events recorded for "${humanizeNode(nodeFilter)}" yet.`
            : "No events recorded yet."}
        </div>
      ) : (
        <>
          {filtered.map((item) => (
            <TimelineRow
              key={`${job?.job_id ?? ""}:${item.key}`}
              item={item}
              job={job}
              waitById={waitById}
              onViewArtifact={onViewArtifact}
            />
          ))}
          {eventsTruncated && (
            <div className="sys-note">Event history truncated at {events.length} events.</div>
          )}
        </>
      )}
    </div>
  );
}
