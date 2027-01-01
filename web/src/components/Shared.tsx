import { Fragment, type ReactNode, useEffect, useRef } from "react";
import { type CodingWorkflowStats, PAGE_SIZE, safeHref } from "../api";
import { relativeDisplayPath } from "../format";
import type { Pages } from "../hooks/usePages";
import type { ChoiceOption, Question, JobStatus, CodeDiff, HtmlTarget, WaitBadge, WaitLink } from "../types";

export function PrLink({ coding }: { coding: CodingWorkflowStats }) {
  if (coding.pr_url === null && coding.pr_number === null) return null;
  const label = coding.pr_number === null ? "PR" : `#${coding.pr_number}`;
  const href = coding.pr_url === null ? null : safeHref(coding.pr_url);
  if (!href) return <span>{label}</span>;
  return (
    <a
      className="ext-link"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      onClick={(e) => e.stopPropagation()}
    >
      {label}
      <ExtLinkIcon />
    </a>
  );
}

export function ExtLinkIcon() {
  return (
    <svg
      className="ext-link-icon"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M6.5 3H3a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1V9.5" />
      <path d="M9.5 2H14v4.5" />
      <path d="M14 2L7.5 8.5" />
    </svg>
  );
}

export function DocIcon() {
  return (
    <svg
      className="ref-link-icon"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M9.5 2H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5.5L9.5 2z" />
      <path d="M9.5 2v3.5H13" />
      <path d="M5.5 8.5h5M5.5 11h3.5" />
    </svg>
  );
}

export function CopyIcon() {
  return (
    <svg
      width={14}
      height={14}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <rect x={5.5} y={5.5} width={8} height={8} rx={1} />
      <path d="M10.5 5.5V3.5a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2" />
    </svg>
  );
}

export function StatsIcon() {
  return (
    <svg
      width={14}
      height={14}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="square"
      aria-hidden="true"
    >
      <path d="M3 13.5V9M8 13.5V2.5M13 13.5V6" />
    </svg>
  );
}

export function BellIcon({ on, disabled }: { on: boolean; disabled: boolean }) {
  return (
    <svg width={14} height={14} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M8 2a4 4 0 0 0-4 4v3l-1.5 2.5h11L12 9V6a4 4 0 0 0-4-4z" fill={on ? "currentColor" : "none"} />
      <path d="M6.5 14h3" />
      {disabled && <path d="M2 2l12 12" />}
    </svg>
  );
}

export function SidebarToggleIcon({ open }: { open: boolean }) {
  return (
    <svg
      width={18}
      height={18}
      viewBox="0 0 18 18"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      aria-hidden="true"
    >
      <rect x={2} y={3} width={14} height={12} rx={1} />
      {open && (
        <rect
          x={2.75}
          y={3.75}
          width={4.25}
          height={10.5}
          fill="currentColor"
          fillOpacity={0.28}
          stroke="none"
        />
      )}
      <line x1={7} y1={3} x2={7} y2={15} />
    </svg>
  );
}

export function MenuIcon({ open }: { open: boolean }) {
  return (
    <svg
      width={18}
      height={18}
      viewBox="0 0 18 18"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="square"
      aria-hidden="true"
    >
      {open ? (
        <>
          <line x1={4} y1={4} x2={14} y2={14} />
          <line x1={14} y1={4} x2={4} y2={14} />
        </>
      ) : (
        <>
          <line x1={2.5} y1={4.75} x2={15.5} y2={4.75} />
          <line x1={2.5} y1={9} x2={15.5} y2={9} />
          <line x1={2.5} y1={13.25} x2={15.5} y2={13.25} />
        </>
      )}
    </svg>
  );
}

export function WarnIcon() {
  return (
    <svg
      className="warn-icon"
      width={12}
      height={12}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M8 2.2 14.2 13.3H1.8L8 2.2z" />
      <path d="M8 6.4v3.4" />
      <circle cx={8} cy={11.5} r={0.75} fill="currentColor" stroke="none" />
    </svg>
  );
}

export function WaitPill({ badge }: { badge: WaitBadge }) {
  return <span className={`wait-badge tone-${badge.tone}`}>{badge.label}</span>;
}

export function PhasePill({ phase, count }: { phase: string; count?: number }) {
  return (
    <span className={`phase-pill ${phase}`}>
      <span className="phase-dot" />
      {count === undefined ? phase : `${count} ${phase}`}
    </span>
  );
}

export function RefItem({
  refObj,
  job,
  onViewArtifact,
}: {
  refObj: WaitLink | CodeDiff | HtmlTarget | null | undefined;
  job: JobStatus | null;
  onViewArtifact: (name: string, label: string) => void;
}) {
  if (!refObj || typeof refObj !== "object") return null;
  const checkout = job?.target_path || "";

  if (refObj.type === "link") {
    const href = safeHref(refObj.url);
    const label = refObj.label || refObj.url;
    return href ? (
      <a className="ext-link" href={href} target="_blank" rel="noopener noreferrer">
        <span>{label}</span>
        <ExtLinkIcon />
      </a>
    ) : (
      <span>{label}</span>
    );
  }
  if (refObj.type === "artifact") {
    const label = refObj.label || refObj.name;
    if (job?.job_id) {
      return (
        <button
          type="button"
          className="ref-link"
          title={refObj.name}
          onClick={() => onViewArtifact(refObj.name, label)}
        >
          <DocIcon />
          <span>{label}</span>
        </button>
      );
    }
    return <code>{label}</code>;
  }
  if (refObj.type === "file" || refObj.type === "patch") {
    const rel = relativeDisplayPath(refObj.path, checkout);
    const label = refObj.label?.trim();
    const display = label && label !== rel && label !== refObj.path ? `${label}: ${rel}` : rel;
    return <code title={rel}>{display}</code>;
  }
  if (refObj.type === "commit_diff") {
    const range = `${refObj.base}${refObj.merge_base ? "..." : ".."}${refObj.head}`;
    const repo = relativeDisplayPath(refObj.repo, "");
    return <code>{refObj.label || `${repo} (${range})`}</code>;
  }
  if (refObj.type === "working_tree_diff") {
    const repo = relativeDisplayPath(refObj.repo, "");
    return <code>{refObj.label || `${repo} (vs ${refObj.base})`}</code>;
  }
  return null;
}

// Historical timeline events can include local files and diffs in links.
export function isWaitLink(ref: WaitLink | CodeDiff | HtmlTarget) {
  return ref?.type === "link" || ref?.type === "artifact";
}

export function RefList({
  refs,
  job,
  onViewArtifact,
}: {
  refs: WaitLink[] | undefined;
  job: JobStatus | null;
  onViewArtifact: (name: string, label: string) => void;
}) {
  const valid = (refs ?? []).filter(isWaitLink);
  if (valid.length === 0) return null;
  return (
    <>
      {valid.map((r, idx) => (
        <Fragment key={idx}>
          {idx > 0 && (
            <span className="ref-sep" aria-hidden="true">
              ·
            </span>
          )}
          <RefItem refObj={r} job={job} onViewArtifact={onViewArtifact} />
        </Fragment>
      ))}
    </>
  );
}

export function OptionContent({ option, question, interactive = false }: {
  option: ChoiceOption;
  question: Question;
  interactive?: boolean;
}) {
  const recommendation = question.recommendation;
  return (
    <span className="option-content">
      {option.label}
      {interactive && option.note === "required" && " (note required)"}
      {(["pros", "cons"] as const).map((kind) => option[kind]?.map((point, i) => (
        <span key={kind + i} className="option-point">
          <strong>{kind === "pros" ? "Pro:" : "Con:"}</strong> {point}
        </span>
      )))}
      {recommendation?.option_id === option.id && (
        <span className="option-advice"><strong>Recommended:</strong> {recommendation.rationale}</span>
      )}
    </span>
  );
}

export function hasDecisionDetails(question: Question) {
  return Boolean(question.recommendation || question.options?.some(o => o.pros?.length || o.cons?.length));
}

export function DecisionOptions({ question }: { question: Question }) {
  if (!hasDecisionDetails(question)) return null;
  return (
    <ul className="decision-options">
      {question.options?.map(option => (
        <li key={option.id}><OptionContent option={option} question={question} /></li>
      ))}
    </ul>
  );
}

export function SearchBox({
  label,
  value,
  onSearch,
}: {
  label: string;
  value: string;
  onSearch: (value: string) => void;
}) {
  return (
    <input
      type="search"
      className="search-box"
      aria-label={label}
      placeholder="Search title, group, workflow or ID"
      maxLength={200}
      value={value}
      onChange={(e) => onSearch(e.target.value)}
    />
  );
}

/** A scrolling server-paged list with its page controls below. */
export function PagedList({
  className,
  pages,
  children,
}: {
  className: string;
  pages: Pages<unknown>;
  children: ReactNode;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const { id, page, rows, total, hasMore, loading, errors, goTo } = pages;
  const before = page * PAGE_SIZE;
  // A failed request leaves rows out, so only a complete page knows its position.
  const complete = rows.length > 0 && (page === 0 || errors.length === 0);
  useEffect(() => {
    scrollRef.current!.scrollTop = 0;
  }, [id]);
  return (
    <>
      {errors.map((msg) => (
        <div key={msg} className="error-banner" role="alert">
          {msg}
        </div>
      ))}
      <div ref={scrollRef} className={className} aria-busy={loading}>
        {children}
      </div>
      {(rows.length > 0 || page > 0) && (
        <nav className="pager" aria-label="Pages">
          <span>
            {complete
              ? `${(before + 1).toLocaleString()}–${(before + rows.length).toLocaleString()} of ${total.toLocaleString()}`
              : `Page ${(page + 1).toLocaleString()}`}
          </span>
          {(page > 0 || hasMore) && (
            <span className="pager-buttons">
              {(
                [
                  ["First", 0, page > 0],
                  ["Previous", page - 1, page > 0],
                  ["Next", page + 1, hasMore],
                ] as const
              ).map(([label, target, enabled]) => (
                <button
                  key={label}
                  type="button"
                  className="text-btn"
                  disabled={loading || !enabled}
                  onClick={() => goTo(target)}
                >
                  {label}
                </button>
              ))}
            </span>
          )}
        </nav>
      )}
    </>
  );
}
