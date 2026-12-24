import { isNonNegInt, isObj, isOptStr, safeHref } from "../api";
import { mean, plural } from "../format";
import type { JobStats, JobStatus } from "../types";
import { ExtLinkIcon, Kv, WarnIcon } from "./Shared";

const DASH = "—";
const workflows = new Set(["code", "ship", "code-and-ship", "single-agent-code"]);

const hasInts = <K extends string>(...keys: K[]) => (v: unknown): v is Record<K, number> =>
  isObj(v) && keys.every((k) => isNonNegInt(v[k]));
const isDiff = (v: unknown) => v === null || hasInts("files", "added", "deleted")(v);
const isOptInt = (v: unknown) => v === null || isNonNegInt(v);

// Infer the view's fields from the same checks used for peer data.
const fields = {
  difficulty: (v: unknown) => v === null || v === "low" || v === "medium" || v === "high",
  coder_model: isOptStr,
  simplifier_model: isOptStr,
  stage1_review_rounds: isNonNegInt,
  stage1_findings: hasInts("blocking", "non_blocking", "fixed", "deferred", "disagreed"),
  stage3_fix_rounds: isNonNegInt,
  pr_number: isOptInt,
  pr_url: isOptStr,
  pr_merged: (v: unknown) => typeof v === "boolean",
  pr_comments: hasInts("total", "fixed", "deferred", "disagreed", "open"),
  commit_count: isOptInt,
  pre_simplify_diff: isDiff,
  post_simplify_diff: isDiff,
  final_diff: isDiff,
};

export type CodingWorkflowStats = {
  [K in keyof typeof fields]: (typeof fields)[K] extends (v: unknown) => v is infer T ? T : never;
};

function isCodingStats(raw: unknown): raw is CodingWorkflowStats {
  return isObj(raw) && Object.entries(fields).every(([key, check]) => check(raw[key]));
}

export function parseCodingStats(job: Pick<JobStatus, "workflow" | "workflow_stats">) {
  return workflows.has(job.workflow) && isCodingStats(job.workflow_stats) ? job.workflow_stats : null;
}

export function codingStats(job: JobStats) {
  if (!workflows.has(job.workflow)) return null;
  const stats = parseCodingStats(job);
  return { stats, invalid: job.workflow_stats !== null && !stats, retro: retrospective(job) };
}

type CodingRow = NonNullable<ReturnType<typeof codingStats>>;

export function CodingMeta({ coding }: { coding: CodingRow }) {
  if (coding.stats) return <PrLink coding={coding.stats} />;
  return coding.invalid ? (
    <span className="warn-pill" title="This job's workflow statistics are not in the coding format this table understands.">
      <WarnIcon /> Unrecognized stats
    </span>
  ) : null;
}

export function CodingHeaders() {
  return (
    <>
      <th>Retrospective</th>
      <th>Difficulty &amp; Models</th>
      <th>S1 Review</th>
      <th>S3 PR</th>
      <th>Diffs &amp; Commits</th>
    </>
  );
}

export function CodingCells({ coding }: { coding: CodingRow | null }) {
  return (
    <>
      <td><Retrospective retro={coding?.retro ?? null} /></td>
      <Metrics coding={coding?.stats ?? null} />
    </>
  );
}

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

function formatDiffStats(diff: CodingWorkflowStats["final_diff"]): string {
  return diff ? `${diff.files}f +${diff.added}/-${diff.deleted}` : "\u2014";
}

function retrospective(job: JobStats) {
  const ratings = job.evaluations
    .filter((e) => e.kind === "pr_retrospective" && Object.keys(e.scores).length > 0)
    .map((e) => ({ ...e, average: mean(Object.values(e.scores)) }));
  return ratings.length ? { ratings, average: mean(ratings.map((r) => r.average)) } : null;
}

function Retrospective({ retro }: Pick<CodingRow, "retro">) {
  if (!retro) return DASH;
  return (
    <details
      className="stat-retro"
      onClick={(e) => e.stopPropagation()}
      onToggle={({ currentTarget }) => {
        if (currentTarget.open) currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
      }}
    >
      <summary>
        {retro.average.toFixed(1)}
        {retro.ratings.length === 1 && <span className="stat-esc"> · 1/2 raters</span>}
      </summary>
      {retro.ratings.map((rating) => (
        <div key={rating.rater} className="retro-rating">
          <strong>{rating.model} · {rating.average.toFixed(1)}</strong>
          <div>{rating.rater}</div>
          {Object.entries(rating.scores).map(([axis, score]) => (
            <Kv key={axis} k={axis.replaceAll("_", " ")}>{score}</Kv>
          ))}
          <p>{rating.summary}</p>
        </div>
      ))}
    </details>
  );
}

const formatDispositions = (c: { fixed: number; deferred: number; disagreed: number }) =>
  `${c.fixed} fix · ${c.deferred} def · ${c.disagreed} dis`;

function Metrics({ coding }: { coding: CodingWorkflowStats | null }) {
  if (!coding) return [0, 1, 2, 3].map((i) => <td key={i}>{DASH}</td>);
  const { stage1_findings: f, pr_comments: c } = coding;
  const hasPr =
    coding.pr_number !== null ||
    coding.pr_url !== null ||
    coding.pr_merged ||
    coding.stage3_fix_rounds > 0 ||
    c.total > 0;
  return (
    <>
      <td>
        <Kv k="Level">{coding.difficulty ?? DASH}</Kv>
        <Kv k="Coder">{coding.coder_model ?? DASH}</Kv>
        <Kv k="Simp">{coding.simplifier_model ?? DASH}</Kv>
      </td>
      <td>
        <div>{plural(coding.stage1_review_rounds, "round")}</div>
        <div title="Findings: blocking / non-blocking">
          {f.blocking} blk / {f.non_blocking} non-blk
        </div>
        <div title="Blocking findings: fixed · deferred · disagreed">{formatDispositions(f)}</div>
      </td>
      <td>
        {hasPr ? (
          <>
            <div>{plural(coding.stage3_fix_rounds, "fix round")}</div>
            <div title="PR comments: fixed · deferred · disagreed · open">
              {c.total === 0 ? "no comments" : `${formatDispositions(c)} · ${c.open} open`}
            </div>
          </>
        ) : (
          DASH
        )}
      </td>
      <td>
        <Kv k="Pre">{formatDiffStats(coding.pre_simplify_diff)}</Kv>
        <Kv k="Post">{formatDiffStats(coding.post_simplify_diff)}</Kv>
        <Kv k="Final">{formatDiffStats(coding.final_diff)}</Kv>
        <Kv k="Commits">{coding.commit_count ?? DASH}</Kv>
      </td>
    </>
  );
}
