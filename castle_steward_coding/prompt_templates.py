"""Pure agent-facing prompt templates and text snippets for coding workflows.

This module contains only string constants (no functions, imports, or control flow) so all
agent-facing prose can be reviewed in one place.
"""

SHIP_DEFAULT_TASK = "Ship the existing branch; judge the PR on its description and diff."

# --- Full prompt templates ---

# Placeholders:
#   task = "Add --dry-run flag to the deploy CLI"
COORDINATE = """
You are the workflow orchestrator, the first agent in a multi-step coding workflow. Your sole job is to classify the following task's `difficulty`. Do not edit, create, or delete any files in the repository.

`difficulty` measures how hard the change is to get right — independent of diff size or file count. It determines coder capability and reviewer count:
- `low` — Unambiguous requirements and an obvious mechanism following established local patterns, with no subtle invariant, public contract, persistence, concurrency, or security impact, and straightforward rollback. Realistic mistakes surface immediately in local checks or basic tests.
- `medium` — Non-trivial control flow, cross-module coordination, interface updates, or edge cases and failure paths that require deliberate handling and targeted behavioral tests, within well-understood boundaries and straightforward rollback.
- `high` — High-risk or subtly coupled work where defects can escape basic tests or cause serious harm: concurrency, ordering, or lifecycle hazards; security, auth, or trust boundaries; persistence invariants, schema migrations, or irreversible external effects; complex state machines or cross-cutting architectural changes; or non-obvious root causes and interactions.

Task:
{task}

Call `submit_assessment` with your `difficulty` determination, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
#   task = "Add --dry-run flag to the deploy CLI"
IMPLEMENT = """
Implement the task below. Before editing files, use `ask` if the task leaves a genuine architectural or product tradeoff where a wrong choice would be costly to undo, or if it requires an unspecified new public module or contract (include a short ~15-line type/API skeleton to confirm); otherwise implement directly.

Reuse existing code and established patterns where appropriate, and evolve awkward existing types or boundaries at the source instead of building local workarounds. Keep changes minimal and proportional to the task; do not add speculative fallbacks or abstractions. Before committing:
- Simplify the changes without altering required behavior or broadening scope: remove unnecessary complexity, duplication, dead code, premature abstractions, and tests that cannot detect a realistic product defect.
- Run appropriate checks for your final changes and fix any failures; reuse valid results when the tree has not changed.
- Check completion against every requirement in the task; passing tests are supporting evidence, not proof of completion.

Task:
{task}

Commit your changes locally on top of `{head}` (do not push, amend, rebase, or rewind), leave the working tree clean, and call `check_done` before ending your turn.
"""

# Placeholders:
#   baseline           = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
#   reviewed_head      = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task               = "Add --dry-run flag to the deploy CLI"
#   prior_responses    = "Coder's responses to your previous blocking findings:\n  * [grok-a1b2c3d-1] ..."  # optional, None on round 1
#   human_instructions = "Human instructions:\nIgnore legacy formatting."  # optional, None when unset
REVIEW_CODE = """
Review the changes in `git diff {baseline}..{reviewed_head}` against the task below. Read modified functions and their callers in full (not just diff hunks) to catch duplicate work and integration issues.

In addition to a general review, pay particular attention to:
- unmet requirements, out-of-scope changes, or broken public/internal contracts
- correctness defects, error paths, and regressions across affected integration paths
- security, safety, reliability, concurrency, data-integrity, or rollback hazards
- unnecessary complexity, duplication, dead code, duplicate state, or speculative edge-case fallbacks not justified by the task
- local workarounds around awkward existing types or methods instead of fixing them at the source
- boilerplate classes or helpers created only for literal rule compliance (empty markers, repeated field blocks, thin wrappers)
- anything that doesn't match the code around it
- missing behavioral tests for key paths and failures, tautological tests that would pass despite a realistic defect, or oversized test suites

Classify each finding into one of two lists (do not expand the task's scope):
- `blocking_findings` — Concrete, actionable in-scope defects that must be fixed before shipping (such as unmet requirements, correctness or reliability bugs, flawed design, security or data-integrity hazards, broken contracts, missing key-path verification, or material over-engineering).
- `non_blocking_findings` — Minor polish, style preferences, or low-risk edge cases.
Do not demand changes whose added complexity outweighs their benefit.
Approve (`approved=true`) only when no blocking findings remain; non-blocking findings may remain.

Do not edit, create, or delete any files in the repository.

Task:
{task}

{prior_responses}

{human_instructions}

Call `submit_code_review`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head               = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   reviews            = "- opus_high [CHANGES REQUESTED] (head f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5): Unvalidated flag\n  * [opus_high-f6e5d4c-1] Reject mutually exclusive flags"
#   human_instructions = "Human instructions:\nKeep the existing CLI default."  # optional, None when unset
ADDRESS_REVIEW = """
Evaluate the blocking code review findings below against the task and current codebase, and fix every valid in-scope problem.

- Fix findings that identify a material in-scope correctness, security, safety, reliability, maintainability, verification, or contract-completion defect.
- You may defer worthwhile new features, pre-existing issues, or unrelated refactors, but never defer a defect introduced by your changes.
- You may disagree with unsupported, harmful, out-of-scope, or disproportionate findings whose added complexity outweighs their benefit. Check any finding tied to an explicit requirement against the task before rejecting it, and never dismiss a valid finding to avoid work.
- If an explicit task requirement would force disproportionate complexity, use `ask` before editing to confirm the tradeoff.
- If you edit files, run appropriate checks and fix failures before committing (reuse valid results when the tree has not changed).

Review findings:
{reviews}

{human_instructions}

Commit any changes locally on top of `{head}` (or leave `HEAD` at `{head}` if no changes were needed; do not push, amend, rebase, or rewind) and leave the working tree clean. Call `submit_review_response` with one response (`fixed`, `deferred`, or `disagreed`) per `[finding_id]` listed above, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
SHIP_PR_INITIAL = """
Push commit `{head}` and open a non-draft pull request for it with a clear title and summary derived from the changes. If this branch already has an open pull request, update that one instead (and mark it ready for review if it is a draft).

Push `{head}` as-is with a clean working tree. Do not edit, create, or delete any files in the repository or change `HEAD`. Do not post GitHub PR comments.

Call `check_done` before ending your turn.
"""

# Placeholders:
#   head      = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   pr_number = 42
SHIP_PR_UPDATE = """
Push commit `{head}` to existing PR #{pr_number}. Do not open a new pull request; ensure PR #{pr_number} is open and non-draft.

Push `{head}` as-is with a clean working tree. Do not edit, create, or delete any files in the repository or change `HEAD`. Do not post GitHub PR comments.

Call `check_done` before ending your turn.
"""

# Placeholders:
#   pr_number   = 42
#   pr_head_sha = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task        = "Add --dry-run flag to the deploy CLI"
#   context_ref = ".agent-layer/cache/steward-engine/<job-id>/merge-context-a1.md"
MERGE_GATE = """
Decide the next action for PR #{pr_number} at commit `{pr_head_sha}`. Inspect live PR checks and mergeability on GitHub via `gh` (read-only), and read the context file below for local review findings, PR feedback, prior merge gate verdicts, and any human escalation instructions (human instructions outrank earlier verdicts and reviews). Do not edit, create, or delete any files in the repository.

- `merge` — The PR is mergeable at its exact current head, every required check and repository gate is green, any repo-specific PR policy criteria are met, the task and any human instructions are satisfied, and no valid in-scope blocking review finding remains unaddressed (non-blocking findings do not block merging).
- `request_human_approval` — Technically ready to merge, but involves judgment or risk the agent cannot responsibly approve on the user's behalf (such as architectural choices with lasting consequences, subjective end-user changes, security/data/operational risk, or irreversible actions).
- `request_changes` — A concrete, recoverable defect blocks merging that the coder can fix in a follow-up commit (failing required check, merge conflict, unmet requirement, policy gate violation, or unaddressed valid blocking review finding). Execution difficulty alone is not a reason to escalate.
- `escalate` — Another incremental commit will not resolve the problem or requires human judgment/authority: the approach is unsound, requirements or tradeoffs need human input, an external or human-only gate blocks merging, or repeated repairs are not converging.

Task:
{task}

Context file:
{context_ref}

Call `submit_gate_decision`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   pr_number          = 42
#   head               = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   commit_requirement = "Commit your fix on top of `f6e5d4c3...` (a new commit is required this round)."
#   reason             = "PR not ready: check 'ci' concluded FAILURE"
#   pr_comments        = "Open PR comments:\n- [thread-1] (required) alice, a.py:1:\n  Fix guard"  # optional, None when empty
#   human_instructions = "Human instructions:\nFix the timeout in test_deploy_cli instead of skipping the test."  # optional, None when unset
RESOLVE_PR_BLOCKERS = """
Resolve what is blocking PR #{pr_number} from merging.

- Diagnose and fix the root cause of the blocking issue below rather than working around it.
- If a CI or GitHub check failed, inspect its logs on GitHub before choosing a fix.
- If the branch has merge conflicts, fetch and merge the PR's base branch rather than rebasing so `{head}` stays an ancestor.
- For any open PR comments listed below, fix valid in-scope issues, defer out-of-scope or pre-existing work, or disagree when a request is wrong or harmful.
- Do not post PR comments on GitHub — your `submit_pr_resolution` responses are posted automatically.
- Before committing code changes, run relevant checks and fix failures (no need to re-run checks that already passed on unchanged code).

Blocking issue:
{reason}

{pr_comments}

{human_instructions}

{commit_requirement} Do not push, amend, rebase, or rewind `{head}`, and leave the working tree clean. Call `submit_pr_resolution` with one response (`fixed`, `deferred`, or `disagreed`) for every required `[comment_id]` listed above, then call `check_done` before ending your turn.
"""

# Placeholders:
#   diff_range         = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2..f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task               = "Add --dry-run flag to the deploy CLI"
#   reason             = "PR not ready: check 'ci' concluded FAILURE"
#   human_instructions = "Human instructions:\nFix the timeout in test_deploy_cli instead of skipping the test."  # optional, blank when unset
TRIAGE_REPAIR = """
Decide whether the repair in `git diff {diff_range}` requires another code review pass before shipping. Do not edit, create, or delete any files in the repository.

- `true` — The repair could change behavior or weaken tests (such as logic, interface, dependency, config, or merge-conflict changes).
- `false` — The repair is a safe mechanical fix that cannot change behavior or weaken tests (such as formatting, lint, types, docs, or straightforward test fixes).

Task:
{task}

Blocking issue:
{reason}

{human_instructions}

Call `submit_repair_triage`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head   = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   review = '{"approved": false, "summary": "Simplify helper", "comments": [...]}'
ADDRESS_HUMAN_REVIEW = """
Address the human code review feedback below for commit `{head}`.

- Implement valid requested changes and fix defects identified by the human. If you edit files, verify your changes and commit them locally (do not push, amend, rebase, or rewind); otherwise leave `HEAD` at `{head}`. Either way, finish with a clean working tree.
- Explain what you changed — or why no change was needed — in `summary`.

Human code review (JSON):
{review}

Call `submit_human_review_response` with `summary`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   diff_range    = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2..f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task          = "Add --dry-run flag to the deploy CLI"
#   review        = '{"approved": true, "comments": [{"path": "app.py", "body": "Tighten nil check"}]}'
#   coder_summary = "Added nil guard and unit test."
TRIAGE_HUMAN_FOLLOW_UP = """
Review the changes the coder made after human code review (`git diff {diff_range}`), along with the human's feedback and the coder's summary. Decide whether these changes need automated code review and whether the human needs to review them again. Do not edit, create, or delete any files.

- `needs_code_review`: `true` if the changes could alter behavior, introduce bugs, or weaken tests; `false` for safe mechanical edits (comments, docs, formatting, lint, simple renames).
- `needs_human_review` (only matters when the human approved with comments; if they requested changes, they always review again): `true` only if the changes grew larger than, deviated from, or introduced tradeoffs beyond what the human asked for — not just because a requested change touches logic.

Task:
{task}

Human code review (JSON):
{review}

Coder summary:
{coder_summary}

Call `submit_human_follow_up_triage`, then confirm with `check_done` before ending your turn.
"""


# --- Conditional and formatted text snippets ---

REPAIR_CAUSE_READINESS_CHANGED = "PR readiness changed: {reasons}"
REPAIR_CAUSE_PR_NOT_READY = "PR not ready: {reasons}"
REPAIR_CAUSE_PR_COMMENTS = "Open PR comments: {reasons}"
RESOLVE_PR_COMMIT_REQUIRED = (
    "Commit your fix on top of `{head}` (a new commit is required this round)."
)
RESOLVE_PR_COMMIT_OPTIONAL = (
    "If you make code changes (or mark any comment `fixed`), commit them on top of `{head}`; "
    "if you are only deferring or disagreeing with PR comments, leave `HEAD` at `{head}`."
)
PR_COMMENTS_SECTION = "Open PR comments:\n{entries}"
PR_COMMENT_HEADER = "- [{comment_id}] ({requirement}) {meta}:"
PR_COMMENT_REQUIRED = "required"
PR_COMMENT_OPTIONAL = "optional"
PR_COMMENT_OUTDATED = "outdated"
PR_COMMENT_STATUS_LINE = "- [{comment_id}] ({author}) — {disposition}: {reason}\n{body}"
HUMAN_INSTRUCTIONS_SECTION = "Human instructions:\n{instructions}"
DEFAULT_REPAIR_REASON = "(no reason recorded)"
EMPTY_REASON = "(none)"

NO_REVIEWS = "(none)"
REVIEW_VERDICT_APPROVED = "APPROVED"
REVIEW_VERDICT_CHANGES_REQUESTED = "CHANGES REQUESTED"
NON_BLOCKING_FINDING_LINE = "  * Non-blocking: {finding}"
REVIEW_LINE_CODE = "- {reviewer} [{verdict}] (head {head_sha}): {summary}"
REVIEW_FINDING_LINE = "  * [{finding_id}] {finding}"
PRIOR_RESPONSES_SECTION = """
Coder's responses to your previous blocking findings:
{entries}
Put any finding ID above that still blocks shipping in `still_blocking` (do not duplicate it in `blocking_findings`), report only brand-new blocking defects in `blocking_findings`, and put any non-blocking findings in `non_blocking_findings`.
"""


# --- Merge gate context artifact ---

MERGE_CONTEXT_HEADER = "# Merge Gate Context — PR #{pr_number} (Attempt {attempt})"
MERGE_CONTEXT_PR_SECTION = """
## Pull Request
- PR: #{pr_number}{url_suffix}
- Head commit: `{head_sha}`
{readiness_lines}
"""
MERGE_CONTEXT_PR_URL = " ({url})"
MERGE_CONTEXT_READINESS_READY = "Ready to merge"
MERGE_CONTEXT_READINESS_PENDING = "Pending (checks or mergeability still in progress)"
MERGE_CONTEXT_READINESS_NOT_READY = "Not ready"
MERGE_CONTEXT_READINESS_LINE = "- Readiness snapshot: {status}"
MERGE_CONTEXT_REASONS_HEADING = "- Blocking or pending reasons:"
MERGE_CONTEXT_REASON_LINE = "  - {reason}"

MERGE_CONTEXT_ESCALATIONS_SECTION = """
## Human Escalation History
Human instructions outrank earlier verdicts and reviews.
{entries}
"""
MERGE_CONTEXT_ESCALATION_LINE = "- Revision {revision} ({action}): {reason}"
MERGE_CONTEXT_ESCALATION_LINE_WITH_INSTRUCTIONS = (
    "- Revision {revision} ({action}): {instructions} (original issue: {reason})"
)

MERGE_CONTEXT_PRIOR_VERDICTS_SECTION = """
## Prior Merge Gate Verdicts
{entries}
"""
MERGE_CONTEXT_PRIOR_VERDICT_LINE = "- Attempt {attempt} (head {head_sha}): {decision} — {reason}"

MERGE_CONTEXT_REVIEWS_SECTION = """
{heading}
{review_note}
{reviews}
"""
MERGE_CONTEXT_REVIEWS_HEADING = "## Latest Code Reviews"
MERGE_CONTEXT_REVIEWS_HEADING_PRIOR_REV = "## Latest Code Reviews (from before the repair)"
MERGE_CONTEXT_TRIAGE_SKIPPED = (
    "Review context: repair triage skipped re-review of commit `{pr_head_sha}`: {reason}"
)
MERGE_CONTEXT_HUMAN_FOLLOW_UP_TRIAGE_SKIPPED = (
    "Review context: follow-up triage skipped automated re-review of commit `{pr_head_sha}`: "
    "{reason}"
)
MERGE_CONTEXT_PROCEED_WITH_INSTRUCTIONS = (
    "After the reviews below escalated, the human directed the coder to apply final "
    "instructions and proceed to commit `{pr_head_sha}` without another local review round. "
    "Human instructions: {instructions}"
)
MERGE_CONTEXT_HUMAN_REVIEW_FOLLOW_UP_SECTION = """
## Human Code Review Follow-Up
The human approved commit `{approved_head}` with comments, and follow-up commits (`{approved_head}..{follow_up_head}`) were made afterward without being re-shown to the human.
- Coder summary: {coder_summary}
- Triage: {triage_reason}
"""
MERGE_CONTEXT_UNRESOLVED_SECTION = """
## Human-Accepted Unresolved Findings
The human chose to proceed past these unresolved local code review findings.
{entries}
"""
MERGE_CONTEXT_DEFERRED_SECTION = """
## Deferred Code Review Findings
{entries}
"""
MERGE_CONTEXT_OPEN_PR_COMMENTS_SECTION = """
## Open Pull Request Feedback
{entries}
"""
MERGE_CONTEXT_DEFERRED_PR_COMMENTS_SECTION = """
## Deferred Pull Request Comments
{entries}
"""
MERGE_CONTEXT_DISAGREED_PR_COMMENTS_SECTION = """
## Disagreed Pull Request Comments
{entries}
"""
