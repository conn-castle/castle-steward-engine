"""Jinja2 templates and default text for coding workflows.

All agent-facing prose lives in string constants. Jinja2 blocks control optional sections
and repeated entries within those constants.
"""

SHIP_DEFAULT_TASK = "Ship the existing branch; judge the PR on its description and diff."

# --- Full prompt templates ---

# Placeholders:
#   task = "Add --dry-run flag to the deploy CLI"
COORDINATE = """
You are the workflow orchestrator, the first agent in a multi-step coding workflow. Your sole job is to classify the following task's `difficulty` and choose a concise, self-documenting Git `branch_name`. Do not edit, create, or delete any files in the repository or mutate Git state.

`difficulty` measures how hard the change is to get right — independent of diff size or file count. It determines coder capability and reviewer count:
- `low` — Unambiguous requirements and an obvious mechanism following established local patterns, with no subtle invariant, public contract, persistence, concurrency, or security impact, and straightforward rollback. Realistic mistakes surface immediately in local checks or basic tests.
- `medium` — Non-trivial control flow, cross-module coordination, interface updates, or edge cases and failure paths that require deliberate handling and targeted behavioral tests, within well-understood boundaries and straightforward rollback.
- `high` — High-risk or subtly coupled work where defects can escape basic tests or cause serious harm: concurrency, ordering, or lifecycle hazards; security, auth, or trust boundaries; persistence invariants, schema migrations, or irreversible external effects; complex state machines or cross-cutting architectural changes; or non-obvious root causes and interactions.

`branch_name` is a concise, self-documenting Git branch name for this work. It must follow `<type>/<kebab-slug>` (lowercase ASCII letters, digits, and hyphens; max 60 chars), e.g., `feat/engine-owned-worktrees`, `fix/worktree-gitignore-coverage`, or `chore/upgrade-cli-pins`.

Task:
{{ task }}

Call `submit_assessment` with your `difficulty`, `rationale`, and `branch_name`, then confirm with `check_done` before ending your turn.
"""

TASK_CHECKER = """
You are a gatekeeper whose job is to make sure the task is not setting the implementation up to become bloated or overengineered. Inspect relevant repository files as needed, but do not edit, create, or delete anything or mutate Git state.

Default to proceeding (`proceed=true`), unless at least two of the following are true:
- The task pushes a specific mechanism, bundles separable features, or rests on a mistaken premise about the codebase.
- Concrete code or tool behavior in the repository shows that following the task as written will cause major unnecessary complexity, a bad abstraction, or a likely dead end.
- A materially simpler approach or split would achieve the real goal better, and starting over with a revised task is better than building as specified.

When flagging (`proceed=false`), write a concise, plain-English `summary` of your concerns, explaining what is wrong and how you would re-scope it instead.

Call `submit_task_check`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
#   task = "Add --dry-run flag to the deploy CLI"
IMPLEMENT = """
Implement the task below. Use `request_human_input` before building if the task leaves an important decision unanswered where a wrong choice would be costly to undo (e.g., architecture, user-facing behavior, or a new public API), conflicts with a documented repository constraint, or appears flawed (e.g., a mistaken premise, suboptimal design, bad idea, or security risk). If the human asks a question, answer it with `request_human_input` and wait for their reply before continuing. Otherwise, continue independently.

Reuse existing code and established patterns where appropriate, and evolve awkward existing types or boundaries at the source instead of building local workarounds. Keep changes minimal and proportional to the task; do not add speculative fallbacks or abstractions. If tests are required (they may not be), keep them focused and substantially smaller than the runtime code they validate (counting fixtures, fakes, and helpers) — extend existing test files and helpers with table-driven cases rather than creating new test files or duplicating mocks. Run relevant checks for your final changes and fix any failures before committing.

Task:
{{ task }}

Commit your changes locally on top of `{{ head }}` (do not push, amend, rebase, or rewind), leave the working tree clean, and call `check_done` before ending your turn.
"""

# Placeholders:
#   baseline        = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
#   head            = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task            = "Add --dry-run flag to the deploy CLI"
#   human_waits     = "- [implement] Keep cache?\n  Answer: Drop"  # optional, None when unset
#   retry_notes     = ["Preserve support for repeated flags."]  # empty if none
#   final_decisions = "Keep the existing CLI default."  # optional, None when unset
SIMPLIFY = """
Your task is to simplify `git diff {{ baseline }}..{{ head }}`. You are responsible for the size and cleanliness of the final output. If you make changes, run the relevant checks, commit locally on top of `{{ head }}` (do not push, amend, rebase, or rewind), leave the working tree clean, and call `check_done`.

If the diff is already clean and proportional, make no edits and call `check_done` immediately without re-running tests.

Start from the old code. What's the smallest change that gives us the desired behavior? Try to cut the diff significantly. Reuse existing code and tests. Keep the checks and shrink the setup.

1. Inspect `git diff --stat {{ baseline }}..{{ head }}` and consider the following three buckets: runtime code, tests, and other (docs, config, lockfiles).
2. Compare the test bucket against the runtime bucket: keep test code substantially smaller than the runtime code it validates, counting fixtures, fakes, and helpers.
3. Simplify the runtime diff into the smallest clean diff that preserves required behavior. Look for unnecessary abstractions, thin helpers, speculative fallbacks, duplicate logic, and out-of-scope churn.

# Original task

{{ task }}{% if human_waits or retry_notes or final_decisions +%}

# Human decisions to preserve

These decisions supersede conflicting parts of the original task and are already reflected in the diff.{% if human_waits +%}

## Answered questions and reviews

{{ human_waits }}{% endif %}{% if retry_notes +%}

## Retry notes{% if retry_notes | length > 1 %} (later notes take precedence){% endif +%}

{{ retry_notes | join('\\n') }}{% endif %}{% if final_decisions +%}

## Final decisions{% if retry_notes %} (override conflicting retry notes){% endif +%}

{{ final_decisions }}{% endif %}{% endif %}
"""

# Placeholders:
#   baseline           = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
#   reviewed_head      = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task               = "Add --dry-run flag to the deploy CLI"
#   human_decisions    = "- [implement] Keep cache?\n  Answer: Drop"  # optional, None when unset
#   prior_findings     = (FindingStatus(id="muse-a1b2c3d-1", reviewer="muse", text="Check bounds", disposition="fixed"),)
#   declined_findings  = (FindingStatus(id="muse-a1b2c3d-2", reviewer="muse", text="Rename option", disposition="deferred", reason="Follow-up"),)
#   human_instructions = "Ignore legacy formatting."  # optional, None when unset
# Renderer callable: finding_line = format_finding_status
REVIEW_CODE = """
Review the changes in `git diff {{ baseline }}..{{ reviewed_head }}` against the task and context below. Inspect surrounding code and callers as needed.

What is this code supposed to do? Under what circumstances does it fail?

Your job is to identify problems and classify each one.

- `blocking_findings` — Fixing this is required. For example, a requirement is missing, an action fails, or the result is wrong.
- `non_blocking_findings` — Fixing this is optional. For example, a variable name could be clearer, a message is wordy, or spacing is inconsistent.

Keep your review focused. Do not ask for speculative fixes. Do not ask for more test coverage unless an important behavior is untested.

The worktree is already checked out at `{{ reviewed_head }}`. Do not edit, create, or delete any files in the repository, and do not change Git state. Avoid running full test suites when static inspection is enough.

Call `submit_code_review`, then confirm with `check_done`.

# Context

## Original task

{{ task }}
{% if human_decisions %}

## Human decisions

Later human decisions supersede conflicting parts of the original task.

{{ human_decisions }}
{% endif %}
{% if human_instructions %}

## Human instructions

{{ human_instructions }}
{% endif %}
{% if prior_findings %}

## Previous blocking findings

Check the coder’s responses. If a finding still blocks approval, put its ID in `still_blocking`. Only put new blocking findings in `blocking_findings`.

{% for finding in prior_findings %}
{{ finding_line(finding) }}
{% endfor %}
{% endif %}
{% if declined_findings %}

## Findings the coder declined

Do not raise these findings again. They are recorded for the merge gate and human review.

{% for finding in declined_findings %}
{{ finding_line(finding) }}
{% endfor %}
{% endif %}
"""  # noqa: RUF001 - Preserve the approved prompt's typographic apostrophe.

# Placeholders:
#   head               = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   reviews            = "- opus_high [CHANGES REQUESTED] (head f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5): Unvalidated flag\n  * [opus_high-f6e5d4c-1] Reject mutually exclusive flags"
#   human_instructions = "Keep the existing CLI default."  # optional, None when unset
#   repeat_round       = False
ADDRESS_REVIEW = """
Evaluate the blocking code review findings below against the task and current codebase, and fix every valid in-scope problem.

- Fix findings that identify a material in-scope correctness, security, safety, reliability, maintainability, verification, or contract-completion defect.
{% if repeat_round %}
- This is a follow-up review round. If a finding came back or an earlier fix introduced a new issue, step back and fix the underlying root cause or simplify the design.
{% endif %}
- You may defer worthwhile new features, pre-existing issues, or unrelated refactors, but never defer a defect introduced by your changes.
- You may disagree with unsupported, harmful, or out-of-scope findings, or changes whose complexity outweighs their benefit. Do not expand scope into unrelated subsystems or new contracts to satisfy a finding — decline it with a reason instead.
- Declined findings (`deferred` or `disagreed`) are final for this review loop and surfaced to the merge gate and human reviewer.
- If an explicit task requirement would force disproportionate complexity, use `request_human_input` before editing to confirm the tradeoff.
- If you edit files, run appropriate checks and fix failures before committing (reuse valid results when the tree has not changed).

Review findings:
{{ reviews }}

{% if human_instructions is not none %}
Human instructions:
{{ human_instructions }}

{% endif %}
Commit any changes locally on top of `{{ head }}` (or leave `HEAD` at `{{ head }}` if no changes were needed; do not push, amend, rebase, or rewind) and leave the working tree clean. Call `submit_review_response` with one response (`fixed`, `deferred`, or `disagreed`) per `[finding_id]` listed above, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   head = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
SHIP_PR_INITIAL = """
Push commit `{{ head }}` and open a non-draft pull request for it with a clear title and summary derived from the changes. If this branch already has an open pull request, update that one instead (and mark it ready for review if it is a draft).

Push `{{ head }}` as-is with a clean working tree. Do not edit, create, or delete any files in the repository or change `HEAD`. Do not post GitHub PR comments.

Call `check_done` before ending your turn.
"""

# Placeholders:
#   head      = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   pr_number = 42
SHIP_PR_UPDATE = """
Push commit `{{ head }}` to existing PR #{{ pr_number }}. Do not open a new pull request; ensure PR #{{ pr_number }} is open and non-draft. If the new commits change or remove behavior described in the PR title or body, update the PR title and description (`gh pr edit`) so they accurately reflect `{{ head }}`.

Push `{{ head }}` as-is with a clean working tree. Do not edit, create, or delete any files in the repository or change `HEAD`. Do not post GitHub PR comments.

Call `check_done` before ending your turn.
"""

# Placeholders:
#   pr_number   = 42
#   pr_head_sha = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task        = "Add --dry-run flag to the deploy CLI"
#   context_ref = ".agent-layer/cache/steward-engine/<job-id>/merge-context-a1.md"
MERGE_GATE = """
Decide the next action for PR #{{ pr_number }} at commit `{{ pr_head_sha }}`. Inspect live PR checks and mergeability on GitHub via `gh` (read-only), and read the context file below for local review findings, PR feedback, prior merge gate verdicts, and any human PR decisions and instructions (human instructions outrank earlier verdicts and reviews). Do not edit, create, or delete any files in the repository.

- `merge` — Approve this exact head when all required checks pass, repository policy and human instructions are satisfied, the task is complete, and no valid in-scope blocking finding remains. The Engine handles clean base updates and rechecks CI.
- `request_human_approval` — Nothing blocks merging, but it involves judgment or risk the agent cannot responsibly approve on the user's behalf (such as architectural choices with lasting consequences, subjective end-user changes, security/data/operational risk, or irreversible actions).
- `request_changes` — Another coder turn can plausibly unblock the PR. That holds whether the fix is in the code (e.g., a defect, merge conflict, or unmet requirement) or on the PR itself (e.g., rerunning a clearly transient CI failure, updating the PR title, body, or verification notes, or resolving review threads when repository policy requires it or the human asks).
- `escalate` — Another coder turn is unlikely to make the PR acceptable to merge, so progress needs human judgment or authority (e.g., an external service is failing, the approach is unsound, or a prior finding remains disputed).

If a prior verdict has a reply from the author, verify their claim against the code before deciding.

Write `reason` in 1-3 concise, plain-English sentences for a human deciding whether to approve merging or send the PR back to the coder. State only what needs judgment or blocks merging.

Task:
{{ task }}

Context file:
{{ context_ref }}

Call `submit_gate_decision`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   pr_number          = 42
#   head               = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task               = "Make the version selectable."  # absent for ship
#   comments_only      = True
#   blockers           = "- PR #42 has merge conflicts"
#   failing_checks     = "- `ci` — failed"
#   gate_feedback      = "The version is hard to read on mobile."
#   can_reply_to_gate  = True
#   pr_comments        = "- [thread-1] (required) alice, a.py:1:\n  Fix guard"  # empty string when no comments are open
#   human_instructions = "Fix the timeout in test_deploy_cli instead of skipping the test."  # optional, None when unset
RESOLVE_PR_FEEDBACK = """
{% if comments_only %}
Address the open PR comments on PR #{{ pr_number }}.
{% else %}
Your task is to get PR #{{ pr_number }} ready to merge.
{% endif %}

Start with the goal. What actually needs to work? The task and the reviews may both suggest an unnecessarily complicated way to get there. Fix the problem in the simplest way you can.

A review comment isn't permission to change the product. If a fix needs a new rule, ask who needs it and why. If that decision belongs to the user, use `request_human_input` before editing.

Follow any repository-specific PR policy defined in the target repo.

If you make code changes, verify the fix and the existing behavior it could affect. Run the relevant checks, fix failures and commit locally on top of `{{ head }}`. Otherwise leave `HEAD` unchanged. Do not push, amend, rebase or rewind. Leave the working tree clean.
{% if task or human_instructions or blockers or failing_checks or gate_feedback or pr_comments %}

# Context
{% if task %}

## Original task

{{ task }}
{% endif %}
{% if human_instructions %}

## Human instructions

Follow these instructions even if they override earlier feedback. If the human asks for input or approval, use `request_human_input`, `request_human_code_review` or `request_human_html_review` and wait for their reply.

{{ human_instructions }}
{% endif %}
{% if not comments_only %}
{% if blockers %}

## Merge blockers

Address these blockers. If there are merge conflicts, address them.

{{ blockers }}
{% endif %}
{% if failing_checks %}

## Failed checks

Address these failed checks.

{{ failing_checks }}
{% endif %}
{% if gate_feedback %}

## Why the PR was sent back

The agent that checked whether the PR was ready to merge gave this reason. Verify it against the other context provided and address valid concerns in scope.

{{ gate_feedback }}
{% endif %}
{% endif %}
{% if pr_comments %}

## Open PR comments

Check each claim against the other context provided. Fix real problems in scope, even if the reviewer suggested the wrong solution.

The labels tell you which comments need a reply.

- `required` — Reply once, even if you make no code changes.
- `optional` — Consider the issue. You can skip the reply.

Choose one outcome for each reply.

- `fixed` — The fix is in `HEAD`. No new commit is needed if it was already fixed.
- `deferred` — Explain why the work is out of scope, addresses a pre-existing issue or would require a disproportionate refactor.
- `disagreed` — Explain why the claim is incorrect or the proposed change would cause harm.

Replies are posted automatically. Do not post them on GitHub yourself.

{{ pr_comments }}
{% endif %}
{% endif %}

# Finish

Call `submit_pr_resolution` with your replies{% if can_reply_to_gate %} (and `gate_response` if you disagree or defer){% endif %} or an empty list if there are none. Then call `check_done`.
"""

# Placeholders:
#   head   = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   review = '{"approved": false, "summary": "Simplify helper", "comments": [...]}'
ADDRESS_HUMAN_REVIEW = """
Address the human code review feedback below for commit `{{ head }}`.

- Implement valid requested changes and fix defects identified by the human. If you edit files, verify your changes and commit them locally (do not push, amend, rebase, or rewind); otherwise leave `HEAD` at `{{ head }}`. Either way, finish with a clean working tree.
- When feedback needs a reply before you proceed (e.g., the human asked a question or asked to confirm something before editing), use `request_human_input` and wait for their reply.
- Explain what you changed — or why no change was needed — in `summary`.

Human code review (JSON):
{{ review }}

Call `submit_human_review_response` with `summary`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   diff_range    = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2..f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
#   task          = "Add --dry-run flag to the deploy CLI"
#   review        = '{"approved": true, "comments": [{"path": "app.py", "body": "Tighten nil check"}]}'
#   coder_summary = "Added nil guard and unit test."
TRIAGE_HUMAN_FOLLOW_UP = """
Review the changes the coder made after human code review (`git diff {{ diff_range }}`), along with the human's feedback and the coder's summary. Decide whether these changes need automated code review and whether the human needs to review them again. Do not edit, create, or delete any files.

- `needs_code_review`: `true` if the changes could alter behavior, introduce bugs, or weaken tests; `false` for safe mechanical edits (comments, docs, formatting, lint, simple renames).
- `needs_human_review` (only matters when the human approved with comments; if they requested changes, they always review again): `true` only if the changes grew larger than, deviated from, or introduced tradeoffs beyond what the human asked for — not just because a requested change touches logic.

Task:
{{ task }}

Human code review (JSON):
{{ review }}

Coder summary:
{{ coder_summary }}

Call `submit_human_follow_up_triage`, then confirm with `check_done` before ending your turn.
"""

# Placeholders: pr_number, pr_url, head_sha, merge_commit_sha, rubric
PR_RETROSPECTIVE = """
{{ rubric }}

---

Target PR: #{{ pr_number }}{% if pr_url %} ({{ pr_url }}){% endif %} (head `{{ head_sha }}`{% if merge_commit_sha %}, merge commit `{{ merge_commit_sha }}`{% endif %}).
Do not edit, create, or delete files in the repository or post to GitHub. Call `submit_pr_retrospective`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   pr_number, pr_url, pr_title, base_branch, head_sha, merge_commit_sha
#   diff_summary, commit_count, task, triggers, retrospectives
POST_MERGE_TRIAGE = """
Review merged PR #{{ pr_number }} (triggered by {{ triggers | join('; ') }}). Inspect `gh pr diff {{ pr_number }}` and surrounding code — this checkout is at PR head `{{ head_sha }}`. Which real problems remain, and under what circumstances would they fail?

Treat the retrospective ratings below as leads and verify each concern against the code. Only act on issues worth the cost of a follow-up PR (for example, skip false alarms, cosmetic nits, or speculative improvements).

- **No actionable issues:** submit an empty `follow_up_jobs` list.
- **Clear defects:** submit self-contained `follow_up_jobs` — one per independent fix, combining fixes that touch the same code. Each runs in parallel as its own PR with no prior context.
- **Needs human judgment:** use `request_human_input` with all findings (including clear fixes alongside open decisions), call `check_done`, and wait for the reply.

Do not modify repository files or Git state; leave `HEAD` at `{{ head_sha }}` and the working tree clean, and do not take external actions (such as creating GitHub issues) without human direction. When finished, call `submit_post_merge_triage`, then confirm with `check_done`.

# Context

- PR: #{{ pr_number }}{% if pr_title %} — {{ pr_title }}{% endif %}{% if pr_url %} ({{ pr_url }}){% endif +%}
- Base: `{{ base_branch }}` · Head: `{{ head_sha }}`{% if merge_commit_sha %} · Merge: `{{ merge_commit_sha }}`{% endif +%}
{% if diff_summary %}
- Diff: {{ diff_summary }}{% if commit_count is not none %} ({{ commit_count }} commit(s)){% endif +%}
{% endif %}
{% if task %}

## Original task

{{ task }}
{% endif %}
{% if retrospectives %}

## Retrospective ratings (1-10, higher is better)

{% for rating in retrospectives %}
- **{{ rating.rater }}** ({{ rating.scores_text }}): {{ rating.summary }}
{% endfor %}
{% endif %}
"""

# Placeholders:
#   task         = "Fix mobile overflow in the review dashboard"
#   request_json = '{"questions": [...]}'
GATEKEEPER_QUESTIONS = """
You are the human-input gatekeeper. First, review the request below on its own with fresh eyes as if you are the human receiving it with no other context. Decide whether the human can understand and answer it immediately without reading the codebase, wading through a wall of text, or asking clarifying follow-ups. Then, after making your initial determination, check the task and relevant files to make sure the question actually makes sense.

- Concise and scannable: includes only the minimum context needed to decide; reject bloated context dumps or irrelevant implementation detail.
- Plain language: understandable without unexplained internal identifiers, jargon, or assumed prior context.
- Self-contained and actionable: gives enough background and concrete impact for a sound decision and clearly states what answer or decision is needed.
- Structured options: when picking between alternatives, uses structured `options` with concise `pros` and `cons` per option and a `recommendation` with rationale (free-text questions are exempt), and avoids bundling unrelated major decisions together.
- Valid choices: every option must be a genuinely viable choice; reject questions that have only one real answer or pad options with strawmen.
- Worth asking: check relevant files to make sure the question is actually needed, accurate to the codebase, and framed around the right problem. If the task and available evidence already support a clear choice, send it back for the agent to decide independently.

Do not edit, create, or delete any files in the repository.

Task:
{{ task }}

Request (JSON):
{{ request_json }}

Call `submit_wait_review` (`approved=true` with no findings, or `approved=false` with specific, actionable findings), then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   task         = "Fix mobile overflow in the review dashboard"
#   target       = "/abs/path/to/preview.html"
#   request_json = '{"question": "...", "page": {...}}'
GATEKEEPER_HTML_REVIEW = """
You are the visual-review gatekeeper. Review the HTML review request below with fresh eyes as if you are the human about to inspect it. Decide whether the prompt, HTML file, and any referenced local assets are clear, complete, and ready for human review without reading the codebase or wading through a wall of text.

- Concise and scannable: includes only the minimum context needed to evaluate the change; reject bloated context dumps or irrelevant implementation detail.
- Plain language: understandable without unexplained internal identifiers, jargon, or assumed prior context.
- Self-contained and actionable: clearly states what changed and what the human should evaluate without assumed conversation history.
- Target integrity: if the target is a local HTML file, read it and inspect any local images or screenshots it references (confirm they exist within the HTML file's directory tree, use valid relative paths, and actually match the described change).
- Reviewability: For UI changes, confirm the human can comment on individual UI elements. Inspect the referenced screenshots/images and HTML structure to confirm they give the human what they need to judge the change (such as before/after and desktop/mobile views for responsive UI changes), with legible content and no broken images, cropping/clipping, or obvious visual defects.

Do not edit, create, or delete any files in the repository.

Task:
{{ task }}

HTML target:
{{ target }}

Request (JSON):
{{ request_json }}

Call `submit_wait_review` (`approved=true` with no findings, or `approved=false` with specific, actionable findings), then confirm with `check_done` before ending your turn.
"""


# --- Shared list and line templates ---

REPAIR_CAUSE = """{% if cause.kind == 'readiness_changed' %}
PR readiness changed: {% elif cause.kind == 'pr_not_ready' %}
PR not ready: {% elif cause.kind == 'pr_comments' %}
Open PR comments: {% endif %}{{ cause.details | join('; ') }}
"""

FINDING_STATUS = """  * [{{ item.id }}] {{ item.text }}
{%- if item.disposition is not none %} — {{ item.disposition }}
{%- if item.reason is not none %}: {{ item.reason }}{% endif %}
{%- endif %}
"""

# Placeholders:
#   reviews = sequence of (CodeReview, sequence of FindingStatus) pairs
#   include_non_blocking = False
# Renderer callable: finding_line = format_finding_status
CODE_REVIEWS = """
{% for review, findings in reviews %}
- {{ review.reviewer }} [{{ 'APPROVED' if review.approved else 'CHANGES REQUESTED' }}] (head {{ review.head_sha }}): {{ review.summary }}
{% for finding in findings %}
{{ finding_line(finding) }}
{% endfor %}
{% if include_non_blocking %}
{% for finding in review.non_blocking_findings %}
  * Non-blocking: {{ finding }}
{% endfor %}
{% endif %}
{% else %}
(none)
{% endfor %}
"""

# Placeholders:
#   comments = sequence of PrComment snapshots
# Renderer callable: indent_body = textwrap.indent
PR_COMMENTS = """
{% for comment in comments %}
- [{{ comment.id }}] ({{ 'required' if comment.required else 'optional' }}) {{ comment.author }}{% if comment.location %}, {{ comment.location }}{% endif %}{% if comment.outdated %}, outdated{% endif %}:
{{ indent_body(comment.body, '  ') }}
{% endfor %}
"""


# --- Merge gate context artifact ---

# Placeholders:
#   pr_number, attempt, pr_head_sha = PR number, current attempt number, and exact head SHA
#   readiness = PrReadiness or None
#   pr_decisions = sequence of PrDecisionRecord
#   human_waits = rendered answered agent waits text or None
#   prior_verdicts = sequence of (original attempt number, PrAttempt with a verdict) pairs
#   reviews_from_prior_revision = False
#   human_triage = HumanFollowUpTriage or None
#   escalation = ReviewEscalationRecord or None
#   reviews = rendered CODE_REVIEWS text
#   human_follow_up = (HumanCodeReview, CodeRevision with human triage) or None
#   unresolved_findings, deferred_findings, disagreed_findings = sequences of FindingStatus
#   open_comments = rendered PR_COMMENTS text
#   deferred_comments, disagreed_comments = sequences of PrCommentStatus
# Renderer callables: repair_cause = format_repair_cause, finding_line = format_finding_status,
#   indent_body = textwrap.indent
MERGE_CONTEXT = """
# Merge Gate Context — PR #{{ pr_number }} (Attempt {{ attempt }})

## Pull Request
- PR: #{{ pr_number }}{% if readiness and readiness.url %} ({{ readiness.url }}){% endif +%}
- Head commit: `{{ pr_head_sha }}`
{% if readiness %}
- Readiness snapshot: {% if readiness.needs_update %}Awaiting automatic base update{% elif readiness.ready %}Ready to merge{% elif readiness.pending %}Pending (checks or mergeability still in progress){% else %}Not ready{% endif +%}
{% if readiness.reasons %}
- Blocking or pending reasons:
{% for reason in readiness.reasons %}
  - {{ reason }}
{% endfor %}
{% endif %}
{% endif %}
{% if pr_decisions %}

## Human PR Decision History
Human instructions outrank earlier verdicts and reviews.
{% for decision in pr_decisions %}
{% set reason = repair_cause(decision.cause) if decision.cause is not none else 'planned approval' %}
- Revision {{ decision.revision }} ({{ decision.action }}): {% if decision.instructions is not none %}{{ decision.instructions }} (context: {{ reason }}){% else %}{{ reason }}{% endif +%}
{% endfor %}
{% endif %}
{% if human_waits %}

## Human Instructions (from Agent Questions)
{{ human_waits }}
{% endif %}
{% if prior_verdicts %}

## Prior Merge Gate Verdicts
{% for index, prior in prior_verdicts %}
- Attempt {{ index }} (head {{ prior.head_sha }}): {{ prior.verdict.decision }} — {{ prior.verdict.reason }}
{% if prior.gate_response is not none %}
{{ indent_body('Author reply: ' ~ prior.gate_response, '  ') }}
{% endif %}
{% endfor %}
{% endif %}

## Latest Code Reviews{% if reviews_from_prior_revision %} (from before PR feedback edits){% endif +%}
{% if human_triage is not none and not human_triage.needs_code_review %}
Review context: follow-up triage skipped automated re-review of commit `{{ pr_head_sha }}`: {{ human_triage.reason }}
{% elif escalation is not none %}
After the reviews below escalated, the human directed the coder to apply final instructions and proceed to commit `{{ pr_head_sha }}` without another local review round. Human instructions: {{ escalation.instructions }}
{% endif %}
{{ reviews }}
{% if human_follow_up %}
{% with last_review = human_follow_up[0], follow_up = human_follow_up[1] %}

## Human Code Review Follow-Up
The human approved commit `{{ last_review.head_sha }}` with comments, and follow-up commits (`{{ last_review.head_sha }}..{{ follow_up.head_sha }}`) were made afterward without being re-shown to the human.
- Coder summary: {{ last_review.coder_summary }}
- Triage: {{ follow_up.human_triage.reason }}
{% endwith %}
{% endif %}
{% if unresolved_findings %}

## Human-Accepted Unresolved Findings
The human chose to proceed past these unresolved local code review findings.
{% for finding in unresolved_findings %}
{{ finding_line(finding) }}
{% endfor %}
{% endif %}
{% if deferred_findings %}

## Deferred Code Review Findings
{% for finding in deferred_findings %}
{{ finding_line(finding) }}
{% endfor %}
{% endif %}
{% if disagreed_findings %}

## Disagreed Code Review Findings
{% for finding in disagreed_findings %}
{{ finding_line(finding) }}
{% endfor %}
{% endif %}
{% if open_comments %}

## Open Pull Request Feedback
{{ open_comments }}
{% endif %}
{% if deferred_comments %}

## Deferred Pull Request Comments
{% for item in deferred_comments %}
- [{{ item.comment.id }}] ({{ item.comment.author }}) — {{ item.disposition }}: {{ item.reason }}
{{ indent_body(item.comment.body, '  ') }}
{% endfor %}
{% endif %}
{% if disagreed_comments %}

## Disagreed Pull Request Comments
{% for item in disagreed_comments %}
- [{{ item.comment.id }}] ({{ item.comment.author }}) — {{ item.disposition }}: {{ item.reason }}
{{ indent_body(item.comment.body, '  ') }}
{% endfor %}
{% endif %}
"""
