"""Jinja2 templates for the cleanup workflow.

Each cycle runs one fresh auditor session, then one planner session per phase (`interfaces` and
`condense`) that plans all waves up front and continues into `update_waves` between waves.
"""

# Placeholders:
#   instructions = Bundled skill body and references for this audit
#   report_path  = "/jobs/1f0c/artifacts/interface-audit-c1.md"
#   update       = False  # True once an earlier cycle's report has been copied to report_path
AUDIT_INTERFACES = """
{{ instructions }}

Use the `interface-audit` instructions and references above{% if update %} with `--update {{ report_path }}`{% endif %} to audit this repository, and save the report to `{{ report_path }}` instead of the default location and filename. Do not edit, create, or delete any other files or mutate Git state.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Shared by both planners. unmerged contains earlier stopped or abandoned tasks.
PLAN_WAVES = """
Submit an ordered list of `waves`. Each task becomes a separate pull request. Put independent tasks in the same wave and separate dependencies or likely merge conflicts into a later wave (some file overlap is fine). Give each task enough context for a separate coding agent to understand the problem and desired outcome, while letting it choose how to implement it. You cannot add tasks later. Submit an empty `waves` list if nothing justifies a pull request. Do not edit, create, or delete any files or mutate Git state.
{% if unmerged %}

Earlier tasks that were stopped or abandoned (never resubmit an abandoned task or one with an open PR; only resubmit a stopped task if you re-scope it to address the concern):
{% for outcome in unmerged %}
- {{ outcome.item.title }} — {% if outcome.phase == 'abandoned' %}abandoned by human{% elif outcome.stop_reason %}{{ outcome.stop_reason }}{% else %}stopped without merging{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   report_path = "/jobs/1f0c/artifacts/interface-audit-c1.md"
#   instructions = rendered PLAN_WAVES text
PLAN_INTERFACES = """
Read the interface audit at `{{ report_path }}` and plan the worthwhile cleanup tasks strictly from the findings recorded in that report. Do not hunt for new bugs or issues outside the audit. Include the audit report path and affected row IDs in each task. Avoid product behavior changes when possible; if one is needed, obtain human approval before including it.

{{ instructions }}
"""

# instructions = rendered PLAN_WAVES text
PLAN_CONDENSE = """
Find anything in this repository that is unused or can be made significantly smaller without losing value or changing behavior, and plan the worthwhile cleanup tasks. Verify something is truly unused before proposing to remove it.

{{ instructions }}
"""

# Placeholders:
#   outcomes          = (CleanupOutcome(...),)  # results of the wave that just finished
#   previous_base_sha = "abc1234..."            # base commit before the previous wave
#   base_sha          = "def5678..."            # refreshed base commit after the previous wave
#   remaining_waves   = ((CleanupItem(...),),)  # planned waves still waiting to run
UPDATE_WAVES = """
The latest wave just finished. Here are the outcomes:
{% for outcome in outcomes %}
- [{{ outcome.item.id }}] {{ outcome.item.title }} — {% if outcome.pr_merged %}merged{% if outcome.pr_number %} (PR #{{ outcome.pr_number }}){% endif %}{% elif outcome.phase == 'abandoned' %}abandoned by human{% elif outcome.stop_reason %}{{ outcome.stop_reason }}{% else %}stopped without merging{% endif +%}
{% endfor %}

{% if previous_base_sha and previous_base_sha != base_sha %}
The detached worktree has been updated to `{{ base_sha[:7] }}` (previous base `{{ previous_base_sha[:7] }}`). Inspect what changed in `{{ previous_base_sha[:7] }}..{{ base_sha[:7] }}` for areas touched by the remaining waves.
{% else %}
No changes landed on the base branch (`{{ base_sha[:7] }}`).
{% endif %}

Remaining planned waves:
{% for wave in remaining_waves %}
Wave {{ loop.index }}:
{% for item in wave %}
- [{{ item.id }}] {{ item.title }}
{% endfor %}
{% endfor %}

Review the remaining waves against the updated codebase and outcomes above. Return the remaining waves by ID (reordering if needed). Drop tasks that are already resolved, invalidated, or blocked by an unmerged prerequisite. If a remaining task needs updating after the latest wave (for example, to remove work that is no longer needed or reflect moved files or changed interfaces), provide an updated `task` (and `title` if needed) to replace it; omit them to keep the existing text. Do not add new tasks, edit files, or mutate Git state.

Call `submit_wave_update`, then confirm with `check_done` before ending your turn.
"""
