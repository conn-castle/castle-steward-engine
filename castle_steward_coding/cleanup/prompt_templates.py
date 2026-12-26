"""Jinja2 templates for the cleanup workflow."""

# Placeholders:
#   report_path          = "/jobs/1f0c/artifacts/interface-audit-w3.md"
#   previous_report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"  # None on the first audit
AUDIT_INTERFACES = """
Use the `interface-audit` skill{% if previous_report_path %} by copying `{{ previous_report_path }}` to `{{ report_path }}` and running `--update {{ report_path }}`{% else %} to audit this repository and save the report to `{{ report_path }}`{% endif %}. Do not edit, create, or delete any other files or mutate Git state.

Set `has_findings_to_fix` to `false` only if the report has no improvements or bugs worth fixing.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   phase       = "interfaces"  # or "condense"
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   merged      = (CleanupOutcome(...),)  # this audit or condense phase
#   unmerged    = (CleanupOutcome(...),)  # earlier tasks that ended without a merged PR
PLAN_WAVE = """
{% if phase == 'interfaces' %}
Read the interface audit at `{{ report_path }}` and decide which improvements and bug fixes should be done in this batch.
{% elif phase == 'condense' %}
Find anything in this repository that is unused or can be made significantly smaller without losing value or changing behavior. Verify something is truly unused before proposing to remove it.
{% endif %}

Each task starts its own coding workflow to implement, review, and merge a separate pull request. Do not edit, create, or delete any files in the repository or mutate Git state.

- `title` — Short name for the change (e.g., "Merge the two retry helpers").
- `task` — What is wrong and what the result should be, in a few sentences. The coder has not seen your research, so include what they need to know, but let them decide how to implement it.{% if phase == 'interfaces' %} Include the audit report path and row ID.{% endif +%}
{% if phase == 'interfaces' %}
- `audit_rows` — Row IDs from the interface audit that this task addresses (e.g., `["C3"]`).
{% endif %}

All tasks in this batch run in parallel, so do your best to avoid ones that depend on each other or would cause non-trivial merge conflicts (some file overlap is fine). Hold conflicting or dependent work for the next round—you will be called again after this batch merges.

Only submit tasks that are clearly worth doing. If there are none, submit an empty `items` list.
{% if merged %}

Already merged in this {% if phase == 'interfaces' %}audit{% else %}phase{% endif %} (treat as done unless current code still shows a remaining gap; verify findings against the current repository before proposing them):
{% for outcome in merged %}
- {% if outcome.item.audit_rows %}[{{ outcome.item.audit_rows | join(', ') }}] {% endif %}{{ outcome.item.title }}{% if outcome.pr_number %} (PR #{{ outcome.pr_number }}){% endif +%}
{% endfor %}
{% endif %}
{% if unmerged %}

Earlier tasks that were stopped or abandoned (do not resubmit an abandoned task; only resubmit a stopped task if you re-scope it to address the concern):
{% for outcome in unmerged %}
- {% if outcome.item.audit_rows %}[{{ outcome.item.audit_rows | join(', ') }}] {% endif %}{{ outcome.item.title }} — {% if outcome.task_check_concern %}stopped by task check: {{ outcome.task_check_concern }}{% else %}abandoned by human{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""
