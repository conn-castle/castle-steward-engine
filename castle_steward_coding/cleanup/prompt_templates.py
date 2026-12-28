"""Jinja2 templates for the cleanup workflow.

Every wave starts a new auditor session and a new planner session, both on the agent `start_wave`
picks. A session continues only within its own step (e.g., after a human reply).
"""

# Placeholders:
#   instructions = Bundled skill body and references for this audit
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   update      = False  # True once an earlier audit's report has been copied to report_path
AUDIT_INTERFACES = """
{{ instructions }}

Use the `interface-audit` instructions and references above{% if update %} with `--update {{ report_path }}`{% endif %} to audit this repository, and save the report to `{{ report_path }}` instead of the default location and filename. Do not edit, create, or delete any other files or mutate Git state.
{% if update %}
The previous wave's original report is preserved separately. If the update guide calls for a fresh audit, leave that original unchanged and replace this wave's copy at `{{ report_path }}` with the fresh report.
{% endif %}

Set `has_findings_to_fix` to `true` only if the report has material interface improvements clearly worth dedicated pull requests; otherwise set it to `false`.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   phase       = "interfaces"  # or "condense"
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   merged      = (CleanupOutcome(...),)  # merged tasks since the current audit (interfaces) or phase
#   unmerged    = (CleanupOutcome(...),)  # earlier tasks that were stopped or abandoned
PLAN_WAVE = """
{% if phase == 'interfaces' %}
Read the interface audit at `{{ report_path }}` and plan this batch strictly from the findings recorded in that report. Do not hunt for new bugs or issues outside the audit.
{% elif phase == 'condense' %}
Find anything in this repository that is unused or can be made significantly smaller without losing value or changing behavior. Verify something is truly unused before proposing to remove it.
{% endif %}

Each task starts its own coding workflow to implement, review, and merge a separate pull request. Do not edit, create, or delete any files in the repository or mutate Git state.

- `title` — Short name for the change (e.g., "Merge the two retry helpers").
- `task` — What is wrong and what the result should be, in a few sentences. The coder has not seen your research, so include what they need to know, but let them decide how to implement it.{% if phase == 'interfaces' %} Include the audit report path and row ID.{% endif +%}
{% if phase == 'interfaces' %}
- `audit_rows` — Row IDs from the interface audit that this task addresses (e.g., `["C3"]`).
{% endif %}
- `final_wave` — Set to `true` if this batch should be the last wave {% if phase == 'interfaces' %}on the current audit{% else %}in this phase{% endif %} (or if `items` is empty).

All tasks in this batch run in parallel, so do your best to avoid ones that depend on each other or would cause non-trivial merge conflicts (some file overlap is fine). Hold conflicting or dependent work for the next round.

Only submit tasks that are clearly worth doing.{% if phase == 'interfaces' %} Each merged wave makes the audit report and its scores more out of date, so keep that in mind when deciding whether to keep going; ending this audit cycle triggers an updated interface audit so the workflow can re-evaluate the codebase and continue if anything material remains.{% else %} If there are none, submit an empty `items` list.{% endif %}
{% if merged %}

Already merged in this {% if phase == 'interfaces' %}audit (treat these as done unless a recorded audit finding is still unresolved; confirm any finding still exists in current code before proposing it){% else %}phase (treat these as done){% endif %}:
{% for outcome in merged %}
- {% if outcome.item.audit_rows %}[{{ outcome.item.audit_rows | join(', ') }}] {% endif %}{{ outcome.item.title }}{% if outcome.pr_number %} (PR #{{ outcome.pr_number }}){% endif +%}
{% endfor %}
{% endif %}
{% if unmerged %}

Earlier tasks that were stopped or abandoned (do not resubmit an abandoned task; only resubmit a stopped task if you re-scope it to address the concern):
{% for outcome in unmerged %}
- {% if outcome.item.audit_rows %}[{{ outcome.item.audit_rows | join(', ') }}] {% endif %}{{ outcome.item.title }} — {% if outcome.phase == 'abandoned' %}abandoned by human{% elif outcome.stop_reason %}{{ outcome.stop_reason }}{% else %}stopped without merging{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""
