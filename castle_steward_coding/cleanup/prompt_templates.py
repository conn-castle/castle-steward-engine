"""Jinja2 templates for the cleanup workflow.

Every wave starts a new auditor session and a new planner session, both on the agent `start_wave`
picks. A session continues only within its own step (e.g., after a human reply).
"""

# Placeholders:
#   report_path          = "/jobs/1f0c/artifacts/interface-audit-w2.md"
#   previous_report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"  # None on the first audit
AUDIT_INTERFACES = """
You are the interface auditor, the first agent in a multi-step cleanup workflow. Your sole job is to audit this repository with the `interface-audit` skill and save the report to `{{ report_path }}`. Next, a planner reads your report and turns the findings worth fixing into coding tasks. Do not edit, create, or delete any other files or mutate Git state.
{% if previous_report_path %}

Refresh the previous audit's report by running the skill with `--update {{ previous_report_path }}`, but save the result to `{{ report_path }}` and leave the previous report unchanged.
{% endif %}

Set `has_candidates` to `false` only if the report has no improvements or bugs worth fixing. The workflow then skips the planner and moves on.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   phase       = "interfaces"  # or "condense" or "dead_code"
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   unmerged    = (CleanupOutcome(...),)  # earlier tasks that ended without a merged PR
PLAN_WAVE = """
You are the planner in a multi-step cleanup workflow. Your sole job is to decide what to clean up and write the coding tasks. After you submit, each task starts its own coding workflow, where other agents implement it, review it, and merge it as a separate pull request. Do not edit, create, or delete any files in the repository or mutate Git state.

{% if phase == 'interfaces' %}
Another agent just audited this repository's interfaces. Read its report at `{{ report_path }}` and decide which improvements and bug fixes are worth making. Submit one task for each.
{% elif phase == 'condense' %}
Find production code and tests in this repository that can be made significantly smaller without changing behavior or losing meaningful test coverage. Submit one task for each opportunity.
{% elif phase == 'dead_code' %}
Find production code, tests, styles, and config in this repository that nothing uses. Check exports, dynamic imports, and external callers before deciding that something is unused. Submit one task to delete all of it.
{% endif %}

- `title` — Short name for the change (e.g., "Merge the two retry helpers").
- `task` — What is wrong and what the result should be, in a few sentences. The coder has not seen your research, so include what they need to know, but let them decide how to implement it.{% if phase == 'interfaces' %} Include the audit report path and row ID.{% endif +%}

{% if phase != 'dead_code' %}
All tasks run at the same time, so do your best to avoid ones that would cause non-trivial merge conflicts with each other. Some file overlap is fine.

{% endif %}
Only submit tasks that are clearly worth a pull request. If there are none, submit an empty `items` list.
{% if unmerged %}

Previous tasks that did not merge (do not resubmit one unless your version fixes what went wrong):
{% for outcome in unmerged %}
- {{ outcome.item.title }}{% if outcome.task_check_concern %}: {{ outcome.task_check_concern }}{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""
