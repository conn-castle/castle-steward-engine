"""Jinja2 templates for the cleanup workflow."""

# Placeholders:
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   update      = False  # True once an earlier audit's report has been copied to report_path
AUDIT_INTERFACES = """
Use the `interface-audit` skill{% if update %} with `--update {{ report_path }}`{% endif %} to audit this repository, and save the report to `{{ report_path }}`. Do not edit, create, or delete any other files or mutate Git state.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   phase       = "interfaces"  # or "condense" or "dead_code"
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   unmerged    = (CleanupOutcome(...),)  # earlier tasks that ended without a merged PR
PLAN_WAVE = """
{% if phase == 'interfaces' %}
Read the interface audit at `{{ report_path }}` and decide which improvements and bug fixes are worth making. Submit one task for each.
{% elif phase == 'condense' %}
Find production code and tests in this repository that can be made significantly smaller without changing behavior or losing meaningful test coverage. Submit one task for each opportunity.
{% elif phase == 'dead_code' %}
Find production code, tests, styles, and config in this repository that nothing uses. Check exports, dynamic imports, and external callers before deciding that something is unused. Submit one task to delete all of it.
{% endif %}

A separate coder implements each task and opens its own pull request. Do not edit, create, or delete any files in the repository or mutate Git state.

- `title` — Short name for the change (e.g., "Merge the two retry helpers").
- `task` — What is wrong and what the result should be, in a few sentences. Let the coder decide how to implement it.{% if phase == 'interfaces' %} Include the audit report path and row ID.{% endif +%}

Only submit tasks that are clearly worth a pull request. If there are none, submit an empty `items` list.
{% if unmerged %}

Previous tasks that did not merge (do not resubmit one unless your version fixes what went wrong):
{% for outcome in unmerged %}
- {{ outcome.item.title }}{% if outcome.task_check_concern %}: {{ outcome.task_check_concern }}{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""
