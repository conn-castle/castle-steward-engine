"""Jinja2 templates for the cleanup workflow."""

# Placeholders:
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   update      = False  # True once an earlier audit's report has been copied to report_path
AUDIT_INTERFACES = """
Use the `interface-audit` skill{% if update %} with `--update {{ report_path }}`{% endif %} to audit this repository, and save the report to `{{ report_path }}`. Do not change any other files or Git state.

Call `submit_interface_audit`, then confirm with `check_done` before ending your turn.
"""

# Placeholders:
#   phase       = "interfaces"  # or "condense" or "dead_code"
#   report_path = "/jobs/1f0c/artifacts/interface-audit-w1.md"
#   unmerged    = (CleanupOutcome(...),)  # earlier tasks that ended without a merged PR
PLAN_WAVE = """
Choose cleanup tasks in this repository for other agents to do. Your job is only to plan: do not change any files or Git state. After you submit, each task goes to its own coding agent, and they all work at the same time.

{% if phase == 'interfaces' %}
Read the interface audit at `{{ report_path }}` and choose which of its findings are worth fixing. In each task, name the finding and give the report path so the coding agent can read it.
{% elif phase == 'condense' %}
Look for code and tests that could be much shorter without changing behavior or losing useful test coverage.
{% elif phase == 'dead_code' %}
Look for code, tests, styles, and config that nothing uses. Check for indirect uses, such as dynamic imports and external callers. Submit at most one task.
{% endif %}

Only choose work that is clearly worth doing. Choosing nothing is fine. Describe what each task should achieve and let the coding agent decide how. No two tasks may change the same files.
{% if unmerged %}

These earlier tasks were not merged. Only choose one again if you change it to fix what went wrong:

{% for outcome in unmerged %}
- {{ outcome.item.title }}{% if outcome.task_check_concern %}: {{ outcome.task_check_concern }}{% endif +%}
{% endfor %}
{% endif %}

Call `submit_cleanup_plan`, then confirm with `check_done` before ending your turn.
"""

# The task given to each coding job. The first line is also the job's title in the dashboard.
# Placeholders:
#   item = CleanupItem(title="Merge the two retry helpers", task="...", paths=("src/retry.py",))
CHILD_TASK = """
{{ item.title }}

{{ item.task }}

Other agents are changing this repository at the same time. To avoid conflicts, keep your changes to these paths where you can:
{% for path in item.paths %}
- `{{ path }}`
{% endfor %}
"""
