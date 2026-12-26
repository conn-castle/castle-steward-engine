"""Jinja2 templates for the cleanup workflow."""

AUDIT_INTERFACES = """
Use the `interface-audit` skill to audit this repository at `{{ base_sha }}`.

{% if update %}
Run it with `--update {{ report_path }}` to refresh the existing report in place.
{% else %}
Run a fresh audit and save the report at `{{ report_path }}`.
{% endif %}

Do not modify any repository files or Git state. Write only the report at `{{ report_path }}`.

Call `submit_interface_audit` with:

- `has_candidates` — `true` if the report has credible improvement candidates or bugs worth fixing. `false` if it concludes `no-material-improvement` and no bugs remain.
- `summary` — A short summary of the result.

Then confirm with `check_done` before ending your turn.
"""

PLAN_WAVE = """
Plan the next wave of parallel `code-and-ship` jobs for this repository at `{{ base_sha }}`. Each item becomes one job that implements, reviews and merges its own pull request. Do not modify any repository files or Git state.

# Goal

{% if phase == 'interfaces' %}
Improve the interfaces between components. Work from the improvement candidates and any bugs in the audit report at `{{ report_path }}`. Point each task to that report path and the relevant row IDs.
{% elif phase == 'condense' %}
Find production code and tests that can be made meaningfully smaller without changing behavior or losing behavioral coverage. Each item should target a clear net reduction in lines of code.
{% else %}
Find unused code, tests, styles, and config. Before proposing a deletion, check dynamic entry points, exports, and external callers to verify that nothing uses it. Submit at most one deletion item, or none if only trivial dead lines remain.
{% endif %}

# Rules

- Keep each `task` short and lead with the outcome. Let the coder pick the structure.
- Include only items that are clearly worth their cost. If there are none, submit an empty list.
- Separate standalone bug fixes from structural refactors.
- Keep `paths` strictly disjoint across items, because the jobs run in parallel. Include the callers, shared schemas, and shared tests each item touches. Hold overlapping work for a later wave.
- Do not propose an item again if a human stopped or abandoned it, unless you re-scope it to address the recorded reason.
- Use `request_human_input` only for a real architectural tradeoff that would be costly to undo.
{% if history %}

# Earlier waves

{% for wave in history %}
- Wave {{ loop.index }} (`{{ wave.phase }}` at `{{ wave.base_sha }}`): {{ wave.summary }}
{% for outcome in wave.outcomes %}
  - {{ outcome_line(outcome) }}
{% endfor %}
{% endfor %}
{% endif %}

# Finish

Call `submit_cleanup_plan` with a short `summary` and your `items`, then confirm with `check_done` before ending your turn.
"""

CHILD_TASK = """
{{ item.title }}

{{ item.task }}

Planned scope (other cleanup jobs may be changing the rest of the repository in parallel):
{% for path in item.paths %}
- `{{ path }}`
{% endfor %}
"""

OUTCOME = """
{{ outcome.item.title }} — {{ 'merged' if outcome.pr_merged else outcome.phase ~ ' without merging' }}
{%- if outcome.pr_number %} (PR #{{ outcome.pr_number }}{% if outcome.pr_url %}, {{ outcome.pr_url }}{% endif %}){% endif %}
{%- if outcome.task_check_concern %}. Stopped by the task check: {{ outcome.task_check_concern }}{% endif %}
"""
