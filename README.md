# Castle Steward Engine

Durable, crash-resumable workflow engine driven through the Agent Layer CLI (`al dispatch`),
paired with the sibling `castle_steward_coding` workflow package registered via Python entry
points (`castle_steward_engine.workflows`).

## Architecture

- `castle_steward_engine`: Generic workflow SDK, SQLite state store + LangGraph checkpointing,
  thin `al -q dispatch` client, per-session stdio MCP server (session files + completion checks;
  never touches SQLite), and `stew-engine` CLI. Never imports workflow packages.
- `castle_steward_coding`: Declarative coding workflows registered via entry points: combined
  `code-and-ship` (`resolve_setup -> coordinate -> high-only check_task -> assign_agents -> record_baseline -> implement ->
  parallel review -> optional simplify_pass -> optional human code review -> ship -> merge gate ->
  exact-head merge -> verify -> cleanup`) alongside
  separately runnable `code` (local implementation, bounded code-review loop, optional
  `simplify_pass`, and optional human code review) and `ship` (PR
  shipment, readiness, merge gate, feedback resolution, exact-head merge,
  and cleanup; `code` and `ship` do not chain statefully). Consolidates `coordinate`, `triage_human_follow_up`, and `merge_gate` under a
  fresh-session `orchestrator` role paired with deterministic, quota-aware coder, simplifier, and
  cross-family reviewer routing. On revision 0, a fresh-session `simplify_pass` can run when
  automated code review ends and added lines exceed `simplify_min_lines` (default `50`).
  It uses `astra_high` for Claude coders, `fable_high` for Codex coders, or whichever has the
  lower usage rate otherwise. `neon_high` is the last resort when neither is usable. Automatic jobs
  fail if none of the three is usable. Before the pass runs, `simplify_gate` re-checks live quota,
  excludes providers that failed during code review, and reassigns the simplifier if needed. A
  manual simplifier is never replaced: the job fails if it can no longer run. The package separates internal state (`models.py`), deterministic routing (`routing.py`),
  agent-facing MCP tool contracts (`tools.py`), human wait definitions (`waits.py`), and pure
  agent-facing prompt templates (`prompt_templates.py`). Imports only top-level
  `castle_steward_engine` public exports.
- Every agent turn completes either by submitting a validated Pydantic payload through a
  per-session MCP tool (or `request_human_input` / `request_human_code_review` / `request_human_html_review`)
  verified by `check_done`, or via a check-only `check_done` callback that verifies live
  external state (such as Git commits and GitHub PRs); agent text output is never parsed.

## Public SDK

Workflows import exclusively from `castle_steward_engine`:
`Workflow`, `Graph`, `Role`, `Turn`, `SandboxMode`, `Wait`, `waits`, `NonBlankStr`, `JobInfo`,
`JobLabel`, `AgentSpec`, `AvailableAgent`, `QuotaReading`, `QuotaSnapshot`, `AppendList`, `END`,
`load_workflows`, `load_workflow`.

`Turn(sandbox=SandboxMode.ISOLATED, ...)` starts the session with `al dispatch start --sandbox
isolated`; the default `SandboxMode.HOST` passes no flag. Agent Layer enforces the sandbox, so an
isolated turn fails until the installed Agent Layer build supports that flag. A session cannot
switch modes.

For exclusive access, use `g.step("publish", publish, serialize_by=lambda s: s.target)`.
Steps with the same nonblank key in one Engine database run one at a time in the
order they reach the queue. A step keeps its place and original UTC start time
(`job.step_started_at`) across restarts until its result is checkpointed. External
writes still need to be safe to replay. Fan-out targets cannot be serialized.

The SDK also exports agent routing primitives for workflow-defined profiles. `resolve_agent`
checks session MCP support and fills model and reasoning defaults, `agent_label` formats the
target, and `filter_for_skills` narrows the available pool for roles that scope skills.
`is_usable` checks availability and quota blocks. `lowest_ratio` prefers known pace ratios at
or below `ON_BUDGET_PACE_RATIO` (1.0), then unknown readings, then over-budget readings.
`fill_agent_shortfall` uses that ranking to add distinct agent families from a caller-defined
pool. `Candidate` records a profile's availability and quota for assignment diagnostics.
If you previously imported `Candidate` from `castle_steward_coding`, switch to
`from castle_steward_engine import Candidate`.

Human waits use a 3-type Input -> Output contract in `castle_steward_engine.waits`:
`QuestionsWait -> QuestionsReply` (one or more free-text or selectable-option questions, with
optional per-question context and off-menu "Other" replies), `CodeReviewWait -> CodeReviewReply`
(`CommitDiff | WorkingTreeDiff | PatchFile`, plus an optional labeled `alternate_diff` the human can
open alongside `diff`; submitting either answers the wait and closes the other), and `HtmlReviewWait -> HtmlReviewReply`
(`File | Link`). Every wait carries shared header fields (`context`, `links`, `is_escalation`,
`version`, plus workflow-only presentation fields `badge`, `subject`, `stats`, `meta`, and
`details`); `Graph.wait` statically pairs each wait variant with
its exact reply type, and roles with `can_ask_human=True` expose three built-in MCP tools
(`request_human_input`, `request_human_code_review`, `request_human_html_review`). Engine callers can pass an
optional `version` consistency guard to `Engine.reply()` (raising `StaleWaitError` on mismatch)
or `--wait-version` on `stew-engine reply`.

For live observability, the engine appends Pydantic-validated `RunEvent` records
(job, step, agent turn, wait, and reply lifecycle events) to the canonical `events` table in
`<state_dir>/engine.db` without affecting checkpoint resume durability. Read them with
`Engine.events(job_id, after_seq=..., limit=...)` (`events`, `RunEvent`, and `TurnUsage` are
re-exported from `castle_steward_engine`). When `al dispatch` reports per-invocation token/cost
usage (`agent-layer >= v1.9.0`), the engine persists `cost_usd` and `usage_json` on each `turns`
row, includes `usage` on `TurnCompletedEvent`, and sums reported turn costs onto
`JobSummary.cost_usd` / `JobStatus.cost_usd` (if `al dispatch cancel` returns before the worker
finalizes partial usage, a cancelled turn may omit `usage`).

For deterministic in-process workflow tests without real LLMs or `al` subprocesses, import the
public test harness (`FakeAgentLayer`, `FakeTurnContext`, `FakeTurnOutcome`, `SimulatedCrash`)
explicitly from `castle_steward_engine.testing`.

## CLI

```bash
stew-engine workflows
stew-engine start code-and-ship [--job-id <uuid>] --input '{"task": "...", "checkout": "/path/to/repo"}'
stew-engine start code [--job-id <uuid>] --input '{"task": "...", "checkout": "/path/to/repo"}'
stew-engine start ship [--job-id <uuid>] --input '{"checkout": "/path/to/repo", "difficulty": "medium"}'
stew-engine run <job_id>
stew-engine inspect <job_id>
stew-engine inspect <job_id> --waits
stew-engine events <job_id> [--after-seq N] [--limit N]
stew-engine reply <job_id> <wait_id> --value '{"answers": [{"choice": "approve"}]}' [--wait-version <version>]
stew-engine pause <job_id>
stew-engine resume <job_id>
stew-engine abandon <job_id>
stew-engine jobs [--phase PHASE] [--group GROUP] [--workflow NAME]
stew-engine check
stew-engine serve [--host 127.0.0.1] [--port 8420] [--max-runners 16] [--allow-host HOST] [--allow-non-loopback]
stew-engine mcp --session-dir <session_dir>
stew-engine version
stew-engine install-launcher
stew-engine update [--wheel <path>] [--extra-wheel <path> | --clear-extra-wheel]
stew-engine rollback
```

`stew-engine workflows` also lists `single-agent-code`, a benchmark-only single-agent `code` workflow.

## Coding Workflow Configuration & Routing

CLI and HTTP jobs for `code`, `code-and-ship`, and `ship` read an optional
`$XDG_CONFIG_HOME/castle-steward-engine/coding-policies.toml` (under `~/.config` by default).
Relative `XDG_CONFIG_HOME` values are ignored. Set `STEW_ENGINE_CODING_POLICY_FILE` to a
nonempty path to require a specific file.

```toml
[defaults]
require_human_code_review = true

[repos."owner/project"]
allow_unattended_merge = true
merge_method = "squash"
allowed_skills.coder = ["playwright"]
```

Use the GitHub `origin` owner/repo (case-insensitive, omit `.git`) or the exact main
checkout directory name, including for linked worktrees. For linked worktrees where Git
reports a separate metadata directory instead of the main checkout, use the GitHub key.
Invalid overrides or multiple matches fail setup.
Setup applies built-ins, `STEW_ENGINE_CODING_*`, `[defaults]`, the matching repo, then non-null
`input.config` fields. Later values win. `allowed_skills` merges per role and `routing` replaces
the full policy. TOML supports skill lists (`[]` disables all) but has no null value.
To load all skills for a role, set it to JSON `null` in `input.config.allowed_skills`
or `STEW_ENGINE_CODING_ALLOWED_SKILLS`. Resumed jobs use the checkpointed `CodingConfig`.

- **Upgrading routing configuration:** Remove retired keys (`profiles.grok`, `profiles.sol_high`,
  `profiles.sol_xhigh`, `profiles.carbon_high`, `low_grok_max_ratio`, `low_codex_min_ratio`) from
  `STEW_ENGINE_CODING_ROUTING` JSON and any per-job `input.config.routing` overrides (Codex profiles
  are now `profiles.astra_medium` and `profiles.astra_high`). Low-difficulty routing uses the shared
  on-budget pace threshold of `1.0`. Finish queued and in-progress coding jobs before upgrading an
  unversioned installation, including an editable checkout. Versioned installations continue active
  jobs on the engine version recorded when the job started; if you set a shared
  `STEW_ENGINE_CODING_ROUTING` override, let queued jobs finish setup before switching it to new
  profile keys.
- **Rollback with waiting jobs.** Let serialized steps finish before rolling back to a version
  without this feature. An older supervisor repeatedly starts waiting jobs until their turn,
  wasting workers and adding extra events to the job history.
- **Coding prerequisites.** For `code`, `code-and-ship`, `ship`, and `single-agent-code`, use
  Agent Layer v1.10.0 or newer in the target checkout. Run `al inspect --json` there to verify
  that User Config is active and both `rules.md` and `rules-personal.md` are active at user scope.
  Project instructions with the same names shadow the required user copies. The `playwright`
  skill and every skill listed in a role allowlist must be active at user or project scope.
  Set `mode = "yolo"` under `[approvals]` in `.agent-layer/config.toml` and run `al sync`.
  Preflight checks this mode and, for jobs that can use Codex, linked worktree trust.
  Enabled Codex can report a trust failure even while unavailable.
  Follow the fix in `al -q dispatch options`. Engine skips checks older CLIs omit.
- **Per-role skill scoping:** `CodingConfig.allowed_skills` (`RoleSkills`, configurable via
  `STEW_ENGINE_CODING_ALLOWED_SKILLS` JSON) passes skill allowlists through to
  `al dispatch start` for `orchestrator`, `coder`, and `reviewer`. Each role defaults to `()`
  (JSON `[]`), which passes `--no-skills`. An allowlist such as `{"coder": ["playwright"]}`
  passes one `--allow-skill` flag per skill for that role. Set a role to `None` (JSON `null`) to
  load all active skills. Every non-`null` role, including the default `()`, needs agents
  reporting `session_skills=True`: the orchestrator must support it, and coder, simplifier, and
  reviewer routing only considers agents that do (others are skipped). Setup fails fast when the
  orchestrator lacks support or too few agents qualify: at least 1 coder and 2 reviewers, or 3
  distinct agents when both `coder` and `reviewer` are scoped.
- **Bounded code-review loop:** Code reviews iterate up to `CodingConfig.max_code_review_rounds`
  (`STEW_ENGINE_CODING_MAX_CODE_REVIEW_ROUNDS`, default `3`) per revision, re-reviewing after each
  `address_review` commit. Code reviewers classify issues into `blocking_findings` (which gate
  approval) and optional `non_blocking_findings` (which do not block approval or trigger
  revision/escalation rounds). The coder has real decline authority: findings marked `deferred` or
  `disagreed` (with a reason) cannot be re-blocked in later review rounds and are surfaced directly
  to the merge gate and human review; declining every finding without a new commit exits the review
  loop cleanly. Reaching the round limit pauses on `escalate_code_review_stuck`. The choices are
  Retry with an optional note, Proceed with unresolved findings, Apply final instructions and proceed
  with a required note for one final `address_review` turn, and Abort workflow. Both proceed choices
  exit through the same `simplify_gate` as a clean review. On revision 0, `simplify_pass` can add a
  commit before optional human review or PR shipment. `single-agent-code` exits cleanly at the
  limit without escalating. PR-stage waits use `ask_ci_wait` when readiness polling times out
  while checks are still pending (`QuestionsWait` with `wait` to keep waiting, `fix` with optional
  note for one bounded turn, or `stop`; never offers merge before `merge_gate` runs) and
  `ask_pr_decision` for planned merge approval or blocked PR escalations (`QuestionsWait` with
  `merge`, `fix`, or `stop` when eligible to merge, or `fix`, `wait` to recheck status, or `stop`
  when blocked by failed checks or other non-eligible blockers; sets `is_escalation=True` when
  stopped by a failure or open feedback, `False` for planned approval).
- **Optional pre-PR human code review (`code` & `code-and-ship`):** Set
  `CodingConfig.require_human_code_review=True` (`STEW_ENGINE_CODING_REQUIRE_HUMAN_CODE_REVIEW`,
  default `False`) to pause at a `CodeReviewWait` (`human_code_review`) after automated code review
  (including stuck-review `proceed`). A clean approval proceeds immediately; any feedback routes to
  `address_human_review` (`submit_human_review_response`, where 0 commits is valid). New follow-up
  commits append a delta revision triaged by a fresh `orchestrator` (`triage_human_follow_up` /
  `submit_human_follow_up_triage`) that may run automated delta review capped at
  `min(max_follow_up_review_rounds, max_code_review_rounds)` (`STEW_ENGINE_CODING_MAX_FOLLOW_UP_REVIEW_ROUNDS`,
  default `2`) and/or add another human look; an agent can never waive a human `Request changes`.
  When follow-up commits after `Approve` + comments skip re-showing to the human, `merge-context-aN.md`
  notes them explicitly.
- **Standalone `ship` input:** `ShipInput` requires `checkout` and `difficulty` (`low` | `medium` |
  `high`); `pr_number` is optional.
- **Optional `base_branch` (`code` and `code-and-ship`)** selects the branch to fetch from
  `origin` (e.g. `staging` or `release/v2`) for a new worktree. Pass the primary checkout.
  Reusable feature worktrees and matching feature branch names are rejected, including with
  `manual_setup`. `code-and-ship` requires the PR to target this base. Omit `base_branch` to
  reuse a feature worktree or start from the origin default.
- **All-or-nothing manual setup (`code` & `code-and-ship`):** Omitting `manual_setup` keeps the
  default automatic path (`coordinate` + `assign_agents`). Supplying `manual_setup` (`ManualSetup`)
  provides the complete `assessment` (`TaskAssessment`: `difficulty`, `rationale`, `branch_name`)
  plus explicit `AgentSpec` choices for `orchestrator`, `coder`, `reviewers` (at least 2 distinct
  providers, none matching `coder.agent`), and `simplifier` (`AgentSpec` or explicit `null`).
  Every chosen role requires an explicit `model`; `reasoning_effort` is required when
  `al dispatch options` reports `reasoning_effort.supported=true` (or a configured default effort)
  and rejected when `false` (for example, `antigravity`; if an older Agent Layer omits both, the
  value is passed through as given). When `manual_setup` is given, `code` and `code-and-ship` skip
  `coordinate` and `assign_agents`, reject conflicting overrides (`orchestrator`,
  `config.orchestrator`, `config.routing`) and linked-worktree branch mismatches (newly created
  worktrees keep the normal `-<job8>` collision suffix if the branch or directory already exists),
  fail fast in `resolve_setup` on unavailable, capability-/skill-incompatible, or quota-blocked
  choices before creating a worktree or running any agent, and disable mid-run automatic reviewer
  substitution so retries/resumes preserve the exact manual team. Example via `stew-engine start`:

  ```bash
  stew-engine start code-and-ship --input '{
    "task": "Add --dry-run flag to deploy CLI",
    "checkout": "/path/to/repo",
    "manual_setup": {
      "assessment": {
        "difficulty": "medium",
        "rationale": "Updates CLI flags and tests within one package.",
        "branch_name": "feat/deploy-dry-run"
      },
      "orchestrator": {"agent": "antigravity", "model": "gemini-4-neon-high"},
      "coder": {"agent": "codex", "model": "gpt-6.3-astra", "reasoning_effort": "high"},
      "reviewers": [
        {"agent": "claude", "model": "opus", "reasoning_effort": "high"},
        {"agent": "antigravity", "model": "gemini-4-neon-high"}
      ],
      "simplifier": null
    }
  }'
  ```
- **Orchestrator:** When unpinned (`CodingConfig.orchestrator = None`), auto-selects the lower
  quota-usage model between `codex` / `gpt-6.3-astra` (`high`) and `antigravity` /
  `gemini-4-neon-high`; per-job `CodeInput.orchestrator` / `ShipInput.orchestrator` overrides
  `CodingConfig.orchestrator`.
  Runs fresh sessions for `coordinate` (`submit_assessment`, continued into `check_task` via
  `submit_task_check` on `high` difficulty), `triage_human_follow_up`
  (`submit_human_follow_up_triage`), and each `merge_gate` attempt (`submit_gate_decision`,
  including `escalate`).
- **Pre-wait gatekeeper:** Agent-authored questions (`request_human_input`) and HTML reviews
  (`request_human_html_review`) pass through a fresh-context gatekeeper (cross-family between
  `codex` / `gpt-6.3-astra` `high` and `antigravity` / `gemini-4-neon-high`) before reaching the
  human. Even manual setups need a priced gatekeeper with quota, session MCP and skill scoping.
  Selection or review failures fail the job. After two rejected drafts the next request opens
  without review and emits a warning. Deterministic `CodeReviewWait` requests bypass review.
- **PR feedback, readiness, and deterministic replies:** `check_readiness` inspects GitHub check
  status (when `mergeStateStatus` is `UNSTABLE`, checks `gh pr checks --required` so failing
  non-required checks do not block readiness when every required check passes, failing closed if
  the repo defines no required checks) and fetches live PR review threads, reviews, and human issue
  comments via `gh api --paginate --slurp`, excluding workflow-posted replies by GitHub ID.
  A human `fix` decision refreshes feedback and reconciles the branch before the next
  `resolve_pr_feedback` turn. Instructions survive rechecks until that turn completes. The coder
  submits `fixed`, `deferred`, or `disagreed` for each required comment through `submit_pr_resolution`,
  which validates Git lineage and accepts `fixed` for fixes already committed on the branch.
  `post_pr_replies` posts replies deterministically one per checkpoint (bounding mid-POST crash
  replays to at most one duplicate). `merge_exact_head` verifies PR feedback has not changed before
  merging and bounces directly to `check_readiness` if readiness or comments change.
- **Merge order.** Each Engine database serializes final updates and merges per GitHub repository
  and base branch. Eligible jobs take turns in the order they reach the merge step.
  Development, review and initial CI stay parallel. A queued job frees its worker. Repair,
  intervention, pause and failure yield the turn. Jobs returning from a blocker rejoin at
  the back. Other hosts and external merges can still move the base during a turn.
  Keep the checkout clean and on the PR branch through merge. The Engine requests an update
  only when GitHub reports `BEHIND`. Enable the up-to-date branch requirement to enforce fresh
  CI against the latest base. A PR can be approved before that update. The Engine fetches
  commits from `origin`, verifies each two-parent merge against Git’s conflict-free tree and
  the base history, fast-forwards the checkout and checks CI and feedback again. Allow up to
  60 seconds for checks to appear after an update. Running checks retain the configured CI
  timeout. A zero timeout permits one update and an immediate check. If checks outlast the
  budget or GitHub refuses the update, the job yields its turn and asks for a decision.
  Routine retries spend no coder turns. Changed feedback goes back through review.
  Divergent history (including a local rebase) or a changed target stops automation.
  Verify the branch before starting a fresh ship. GitHub guards writes by head SHA, so avoid
  retargeting a PR during a merge even though the Engine rechecks the target before writing.
  Existing jobs stay pinned to the version that started them.
- **Check-only coder completion & submission tools:** `implement`, `simplify_pass`, and `ship_pr` verify live Git
  lineage and GitHub PR state directly inside `check_done` (no `submit_commit` or `submit_ship` MCP
  tools); `address_review` submits via `submit_review_response`, `address_human_review` submits via
  `submit_human_review_response`, and `resolve_pr_feedback` submits
  via `submit_pr_resolution`. The `coder` role exposes `submit_review_response`,
  `submit_human_review_response`, `submit_pr_resolution`, `request_human_input`,
  `request_human_code_review`, `request_human_html_review`, and `check_done`.
- **Immutable artifact mirrors:** Merge-gate context files (`merge-context-aN.md`) are written
  canonically under `<state_dir>/artifacts/<job_id>/` and mirrored read-only (`0o444`) under
  `CodingConfig.artifact_mirror_dir` (configurable via `STEW_ENGINE_CODING_ARTIFACT_MIRROR_DIR`,
  default `.agent-layer/cache/steward-engine`) inside `<checkout>/<artifact_mirror_dir>/<job_id>/`
  so every provider reads workspace-relative paths cleanly. `code-and-ship` and `ship` setup
  (`resolve_setup` / `resolve_ship_setup`) require the configured mirror directory to be gitignored
  in the target checkout (the default in Agent Layer repositories). Post-merge `cleanup` removes
  the job's checkout mirror directory; aborted, declined, or failed runs leave their gitignored
  cache directory in place, and canonical copies always remain in `state_dir`.
- **Deterministic routing:** `RoutingPolicy` and `AgentProfiles` in
  `castle_steward_coding/routing.py` define the coding defaults and concrete profiles. The
  coding workflow applies its difficulty rules and the SDK routing primitives to assign a coder,
  a simplifier, and distinct cross-family reviewers. `AgentLayer.quota()` parses
  `al -q dispatch quota` into `QuotaSnapshot` for burn-rate pace thresholds and lowest-pace
  reviewer selection.
- **Nested dispatch:** `AgentLayer.start()` passes `--max-depth 2`. A top-level engine starts
  workers at depth 1, so a worker can dispatch a consultant at depth 2 if the repository and
  inherited caps permit it. Agent Layer rejects dispatches once the caller reaches the effective
  cap. The worker is responsible for consulting another agent only when a human explicitly asks.
  Pausing or abandoning a job cancels its tracked turns. A nested consultation runs independently
  and can continue after its parent turn is cancelled.

## Installation

Install the latest wheel release into an isolated versioned environment (`~/.local/share/castle-steward-engine`) and install the `~/.local/bin/stew-engine` launcher:

```bash
curl -fsSL https://raw.githubusercontent.com/conn-castle/castle-steward-engine/main/deploy/install.sh | sh
```

Service templates for running `stew-engine serve` as a background daemon live in `deploy/stew-engine.service` (systemd user unit) and `deploy/com.conn-castle.stew-engine.plist` (macOS launchd).

When running from a versioned install, `stew-engine serve` checks GitHub Releases every 15 minutes (`STEW_ENGINE_SERVE_AUTO_UPDATE=true`, `STEW_ENGINE_SERVE_RELEASE_URL`, `STEW_ENGINE_SERVE_UPDATE_INTERVAL_SECONDS`), installs compatible updates automatically, prunes unreferenced versions, and exits with code `75` so systemd/launchd restarts it while active jobs stay pinned to their previous version. Breaking schema-epoch releases enter HTTP drain mode (`409` on `POST /api/jobs` unless `force=true`) until zero open jobs remain, then cut over automatically (`stew-engine start` CLI bypasses HTTP drain, with the database migration refusing to bump epochs while open jobs exist). Set `STEW_ENGINE_SERVE_AUTO_UPDATE=false` when testing a locally installed wheel.

### Cross-Device Dispatch HTTP API

`stew-engine serve` also exposes stateless `POST /api/dispatch/*` endpoints (`options`, `quota`, `reserve`, `start`, `continue`, `inspect`, `wait`, `output`, `cancel`) that wrap `al dispatch` directly inside the host's native service session without touching `Supervisor`, `engine.db`, or workflow jobs. Every route requires `Content-Type: application/json`, an existing absolute `workdir` containing a real `.agent-layer/` directory, and rejects requests carrying an `Origin` header (`403`) so browser tabs cannot invoke them.

`POST /api/dispatch/options` returns `approvals_mode` and an `agents` array including unavailable
providers. Look up providers by each entry’s `agent` field. Missing `approvals_mode` and
`linked_worktree_trust` values are `null`.

Custom `AgentLayerClient.options()` implementations must return `DispatchOptions` with
provider entries in `agents`. Call `options.available_agents()` for the previous routing map.

### Optional extra wheel

Install one trusted local wheel alongside Engine. Packages can register workflows through the `castle_steward_engine.workflows` entry point group.

```bash
stew-engine update --extra-wheel ./example-1.0-py3-none-any.whl
stew-engine update --clear-extra-wheel
```

Engine caches both wheels. Manual and automatic upgrades keep the extra wheel until you replace or clear it. On older installations without a cached Engine wheel, include `--wheel PATH` once.

Each Engine release and extra wheel build gets its own environment. Engine checks dependencies and workflow discovery before switching. Open jobs stay on their original environment. Rollback swaps the two most recent environments, including changes to the extra wheel alone.

After a manual update or rollback, restart `stew-engine serve` when `restart_required` is true. Automatic upgrades wait for that restart.

Dashboard code and HTML reviews always run the review tools bundled with the running Engine. `make wheel` copies them from the canonical `.agent-layer/skills-imported/request-human-{code,html}-review/scripts` imports, and source checkouts run those imports in place. External skill directories are never used, and `serve --skills-dir` is accepted but ignored so existing service commands keep working. Runtime prerequisites on the host: `node` on the service `PATH` for HTML reviews, `git` for commit and working-tree code diffs, and the `tailscale` CLI when reviews are opened from a non-loopback dashboard host. If Engine cannot collect a review, it records a `review_collect_failed` warning on the job and leaves the wait pending so the reviewer can reopen the review and submit again.

## Development

Python 3.14 and 3.15 are supported. `make install` uses `uv.lock` and defaults to Python `3.15.2`. Run `UV_PYTHON=3.14 make install` to use Python 3.14.
The web dashboard lives in `web/` (React + Vite + TypeScript) and compiles static assets into gitignored `castle_steward_engine/ui/` using Node 22+ and `pnpm` (no Node server runs at runtime). After pulling changes into an editable checkout used by `stew-engine serve`, run `make ui-build` (or `make install` if `web/pnpm-lock.yaml` changed) before restarting the daemon.

```bash
make bootstrap    # create .venv, install Python + web deps, build UI, install hooks
make ui-build     # build web/ into castle_steward_engine/ui/
make wheel        # build a standalone wheel with bundled UI, review tools, lockfile, and Python pin
make wheel-smoke  # build wheels in temp dirs and smoke-test install, update, CLI, HTTP/UI, and reviews
make check        # uv lock --check, ruff, ui-check (tsc, vitest, vite build), mypy, pytest
make hooks-check  # run pre-commit and pre-push hooks across all project files
```

After changing a Pydantic schema used by the dashboard, run `pnpm --dir web run generate-types` and commit the updated `web/src/types.ts`. Pre-commit and `pnpm --dir web run check` verify that the file is current.

### Database Migrations

To generate a new Alembic migration after updating `castle_steward_engine/store.py` (against a DB upgraded to `head`):

```bash
.venv/bin/alembic -x sqlalchemy.url=sqlite:///path/to/engine.db revision --autogenerate -m "<msg>"
```
