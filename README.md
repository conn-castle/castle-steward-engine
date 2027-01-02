# Castle Steward Engine

A durable, crash-resumable engine that runs AI coding agents through multi-step workflows. Agents
are launched through the Agent Layer CLI (`al dispatch`).

- `castle_steward_engine`: the generic workflow SDK, job engine, CLI, and HTTP daemon.
- `castle_steward_coding`: the coding workflows, registered as plugins through Python entry points.
- `web/`: the dashboard served by the daemon.
- `skills/stew-engine/`: Agent Skill for delegating and managing Engine jobs (`al skills add https://github.com/conn-castle/castle-steward-engine.git skills/stew-engine --user-config --yes`).

This README is only an overview, plus what the code does not make obvious. For everything else, see
the code and `stew-engine --help`.

## Workflows

- `code`: implements a task in a Git worktree, then has other agents review and simplify it.
- `ship`: takes an existing branch through a pull request, CI, feedback, and merge.
- `code-and-ship`: does both in one job.
- `single-agent-code`: a single-agent version of `code`, used only for benchmarks.

## Getting started

```bash
curl -fsSL https://raw.githubusercontent.com/conn-castle/castle-steward-engine/main/deploy/install.sh | sh
stew-engine start code --input '{"task": "...", "checkout": "/path/to/repo"}'
stew-engine run <job_id>
```

`stew-engine serve` runs jobs in the background and hosts the dashboard. `deploy/` has systemd and
launchd service templates.

Use `stew-engine wait <job_id> [job_id ...] [--timeout SECONDS]` to watch jobs with or without
the daemon. It returns when any job is already or becomes `waiting`, `paused`, `failed`,
`abandoned`, or `completed`. Only the listed IDs are watched. A parent can stay `queued` while a
child needs input or has failed, so include child IDs to be notified about them.

The optional timeout accepts finite positive seconds, including fractions.
Both a match and a timeout exit 0 with JSON containing `timed_out`, `triggered_job_ids`
(empty on timeout), and `statuses` (full `inspect` snapshots for all jobs in argument order).
If the deadline passes before the next poll, the timeout snapshots can show changes that
weren't observed before the deadline.

Each target repository needs Agent Layer v1.14.3 or newer with:

- User Config active, including `rules.md` and `rules-personal.md` at user scope. Project
  instructions with the same names shadow the user copies and fail the check.
- The `playwright` skill active.
- `mode = "yolo"` under `[approvals]` in `.agent-layer/config.toml`, followed by `al sync`.

Starting a job checks these first and records no job if one is missing. `stew-engine start` checks
with your shell's environment, so give it the same `PATH`, `STEW_ENGINE_AGENT_LAYER_EXECUTABLE` and
`STEW_ENGINE_CODING_*` values as the service.

Dashboard reviews also need `node` on the service `PATH` for HTML reviews, and the `tailscale` CLI
when the dashboard is opened from another device.

## Configuration

`CodingConfig` in `castle_steward_coding/config.py` lists the coding settings. Set defaults for all
repositories or one repository in `~/.config/castle-steward-engine/coding-policies.toml`:

```toml
[defaults]
require_human_code_review = true

[repos."owner/project"]
allow_unattended_merge = true
```

Later sources win: built-in defaults, `STEW_ENGINE_CODING_*` variables, `[defaults]`, the matching
repository, then the job's `input.config`. A job keeps the configuration it started with. TOML has
no null, so to load every skill for a role, set it to `null` in one of the JSON sources.

## Operating notes

- **During a merge:** keep the checkout clean and on the PR branch. Do not rebase it or retarget the
  PR. Merges are queued per engine database, so other hosts and manual merges can still move the
  base branch. Require up-to-date branches on GitHub if CI must pass against the latest base.
- **Blocked PRs:** a repository admin can choose **Admin merge** on the PR decision card. It runs
  `gh pr merge --admin` for the confirmed commit only. A GitHub ruleset can still refuse it.
- **Upgrading:** versioned installs keep open jobs on the version that started them. Editable
  checkouts do not, so finish open jobs first. Also finish or abandon open jobs before manually
  installing a version with a higher `schema_epoch` (see `stew-engine version`); only the
  auto-updater waits for them. If the daemon then refuses to start because jobs are open, run
  `stew-engine rollback`, restart it, and finish or abandon them. Shared
  `STEW_ENGINE_CODING_ROUTING` overrides must match the new version's profile names.
- **Rolling back:** let jobs queued for a merge finish first. Versions without merge queueing
  restart them repeatedly.
- **Extra wheel updates:** the daemon keeps a manually installed extra wheel unless
  `STEW_ENGINE_EXTRA_WHEEL_RELEASE_URL` names a GitHub `releases/latest` API URL to update it from.
  For a private repository, install a GitHub App on it with read-only **Contents** permission. Set
  `STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_ID` to the App ID or client ID, and
  `STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_PRIVATE_KEY_FILE` to a mode `0600` file holding its private
  key in PEM format. An Engine and extra-wheel pair that fails to install is skipped until either
  one has a new release or the daemon restarts. To check now and retry a failed install, send
  `POST /api/updates/check` with `Content-Type: application/json`.
- **Testing a local wheel:** set `STEW_ENGINE_SERVE_AUTO_UPDATE=false`, or the daemon may replace it.
- **Pausing or abandoning a job:** this cancels the job's own agents, but not other agents they
  consulted.

## Development

Run `make bootstrap` once and `make check` before pushing. The `Makefile` describes the other
targets. The dashboard needs Node 22+ and `pnpm`.

- After pulling into an editable checkout used by `stew-engine serve`, run `make ui-build` and
  restart the daemon.
- After changing a Pydantic schema used by the dashboard, run `pnpm --dir web run generate-types`.
- After changing `castle_steward_engine/store.py`, generate a migration against a database already
  upgraded to `head`:

  ```bash
  .venv/bin/alembic -x sqlalchemy.url=sqlite:///path/to/engine.db revision --autogenerate -m "<msg>"
  ```

## License

Castle Steward Engine is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE).
Free for non-commercial use; commercial use requires a separate license from Conn Castle Studios.
