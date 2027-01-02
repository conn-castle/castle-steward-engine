"""Thin CLI: `stew-engine [--state-dir PATH] <subcommand>`.

Subcommands:
- `workflows`, `start`, `run`, `inspect`, `wait`, `events`, `reply`, `pause`, `resume`, `abandon`,
  `jobs`, `check`, `serve`, `mcp`, `version`, `install-launcher`, `update`, `rollback`.

I/O & exit-code contract:
- All non-`mcp` subcommands print structured JSON to stdout and exit `0` on success (`check`
  prints its JSON report to stdout and exits `1` when incompatible active jobs are found).
- On runtime or validation errors, non-`mcp` subcommands print
  `{"error": "<ExceptionType>", "message": "..."}` JSON to stderr and exit `1`
  (argparse argument errors exit `2`).
- Environment defaults (`STEW_ENGINE_STATE_DIR`, `STEW_ENGINE_AGENT_LAYER_EXECUTABLE`) are read
  via `EngineSettings` here; `--state-dir` overrides `STEW_ENGINE_STATE_DIR`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic_settings import BaseSettings, SettingsConfigDict

from castle_steward_engine.agent_layer import DEFAULT_AGENT_LAYER_EXECUTABLE
from castle_steward_engine.sdk.workflow import load_workflows
from castle_steward_engine.status import CheckResult, Phase, WaitResult

if TYPE_CHECKING:
    from castle_steward_engine.engine import Engine


class EngineSettings(BaseSettings):
    """Environment-backed defaults for CLI-constructed `Engine` instances.

    `STEW_ENGINE_*` environment variables (`STEW_ENGINE_STATE_DIR` and
    `STEW_ENGINE_AGENT_LAYER_EXECUTABLE`) are read only in the CLI layer; programmatic
    `Engine(state_dir=None)` callers never consult `STEW_ENGINE_*` variables and fall back
    only to the standard XDG `default_state_dir()`.
    """

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_", extra="forbid", frozen=True)

    state_dir: Path | None = None
    agent_layer_executable: str = DEFAULT_AGENT_LAYER_EXECUTABLE


def _load_json_arg(raw: str | None, file_path: str | None) -> Any:
    """Parse a mutually exclusive JSON string or file path argument."""
    if file_path is not None:
        return json.loads(Path(file_path).read_text(encoding="utf-8"))
    assert raw is not None
    return json.loads(raw)


def _add_job_commands(subparsers: Any) -> None:
    start_parser = subparsers.add_parser("start", help="Record a new queued job without running it")
    start_parser.add_argument("workflow", help="Workflow name")
    start_parser.add_argument("--job-id", default=None, help="Optional caller-supplied job UUID")
    start_input = start_parser.add_mutually_exclusive_group(required=True)
    start_input.add_argument("--input", dest="input_json", default=None, help="JSON input object")
    start_input.add_argument("--input-file", default=None, help="Path to JSON input file")

    run_parser = subparsers.add_parser("run", help="Run or resume an active job")
    run_parser.add_argument("job_id", help="Job UUID")

    reply_parser = subparsers.add_parser("reply", help="Record a validated reply to a pending wait")
    reply_parser.add_argument("job_id", help="Job UUID")
    reply_parser.add_argument("wait_id", help="Pending wait ID from inspect")
    reply_parser.add_argument(
        "--wait-version",
        dest="wait_version",
        default=None,
        help="Optional caller-side consistency guard matching the pending wait's version",
    )
    reply_value = reply_parser.add_mutually_exclusive_group(required=True)
    reply_value.add_argument("--value", dest="value_json", default=None, help="JSON reply value")
    reply_value.add_argument("--value-file", default=None, help="Path to JSON reply file")

    for name, help_text in (
        ("pause", "Immediately pause a job and cancel active turns"),
        ("resume", "Resume a paused or failed job (clears last_error)"),
        ("abandon", "Terminally abandon a job and cancel active turns"),
    ):
        parser = subparsers.add_parser(name, help=help_text)
        parser.add_argument("job_id", help="Job UUID")
        if name == "resume":
            parser.add_argument(
                "--allow-fresh-retry",
                action="store_true",
                help=(
                    "Replace an unconfirmed initial session handle and retry its first turn "
                    "fresh after an exit-87 failure; confirm no partial work ran first"
                ),
            )
            parser.add_argument(
                "--session",
                default=None,
                help=(
                    "Target session name to disambiguate --allow-fresh-retry when multiple "
                    "stopped turns exist (requires --allow-fresh-retry)"
                ),
            )

    inspect_parser = subparsers.add_parser("inspect", help="Inspect job status without blocking")
    inspect_parser.add_argument("job_id", help="Job UUID")
    inspect_parser.add_argument(
        "--waits",
        action="store_true",
        help="Print only pending waits as a JSON array",
    )

    wait_parser = subparsers.add_parser("wait", help="Wait for any job to need attention or stop")
    wait_parser.add_argument("job_id", nargs="+", help="Job UUID")
    wait_parser.add_argument(
        "--timeout", metavar="SECONDS", help="Positive seconds (default: unlimited)"
    )

    events_parser = subparsers.add_parser("events", help="Read append-only run events for a job")
    events_parser.add_argument("job_id", help="Job UUID")
    events_parser.add_argument(
        "--after-seq",
        type=int,
        default=0,
        help="Return only events with seq greater than this value",
    )
    events_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of events to return",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construct the `stew-engine` argument parser."""
    parser = argparse.ArgumentParser(prog="stew-engine", description="Castle Steward Engine CLI")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Engine state directory (overrides STEW_ENGINE_STATE_DIR)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("workflows", help="List installed workflow entry points")
    _add_job_commands(subparsers)

    jobs_parser = subparsers.add_parser("jobs", help="List jobs stored in engine.db")
    jobs_parser.add_argument(
        "--phase",
        choices=tuple(Phase),
        default=None,
        help="Filter by job phase",
    )
    jobs_parser.add_argument("--group", default=None, help="Filter by job group")
    jobs_parser.add_argument("--workflow", default=None, help="Filter by workflow name")

    subparsers.add_parser(
        "check", help="Verify active job checkpoints load cleanly against current workflow code"
    )

    serve_parser = subparsers.add_parser(
        "serve", help="Run the HTTP/SSE daemon and detached-runner supervisor"
    )
    serve_parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8420)")
    serve_parser.add_argument(
        "--max-runners",
        type=int,
        default=None,
        help="Maximum concurrent detached `run` subprocesses (default: 16)",
    )
    serve_parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Active-runner poll interval in seconds (default: 0.25)",
    )
    serve_parser.add_argument(
        "--allow-host",
        dest="allowed_hosts",
        action="append",
        default=None,
        help="Additional TrustedHost header allowlist entry (repeatable)",
    )
    serve_parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        default=None,
        help="Allow binding to a non-loopback host address",
    )
    serve_parser.add_argument(
        "--skills-dir",
        type=Path,
        default=None,
        help="Ignored; Engine always uses the review tools bundled with this release",
    )
    serve_parser.add_argument(
        "--device-name",
        default=None,
        help="Display name for this engine host in the dashboard (defaults to hostname)",
    )
    serve_parser.add_argument(
        "--allow-origin",
        dest="allowed_origins",
        action="append",
        default=None,
        help="Allowed CORS origin for cross-device dashboards (repeatable)",
    )
    serve_parser.add_argument(
        "--allow-origin-regex",
        dest="allowed_origin_regex",
        default=None,
        help=(
            "Allowed CORS origin regex pinned to your tailnet "
            "(e.g. '^https://[a-z0-9-]+\\.your-tailnet\\.ts\\.net$')"
        ),
    )
    serve_parser.add_argument(
        "--extra-wheel-release-url",
        help="GitHub Releases API URL for extra-wheel updates "
        "(or STEW_ENGINE_EXTRA_WHEEL_RELEASE_URL)",
    )
    serve_parser.add_argument(
        "--extra-wheel-github-app-id",
        help="GitHub App ID or client ID for a private extra-wheel repository "
        "(or STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_ID)",
    )
    serve_parser.add_argument(
        "--extra-wheel-github-app-private-key-file",
        type=Path,
        help="Owner-only file with the GitHub App's RSA private key in PEM format "
        "(or STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_PRIVATE_KEY_FILE)",
    )

    mcp_parser = subparsers.add_parser("mcp", help="Run the per-session stdio MCP server")
    mcp_parser.add_argument(
        "--session-dir", type=Path, required=True, help="Session directory path"
    )
    _add_install_commands(subparsers)
    return parser


def _add_install_commands(subparsers: Any) -> None:
    subparsers.add_parser("version", help="Print installed engine version and schema epoch")
    subparsers.add_parser(
        "install-launcher", help="Install ~/.local/bin/stew-engine POSIX launcher"
    )
    update_parser = subparsers.add_parser(
        "update", help="Install an Engine wheel and/or optional extra wheel and activate"
    )
    update_parser.add_argument(
        "--wheel", type=Path, default=None, help="Path to an Engine wheel built with 'make wheel'"
    )
    extra_group = update_parser.add_mutually_exclusive_group()
    extra_group.add_argument(
        "--extra-wheel",
        type=Path,
        default=None,
        help="Path to one optional local wheel installed alongside Engine",
    )
    extra_group.add_argument(
        "--clear-extra-wheel",
        action="store_true",
        help="Remove the active extra wheel",
    )
    subparsers.add_parser(
        "rollback", help="Swap active and previous installed engine versions atomically"
    )


def _run_install_command(args: argparse.Namespace) -> tuple[str, int] | None:
    if args.command == "version":
        from castle_steward_engine.version import (
            SCHEMA_EPOCH,
            VersionInfo,
            engine_version,
            versioned_install_root,
        )

        root = versioned_install_root()
        info = VersionInfo(
            version=engine_version(),
            schema_epoch=SCHEMA_EPOCH,
            install_root=str(root) if root is not None else None,
            # Deployed updaters through 0.1.194 require this when carrying an extra wheel.
            extra_wheel_pinning=True,
        )
        return info.model_dump_json(indent=2), 0
    if args.command == "install-launcher":
        from castle_steward_engine.install import install_launcher

        return json.dumps({"launcher": str(install_launcher())}, indent=2), 0
    if args.command not in ("update", "rollback"):
        return None

    from castle_steward_engine.install import install_and_activate, rollback_version
    from castle_steward_engine.version import default_install_dir, versioned_install_root

    install_dir = versioned_install_root() or default_install_dir()
    if args.command == "update":
        version, previous = install_and_activate(
            install_dir,
            wheel_path=args.wheel,
            extra_wheel=args.extra_wheel,
            clear_extra_wheel=args.clear_extra_wheel,
        )
    else:
        version, previous = rollback_version(install_dir)
    return (
        json.dumps(
            {
                "version": version,
                "previous_version": previous,
                "install_root": str(install_dir.resolve()),
                "restart_required": previous != version,
            },
            indent=2,
        ),
        0,
    )


_ACTIVE_PHASES = {Phase.QUEUED, Phase.RUNNING, Phase.PAUSING, Phase.ABANDONING}


def _wait(engine: Engine, job_ids: Sequence[UUID], timeout: float | None) -> WaitResult:
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("--timeout must be a finite positive number of seconds")
    deadline = monotonic() + timeout if timeout is not None else math.inf
    while True:
        phases = engine.job_phases(job_ids)
        if monotonic() >= deadline or not _ACTIVE_PHASES.issuperset(phases.values()):
            # A job may have resumed since the probe. Only report matches still in the snapshots.
            statuses = tuple(engine.inspect(job_id) for job_id in job_ids)
            triggered = tuple(s.job_id for s in statuses if s.phase not in _ACTIVE_PHASES)
            if triggered or monotonic() >= deadline:
                return WaitResult(
                    timed_out=not triggered, triggered_job_ids=triggered, statuses=statuses
                )
        sleep(max(0, min(0.25, deadline - monotonic())))


def _dispatch_engine_command(engine: Engine, args: argparse.Namespace) -> tuple[str, int]:
    if args.command == "start":
        raw_input = _load_json_arg(args.input_json, args.input_file)
        job_id = UUID(args.job_id) if args.job_id is not None else None
        return engine.start(args.workflow, raw_input, job_id=job_id).model_dump_json(indent=2), 0
    if args.command == "run":
        from castle_steward_engine.engine import configure_engine_logging

        configure_engine_logging()
        # Reviewers must not write bytecode into the worktree. Agent Layer has no per-turn
        # environment option, so every agent in the job inherits this from the runner.
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        return engine.run(UUID(args.job_id)).model_dump_json(indent=2), 0
    if args.command == "reply":
        value = _load_json_arg(args.value_json, args.value_file)
        engine.reply(UUID(args.job_id), args.wait_id, value, version=args.wait_version)
        return json.dumps({"ok": True, "job_id": args.job_id, "wait_id": args.wait_id}, indent=2), 0
    if args.command == "resume":
        status = engine.resume(
            UUID(args.job_id),
            allow_fresh_retry=args.allow_fresh_retry,
            session_name=args.session,
        )
        return status.model_dump_json(indent=2), 0
    if args.command in ("pause", "abandon"):
        method = getattr(engine, args.command)
        return method(UUID(args.job_id)).model_dump_json(indent=2), 0
    return _dispatch_read_command(engine, args)


def _dispatch_read_command(engine: Engine, args: argparse.Namespace) -> tuple[str, int]:
    if args.command == "inspect":
        status = engine.inspect(UUID(args.job_id))
        if args.waits:
            return json.dumps(status.model_dump(mode="json")["pending_waits"], indent=2), 0
        return status.model_dump_json(indent=2), 0
    if args.command == "wait":
        job_ids = tuple(dict.fromkeys(UUID(value) for value in args.job_id))
        timeout = float(args.timeout) if args.timeout is not None else None
        return _wait(engine, job_ids, timeout).model_dump_json(indent=2), 0
    if args.command == "events":
        events = engine.events(UUID(args.job_id), after_seq=args.after_seq, limit=args.limit)
        return json.dumps([event.model_dump(mode="json") for event in events], indent=2), 0
    if args.command == "jobs":
        jobs = engine.list_jobs(
            phase=Phase(args.phase) if args.phase is not None else None,
            group=args.group,
            workflow=args.workflow,
        )
        return json.dumps([job.model_dump(mode="json") for job in jobs], indent=2), 0
    if args.command == "check":
        result = engine.check_active_jobs()
        return result.model_dump_json(indent=2), 0 if result.ok else 1
    raise ValueError(f"Unknown command: {args.command!r}")


def _run_command(args: argparse.Namespace) -> tuple[str, int]:
    if (install_result := _run_install_command(args)) is not None:
        return install_result

    if args.command == "workflows":
        payload = [
            workflow.describe().model_dump(mode="json")
            for _, workflow in sorted(load_workflows().items())
        ]
        return json.dumps(payload, indent=2), 0

    from castle_steward_engine.job_dir import JobDir, default_state_dir

    settings = EngineSettings()
    state_dir = args.state_dir or settings.state_dir or default_state_dir()
    db_exists = JobDir(state_dir).db_path.is_file()

    if args.command == "jobs" and not db_exists:
        return "[]", 0

    if args.command == "check" and not db_exists:
        return CheckResult(ok=True, checked=0, issues=[]).model_dump_json(indent=2), 0

    from castle_steward_engine.agent_layer import AgentLayer
    from castle_steward_engine.engine import Engine
    from castle_steward_engine.version import installed_version

    with Engine(
        state_dir=state_dir,
        agent_layer=AgentLayer(settings.agent_layer_executable),
        create=args.command == "start" and not db_exists,
        installed_version=installed_version(),
    ) as engine:
        return _dispatch_engine_command(engine, args)


def _serve_overrides(args: argparse.Namespace) -> dict[str, Any]:
    mapping = (
        ("host", "host"),
        ("port", "port"),
        ("max_runners", "max_runners"),
        ("poll_interval", "poll_interval_seconds"),
        ("device_name", "device_name"),
        ("allowed_origin_regex", "allowed_origin_regex"),
        ("extra_wheel_release_url", "extra_wheel_release_url"),
        ("extra_wheel_github_app_id", "extra_wheel_github_app_id"),
        ("extra_wheel_github_app_private_key_file", "extra_wheel_github_app_private_key_file"),
    )
    overrides: dict[str, Any] = {
        dest: val for src, dest in mapping if (val := getattr(args, src)) is not None
    }
    if args.allowed_hosts is not None:
        overrides["allowed_hosts"] = tuple(args.allowed_hosts)
    if args.allowed_origins is not None:
        overrides["allowed_origins"] = tuple(args.allowed_origins)
    if args.allow_non_loopback:
        overrides["allow_non_loopback"] = True
    return overrides


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a `stew-engine` CLI invocation and return its process exit code (`0` or `1`).

    Imports heavy engine/SQLite/LangGraph modules lazily so `stew-engine mcp` and
    `stew-engine workflows` start cleanly without loading the runtime or database stack.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "update" and not (args.wheel or args.extra_wheel or args.clear_extra_wheel):
        parser.error("update requires --wheel, --extra-wheel, or --clear-extra-wheel")

    if args.command == "mcp":
        from castle_steward_engine.mcp_server import serve_stdio

        serve_stdio(args.session_dir)
        return 0

    if args.command == "serve":
        if args.skills_dir is not None:
            print(
                f"warning: ignoring --skills-dir {args.skills_dir}; "
                "Engine uses the review tools bundled with this release",
                file=sys.stderr,
            )
        try:
            from castle_steward_engine.job_dir import default_state_dir
            from castle_steward_engine.serve import ServeSettings, serve
            from castle_steward_engine.version import installed_version, versioned_install_root

            engine_settings = EngineSettings()
            state_dir = args.state_dir or engine_settings.state_dir or default_state_dir()
            return serve(
                state_dir,
                settings=ServeSettings(**_serve_overrides(args)),
                agent_layer_executable=engine_settings.agent_layer_executable,
                installed_version=installed_version(),
                install_root=versioned_install_root(),
            )
        except Exception as exc:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
            return 1

    try:
        output, exit_code = _run_command(args)
        print(output)
        return exit_code
    except KeyboardInterrupt:
        if args.command == "wait":
            return 130
        raise
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
