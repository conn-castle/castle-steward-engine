"""AST and runtime subprocess enforcement of architectural import boundaries."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
import typing
from dataclasses import fields
from importlib import import_module
from pathlib import Path

import pytest

import castle_steward_engine
from castle_steward_engine import errors, sdk

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "castle_steward_engine"
CODING_DIR = ROOT / "castle_steward_coding"
STDLIB = sys.stdlib_module_names | {"__future__"}
STORAGE_AND_GRAPH = {"sqlite3", "sqlalchemy", "sqlmodel", "alembic", "langgraph"}


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((0, alias.name))
                if alias.asname is None and "." in alias.name:  # `import a.b` binds `a`
                    found.append((0, alias.name.partition(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or ""))
    return found


def test_engine_import_boundaries() -> None:
    facades = {"castle_steward_engine", "castle_steward_engine.sdk"}
    exempt = {ENGINE_DIR / "__init__.py", ENGINE_DIR / "testing.py"}
    for path in [*ENGINE_DIR.rglob("*.py"), *ROOT.glob("web/scripts/*.py")]:
        for level, mod in _imports(path):
            assert level <= 1, f"{path} has escaping relative import level={level}"
            assert not mod.startswith("castle_steward_coding"), f"{path} imports {mod}"
            if path == ENGINE_DIR / "engine.py":
                assert mod not in {
                    "castle_steward_engine.runtime.agent_runner",
                    "castle_steward_engine.runtime.children",
                }
            if path.is_relative_to(ENGINE_DIR) and path not in exempt:
                assert level == 0, f"{path} must not use relative imports"
                assert mod.removesuffix(".__init__") not in facades, (path, mod)


def test_all_engine_exceptions_live_in_errors_module() -> None:
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        if path.name in ("errors.py", "testing.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Error"):
                raise AssertionError(
                    f"Exception class {node.name!r} in {path.name} must be defined in errors.py"
                )
    for name, obj in inspect.getmembers(errors, inspect.isclass):
        if obj.__module__ == errors.__name__ and name.endswith("Error"):
            assert issubclass(obj, errors.EngineError), f"{name} must inherit from EngineError"


def test_sdk_imports_only_stdlib_pydantic_and_earlier_layers() -> None:
    sdk_dir = ENGINE_DIR / "sdk"
    layers = [
        sdk_dir / "waits.py",
        sdk_dir / "providers.py",
        sdk_dir / "events.py",
        sdk_dir / "job.py",
        sdk_dir / "retry.py",
        sdk_dir / "routing.py",
        sdk_dir / "roles.py",
        sdk_dir / "graph.py",
        sdk_dir / "workflow.py",
        sdk_dir / "__init__.py",
    ]
    assert set(sdk_dir.rglob("*.py")) == set(layers)
    assert "JobInfo" not in (sdk_dir / "retry.py").read_text(encoding="utf-8")

    external = (STDLIB | {"pydantic"}) - {"sqlite3", "subprocess"}
    earlier: set[str] = set()
    for path in [ENGINE_DIR / "errors.py", *layers]:
        for level, mod in _imports(path):
            assert level == 0, f"{path} must not use relative imports (level={level}, {mod!r})"
            assert mod in earlier or mod.partition(".")[0] in external, (path, mod)
        earlier.add(".".join(path.relative_to(ROOT).with_suffix("").parts))


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (sdk.ExecutionControl, "check_stop warn"),
        (sdk.StartAgentLayerAccess, "available_agents discover inspect"),
        (sdk.ProviderAccess, "available_agents discover quota"),
        (sdk.AgentLayerAccess, "available_agents discover inspect quota sync"),
        (sdk.TargetClaim, "claim claimed"),
        (sdk.StartInfo, "agent_layer job_id"),
        (
            sdk.JobInfo,
            "agent_layer artifacts_dir check_stop events job_id step_started_at target warn",
        ),
    ],
)
def test_host_capability_surface_is_pinned(cls: type, expected: str) -> None:
    """Changing what workflows can reach must be a deliberate edit here."""
    members = (
        typing.get_protocol_members(cls)
        if typing.is_protocol(cls)
        else {*dir(cls), *(f.name for f in fields(cls))}
    )
    assert {name for name in members if not name.startswith("_")} == set(expected.split())


def test_mcp_server_never_imports_sqlite_or_langgraph() -> None:
    for level, mod in _imports(ENGINE_DIR / "mcp_server.py"):
        assert level == 0, f"mcp_server.py must not use relative imports (level={level})"
        assert mod.split(".")[0] not in STORAGE_AND_GRAPH, f"mcp_server.py imports {mod}"


def test_runtime_imports_follow_layer_order() -> None:
    runtime_dir = ENGINE_DIR / "runtime"
    package = "castle_steward_engine.runtime"
    layers = [
        "__init__",
        "session_files",
        "checkpoints",
        "context",
        "turns",
        "agent_runner",
        "children",
        "compile",
    ]
    assert set(runtime_dir.rglob("*.py")) == {runtime_dir / f"{name}.py" for name in layers}
    forbidden = {
        "session_files": {"mcp", *STORAGE_AND_GRAPH},
        "context": {"langgraph"},
    }
    earlier: set[str] = set()
    for name in layers:
        for _level, mod in _imports(runtime_dir / f"{name}.py"):
            assert mod.partition(".")[0] not in forbidden.get(name, set()), (name, mod)
            assert mod != "castle_steward_engine.mcp_server", name
            if name == "session_files":
                assert mod not in {"castle_steward_engine.store", "castle_steward_engine.db"}
            if mod.startswith(package):
                assert mod in earlier, f"runtime/{name}.py must not import {mod}"
        earlier.add(f"{package}.{name}")


def test_langgraph_stays_in_runtime_and_engine() -> None:
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        if path.is_relative_to(ENGINE_DIR / "runtime") or path == ENGINE_DIR / "engine.py":
            continue
        for _level, mod in _imports(path):
            assert mod.partition(".")[0] != "langgraph", f"{path} imports {mod}"


def test_store_never_imports_sqlite3() -> None:
    for filename in ("db.py", "store.py", "devices.py"):
        for _level, mod in _imports(ENGINE_DIR / filename):
            assert mod.split(".")[0] not in {"sqlite3", "threading"}, f"{filename} imports {mod}"
            assert not mod.startswith("castle_steward_engine.migrations"), (
                f"{filename} imports {mod}"
            )
            assert mod not in {"castle_steward_engine.devices", "castle_steward_engine.store"}


def test_checkpointer_internals_stay_in_checkpoints_module() -> None:
    checkpoints_path = ENGINE_DIR / "runtime" / "checkpoints.py"
    compile_path = ENGINE_DIR / "runtime" / "compile.py"
    internal_tokens = ("branch:to:", "__pregel", "counters_since_delta_snapshot")
    saver_attrs = {"checkpointer", "get_tuple", "put_writes", "delete_thread"}
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_state_checkpointer", f"{path}:{node.lineno}"
                if path != checkpoints_path:
                    assert node.attr not in saver_attrs, f"{path}:{node.lineno} uses .{node.attr}"
                    if path != ENGINE_DIR / "store.py":
                        assert node.attr != "cursor", f"{path}:{node.lineno} uses .cursor"
                    assert not (
                        isinstance(node.value, ast.Attribute) and node.value.attr == "saver"
                    ), f"{path}:{node.lineno} uses .saver.{node.attr}"
            elif (
                path != checkpoints_path
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
            ):
                assert not [t for t in internal_tokens if t in node.value], f"{path}:{node.lineno}"
        if path == checkpoints_path:
            continue
        for _level, mod in _imports(path):
            assert mod != "sqlite3", f"{path} imports sqlite3"
            assert not mod.startswith("langgraph.channels"), f"{path} imports {mod}"
            if mod.startswith("langgraph.checkpoint"):
                assert path == compile_path and mod == "langgraph.checkpoint.sqlite", (
                    f"{path} imports {mod}"
                )


def test_agent_layer_details_stay_in_agent_layer_package() -> None:
    package = ENGINE_DIR / "agent_layer"
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        if path.is_relative_to(package) or path == ENGINE_DIR / "testing.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            match node:
                case ast.Constant(value=str(value)):
                    assert ".agent-layer" not in value, f"{path}:{node.lineno}"
                case ast.Name(id=name) | ast.Attribute(attr=name) | ast.alias(name=name):
                    assert not name.startswith("EXIT_"), f"{path}:{node.lineno} uses {name}"


def test_agent_layer_never_imports_storage_or_workflow_runtime() -> None:
    paths = sorted((ENGINE_DIR / "agent_layer").rglob("*.py"))
    assert paths
    forbidden = {
        "store",
        "db",
        "engine",
        "mcp_server",
        "sdk.graph",
        "sdk.workflow",
    }
    for path in paths:
        for _level, mod in _imports(path):
            assert mod.partition(".")[0] not in STORAGE_AND_GRAPH, (path, mod)
            assert mod.removeprefix("castle_steward_engine.") not in forbidden, (path, mod)
            assert not mod.startswith("castle_steward_engine.runtime"), (path, mod)


def test_daemon_callers_route_through_supervisor_and_engine() -> None:
    for filename in ("serve.py", "review_bridge.py", "cli.py", "update.py"):
        path = ENGINE_DIR / filename
        for _level, mod in _imports(path):
            assert mod not in {
                "castle_steward_engine.store",
                "castle_steward_engine.db",
                "castle_steward_engine.devices",
            }, f"{filename} imports {mod}"
        forbidden = {"store", "devices"} if filename == "cli.py" else {"store", "devices", "engine"}
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden, f"{filename}:{node.lineno} uses .{node.attr}"


def test_coding_import_boundaries() -> None:
    engine_names = {*sdk.__all__, "atomic_write_text", "hold_flock", "merge_review_base"}
    engine_names.update(
        name
        for name, cls in inspect.getmembers(errors, inspect.isclass)
        if issubclass(cls, errors.EngineError)
    )
    coding_files = sorted(CODING_DIR.rglob("*.py"))
    for module in (
        "config",
        "git_ops",
        "github_client",
        "models",
        "roles",
        "routing",
        "state",
        "stats",
        "tools",
        "waits",
        "prompt_templates",
    ):
        assert CODING_DIR / f"{module}.py" in coding_files
    tpl_tree = ast.parse((CODING_DIR / "prompt_templates.py").read_text(encoding="utf-8"))
    for node in ast.walk(tpl_tree):
        assert not isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ), f"prompt_templates.py must contain only pure text constants, found {type(node).__name__}"
    allowed = {"jinja2", "pydantic", "pydantic_settings", "castle_steward_coding"}
    git_layers = {"git_ops", "github_client", "github", "ship", "worktree"}
    stage_layers = {
        "code",
        "prompts",
        "retrospective",
        "review",
        "ship",
        "single_agent",
        "summaries",
        "triage",
        "waits",
        "workflows",
    }
    blocked = {
        "_git_cli": git_layers,
        "git_ops": git_layers - {"git_ops"},
        "github_client": git_layers - {"github_client"},
        "config": {"github_client", "models", "roles", "state", "stats", *stage_layers},
        "models": {"roles", "state", "stats", *stage_layers},
        "state": {"roles", "stats", *stage_layers},
        "stats": {"config", "roles", *stage_layers},
        "roles": {"config", "state", "stats", *stage_layers},
        "waits": {"_git_cli", "github_client", "worktree"},
        "ship": {"github_client"},
        **{name: {"github", "github_client"} for name in ("review", "tools", "single_agent")},
    }
    pure_wait_helpers = {
        "git_ops": {"short_sha"},
        "github": {
            "DiffStats",
            "PrComment",
            "PrReadiness",
            "feedback_keys",
            "pending_check_reason",
        },
    }
    for path in coding_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        engine_aliases: set[str] = set()
        wait_git_aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for alias in node.names:
                mod = alias.name
                if isinstance(node, ast.ImportFrom):
                    assert node.level <= 1, f"{path} has escaping relative import"
                    mod = node.module or ""
                    if node.level:
                        mod = f"castle_steward_coding.{mod}"
                top, _, sub = mod.partition(".")
                if top == "castle_steward_engine":
                    assert not sub, f"{path} must import only top-level {top}, not {mod}"
                    assert isinstance(node, ast.ImportFrom), f"{path} must import names from {top}"
                    assert alias.name in castle_steward_engine.__all__, (path, alias.name)
                    assert alias.name in engine_names, (path, alias.name)
                    engine_aliases.add(alias.asname or alias.name)
                else:
                    assert top in STDLIB or top in allowed, f"{path} unexpected import: {mod}"
                    if top in {"pydantic_settings", "tomllib"}:
                        assert path.stem == "config", (path, mod)
                    if top == "castle_steward_coding":
                        sibling = (sub or alias.name).split(".")[0]
                        assert sibling not in blocked.get(path.stem, set()), (path, sibling)
                        if path.parent == CODING_DIR:
                            assert sibling != "cleanup", (path, sibling)
                        if path.stem == "waits":
                            if isinstance(node, ast.ImportFrom):
                                assert alias.name != "*", (path, mod)
                                if not sub and alias.name in pure_wait_helpers:
                                    wait_git_aliases[alias.asname or alias.name] = alias.name
                                elif sibling in pure_wait_helpers:
                                    assert (
                                        sub == sibling and alias.name in pure_wait_helpers[sub]
                                    ), (
                                        path,
                                        f"{mod}.{alias.name}",
                                    )
                            elif not sub:
                                pkg = alias.asname or alias.name
                                for target in pure_wait_helpers:
                                    wait_git_aliases[f"{pkg}.{target}"] = target
                            elif sibling in pure_wait_helpers:
                                assert sub == sibling, (path, mod)
                                wait_git_aliases[alias.asname or alias.name] = sibling
                    if path.stem in {"github", "waits"}:
                        assert top != "subprocess", path
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            if isinstance(node.value, ast.Name) and node.value.id in engine_aliases:
                assert not node.attr.startswith("_"), (path, ast.unparse(node))
            # Wait builders take already-fetched data: no live Git or GitHub calls.
            if (git_mod := wait_git_aliases.get(ast.unparse(node.value))) is not None:
                assert node.attr in pure_wait_helpers[git_mod], (path, ast.unparse(node))


@pytest.mark.parametrize("package", ["castle_steward_coding", "castle_steward_coding.cleanup"])
def test_prompt_template_context_matches_render_calls(package: str) -> None:
    from jinja2 import meta

    from castle_steward_coding.prompts import _ENV

    prompt_templates = import_module(f"{package}.prompt_templates")
    templates = {name: value for name, value in vars(prompt_templates).items() if name.isupper()}
    source = ROOT.joinpath(*package.split("."), "prompts.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    referenced = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tpl"
    }
    assert referenced == templates.keys()
    for call in ast.walk(tree):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_render"
        ):
            continue
        template = call.args[0]
        assert isinstance(template, ast.Attribute) and template.attr in templates
        expected = meta.find_undeclared_variables(_ENV.parse(templates[template.attr]))
        assert {kw.arg for kw in call.keywords} == expected, template.attr


def test_lazy_top_level_and_mcp_never_load_langgraph_sqlite_or_testing() -> None:
    code = (
        "import sys, castle_steward_engine, castle_steward_engine.mcp_server, "
        "castle_steward_engine.cli; "
        "assert castle_steward_engine.QuotaSnapshot().by_agent == {}; "
        "assert castle_steward_engine.QuotaReading().blocked is False; "
        "assert castle_steward_engine.waits.QuestionsWait("
        "questions=(castle_steward_engine.waits.Question(prompt='q'),)).type == 'questions'; "
        "assert castle_steward_engine.NonBlankStr is castle_steward_engine.waits.NonBlankStr; "
        "assert castle_steward_engine.Wait is castle_steward_engine.waits.Wait; "
        "assert castle_steward_engine.RunEvent is castle_steward_engine.events.RunEvent; "
        "assert castle_steward_engine.retry.DEFAULT_ATTEMPTS > 0; "
        "assert issubclass(castle_steward_engine.TransientExternalError, RuntimeError); "
        "assert 'castle_steward_coding' not in sys.modules; "
        "names = ['code-and-ship', 'code', 'ship', 'single-agent-code', "
        "'cleanup', 'cleanup-task']; "
        "assert [castle_steward_engine.load_workflow(n).name for n in names] == names; "
        "bad = [m for m in ('langgraph', 'sqlite3', 'sqlalchemy', 'sqlmodel', 'alembic', "
        "'castle_steward_engine.serve', 'castle_steward_engine.supervisor', "
        "'castle_steward_engine.testing') "
        "if m in sys.modules]; "
        "assert not bad, f'unexpectedly imported: {bad}'; "
        "assert all(hasattr(castle_steward_engine, n) for n in castle_steward_engine.__all__)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_serve_settings_only_constructed_in_cli() -> None:
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        if path.name == "cli.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("EngineSettings", "ServeSettings")
            ):
                raise AssertionError(
                    f"{node.func.id}() must only be constructed in cli.py, not {path.name}"
                )


def test_registered_workflow_models_are_pydantic_complete_at_import() -> None:
    from castle_steward_coding import state as coding_state
    from castle_steward_engine.sdk.workflow import load_workflows

    for name, wf in sorted(load_workflows().items()):
        assert wf.input.__pydantic_complete__, f"{name}.input has unresolved forward refs"
        assert wf.state.__pydantic_complete__, f"{name}.state has unresolved forward refs"
    for update_cls, state_cls in (
        (coding_state.WorkflowStateUpdate, coding_state.WorkflowState),
        (coding_state.CodeBaseStateUpdate, coding_state.CodeStateBase),
        (coding_state.CodeStateUpdate, coding_state.CodeState),
        (coding_state.ShipStateUpdate, coding_state.ShipStateBase),
    ):
        unknown = set(update_cls.__annotations__) - set(state_cls.model_fields)
        assert not unknown, f"{update_cls.__name__} keys missing on {state_cls.__name__}: {unknown}"
    for review_query in ("valid_code_reviews", "code_reviews_for", "blocking_findings"):
        assert hasattr(coding_state.CodeStateBase, review_query)
        assert not hasattr(coding_state.ShipState, review_query)


def test_dispatch_api_never_imports_supervisor_store_engine_or_db() -> None:
    forbidden_mods = {
        "castle_steward_engine.supervisor",
        "castle_steward_engine.store",
        "castle_steward_engine.db",
        "castle_steward_engine.devices",
        "castle_steward_engine.engine",
        "castle_steward_engine.serve",
    }
    for level, mod in _imports(ENGINE_DIR / "dispatch_api.py"):
        assert level == 0, f"dispatch_api.py must not use relative imports (level={level})"
        assert mod.split(".")[0] not in STORAGE_AND_GRAPH, f"dispatch_api.py imports {mod}"
        assert mod not in forbidden_mods, f"dispatch_api.py imports {mod}"
