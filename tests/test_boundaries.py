"""AST and runtime subprocess enforcement of architectural import boundaries."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "castle_steward_engine"
CODING_DIR = ROOT / "castle_steward_coding"
STDLIB = sys.stdlib_module_names | {"__future__"}


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or ""))
    return found


def test_engine_never_imports_coding_or_workflows() -> None:
    for path in sorted(ENGINE_DIR.rglob("*.py")):
        for level, mod in _imports(path):
            assert level <= 1, f"{path} has escaping relative import level={level}"
            assert not mod.startswith("castle_steward_coding"), f"{path} imports {mod}"


def test_all_engine_exceptions_live_in_errors_module() -> None:
    import inspect

    from castle_steward_engine import errors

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


def test_workflow_sdk_only_imports_stdlib_and_pydantic() -> None:
    forbidden = {"langgraph", "mcp", "sqlite3", "sqlalchemy", "sqlmodel", "alembic", "subprocess"}
    for filename, allowed_mods in (
        ("errors.py", set[str]()),
        (
            "retry.py",
            {"castle_steward_engine.errors", "castle_steward_engine.workflow"},
        ),
        (
            "routing.py",
            {"castle_steward_engine.waits", "castle_steward_engine.workflow"},
        ),
        ("waits.py", set[str]()),
        ("workflow.py", {"castle_steward_engine.errors", "castle_steward_engine.waits"}),
        (
            "events.py",
            {
                "castle_steward_engine.errors",
                "castle_steward_engine.waits",
                "castle_steward_engine.workflow",
            },
        ),
    ):
        sdk_path = ENGINE_DIR / filename
        for level, mod in _imports(sdk_path):
            assert level == 0, f"{filename} must not use relative imports (level={level}, {mod!r})"
            top = mod.split(".")[0]
            assert top not in forbidden, f"{filename} must not import {mod}"
            assert top in STDLIB or top == "pydantic" or mod in allowed_mods, (
                f"{filename} unexpected import: {mod}"
            )


def test_mcp_server_never_imports_sqlite_or_langgraph() -> None:
    for level, mod in _imports(ENGINE_DIR / "mcp_server.py"):
        assert level == 0, f"mcp_server.py must not use relative imports (level={level})"
        assert mod.split(".")[0] not in {
            "sqlite3",
            "sqlalchemy",
            "sqlmodel",
            "alembic",
            "langgraph",
        }, f"mcp_server.py imports {mod}"


def test_store_never_imports_sqlite3() -> None:
    for _level, mod in _imports(ENGINE_DIR / "store.py"):
        assert mod.split(".")[0] not in {"sqlite3", "threading"}, f"store.py imports {mod}"
        assert not mod.startswith("castle_steward_engine.migrations"), f"store.py imports {mod}"


def test_coding_import_boundaries() -> None:
    import castle_steward_engine

    engine_public = set(castle_steward_engine.__all__)
    coding_files = sorted(CODING_DIR.rglob("*.py"))
    assert CODING_DIR / "git_ops.py" in coding_files
    assert CODING_DIR / "github_client.py" in coding_files
    assert CODING_DIR / "models.py" in coding_files
    assert CODING_DIR / "routing.py" in coding_files
    assert CODING_DIR / "tools.py" in coding_files
    assert CODING_DIR / "waits.py" in coding_files
    assert CODING_DIR / "prompt_templates.py" in coding_files
    tpl_tree = ast.parse((CODING_DIR / "prompt_templates.py").read_text(encoding="utf-8"))
    for node in ast.walk(tpl_tree):
        assert not isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ), f"prompt_templates.py must contain only pure text constants, found {type(node).__name__}"
    allowed = {"jinja2", "pydantic", "pydantic_settings", "castle_steward_coding"}
    forbidden_siblings: dict[str, set[str]] = {
        "git_ops.py": {"github_client", "github", "ship", "worktree"},
        "github_client.py": {"github", "ship", "worktree"},
        "ship.py": {"github_client"},
        "review.py": {"github", "github_client"},
        "tools.py": {"github", "github_client"},
        "single_agent.py": {"github", "github_client"},
    }
    forbidden_stdlib: dict[str, set[str]] = {
        "github.py": {"subprocess"},
    }
    for path in coding_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        blocked = forbidden_siblings.get(path.name, set())
        blocked_stdlib = forbidden_stdlib.get(path.name, set())
        engine_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in {"langgraph", "sqlalchemy", "sqlmodel", "alembic"}, (
                        f"{path} must not import {alias.name}"
                    )
                    assert top not in blocked_stdlib, f"{path.name} must not import {alias.name}"
                    if top == "castle_steward_engine":
                        assert alias.name == "castle_steward_engine", (
                            f"{path} must import only top-level castle_steward_engine, "
                            f"not {alias.name}"
                        )
                        engine_aliases.add(alias.asname or alias.name)
                    else:
                        assert top in STDLIB or top in allowed, (
                            f"{path} unexpected import: {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                assert node.level <= 1, f"{path} has escaping relative import level={node.level}"
                mod = node.module or ""
                if node.level == 1:
                    imported = {mod.split(".")[0]} if mod else {a.name for a in node.names}
                    assert not (imported & blocked), (
                        f"{path.name} must not import {sorted(imported & blocked)}"
                    )
                    continue
                top = mod.split(".")[0]
                assert top not in {"langgraph", "sqlalchemy", "sqlmodel", "alembic"}, (
                    f"{path} must not import {mod}"
                )
                assert top not in blocked_stdlib, f"{path.name} must not import {mod}"
                if top == "castle_steward_engine":
                    assert mod == "castle_steward_engine", (
                        f"{path} must import only top-level castle_steward_engine, not {mod}"
                    )
                    for alias in node.names:
                        assert not alias.name.startswith("_") and alias.name in engine_public, (
                            f"{path} must import only public castle_steward_engine exports, "
                            f"not {alias.name!r}"
                        )
                        engine_aliases.add(alias.asname or alias.name)
                else:
                    assert top in STDLIB or top in allowed, f"{path} unexpected import: {mod}"
                    if top == "castle_steward_coding":
                        parts = mod.split(".")
                        imported = {parts[1]} if len(parts) > 1 else {a.name for a in node.names}
                        assert not (imported & blocked), (
                            f"{path.name} must not import {sorted(imported & blocked)}"
                        )
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in engine_aliases
                and node.attr.startswith("_")
            ):
                raise AssertionError(
                    f"{path} must not access private engine attribute {node.value.id}.{node.attr}"
                )


def test_prompt_template_context_matches_render_calls() -> None:
    from jinja2 import meta

    from castle_steward_coding import prompt_templates
    from castle_steward_coding.prompts import _ENV

    templates = {name: value for name, value in vars(prompt_templates).items() if name.isupper()}
    tree = ast.parse((CODING_DIR / "prompts.py").read_text(encoding="utf-8"))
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
        "assert [castle_steward_engine.load_workflow(n).name for n in "
        "('code-and-ship', 'code', 'ship', 'single-agent-code')] == "
        "['code-and-ship', 'code', 'ship', 'single-agent-code']; "
        "bad = [m for m in ('langgraph', 'sqlite3', 'sqlalchemy', 'sqlmodel', 'alembic', "
        "'castle_steward_engine.serve', 'castle_steward_engine.supervisor', "
        "'castle_steward_engine.testing') "
        "if m in sys.modules]; "
        "assert not bad, f'unexpectedly imported: {bad}'"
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
    from castle_steward_engine import load_workflows

    for name, wf in sorted(load_workflows().items()):
        assert wf.input.__pydantic_complete__, f"{name}.input has unresolved forward refs"
        assert wf.state.__pydantic_complete__, f"{name}.state has unresolved forward refs"


def test_dispatch_api_never_imports_supervisor_store_engine_or_db() -> None:
    forbidden_top = {"sqlite3", "sqlalchemy", "sqlmodel", "alembic", "langgraph"}
    forbidden_mods = {
        "castle_steward_engine.supervisor",
        "castle_steward_engine.store",
        "castle_steward_engine.engine",
        "castle_steward_engine.serve",
    }
    for level, mod in _imports(ENGINE_DIR / "dispatch_api.py"):
        assert level == 0, f"dispatch_api.py must not use relative imports (level={level})"
        assert mod.split(".")[0] not in forbidden_top, f"dispatch_api.py imports {mod}"
        assert mod not in forbidden_mods, f"dispatch_api.py imports {mod}"
