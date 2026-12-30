"""End-to-end packaged wheel smoke test: install.sh, optional extra wheel, and auto-update."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import pytest

from castle_steward_engine.install import _inspect_wheel
from tests.conftest import LocalReleaseServer, write_app_key

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_HOST_ENV = dict(os.environ)  # capture before conftest overrides XDG_DATA_HOME

_SMOKE_PLUGIN_PY = """\
import json, sys
from pathlib import Path
from pydantic import BaseModel, ConfigDict
from castle_steward_engine import END, Graph, JobInfo, JobLabel, Workflow, waits
from castle_steward_engine.version import engine_version

class In(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
class St(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input: In
    answer: str = ""

def _rec(s: St, j: JobInfo) -> dict[str, object]:
    (j.artifacts_dir / "runner.json").write_text(json.dumps({
        "tag": __TAG__, "version": engine_version(),
        "prefix": str(Path(sys.prefix).resolve()), "answer": s.answer,
    }))
    return {}

def _ask(s: St):
    path = Path(s.input.name)
    if path.suffix == ".patch":
        return waits.CodeReviewWait(question="Review", diff=waits.PatchFile(path=path))
    if path.suffix == ".html":
        return waits.HtmlReviewWait(question="Review", page=waits.File(path=path))
    return waits.QuestionsWait(questions=(waits.Question(prompt=s.input.name),))

def _answer(_s, r):
    if isinstance(r, waits.QuestionsReply):
        return {"answer": r.answers[0].text}
    return {"answer": f"{r.approved}:{r.summary}"}

_g: Graph[St] = Graph()
_g.wait(
    "ask", ask=_ask, then=_answer,
).step("rec", _rec).entry("ask").edge("ask", "rec").edge("rec", END)
WORKFLOW = Workflow(
    name=__WF_NAME__, input=In, state=St, graph=_g,
    label=lambda i: JobLabel(group="smoke", title=i.name),
)
"""


def _run(cmd: list[str], *, env: dict[str, str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{cmd!r} ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


def _http(method: str, url: str, body: dict[str, Any] | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {}
    if data is not None:
        parts = urlsplit(url)
        headers = {"Content-Type": "application/json", "Origin": f"{parts.scheme}://{parts.netloc}"}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with _OPENER.open(req, timeout=10.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _single_wheel(directory: Path) -> tuple[Path, str, str]:
    wheels = sorted(directory.glob("*.whl"))
    assert len(wheels) == 1, f"expected 1 wheel in {directory}, found {wheels}"
    whl = wheels[0]
    return whl, _inspect_wheel(whl)[0], hashlib.sha256(whl.read_bytes()).hexdigest()


def _build_extra_wheel(
    dest: Path,
    *,
    env: dict[str, str],
    tag: str = "v1",
    wf_name: str = "smoke-wait",
    deps: tuple[str, ...] = ("castle-steward-engine", "pydantic>=2.0"),
) -> Path:
    src, out = dest / "src", dest / "dist"
    src.mkdir(parents=True, exist_ok=True)
    plugin = _SMOKE_PLUGIN_PY.replace("__TAG__", repr(tag)).replace("__WF_NAME__", repr(wf_name))
    (src / "smoke_wf.py").write_text(plugin, encoding="utf-8")
    deps_toml = ", ".join(json.dumps(d) for d in deps)
    (src / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "smoke-wf"\nversion = "0.1.0"\n'
        f"dependencies = [{deps_toml}]\n"
        '[project.entry-points."castle_steward_engine.workflows"]\n'
        f'{json.dumps(wf_name)} = "smoke_wf:WORKFLOW"\n'
        '[tool.setuptools]\npy-modules = ["smoke_wf"]\n',
        encoding="utf-8",
    )
    _run(["uv", "build", "--wheel", "--out-dir", str(out), str(src)], env=env)
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0]


def _wait_health(base: str, proc: subprocess.Popen[Any], log: Path) -> dict[str, Any]:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        assert proc.poll() is None, log.read_text(errors="replace")
        try:
            status, body = _http("GET", f"{base}/api/health")
            if status == 200:
                return dict(json.loads(body))
        except OSError:
            pass
        time.sleep(0.1)
    pytest.fail(f"health timeout:\n{log.read_text(errors='replace')}")


def _wait_phase(base: str, job_id: str, expected: str) -> dict[str, Any]:
    deadline, last = time.monotonic() + 20.0, {}
    while time.monotonic() < deadline:
        last = dict(json.loads(_http("GET", f"{base}/api/jobs/{job_id}")[1]))
        if last["phase"] == expected:
            return last
        time.sleep(0.1)
    pytest.fail(f"job {job_id} did not reach {expected!r}; last={last!r}")


def _start_wait_job(base: str, name: str) -> tuple[str, str]:
    st, raw = _http("POST", f"{base}/api/jobs", {"workflow": "smoke-wait", "input": {"name": name}})
    assert st == 201
    jid = json.loads(raw)["job_id"]
    return jid, _wait_phase(base, jid, "waiting")["pending_waits"][0]["wait_id"]


def _reply_wait(base: str, jid: str, wid: str, text: str) -> None:
    reply = {"value": {"answers": [{"text": text}]}}
    assert _http("POST", f"{base}/api/jobs/{jid}/waits/{wid}/reply", reply)[0] == 200


def _submit_review(base: str, target: Path) -> None:
    """Submit through the installed tool and verify the workflow received the verdict."""
    job_id, wait_id = _start_wait_job(base, str(target))
    job_url = f"{base}/api/jobs/{job_id}"
    url = json.loads(_http("POST", f"{job_url}/waits/{wait_id}/open-review", {})[1])["url"]
    if target.suffix == ".html":
        # The HTML overlay embeds its per-session submission endpoint in the page.
        endpoint = re.search(r'const endpoint = "(/[^"]+)"', _http("GET", url)[1])
        assert endpoint is not None
        url = urljoin(url, endpoint[1] + "/")
    assert _http("POST", url + "submit", {"approved": True, "summary": target.name})[0] == 200
    _wait_phase(base, job_id, "completed")
    raw = _http("GET", f"{job_url}/artifacts/runner.json")[1]
    assert json.loads(raw)["answer"] == f"True:{target.name}"


def test_packaged_wheel_install_script_cli_and_cross_version_auto_update(tmp_path: Path) -> None:
    smoke_dir_raw = os.environ.get("STEW_ENGINE_SMOKE_DIR")
    if not smoke_dir_raw:
        pytest.skip("set STEW_ENGINE_SMOKE_DIR (or run 'make wheel-smoke')")
    next_dir_raw = os.environ.get("STEW_ENGINE_SMOKE_NEXT_DIR")
    assert next_dir_raw, "STEW_ENGINE_SMOKE_NEXT_DIR must be set alongside STEW_ENGINE_SMOKE_DIR"

    whl_n, ver_n, sha_n = _single_wheel(Path(smoke_dir_raw).resolve())
    whl_n1, ver_n1, sha_n1 = _single_wheel(Path(next_dir_raw).resolve())
    assert ver_n != ver_n1

    home, xdg, work, tmp_dir, extras = (
        tmp_path / n for n in ("home", "xdg", "work", "tmp", "extras")
    )
    for d in (home, xdg, work, tmp_dir):
        d.mkdir()
    # Both tools must work even when the service points at broken external copies.
    stale = tmp_path / "stale-skills"
    for kind, script in (("code", "code_review.py"), ("html", "html_review.mjs")):
        scripts = stale / f"request-human-{kind}-review/scripts"
        scripts.mkdir(parents=True)
        (scripts / script).write_text("invalid script")
    install_root = (xdg / "castle-steward-engine").resolve()
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "XDG_DATA_HOME": str(xdg),
        "UV_CACHE_DIR": _run(["uv", "cache", "dir"], env=_HOST_ENV).strip(),
        "UV_PYTHON_INSTALL_DIR": _run(["uv", "python", "dir"], env=_HOST_ENV).strip(),
        "TMPDIR": str(tmp_dir),
        "STEW_ENGINE_RELEASE_BASE_URL": Path(smoke_dir_raw).resolve().as_uri(),
    }

    install_sh = str(_REPO_ROOT / "deploy/install.sh")
    _run(["sh", install_sh], env=env, cwd=work)
    _run(["sh", install_sh], env=env, cwd=work)  # idempotent re-run

    launcher = str(home / ".local/bin/stew-engine")

    def _cli(*args: str) -> Any:
        return json.loads(_run([launcher, *args], env=env, cwd=work))

    ver_out = _cli("version")
    assert ver_out["version"] == ver_n and ver_out["install_root"] == str(install_root)
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = set(pyproject["project"]["entry-points"]["castle_steward_engine.workflows"])
    assert {w["name"] for w in _cli("workflows")} >= expected
    venv_py = str(install_root / "versions" / ver_n / "venv/bin/python")
    rubric = _run(
        [
            venv_py,
            "-c",
            (
                "from castle_steward_coding import retrospective as r; "
                "from castle_steward_coding.cleanup.prompts import audit_interfaces_prompt; "
                "from castle_steward_coding.cleanup.state import CleanupState; "
                "ver, body = r.load_skill(); assert ver == 1; print(body); "
                "state = CleanupState(input=dict(checkout='/'), report_path='/new', "
                "previous_report_path='/old'); print(audit_interfaces_prompt(state))"
            ),
        ],
        env=env,
        cwd=work,
    )
    assert rubric.startswith("# pr-retrospective") and not rubric.startswith("---")

    assert "# interface-audit" in rubric and "# Interface Audit Report Structure" in rubric
    assert "# Interface Audit Update Workflow" in rubric

    # Install locally built extra wheel on N, delete source, and verify bad wheels fail safely.
    w_v1 = _build_extra_wheel(extras / "v1", env=env, tag="v1")
    env_v1 = _cli("update", "--extra-wheel", str(w_v1))["version"]
    assert env_v1.startswith(f"{ver_n}+extra+")
    w_v1.unlink()
    assert {w["name"] for w in _cli("workflows")} >= expected | {"smoke-wait"}
    bad_whl = extras / "corrupt-0.1.0-py3-none-any.whl"
    bad_whl.write_text("not a zip", encoding="utf-8")
    for bad in (
        bad_whl,
        whl_n1,
        _build_extra_wheel(extras / "bad_dep", env=env, deps=("pydantic<2.0",)),
        _build_extra_wheel(extras / "dup_wf", env=env, wf_name="code"),
    ):
        res = subprocess.run(
            [launcher, "update", "--extra-wheel", str(bad)],
            env=env,
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 1 and json.loads(res.stderr)["error"] == "EngineError"
    assert (install_root / "current").readlink() == Path(f"versions/{env_v1}")
    assert not [p for p in (install_root / "versions").iterdir() if p.name.startswith(".staging")]

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    base = f"http://127.0.0.1:{port}"
    rel_srv, extra_srv = LocalReleaseServer(), LocalReleaseServer()
    rel_srv.publish(ver_n, whl_n, sha_n)
    cached = install_root / "current" / "extra-wheel" / w_v1.name
    extra_srv.publish("plugin/1", cached, hashlib.sha256(cached.read_bytes()).hexdigest())
    app_key = tmp_path / "app.pem"
    write_app_key(app_key)
    serve_env = {
        **env,
        "STEW_ENGINE_SERVE_RELEASE_URL": f"{rel_srv.base_url}/releases/latest",
        "STEW_ENGINE_EXTRA_WHEEL_RELEASE_URL": (
            f"{extra_srv.base_url}/repos/acme/plugin/releases/latest"
        ),
        "STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_ID": "123",
        "STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_PRIVATE_KEY_FILE": str(app_key),
        "STEW_ENGINE_SERVE_UPDATE_INTERVAL_SECONDS": "0.2",
        "STEW_ENGINE_SERVE_POLL_INTERVAL_SECONDS": "0.05",
    }
    cmd = [
        launcher,
        "--state-dir",
        str(tmp_path / "state"),
        "serve",
        "--skills-dir",
        str(stale),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]

    def _start_serve(log: Path) -> subprocess.Popen[Any]:
        with log.open("w", encoding="utf-8") as log_f:
            return subprocess.Popen(
                cmd, cwd=work, env=serve_env, stdout=log_f, stderr=subprocess.STDOUT
            )

    proc: subprocess.Popen[Any] | None = None
    try:
        log_v1 = tmp_path / "serve-v1.log"
        proc = _start_serve(log_v1)
        health_v1 = _wait_health(base, proc, log_v1)
        assert health_v1["version"] == env_v1 and health_v1["draining_for"] is None
        status, body = _http("GET", f"{base}/")
        assert status == 200 and "<html" in body.lower()
        assert _http("GET", f"{base}/api/workflows")[0] == 200
        assert _http("GET", f"{base}/api/jobs")[0] == 200

        job_a, wait_a = _start_wait_job(base, "a")

        deadline = time.monotonic() + 5.0
        while rel_srv.not_modified_count < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rel_srv.not_modified_count >= 1

        # Same-version extra wheel with changed content: old wait stays on v1, new job uses v2.
        w_v2 = _build_extra_wheel(extras / "v2", env=env, tag="v2")
        assert w_v2.name == w_v1.name
        sha_v2 = hashlib.sha256(w_v2.read_bytes()).hexdigest()
        fp_v2 = sha_v2[:12]
        env_v2 = f"{ver_n}+extra+{fp_v2}"
        assert env_v2 != env_v1
        extra_srv.publish("plugin/2", w_v2, sha_v2)
        w_v2.unlink()
        assert proc.wait(timeout=60.0) == 75, log_v1.read_text(errors="replace")
        assert (install_root / "current").readlink() == Path(f"versions/{env_v2}")
        sent = [(path, headers["Authorization"]) for path, headers in extra_srv.requests]
        assert (f"/assets/{w_v2.name}", "Bearer ghs_1") in sent

        log_v2 = tmp_path / "serve-v2.log"
        proc = _start_serve(log_v2)
        health_v2 = _wait_health(base, proc, log_v2)
        assert health_v2["version"] == env_v2 and health_v2["draining_for"] is None
        job_b, wait_b = _start_wait_job(base, "b")
        _reply_wait(base, job_a, wait_a, "from-a")
        _wait_phase(base, job_a, "completed")

        # Automatic N -> N+1 carries forward the deleted v2 wheel and prunes env_v1.
        env_n1 = f"{ver_n1}+extra+{fp_v2}"
        rel_srv.publish(ver_n1, whl_n1, sha_n1)
        assert proc.wait(timeout=60.0) == 75, log_v2.read_text(errors="replace")
        assert (install_root / "current").readlink() == Path(f"versions/{env_n1}")
        assert (install_root / "previous").readlink() == Path(f"versions/{env_v2}")
        assert not (install_root / "versions" / env_v1).exists()

        log_n1 = tmp_path / "serve-n1.log"
        proc = _start_serve(log_n1)
        health_n1 = _wait_health(base, proc, log_n1)
        assert health_n1["version"] == env_n1 and health_n1["draining_for"] is None
        job_c, wait_c = _start_wait_job(base, "c")

        for jid, wid, text in ((job_b, wait_b, "from-b"), (job_c, wait_c, "from-c")):
            _reply_wait(base, jid, wid, text)
            _wait_phase(base, jid, "completed")

        patch = work / "smoke.patch"
        patch.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n")
        _submit_review(base, patch)
        page = work / "smoke.html"
        page.write_text("<html><head></head><body><h1>Smoke</h1></body></html>")
        _submit_review(base, page)

        for jid, eid, tag, ver, ans in (
            (job_a, env_v1, "v1", ver_n, "from-a"),
            (job_b, env_v2, "v2", ver_n, "from-b"),
            (job_c, env_n1, "v2", ver_n1, "from-c"),
        ):
            info = json.loads(_http("GET", f"{base}/api/jobs/{jid}/artifacts/runner.json")[1])
            assert info == {
                "tag": tag,
                "version": ver,
                "prefix": str((install_root / "versions" / eid / "venv").resolve()),
                "answer": ans,
            }

        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15.0) == 0, log_n1.read_text(errors="replace")
        assert _cli("rollback")["version"] == env_v2
        assert _cli("update", "--wheel", str(whl_n1))["version"] == env_n1
        next((install_root / "versions" / env_n1 / "extra-wheel").glob("*.whl")).unlink()
        missing = subprocess.run(
            [launcher, "update", "--wheel", str(whl_n)],
            env=env,
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing.returncode == 1 and json.loads(missing.stderr)["error"] == "EngineError"
        # Re-supplying wheels repairs missing engine-wheel and missing/corrupt extra-wheel caches.
        w_v2_cached = next((install_root / "versions" / env_v2 / "extra-wheel").glob("*.whl"))
        next((install_root / "versions" / env_n1 / "engine-wheel").glob("*.whl")).unlink()
        assert (
            _cli("update", "--wheel", str(whl_n1), "--extra-wheel", str(w_v2_cached))["version"]
            == env_n1
        )
        next((install_root / "versions" / env_n1 / "extra-wheel").glob("*.whl")).write_bytes(b"bad")
        assert _cli("update", "--extra-wheel", str(w_v2_cached))["version"] == env_n1
        assert _cli("update", "--wheel", str(whl_n1))["version"] == env_n1
        assert _cli("update", "--clear-extra-wheel")["version"] == ver_n1
        assert "smoke-wait" not in {w["name"] for w in _cli("workflows")}
    finally:
        rel_srv.close()
        extra_srv.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
