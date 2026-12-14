"""End-to-end packaged wheel smoke test: install.sh, CLI, HTTP/UI, and N -> N+1 auto-update."""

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
from urllib.parse import urlsplit

import pytest

from castle_steward_engine.install import _inspect_wheel
from tests.conftest import LocalReleaseServer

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
        "version": engine_version(), "prefix": str(Path(sys.prefix).resolve()), "answer": s.answer,
    }))
    return {}

_g: Graph[St] = Graph()
_g.wait(
    "ask",
    ask=lambda s: waits.QuestionsWait(questions=(waits.Question(prompt=s.input.name),)),
    then=lambda _s, r: {"answer": r.answers[0].text},
).step("rec", _rec).entry("ask").edge("ask", "rec").edge("rec", END)
WORKFLOW = Workflow(
    name="smoke-wait", input=In, state=St, graph=_g,
    label=lambda i: JobLabel(group="smoke", title=i.name),
)

def _review_workflow(name, ask):
    g: Graph[St] = Graph()
    g.wait(
        "review", ask=ask, then=lambda _s, r: {"answer": f"{r.approved}:{r.summary}"},
    ).step("rec", _rec).entry("review").edge("review", "rec").edge("rec", END)
    label = lambda _i: JobLabel(group="smoke")
    return Workflow(name=name, input=In, state=St, graph=g, label=label)

CODE_REVIEW = _review_workflow("smoke-code-review", lambda s: waits.CodeReviewWait(
    question="Review", diff=waits.PatchFile(path=Path(s.input.name))))
HTML_REVIEW = _review_workflow("smoke-html-review", lambda s: waits.HtmlReviewWait(
    question="Review", page=waits.File(path=Path(s.input.name))))
"""


def _run(cmd: list[str], *, env: dict[str, str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{cmd!r} ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


def _http(
    method: str, url: str, body: dict[str, Any] | None = None, *, origin: str | None = None
) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if origin is not None:
        headers["Origin"] = origin
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with _OPENER.open(req, timeout=10.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _single_wheel(directory: Path) -> tuple[Path, str, str]:
    wheels = sorted(directory.glob("*.whl"))
    assert len(wheels) == 1, f"expected 1 wheel in {directory}, found {wheels}"
    whl = wheels[0]
    return whl, _inspect_wheel(whl)[0], hashlib.sha256(whl.read_bytes()).hexdigest()


def _write_smoke_plugin(plugin_dir: Path) -> None:
    di = plugin_dir / "smoke_wf-0.1.0.dist-info"
    di.mkdir(parents=True)
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: smoke-wf\nVersion: 0.1.0\n")
    (di / "entry_points.txt").write_text(
        "[castle_steward_engine.workflows]\nsmoke-wait = smoke_wf:WORKFLOW\n"
        "smoke-code-review = smoke_wf:CODE_REVIEW\nsmoke-html-review = smoke_wf:HTML_REVIEW\n"
    )
    (plugin_dir / "smoke_wf.py").write_text(_SMOKE_PLUGIN_PY, encoding="utf-8")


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


def _write_stale_skills(skills_dir: Path) -> None:
    """Mimic an outdated external skill copy that must never handle Engine reviews."""
    for rel, body in (
        ("request-human-code-review/scripts/code_review.py", "raise SystemExit(3)\n"),
        ("request-human-html-review/scripts/html_review.mjs", "process.exit(3)\n"),
    ):
        (skills_dir / rel).parent.mkdir(parents=True)
        (skills_dir / rel).write_text(body, encoding="utf-8")


def _job_answer(base: str, job_id: str) -> str:
    _wait_phase(base, job_id, "completed")
    raw = _http("GET", f"{base}/api/jobs/{job_id}/artifacts/runner.json")[1]
    return str(json.loads(raw)["answer"])


def _open_bundled_review(base: str, workflow: str, target: Path) -> tuple[str, str, str]:
    """Open a review via the dashboard API; return `(job_id, review_url, review_origin)`."""
    st, raw = _http(
        "POST", f"{base}/api/jobs", {"workflow": workflow, "input": {"name": str(target)}}
    )
    assert st == 201
    job_id = json.loads(raw)["job_id"]
    wait_id = _wait_phase(base, job_id, "waiting")["pending_waits"][0]["wait_id"]
    open_url = f"{base}/api/jobs/{job_id}/waits/{wait_id}/open-review"
    url = json.loads(_http("POST", open_url, {}, origin=base)[1])["url"]
    parts = urlsplit(url)
    return job_id, url, f"{parts.scheme}://{parts.netloc}"


def _review_bundled_tools_end_to_end(base: str, work: Path) -> None:
    """Submit real code and HTML reviews through the review tools shipped in the wheel."""
    patch = work / "smoke.patch"
    patch.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n", encoding="utf-8")
    job, url, origin = _open_bundled_review(base, "smoke-code-review", patch)
    assert (
        _http("POST", f"{url}submit", {"approved": True, "summary": "code"}, origin=origin)[0]
        == 200
    )
    assert _job_answer(base, job) == "True:code"

    page = work / "smoke.html"
    page.write_text("<html><head></head><body><h1>Smoke</h1></body></html>", encoding="utf-8")
    job, url, origin = _open_bundled_review(base, "smoke-html-review", page)
    endpoint = re.search(r'const endpoint = "(/[^"]+)"', _http("GET", url)[1])
    assert endpoint is not None
    submit = f"{origin}{endpoint[1]}/submit"
    assert _http("POST", submit, {"approved": True, "summary": "html"}, origin=origin)[0] == 200
    assert _job_answer(base, job) == "True:html"


def test_packaged_wheel_install_script_cli_and_cross_version_auto_update(tmp_path: Path) -> None:
    smoke_dir_raw = os.environ.get("STEW_ENGINE_SMOKE_DIR")
    if not smoke_dir_raw:
        pytest.skip("set STEW_ENGINE_SMOKE_DIR (or run 'make wheel-smoke')")
    next_dir_raw = os.environ.get("STEW_ENGINE_SMOKE_NEXT_DIR")
    assert next_dir_raw, "STEW_ENGINE_SMOKE_NEXT_DIR must be set alongside STEW_ENGINE_SMOKE_DIR"

    whl_n, ver_n, sha_n = _single_wheel(Path(smoke_dir_raw).resolve())
    whl_n1, ver_n1, sha_n1 = _single_wheel(Path(next_dir_raw).resolve())
    assert ver_n != ver_n1

    home, xdg, work, tmp_dir, plugin_dir = (
        tmp_path / n for n in ("home", "xdg", "work", "tmp", "plugin")
    )
    for d in (home, xdg, work, tmp_dir):
        d.mkdir()
    _write_smoke_plugin(plugin_dir)
    _write_stale_skills(tmp_path / "stale-skills")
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
    ver_out = json.loads(_run([launcher, "version"], env=env, cwd=work))
    assert ver_out["version"] == ver_n and ver_out["install_root"] == str(install_root)
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = set(pyproject["project"]["entry-points"]["castle_steward_engine.workflows"])
    assert {
        w["name"] for w in json.loads(_run([launcher, "workflows"], env=env, cwd=work))
    } >= expected

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    base = f"http://127.0.0.1:{port}"
    rel_srv = LocalReleaseServer()
    rel_srv.publish(ver_n, whl_n, sha_n)
    serve_env = {
        **env,
        "PYTHONPATH": str(plugin_dir),
        "STEW_ENGINE_SERVE_RELEASE_URL": f"{rel_srv.base_url}/releases/latest",
        "STEW_ENGINE_SERVE_UPDATE_INTERVAL_SECONDS": "0.2",
        "STEW_ENGINE_SERVE_POLL_INTERVAL_SECONDS": "0.05",
    }
    cmd = [
        launcher,
        "--state-dir",
        str(tmp_path / "state"),
        "serve",
        "--skills-dir",
        str(tmp_path / "stale-skills"),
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
        log_n = tmp_path / "serve-n.log"
        proc = _start_serve(log_n)
        health_n = _wait_health(base, proc, log_n)
        assert health_n["version"] == ver_n and health_n["draining_for"] is None
        status, body = _http("GET", f"{base}/")
        assert status == 200 and "<html" in body.lower()
        assert _http("GET", f"{base}/api/workflows")[0] == 200
        assert _http("GET", f"{base}/api/jobs")[0] == 200

        st_a, raw_a = _http(
            "POST", f"{base}/api/jobs", {"workflow": "smoke-wait", "input": {"name": "a"}}
        )
        assert st_a == 201
        job_a = json.loads(raw_a)["job_id"]
        wait_a = _wait_phase(base, job_a, "waiting")["pending_waits"][0]["wait_id"]

        deadline = time.monotonic() + 5.0
        while rel_srv.not_modified_count < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rel_srv.not_modified_count >= 1

        rel_srv.publish(ver_n1, whl_n1, sha_n1)
        assert proc.wait(timeout=60.0) == 75, log_n.read_text(errors="replace")
        assert (install_root / "current").readlink() == Path(f"versions/{ver_n1}")
        assert (install_root / "previous").readlink() == Path(f"versions/{ver_n}")

        log_n1 = tmp_path / "serve-n1.log"
        proc = _start_serve(log_n1)
        health_n1 = _wait_health(base, proc, log_n1)
        assert health_n1["version"] == ver_n1 and health_n1["draining_for"] is None

        st_b, raw_b = _http(
            "POST", f"{base}/api/jobs", {"workflow": "smoke-wait", "input": {"name": "b"}}
        )
        assert st_b == 201
        job_b = json.loads(raw_b)["job_id"]
        wait_b = _wait_phase(base, job_b, "waiting")["pending_waits"][0]["wait_id"]

        for jid, wid, text in ((job_a, wait_a, "from-a"), (job_b, wait_b, "from-b")):
            reply = {"value": {"answers": [{"text": text}]}}
            assert _http("POST", f"{base}/api/jobs/{jid}/waits/{wid}/reply", reply)[0] == 200
        _wait_phase(base, job_a, "completed")
        _wait_phase(base, job_b, "completed")
        _review_bundled_tools_end_to_end(base, work)

        for jid, ver, ans in ((job_a, ver_n, "from-a"), (job_b, ver_n1, "from-b")):
            info = json.loads(_http("GET", f"{base}/api/jobs/{jid}/artifacts/runner.json")[1])
            assert info == {
                "version": ver,
                "prefix": str((install_root / "versions" / ver / "venv").resolve()),
                "answer": ans,
            }

        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15.0) == 0, log_n1.read_text(errors="replace")
    finally:
        rel_srv.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
