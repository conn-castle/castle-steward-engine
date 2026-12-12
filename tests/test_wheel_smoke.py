"""End-to-end packaged wheel smoke test via deploy/install.sh, CLI, and HTTP/UI."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import tomllib
import urllib.request
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_HOST_ENV = dict(os.environ)  # capture before conftest overrides XDG_DATA_HOME


def _run(cmd: list[str], *, env: dict[str, str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{cmd!r} ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


def _http_get(url: str) -> tuple[int, str]:
    with _OPENER.open(url, timeout=5.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def test_packaged_wheel_install_script_cli_and_serve(tmp_path: Path) -> None:
    smoke_dir_raw = os.environ.get("STEW_ENGINE_SMOKE_DIR")
    if not smoke_dir_raw:
        pytest.skip("set STEW_ENGINE_SMOKE_DIR (or run 'make wheel-smoke')")
    home, xdg, work, tmp_dir = (tmp_path / n for n in ("home", "xdg", "work", "tmp"))
    for d in (home, xdg, work, tmp_dir):
        d.mkdir()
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
    assert json.loads(_run([launcher, "version"], env=env, cwd=work))["install_root"] == str(
        (xdg / "castle-steward-engine").resolve()
    )
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = set(pyproject["project"]["entry-points"]["castle_steward_engine.workflows"])
    assert {
        w["name"] for w in json.loads(_run([launcher, "workflows"], env=env, cwd=work))
    } >= expected

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    base = f"http://127.0.0.1:{port}"
    log = tmp_path / "serve.log"
    cmd = [
        launcher,
        "--state-dir",
        str(tmp_path / "state"),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with log.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                assert proc.poll() is None, log.read_text(errors="replace")
                try:
                    if _http_get(f"{base}/api/health")[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                pytest.fail(f"health timeout:\n{log.read_text(errors='replace')}")

            status, body = _http_get(f"{base}/")
            assert status == 200 and "<html" in body.lower()
            assert _http_get(f"{base}/api/workflows")[0] == 200
            assert _http_get(f"{base}/api/jobs")[0] == 200
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=15.0) == 0, log.read_text(errors="replace")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
