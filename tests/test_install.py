"""Tests for local versioned wheel installation, atomic symlink switching, and POSIX launcher."""

from __future__ import annotations

import json
import os
import select
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from castle_steward_engine import install as inst
from castle_steward_engine.cli import main as cli_main
from castle_steward_engine.errors import EngineError
from castle_steward_engine.version import SCHEMA_EPOCH, versioned_install_root
from tests.conftest import make_test_wheel

_STUB_UV = """\
import sys
from pathlib import Path
fixed, epoch, *args = sys.argv[1:]
if args[:1] == ["venv"]:
    venv = Path(args[-1])
    py, vf = venv / "bin/python", venv / "ver.txt"
    py.parent.mkdir(parents=True, exist_ok=True)
    sh = '#!/bin/sh\\n[ "$2" = "-c" ] || [ "$4" = "workflows" ] && exit 0\\n'
    py.write_text(
        sh + f'printf \\'{{"version":"%s","schema_epoch":{epoch}}}\\\\n\\' "$(cat "{vf}")"\\n'
    )
    py.chmod(0o755)
    if fixed:
        vf.write_text(fixed)
elif "--no-deps" in args or "-c" in args:
    vf = Path(args[args.index("--python") + 1]).parent.parent / "ver.txt"
    if not vf.exists():
        whl = args[-2] if "-c" in args else args[-1]
        vf.write_text(Path(whl).name.split("-")[1])
"""


def _stub_uv(tmp_path: Path, *, reported: str = "", epoch: int = SCHEMA_EPOCH) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    script, wrapper = tmp_path / "uv.py", tmp_path / "uv"
    script.write_text(_STUB_UV, encoding="utf-8")
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{script}" "{reported}" "{epoch}" "$@"\n'
    )
    wrapper.chmod(0o755)
    return str(wrapper)


def test_install_activate_rollback_launcher_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    xdg, home = tmp_path / "xdg", tmp_path / "home"
    root = xdg / "castle-steward-engine"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.setenv("HOME", str(home))
    w1, w2 = make_test_wheel(tmp_path, "1.0.0"), make_test_wheel(tmp_path, "2.0.0")
    slow_uv = tmp_path / "slow-uv"
    fifo = slow_uv.with_suffix(".pipe")
    os.mkfifo(fifo)
    slow_uv.write_text('#!/bin/sh\nsleep 5 > "$0.pipe" &\nwait\n')
    slow_uv.chmod(0o755)
    with (
        monkeypatch.context() as patch,
        os.fdopen(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK), "rb") as reader,
    ):
        patch.setattr(inst, "_INSTALL_TIMEOUT_SECONDS", 0.5)
        with pytest.raises(EngineError, match="Virtual environment creation timed out"):
            inst.ensure_installed(root, wheel_path=w1, uv_executable=str(slow_uv))
        # EOF means the backend closed its pipe even though the shell was killed.
        assert select.select([reader], [], [], 1)[0] and reader.read() == b""
    assert not list((root / "versions").glob(".staging-*"))

    uv, orig_iw = _stub_uv(tmp_path / "uv"), inst.install_wheel
    monkeypatch.setattr(
        inst,
        "install_wheel",
        lambda d, *, wheel_path, extra_wheel=None, **_kw: orig_iw(
            d, wheel_path=wheel_path, extra_wheel=extra_wheel, uv_executable=uv
        ),
    )

    assert cli_main(["version"]) == 0
    version = json.loads(capsys.readouterr().out)
    assert version["schema_epoch"] == SCHEMA_EPOCH
    assert version["extra_wheel_pinning"] is True
    assert cli_main(["install-launcher"]) == 0
    launcher = Path(json.loads(capsys.readouterr().out)["launcher"])
    assert launcher == home / ".local/bin/stew-engine"
    assert stat.S_IMODE(launcher.stat().st_mode) == 0o755
    for bad_args in (["update"], ["update", "--extra-wheel", "a.whl", "--clear-extra-wheel"]):
        with pytest.raises(SystemExit) as bare_exc:
            cli_main(bad_args)
        assert bare_exc.value.code == 2
    capsys.readouterr()

    assert cli_main(["update", "--extra-wheel", str(tmp_path / "missing.whl")]) == 1
    assert "No cached engine wheel" in json.loads(capsys.readouterr().err)["message"]

    with pytest.raises(EngineError, match=r"missing bundled .*install metadata"):
        orig_iw(root, wheel_path=make_test_wheel(tmp_path, "3.0.0", meta=False), uv_executable=uv)
    bad_uv = _stub_uv(tmp_path / "bad_uv", reported="wrong")
    with pytest.raises(EngineError, match="reported version"):
        orig_iw(root, wheel_path=make_test_wheel(tmp_path, "9.0.0"), uv_executable=bad_uv)
    assert not [p for p in (root / "versions").iterdir() if p.name.startswith(".staging-")]

    for cmd, exp in (
        (["update", "--wheel", str(w1)], ("1.0.0", None, True)),
        (["update", "--wheel", str(w2)], ("2.0.0", "1.0.0", True)),
        (["update", "--wheel", str(w2)], ("2.0.0", "2.0.0", False)),
        (["rollback"], ("1.0.0", "2.0.0", True)),
        (["update", "--wheel", str(w2)], ("2.0.0", "1.0.0", True)),
        (["rollback"], ("1.0.0", "2.0.0", True)),
        (["rollback"], ("2.0.0", "1.0.0", True)),
    ):
        assert cli_main(cmd) == 0
        p = json.loads(capsys.readouterr().out)
        assert (p["version"], p["previous_version"], p["restart_required"]) == exp
        if exp[0] == "1.0.0" and exp[1] is None:
            with pytest.raises(EngineError, match="No previous version"):
                inst.rollback_version(root)
    assert (root / "current").readlink() == Path("versions/2.0.0")
    assert (root / "previous").readlink() == Path("versions/1.0.0")
    assert cli_main(["update", "--extra-wheel", str(tmp_path / "not-a-wheel.txt")]) == 1
    capsys.readouterr()
    assert inst.activate_version(root, "1.0.0", expected_current="1.0.0") is None
    assert (root / "current").readlink() == Path("versions/2.0.0")
    assert orig_iw(root, wheel_path=w1, uv_executable=uv) == ("1.0.0", False)

    # Real POSIX launcher subprocess resolves current -> versions/2.0.0 with zero leaked env vars.
    stub_py = root / "versions/2.0.0/venv/bin/python"
    probe = (
        'import json, os, sys; print(json.dumps({"a0": sys.argv[1], "args": sys.argv[2:], '
        '"leaked": [k for k in ("INSTALL_DIR", "TARGET") if k in os.environ]}))'
    )
    stub_py.write_text(f'#!/bin/sh\nexec "{sys.executable}" -c \'{probe}\' "$0" "$@"\n')
    env = {k: v for k, v in os.environ.items() if k not in ("INSTALL_DIR", "TARGET")}
    env["XDG_DATA_HOME"] = str(xdg)
    cmd = [str(launcher), "version", "--x"]
    out = json.loads(
        subprocess.run(cmd, capture_output=True, text=True, env=env, check=True).stdout
    )
    assert out["a0"] == str(stub_py.resolve()) and "current" not in Path(out["a0"]).parts
    assert out["args"] == ["-P", "-m", "castle_steward_engine", "version", "--x"]
    assert out["leaked"] == []

    # Failed symlink switches preserve both `current` and `previous`, and clean up versions/<ver>.
    orig_sym = inst._atomic_symlink
    for fail_link in ("current", "previous"):

        def _fail(lp: Path, tgt: str, _name: str = fail_link) -> None:
            if lp.name == _name:
                raise OSError("x")
            orig_sym(lp, tgt)

        monkeypatch.setattr(inst, "_atomic_symlink", _fail)
        assert (
            cli_main(["update", "--wheel", str(make_test_wheel(tmp_path, f"4.{fail_link}"))]) == 1
        )
        capsys.readouterr()
        assert not (root / f"versions/4.{fail_link}").exists()
        assert (root / "current").readlink() == Path("versions/2.0.0")
        assert (root / "previous").readlink() == Path("versions/1.0.0")
    monkeypatch.setattr(inst, "_atomic_symlink", orig_sym)

    assert (
        versioned_install_root(root / "versions/2.0.0/venv") == root
        and versioned_install_root(root / "versions/.staging-1/venv") is None
        and versioned_install_root(tmp_path / ".venv") is None
    )

    # ensure_installed installs without activating and installed_schema_epoch reads staged epoch.
    monkeypatch.setattr(inst, "install_wheel", orig_iw)
    uv_e2 = _stub_uv(tmp_path / "uv_e2", epoch=SCHEMA_EPOCH + 1)
    assert inst.ensure_installed(
        root, wheel_path=make_test_wheel(tmp_path, "3.0.0"), uv_executable=uv_e2
    ) == ("3.0.0")
    assert inst.read_link_version(root, "current") == "2.0.0"
    assert inst.installed_schema_epoch(root, "3.0.0") == SCHEMA_EPOCH + 1

    # Reject reserved `+extra+` Engine versions, pre-feature extra installs, and ambiguous caches.
    with pytest.raises(EngineError, match=r"cannot contain '\+extra\+'"):
        orig_iw(root, wheel_path=make_test_wheel(tmp_path, "0.3.0+extra+local"), uv_executable=uv)
    extra_file = tmp_path / "plugin-0.1.0-py3-none-any.whl"
    extra_file.write_bytes(b"extra-wheel-bytes")
    with pytest.raises(EngineError, match="does not support extra-wheel environment pinning"):
        orig_iw(
            root, wheel_path=w1, extra_wheel=inst._read_extra_wheel(extra_file), uv_executable=uv
        )
    assert not [p for p in (root / "versions").iterdir() if p.name.startswith(".staging-")]
    (root / "versions/1.0.0/engine-wheel/second-1.0.0-py3-none-any.whl").write_bytes(b"dup")
    with pytest.raises(EngineError, match="Expected at most one wheel"):
        orig_iw(root, wheel_path=w1, uv_executable=uv)
