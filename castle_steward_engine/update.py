"""Background auto-updater, breaking-epoch drain coordinator, and version pruner."""

from __future__ import annotations

import hashlib
import http.client
import logging
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import suppress
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from castle_steward_engine._retry import (
    is_transient_http,
    is_transient_network_error,
    retry_external,
)
from castle_steward_engine.errors import EngineError, TransientExternalError
from castle_steward_engine.install import (
    activate_version,
    ensure_installed,
    env_id_for_release,
    installed_schema_epoch,
    prune_versions,
    read_link_version,
    split_env_id,
    stored_extra_wheel,
)
from castle_steward_engine.review_bridge import ReviewBridge
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.urls import validate_release_url
from castle_steward_engine.version import (
    SCHEMA_EPOCH,
    engine_version,
    validate_version,
    version_python,
)
from castle_steward_engine.waits import is_safe_artifact_name

logger = logging.getLogger(__name__)

UPDATE_RESTART_EXIT_CODE = 75
DEFAULT_RELEASE_URL = (
    "https://api.github.com/repos/conn-castle/castle-steward-engine/releases/latest"
)
DEFAULT_UPDATE_INTERVAL_SECONDS = 900.0
_SHA256_RE = re.compile(r"sha256:([0-9a-fA-F]{64})")


def _rate_limit_delay(headers: Message) -> float:
    if retry_after := headers.get("Retry-After"):
        with suppress(ValueError, OverflowError):
            return max(0.0, float(int(retry_after)))
        with suppress(ValueError, OverflowError, OSError):
            return max(0.0, parsedate_to_datetime(retry_after).timestamp() - time.time())
    if headers.get("X-RateLimit-Remaining") == "0":
        with suppress(ValueError, OverflowError):
            return max(0.0, int(headers.get("X-RateLimit-Reset", "")) - time.time())
    return 60.0


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_release_url(newurl, label="redirect URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)  # type: ignore[arg-type]


_URL_OPENER = urllib.request.build_opener(_ValidatingRedirectHandler)


class _ReleaseAsset(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    name: str
    browser_download_url: str
    digest: str | None = None


class ReleaseInfo(BaseModel):
    """Validated target release extracted from a GitHub Releases API payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    asset_name: str
    wheel_url: str
    sha256: str

    @classmethod
    def from_github_json(cls, raw_json: bytes) -> ReleaseInfo:
        class _Payload(BaseModel):
            model_config = ConfigDict(extra="ignore", frozen=True)
            tag_name: str
            assets: list[_ReleaseAsset] = Field(default_factory=list)

        try:
            payload = _Payload.model_validate_json(raw_json)
        except ValidationError as exc:
            raise EngineError(f"Invalid release metadata JSON: {exc}") from exc
        version = payload.tag_name.strip().removeprefix("v")
        validate_version(version)
        wheels = [asset for asset in payload.assets if asset.name.endswith(".whl")]
        if len(wheels) != 1:
            raise EngineError(
                f"Release {payload.tag_name!r} must have 1 .whl asset (found {len(wheels)})"
            )
        asset = wheels[0]
        if not is_safe_artifact_name(asset.name):
            raise EngineError(f"Unsafe wheel asset filename: {asset.name!r}")
        wheel_url = validate_release_url(asset.browser_download_url, label="wheel download URL")
        match = _SHA256_RE.fullmatch((asset.digest or "").strip())
        if match is None:
            raise EngineError(f"Release asset {asset.name!r} is missing a valid sha256 digest")
        return cls(
            version=version,
            asset_name=asset.name,
            wheel_url=wheel_url,
            sha256=match.group(1).lower(),
        )


class Updater:
    """Single-thread daemon updater coordinating staging, draining, cutover, and pruning."""

    def __init__(
        self,
        *,
        install_root: Path,
        running_version: str,
        supervisor: Supervisor,
        review_bridge: ReviewBridge,
        release_url: str = DEFAULT_RELEASE_URL,
        interval_seconds: float = DEFAULT_UPDATE_INTERVAL_SECONDS,
        on_restart: Callable[[], None],
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        self._release_url = validate_release_url(release_url)
        self._install_root = install_root.resolve()
        self._running_version = running_version
        self._supervisor = supervisor
        self._review_bridge = review_bridge
        self._interval_seconds = interval_seconds
        self._on_restart = on_restart

        self._etag: str | None = None
        self._cached_release: ReleaseInfo | None = None
        self._pending_target: str | None = None
        self._pending_epoch: int | None = None
        self._rejected_version: str | None = None
        self._restart_signaled = False
        self._stop_event = threading.Event()
        self._rate_limited_until = 0.0
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._unsub: Callable[[], None] | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._unsub = self._supervisor.subscribe(self._wake_event.set)
        self._thread = threading.Thread(target=self._loop, name="stew-engine-updater", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=5.0)

    def _check_stop(self) -> None:
        if self._stop_event.is_set():
            raise CancelledError()

    def _read_url(
        self, req: urllib.request.Request, *, label: str, timeout: float
    ) -> tuple[bytes, str | None] | None:
        def read() -> tuple[bytes, str | None] | None:
            try:
                with _URL_OPENER.open(req, timeout=timeout) as resp:
                    return resp.read(), resp.headers.get("ETag")
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code == 304 and req.has_header("If-none-match"):
                        return None
                    headers = exc.headers or Message()
                    rate_limited = exc.code == 429 or (
                        exc.code == 403
                        and (
                            headers.get("X-RateLimit-Remaining") == "0"
                            or headers.get("Retry-After") is not None
                        )
                    )
                    message = f"{label} failed (HTTP {exc.code}): {exc.reason}"
                    if rate_limited:
                        delay = _rate_limit_delay(headers)
                        self._rate_limited_until = time.monotonic() + delay
                        raise TransientExternalError(message, retry_after=delay) from exc
                    if is_transient_http(exc.code):
                        raise TransientExternalError(message) from exc
                    raise EngineError(message) from exc
            except (OSError, EOFError, http.client.HTTPException) as exc:
                error = TransientExternalError if is_transient_network_error(exc) else EngineError
                raise error(f"{label} failed: {exc}") from exc

        # The regular poll handles longer outages and pending cutovers between polls.
        return retry_external(label, read, check_stop=self._check_stop, attempts=4)

    def _fetch_release(self) -> ReleaseInfo | None:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"castle-steward-engine/{engine_version()}",
        }
        if self._etag is not None:
            headers["If-None-Match"] = self._etag
        req = urllib.request.Request(self._release_url, headers=headers)
        response = self._read_url(req, label="Release check", timeout=30.0)
        if response is None:
            return self._cached_release
        data, etag = response
        release = ReleaseInfo.from_github_json(data)
        self._etag, self._cached_release = etag, release
        return release

    def _download_and_install(self, release: ReleaseInfo, target: str) -> None:
        extra_wheel = stored_extra_wheel(self._install_root, self._running_version)
        req = urllib.request.Request(
            release.wheel_url,
            headers={"User-Agent": f"castle-steward-engine/{engine_version()}"},
        )
        response = self._read_url(req, label="Wheel download", timeout=300.0)
        assert response is not None  # A wheel request has no conditional headers.
        data, _etag = response
        self._check_stop()

        actual = hashlib.sha256(data).hexdigest().lower()
        if actual != release.sha256:
            raise EngineError(
                f"Wheel SHA-256 mismatch for {release.asset_name}: "
                f"expected {release.sha256}, got {actual}"
            )
        with tempfile.TemporaryDirectory(prefix="stew-engine-update-") as tmp_dir:
            wheel_path = Path(tmp_dir) / release.asset_name
            wheel_path.write_bytes(data)
            installed = ensure_installed(
                self._install_root, wheel_path=wheel_path, extra_wheel=extra_wheel
            )
            if installed != target:
                self._rejected_version = target
                raise EngineError(
                    f"Wheel {release.asset_name} installed {installed!r}, expected {target!r}"
                )

    def _is_skipped_target(self, target: str) -> bool:
        if target in (self._running_version, self._rejected_version):
            return True
        previous = read_link_version(self._install_root, "previous")
        return previous is not None and split_env_id(target)[0] == split_env_id(previous)[0]

    def _current_changed(self, target: str) -> bool:
        current = read_link_version(self._install_root, "current")
        if current == self._running_version:
            return False
        self._pending_target = self._pending_epoch = None
        self._supervisor.clear_drain()
        logger.info(
            "Deferring auto-upgrade to %s: active version is %s (running %s)",
            target,
            current,
            self._running_version,
        )
        return True

    def _stage_release(self, release: ReleaseInfo) -> None:
        target = env_id_for_release(release.version, self._running_version)
        if self._current_changed(target):
            return
        if self._rejected_version is not None and target != self._rejected_version:
            self._rejected_version = None
        if self._is_skipped_target(target):
            self._pending_target = self._pending_epoch = None
            self._supervisor.clear_drain()
            return
        if not version_python(self._install_root, target).is_file():
            self._download_and_install(release, target)
        target_epoch = installed_schema_epoch(self._install_root, target)
        if target_epoch < SCHEMA_EPOCH:
            logger.error(
                "Ignoring release %s: schema epoch %d is older than running epoch %d",
                target,
                target_epoch,
                SCHEMA_EPOCH,
            )
            self._rejected_version = target
            self._pending_target = self._pending_epoch = None
            self._supervisor.clear_drain()
            return
        self._pending_target, self._pending_epoch = target, target_epoch
        if target_epoch == SCHEMA_EPOCH:
            self._supervisor.clear_drain()
        else:
            self._supervisor.drain(target)

    def _prune(self) -> None:
        try:
            keep = {self._running_version}
            for name in (self._supervisor.draining_for, self._pending_target):
                if name is not None:
                    keep.add(name)
            for job in self._supervisor.store.list_active_jobs():
                if job.engine_version is not None:
                    keep.add(job.engine_version)
            prune_versions(self._install_root, keep)
        except Exception:
            logger.exception("Failed to prune unused engine versions")

    def _try_cutover(self) -> bool:
        if self._restart_signaled or self._stop_event.is_set():
            return self._restart_signaled
        target, epoch = self._pending_target, self._pending_epoch
        if target is None or epoch is None:
            return False
        if self._current_changed(target):
            return False
        if self._is_skipped_target(target):
            self._pending_target = self._pending_epoch = None
            self._supervisor.clear_drain()
            return False
        self._review_bridge.prune_stale_sessions()
        if self._stop_event.is_set():
            return False
        if active := self._review_bridge.active_sessions():
            logger.info(
                "Deferring upgrade to %s while review sessions are active: %s",
                target,
                ", ".join(
                    f"{s.job_id}/{s.wait_id}{' (alternate)' if s.alternate else ''}" for s in active
                ),
            )
            return False

        if not self._supervisor.cutover(
            lambda: (
                activate_version(self._install_root, target, expected_current=self._running_version)
                is not None
            ),
            require_idle=epoch > SCHEMA_EPOCH,
        ):
            self._current_changed(target)
            return False

        self._pending_target = self._pending_epoch = None
        self._restart_signaled = True
        try:
            self._prune()
        finally:
            logger.info(
                "Activated %s; requesting clean restart (exit %d)", target, UPDATE_RESTART_EXIT_CODE
            )
            self._on_restart()
        return True

    def tick(self) -> bool:
        """Fetch latest release, stage/drain/cutover as needed, and prune unused versions."""
        if self._restart_signaled:
            return True
        cancelled = False
        try:
            release = self._fetch_release()
            self._check_stop()
            if release is not None:
                self._stage_release(release)
                self._try_cutover()
        except CancelledError:
            if not self._stop_event.is_set():
                raise
            cancelled = True
        finally:
            if not self._restart_signaled and not cancelled:
                self._prune()
        return self._restart_signaled

    def _loop(self) -> None:
        next_poll_at = 0.0
        while not self._stop_event.is_set():
            self._wake_event.clear()
            should_poll = time.monotonic() >= next_poll_at
            try:
                if should_poll:
                    self.tick()
                else:
                    self._try_cutover()
            except Exception:
                logger.exception("Auto-updater cycle failed")
            if should_poll:
                next_poll_at = max(
                    time.monotonic() + self._interval_seconds, self._rate_limited_until
                )
            if self._stop_event.is_set() or self._restart_signaled:
                return
            self._wake_event.wait(timeout=max(0.0, next_poll_at - time.monotonic()))
