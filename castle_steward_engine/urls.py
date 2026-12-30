"""URL and loopback host validation utilities."""

from __future__ import annotations

import ipaddress
import re
from contextlib import suppress
from urllib.parse import urlsplit

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

from castle_steward_engine.errors import EngineError, InvalidDeviceError

_HTTP_URL_ADAPTER: TypeAdapter[AnyHttpUrl] = TypeAdapter(AnyHttpUrl)


def is_loopback_host(host: str) -> bool:
    """Return True iff `host` is `localhost` or a loopback IPv4/IPv6 literal."""
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(cleaned).is_loopback
    return False


def is_loopback_url(url: str) -> bool:
    """Return True iff `url`'s hostname is a loopback host."""
    return is_loopback_host(urlsplit(url).hostname or "")


def validate_release_url(url: str, *, label: str = "release URL") -> str:
    """Require `https://` for remote hosts; allow `http://` only on loopback."""
    with suppress(ValueError):  # Parsing a malformed host or port raises.
        parts = urlsplit(url)
        secure = parts.scheme == "https" or (parts.scheme == "http" and is_loopback_url(url))
        if secure and parts.hostname and parts.port != 0:
            return url
    raise EngineError(f"Invalid {label} (https required outside loopback): {url!r}")


def release_origin(url: str) -> tuple[str, str | None, int]:
    """Return the scheme, host and effective port as parsed by urllib for release requests."""
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def github_repository(url: str) -> tuple[str, str, str]:
    """Return the API origin, owner and name from a GitHub `/repos/{owner}/{repo}/...` API URL."""
    parts = urlsplit(url)
    match = re.fullmatch(r"/repos/([A-Za-z0-9_-]+)/(?!\.\.?/)([A-Za-z0-9._-]+)/.+", parts.path)
    if match is None:
        raise EngineError(f"Expected a GitHub API URL with /repos/{{owner}}/{{repo}}/, got {url!r}")
    return f"{parts.scheme}://{parts.netloc}", match[1], match[2]


def normalize_device_url(raw: str) -> str:
    """Validate and normalize a remote engine origin (`http(s)://host[:port]`)."""
    cleaned = raw.strip()
    if "\\" in cleaned or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise InvalidDeviceError("Device URL must be a valid http:// or https:// origin")
    try:
        parsed = _HTTP_URL_ADAPTER.validate_python(cleaned)
    except ValidationError as exc:
        raise InvalidDeviceError("Device URL must be a valid http:// or https:// origin") from exc
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query is not None
        or parsed.fragment is not None
        or (parsed.path or "/") != "/"
    ):
        raise InvalidDeviceError(
            "Device URL must be a plain http:// or https:// origin (no path/query)"
        )
    return str(parsed).rstrip("/")
