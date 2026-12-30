"""URL and loopback host validation utilities."""

from __future__ import annotations

import ipaddress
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


def validate_release_url(url: str, *, label: str = "release_url") -> str:
    """Require `https://` for remote hosts; allow `http://` only on loopback."""
    with suppress(ValueError):  # Parsing a malformed host or port raises.
        parts = urlsplit(url)
        if (
            parts.hostname
            and parts.port != 0
            and (parts.scheme == "https" or (parts.scheme == "http" and is_loopback_url(url)))
        ):
            return url
    raise EngineError(f"Invalid {label} (https required outside loopback): {url!r}")


def is_same_origin(url: str, other: str) -> bool:
    """Compare the scheme, hostname, and effective port of two validated release URLs."""
    # Parse like urllib, which sends the requests; other parsers can disagree on the host.
    parts, others = urlsplit(url), urlsplit(other)
    ports = {"http": 80, "https": 443}
    return (parts.scheme, parts.hostname, parts.port or ports[parts.scheme]) == (
        others.scheme,
        others.hostname,
        others.port or ports[others.scheme],
    )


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
