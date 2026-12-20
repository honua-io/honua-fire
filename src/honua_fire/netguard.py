"""Outbound network guard and allow-listed HTTPS fetch (rule R11)."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import math
import re
import socket
import ssl
from collections.abc import ItemsView, Iterable, Iterator, Mapping, Sequence
from typing import Protocol
from urllib.parse import urlsplit

from honua_fire.policy import Policy, _is_plain_host_name

__all__ = [
    "NetworkRefused",
    "Transport",
    "check_url",
    "check_address",
    "fetch",
]

_ASCII_DIGITS_RE = re.compile(r"[0-9]+", re.ASCII)
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_READ_CHUNK = 65_536
_HTTPS_PORT = 443
_IPV6_GLOBAL = ipaddress.IPv6Network("2000::/3")
_IPV6_REFUSED = (
    ipaddress.IPv6Network("2001::/23"),
    ipaddress.IPv6Network("2001:db8::/32"),
    ipaddress.IPv6Network("2002::/16"),
    ipaddress.IPv6Network("3fff::/20"),
)
_IPV4_REFUSED = (ipaddress.IPv4Network("192.88.99.0/24"),)


class NetworkRefused(ValueError):
    """Raised when the network guard refuses a URL, address, response, or body."""


class Transport(Protocol):
    """Pluggable DNS resolution and HTTPS GET transport used by fetch."""

    def resolve(self, host: str) -> Sequence[str]:
        """Resolve host into IP address strings."""

    def get(
        self, host: str, address: str, target: str, timeout_s: float
    ) -> tuple[int, Mapping[str, str], Iterable[bytes]]:
        """Send one HTTPS GET to address with Host set to host and return response parts."""


class _HeaderItems(ItemsView[str, str]):
    def __init__(self, pairs: tuple[tuple[str, str], ...]) -> None:
        self._pairs = pairs

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)


class _HeaderMap(Mapping[str, str]):
    """Read-only header mapping that preserves duplicate headers in items()."""

    def __init__(self, pairs: Sequence[tuple[str, str]]) -> None:
        self._pairs = tuple(pairs)

    def __getitem__(self, key: str) -> str:
        target = key.lower()
        for k, v in self._pairs:
            if k.lower() == target:
                return v
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (k for k, _ in self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def items(self) -> ItemsView[str, str]:
        return _HeaderItems(self._pairs)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects directly to a checked IP address and checks host TLS."""

    def __init__(self, host: str, address: str, timeout_s: float) -> None:
        context = ssl.create_default_context()
        super().__init__(host=host, port=_HTTPS_PORT, timeout=timeout_s, context=context)
        self._pinned_address = address
        self._tls_context = context

    def connect(self) -> None:
        ip = ipaddress.ip_address(self._pinned_address)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        family = socket.AF_INET6 if isinstance(ip, ipaddress.IPv6Address) else socket.AF_INET
        raw_sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            raw_sock.settimeout(self.timeout)
            raw_sock.connect((str(ip), _HTTPS_PORT))
            self.sock = self._tls_context.wrap_socket(raw_sock, server_hostname=self.host)
        except OSError:
            raw_sock.close()
            raise


class _ResponseBody:
    """Chunked response body reader owned by the default transport."""

    def __init__(
        self, conn: http.client.HTTPSConnection, response: http.client.HTTPResponse
    ) -> None:
        self._conn = conn
        self._response = response

    def close(self) -> None:
        self._response.close()
        self._conn.close()

    def __iter__(self) -> Iterator[bytes]:
        try:
            while True:
                try:
                    chunk = self._response.read(_READ_CHUNK)
                except (OSError, http.client.HTTPException) as exc:
                    raise NetworkRefused(f"failed reading response body: {exc}") from exc
                if not chunk:
                    break
                yield chunk
        finally:
            self.close()


class _DefaultTransport:
    """Direct socket/TLS/HTTP transport with no environment proxy and no redirects."""

    def resolve(self, host: str) -> Sequence[str]:
        try:
            infos = socket.getaddrinfo(host, _HTTPS_PORT, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise NetworkRefused(f"DNS resolution failed for {host!r}: {exc}") from exc
        seen: set[str] = set()
        addresses: list[str] = []
        for family, _socktype, _proto, _canonname, sockaddr in infos:
            if family in (socket.AF_INET, socket.AF_INET6):
                addr = str(sockaddr[0])
                if addr not in seen:
                    seen.add(addr)
                    addresses.append(addr)
        return tuple(addresses)

    def get(
        self, host: str, address: str, target: str, timeout_s: float
    ) -> tuple[int, Mapping[str, str], Iterable[bytes]]:
        conn = _PinnedHTTPSConnection(host=host, address=address, timeout_s=timeout_s)
        try:
            conn.putrequest("GET", target, skip_host=True)
            conn.putheader("Host", host)
            conn.putheader("Connection", "close")
            conn.endheaders()
            response = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            raise NetworkRefused(f"HTTPS request failed for {host!r}: {exc}") from exc
        headers = _HeaderMap(response.headers.items())
        return response.status, headers, _ResponseBody(conn, response)


def _split_authority_path_query(rest: str) -> tuple[str, str, str]:
    slash_idx = rest.find("/")
    query_idx = rest.find("?")
    if slash_idx == -1 and query_idx == -1:
        return rest, "", ""
    if query_idx != -1 and (slash_idx == -1 or query_idx < slash_idx):
        return rest[:query_idx], "", rest[query_idx + 1 :]
    if query_idx == -1:
        return rest[:slash_idx], rest[slash_idx:], ""
    return rest[:slash_idx], rest[slash_idx:query_idx], rest[query_idx + 1 :]


def _check_authority(authority: str) -> str:
    if "@" in authority:
        raise NetworkRefused("url must not contain user information")
    if "[" in authority or "]" in authority:
        raise NetworkRefused("url host must be a plain host name")
    if ":" in authority:
        raw_host, raw_port = authority.split(":", 1)
        if raw_port != str(_HTTPS_PORT):
            raise NetworkRefused(f"url port {raw_port!r} refused; only port 443 is allowed")
    else:
        raw_host = authority
    host = raw_host.lower()
    if not _is_plain_host_name(host):
        raise NetworkRefused(f"url host {raw_host!r} is not a plain host name")
    return host


def _cross_check_urlsplit(url: str, host: str, raw_path: str, raw_query: str) -> None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise NetworkRefused(f"url could not be parsed: {exc}") from exc
    if parsed.scheme.lower() != "https":
        raise NetworkRefused("url scheme must be https")
    if parsed.username is not None or parsed.password is not None:
        raise NetworkRefused("url must not contain user information")
    if parsed.fragment != "":
        raise NetworkRefused("url must not contain a fragment")
    if port is not None and port != _HTTPS_PORT:
        raise NetworkRefused(f"url port {port} refused")
    if parsed.hostname != host or parsed.path != raw_path or parsed.query != raw_query:
        raise NetworkRefused("url parsing did not match normalized components")


def check_url(url: str, policy: Policy) -> str:
    """Check a URL against policy without using the network and return its canonical form."""
    if not isinstance(policy, Policy):
        raise ValueError("policy must be a Policy")
    if not isinstance(url, str) or not url:
        raise NetworkRefused("url must be non-empty text")
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E or ch == "\\" for ch in url):
        raise NetworkRefused("url must be printable ASCII without spaces, controls, or backslashes")
    if len(url) < 8 or url[:8].lower() != "https://":
        raise NetworkRefused("url scheme must be https://")
    if "#" in url:
        raise NetworkRefused("url must not contain a fragment or '#'")
    authority, raw_path, raw_query = _split_authority_path_query(url[8:])
    host = _check_authority(authority)
    _cross_check_urlsplit(url, host, raw_path, raw_query)
    if host not in policy.network_hosts:
        raise NetworkRefused(f"host {host!r} is not in policy.network_hosts")
    path = raw_path if raw_path else "/"
    target = f"{path}?{raw_query}" if raw_query else path
    return f"https://{host}{target}"


def check_address(address: str) -> None:
    """Refuse any IP address that is not a public non-multicast internet address."""
    if not isinstance(address, str):
        raise NetworkRefused("address must be text")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError as exc:
        raise NetworkRefused(f"invalid IP address: {address!r}") from exc
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global or ip.is_multicast:
        raise NetworkRefused(f"non-public IP address refused: {address!r}")
    if isinstance(ip, ipaddress.IPv6Address):
        if ip not in _IPV6_GLOBAL or any(ip in net for net in _IPV6_REFUSED):
            raise NetworkRefused(f"reserved IPv6 address refused: {address!r}")
    elif any(ip in net for net in _IPV4_REFUSED):
        raise NetworkRefused(f"reserved IPv4 address refused: {address!r}")


def _check_fetch_args(
    policy: Policy,
    max_bytes: int,
    expected_sha256: str | None,
    timeout_s: float,
    transport: Transport | None,
) -> float:
    if not isinstance(policy, Policy):
        raise ValueError("policy must be a Policy")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int | float):
        raise ValueError("timeout_s must be a positive finite number")
    try:
        timeout_val = float(timeout_s)
    except OverflowError as exc:
        raise ValueError("timeout_s must be a positive finite number") from exc
    if not math.isfinite(timeout_val) or timeout_val <= 0.0:
        raise ValueError("timeout_s must be a positive finite number")
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str) or _HEX64_RE.fullmatch(expected_sha256) is None
    ):
        raise ValueError("expected_sha256 must be 64 lower-case hex characters or None")
    if transport is not None and (
        not callable(getattr(transport, "resolve", None))
        or not callable(getattr(transport, "get", None))
    ):
        raise ValueError("transport must provide resolve and get methods")
    return timeout_val


def _parse_content_length(headers: Mapping[str, str], max_bytes: int) -> int | None:
    if isinstance(headers, str | bytes) or not callable(getattr(headers, "items", None)):
        raise NetworkRefused("response headers must be a mapping")
    values: list[str] = []
    for key, value in headers.items():
        if not isinstance(key, str):
            raise NetworkRefused("response header name must be text")
        if key.lower() == "content-length":
            if not isinstance(value, str):
                raise NetworkRefused("Content-Length header value must be text")
            values.append(value)
    if not values:
        return None
    if len(values) > 1:
        raise NetworkRefused("Content-Length header given more than once")
    raw_len = values[0]
    if _ASCII_DIGITS_RE.fullmatch(raw_len) is None:
        raise NetworkRefused(f"invalid Content-Length header: {raw_len!r}")
    try:
        declared = int(raw_len)
    except ValueError as exc:
        raise NetworkRefused(f"Content-Length exceeds integer limit: {exc}") from exc
    if declared > max_bytes:
        raise NetworkRefused(f"Content-Length {declared} exceeds max_bytes {max_bytes}")
    return declared


def _read_body(body_chunks: Iterable[bytes], max_bytes: int, declared_length: int | None) -> bytes:
    if isinstance(body_chunks, bytes | bytearray | str) or not isinstance(body_chunks, Iterable):
        raise NetworkRefused("response body must be an iterable of bytes")
    chunks: list[bytes] = []
    total = 0
    for chunk in body_chunks:
        if not isinstance(chunk, bytes):
            raise NetworkRefused("response body chunk must be bytes")
        total += len(chunk)
        if total > max_bytes:
            raise NetworkRefused(f"response body exceeds max_bytes ({max_bytes})")
        if declared_length is not None and total > declared_length:
            raise NetworkRefused(f"response body exceeds Content-Length ({declared_length})")
        chunks.append(chunk)
    body = b"".join(chunks)
    if declared_length is not None and len(body) != declared_length:
        raise NetworkRefused(
            f"response body length {len(body)} differs from Content-Length {declared_length}"
        )
    return body


def fetch(
    url: str,
    policy: Policy,
    *,
    max_bytes: int,
    expected_sha256: str | None = None,
    timeout_s: float = 30.0,
    transport: Transport | None = None,
) -> bytes:
    """Fetch a URL over HTTPS subject to policy allow-list, address, size, and hash checks."""
    timeout_val = _check_fetch_args(policy, max_bytes, expected_sha256, timeout_s, transport)
    checked_url = check_url(url, policy)
    after_scheme = checked_url[8:]
    slash_idx = after_scheme.index("/")
    host = after_scheme[:slash_idx]
    target = after_scheme[slash_idx:]

    active_transport: Transport = _DefaultTransport() if transport is None else transport
    raw_addresses = active_transport.resolve(host)
    if isinstance(raw_addresses, str | bytes) or not isinstance(raw_addresses, Sequence):
        raise NetworkRefused("transport.resolve must return a sequence of addresses")
    addresses = tuple(raw_addresses)
    if not addresses:
        raise NetworkRefused(f"no addresses resolved for host {host!r}")
    for addr in addresses:
        check_address(addr)

    status, headers, body_chunks = active_transport.get(host, addresses[0], target, timeout_val)
    try:
        if isinstance(status, bool) or not isinstance(status, int) or status != 200:
            raise NetworkRefused(f"HTTP status {status!r} refused; only status 200 is accepted")
        declared_length = _parse_content_length(headers, max_bytes)
        body = _read_body(body_chunks, max_bytes, declared_length)
    finally:
        if isinstance(body_chunks, _ResponseBody):
            body_chunks.close()

    if expected_sha256 is not None:
        actual = hashlib.sha256(body).hexdigest()
        if actual != expected_sha256:
            raise NetworkRefused(
                f"response sha256 {actual} does not match expected {expected_sha256}"
            )
    return body
