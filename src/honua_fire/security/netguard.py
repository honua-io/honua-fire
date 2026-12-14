"""Network allowlist, SSRF/IMDS/VSI blockers, bounded zip extraction, and no-pickle helpers."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import stat
import urllib.request
import zipfile
from collections.abc import Collection
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import yaml


class SecurityError(RuntimeError):
    """Base security violation error."""


class NetworkPolicyError(SecurityError):
    """Raised when a URL, VSI path, redirect, or network request violates offline/allowlist policy."""


class UnsafeArchiveError(SecurityError):
    """Raised when a zip/bundle archive violates size, expansion, path, symlink, or duplicate limits."""


class UnsafeSerializationError(SecurityError):
    """Raised when executable serialization (pickle/joblib/dill) is encountered."""


DEFAULT_MAX_EXTRACT_BYTES: int = 256 * 1024 * 1024  # 256 MiB
DEFAULT_MAX_EXPANSION_RATIO: float = 50.0
DEFAULT_MAX_EXTRACT_FILES: int = 10_000

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "earth-search.aws.element84.com",
        "data.geoplatform.gov",
        "services3.arcgis.com",
        "noaa-hrrr-bdp-pds.s3.amazonaws.com",
        "landfire.gov",
        "www.landfire.gov",
        "firms.modaps.eosdis.nasa.gov",
        "api.weather.gov",
        "planetarycomputer.microsoft.com",
    }
)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)

_IMDS_IPS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)

_VSI_PREFIXES: tuple[str, ...] = (
    "/vsi",
    "vsicurl:",
    "vsis3:",
    "vsigs:",
    "vsiaz:",
    "vsizip:",
    "vsitar:",
    "vsimem:",
    "vsisubfile:",
)

FORBIDDEN_SERIALIZATION_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pkl",
        ".pickle",
        ".joblib",
        ".dill",
        ".cloudpickle",
    }
)

# Binary pickle protocol 2..5 leading magic bytes (\x80\x02 .. \x80\x05).
_PICKLE_BINARY_MAGICS: tuple[bytes, ...] = (
    b"\x80\x02",
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
)


def is_vsi_path(path_or_url: str) -> bool:
    """Return True if a path or URI uses a GDAL /vsi* virtual filesystem prefix."""
    lowered = path_or_url.strip().lower()
    return any(lowered.startswith(prefix) for prefix in _VSI_PREFIXES) or "/vsi" in lowered


def assert_no_vsi_path(path_or_url: str) -> str:
    """Reject any GDAL /vsi* virtual filesystem path."""
    if is_vsi_path(path_or_url):
        raise NetworkPolicyError(f"GDAL virtual filesystem path blocked by security policy: {path_or_url!r}")
    return path_or_url


def assert_offline_mode(*, offline: bool, operation: str = "network access") -> None:
    """Block live network execution when running in offline mode."""
    if offline:
        raise NetworkPolicyError(f"{operation} is disabled in offline mode.")


def _assert_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, *, raw_host: str) -> None:
    ip_str = str(ip_obj)
    if ip_str in _IMDS_IPS:
        raise NetworkPolicyError(f"Cloud metadata (IMDS) IP blocked: {raw_host!r}")
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise NetworkPolicyError(f"Non-public IP address blocked (SSRF protection): {raw_host!r}")


def validate_url(
    url: str,
    *,
    allowed_hosts: Collection[str] | None = DEFAULT_ALLOWED_HOSTS,
    resolve_dns: bool = False,
) -> str:
    """Validate that a URL is HTTPS-only, allowlisted, and free of SSRF/IMDS/private-IP/VSI hazards."""
    cleaned = url.strip()
    assert_no_vsi_path(cleaned)

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise NetworkPolicyError(f"Only https:// URLs are allowed, got scheme {parsed.scheme!r}: {cleaned!r}")

    if parsed.username or parsed.password:
        raise NetworkPolicyError(f"URL credentials/userinfo are prohibited: {cleaned!r}")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise NetworkPolicyError(f"URL is missing a hostname: {cleaned!r}")

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
        raise NetworkPolicyError(f"Blocked internal/local hostname: {hostname!r}")

    # Direct IP literal check (IPv4 or IPv6).
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        _assert_public_ip(ip_literal, raw_host=hostname)
        # Never allow raw IP literals when an explicit hostname allowlist is enforced unless listed.
        if allowed_hosts is not None and hostname not in {h.lower() for h in allowed_hosts}:
            raise NetworkPolicyError(f"Raw IP address not in allowed_hosts: {hostname!r}")

    if allowed_hosts is not None:
        allowed_lower = {h.strip().lower().rstrip(".") for h in allowed_hosts}
        if hostname not in allowed_lower:
            raise NetworkPolicyError(
                f"Host {hostname!r} is not in the approved HTTPS allowlist."
            )

    if resolve_dns and ip_literal is None:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise NetworkPolicyError(f"DNS resolution failed for {hostname!r}: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if sockaddr:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
                _assert_public_ip(resolved_ip, raw_host=f"{hostname} -> {resolved_ip}")

    return cleaned


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP redirect handler that strictly blocks all 3xx redirects."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise NetworkPolicyError(f"HTTP redirect ({code}) blocked by security policy: {newurl!r}")


def safe_https_get(
    url: str,
    *,
    offline: bool = True,
    allowed_hosts: Collection[str] | None = DEFAULT_ALLOWED_HOSTS,
    timeout_seconds: float = 10.0,
    max_bytes: int = 10 * 1024 * 1024,
) -> bytes:
    """Perform a bounded HTTPS GET with offline guard, allowlist, DNS SSRF check, and no redirects."""
    assert_offline_mode(offline=offline, operation=f"HTTPS GET {url}")
    validated = validate_url(url, allowed_hosts=allowed_hosts, resolve_dns=True)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    request = urllib.request.Request(validated, method="GET", headers={"User-Agent": "honua-fire/0.1"})
    with opener.open(request, timeout=timeout_seconds) as response:
        data = response.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise NetworkPolicyError(f"Response from {validated!r} exceeded {max_bytes} byte limit.")
        return bytes(data)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    return unix_mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFSOCK)


def _validate_zip_member_path(filename: str) -> PurePosixPath:
    if "\x00" in filename:
        raise UnsafeArchiveError(f"Archive member contains null byte: {filename!r}")
    if "\\" in filename:
        raise UnsafeArchiveError(f"Archive member contains Windows backslash separator: {filename!r}")
    if filename.startswith("/") or (len(filename) >= 2 and filename[1] == ":"):
        raise UnsafeArchiveError(f"Archive member uses absolute path: {filename!r}")

    posix_path = PurePosixPath(filename)
    parts = posix_path.parts
    if not parts or any(part in ("..", "") for part in parts):
        raise UnsafeArchiveError(f"Archive member attempts path traversal: {filename!r}")
    return posix_path


def safe_extract_zip(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    max_total_bytes: int = DEFAULT_MAX_EXTRACT_BYTES,
    max_expansion_ratio: float = DEFAULT_MAX_EXPANSION_RATIO,
    max_files: int = DEFAULT_MAX_EXTRACT_FILES,
    reject_pickle: bool = True,
) -> list[Path]:
    """Safely extract a zip/firebundle archive with size, expansion, traversal, symlink, duplicate, and pickle guards."""
    src = Path(archive_path)
    dst = Path(dest_dir).resolve()
    if not src.is_file():
        raise UnsafeArchiveError(f"Archive does not exist or is not a regular file: {src}")

    archive_size = max(src.stat().st_size, 1)
    dst.mkdir(parents=True, exist_ok=True)

    extracted_paths: list[Path] = []
    seen_members: set[str] = set()
    declared_total_bytes = 0
    streamed_total_bytes = 0

    try:
        with zipfile.ZipFile(src, mode="r") as zf:
            infos = zf.infolist()
            if len(infos) > max_files:
                raise UnsafeArchiveError(
                    f"Archive contains {len(infos)} entries, exceeding max_files={max_files}."
                )

            # First pass: inspect all entries before writing any bytes to disk.
            validated_members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
            for info in infos:
                if _is_zip_symlink(info):
                    raise UnsafeArchiveError(
                        f"Archive member '{info.filename}' is a symlink or special file (prohibited)."
                    )
                rel_path = _validate_zip_member_path(info.filename)
                canonical_name = rel_path.as_posix()
                if canonical_name in seen_members:
                    raise UnsafeArchiveError(
                        f"Archive contains duplicate entry: '{canonical_name}'."
                    )
                seen_members.add(canonical_name)

                if not info.is_dir():
                    if reject_pickle and rel_path.suffix.lower() in FORBIDDEN_SERIALIZATION_EXTENSIONS:
                        raise UnsafeSerializationError(
                            f"Archive contains prohibited executable serialization file: '{canonical_name}'."
                        )
                    declared_total_bytes += info.file_size
                    if declared_total_bytes > max_total_bytes:
                        raise UnsafeArchiveError(
                            f"Archive uncompressed size ({declared_total_bytes} B) exceeds limit ({max_total_bytes} B)."
                        )
                    ratio = declared_total_bytes / archive_size
                    if ratio > max_expansion_ratio:
                        raise UnsafeArchiveError(
                            f"Archive expansion ratio ({ratio:.1f}x) exceeds limit ({max_expansion_ratio:.1f}x)."
                        )

                target = (dst / Path(*rel_path.parts)).resolve()
                try:
                    target.relative_to(dst)
                except ValueError as exc:
                    raise UnsafeArchiveError(
                        f"Archive member '{info.filename}' escapes destination directory."
                    ) from exc

                validated_members.append((info, rel_path))

            # Second pass: stream bytes with live size/ratio enforcement (guards forged zip headers).
            for info, rel_path in validated_members:
                target = dst / Path(*rel_path.parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, mode="r") as member_stream:
                    header_checked = False
                    with target.open("wb") as out_fp:
                        while True:
                            chunk = member_stream.read(65536)
                            if not chunk:
                                break
                            if reject_pickle and not header_checked:
                                assert_no_pickle_bytes(chunk, source_name=rel_path.as_posix())
                                header_checked = True
                            streamed_total_bytes += len(chunk)
                            if streamed_total_bytes > max_total_bytes:
                                raise UnsafeArchiveError(
                                    f"Streamed extraction exceeded max_total_bytes ({max_total_bytes} B)."
                                )
                            if (streamed_total_bytes / archive_size) > max_expansion_ratio:
                                raise UnsafeArchiveError(
                                    f"Streamed expansion ratio exceeded {max_expansion_ratio:.1f}x."
                                )
                            out_fp.write(chunk)
                extracted_paths.append(target)
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"Corrupt or invalid zip archive: {exc}") from exc

    return extracted_paths


def assert_no_pickle_bytes(data: bytes, *, source_name: str = "payload") -> None:
    """Reject binary pickle protocol payloads."""
    if any(data.startswith(magic) for magic in _PICKLE_BINARY_MAGICS):
        raise UnsafeSerializationError(
            f"Binary pickle payload detected in '{source_name}'; executable serialization is prohibited."
        )


def assert_safe_data_file(path: Path | str) -> Path:
    """Verify a data file does not use pickle/joblib/dill extension or pickle binary magic bytes."""
    p = Path(path)
    assert_no_vsi_path(str(p))
    if p.suffix.lower() in FORBIDDEN_SERIALIZATION_EXTENSIONS:
        raise UnsafeSerializationError(
            f"Prohibited executable serialization extension '{p.suffix}' on file '{p.name}'."
        )
    if p.is_file():
        with p.open("rb") as fp:
            head = fp.read(16)
        assert_no_pickle_bytes(head, source_name=p.name)
    return p


def load_safe_json(path: Path | str) -> Any:
    """Load JSON safely after verifying file is not a VSI path or pickle payload."""
    p = assert_safe_data_file(path)
    with p.open("r", encoding="utf-8") as fp:
        return json.load(fp)


_WORKSTATION_PATH_MARKERS: tuple[str, ...] = (
    "/home/",
    "/Users/",
    "/mnt/",
    "C:\\",
    "D:\\",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file by streaming."""
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def assert_no_workstation_paths(payload: Any, *, forbidden_root: str | None = None) -> None:
    """Verify serialized output contains zero absolute workstation paths."""
    serialized = json.dumps(payload, sort_keys=True)
    for marker in _WORKSTATION_PATH_MARKERS:
        if marker in serialized:
            raise ValueError(
                f"Workstation path marker {marker!r} leaked into inventory payload."
            )
    if forbidden_root and forbidden_root in serialized:
        raise ValueError("Absolute archive_root path leaked into inventory payload.")


def load_safe_yaml(path: Path | str) -> Any:
    """Load YAML strictly via yaml.safe_load (never executing arbitrary YAML tags)."""
    p = assert_safe_data_file(path)
    with p.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)
