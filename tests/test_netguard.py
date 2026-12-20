"""Tests for URL, IP address, and allow-listed fetch network guard (rule R11)."""

from __future__ import annotations

import hashlib
import http.client
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from honua_fire.netguard import NetworkRefused, check_address, check_url, fetch
from honua_fire.policy import Policy, default_policy


def _allowed_policy(*hosts: str) -> Policy:
    return Policy(
        licences_allowed=("apache-2.0",),
        network_hosts=hosts if hosts else ("allowed.example",),
        spend_cap_usd=0.0,
    )


@dataclass
class _CountingChunks:
    """Iterable of byte chunks that records how many chunks were consumed."""

    source: Sequence[bytes]
    consumed: int = 0
    iterated: bool = False

    def __iter__(self) -> Iterator[bytes]:
        self.iterated = True
        for chunk in self.source:
            self.consumed += 1
            yield chunk


@dataclass
class _FakeTransport:
    """In-memory Transport that records every resolve and get call without opening sockets."""

    addresses: object = field(default_factory=lambda: ("93.184.216.34",))
    status: object = 200
    headers: object = field(default_factory=dict)
    body: object = field(default_factory=lambda: _CountingChunks((b"ok",)))
    resolve_calls: list[str] = field(default_factory=list)
    get_calls: list[tuple[str, str, str, float]] = field(default_factory=list)

    def resolve(self, host: str) -> Sequence[str]:
        self.resolve_calls.append(host)
        return self.addresses  # type: ignore[return-value]

    def get(
        self, host: str, address: str, target: str, timeout_s: float
    ) -> tuple[int, Mapping[str, str], Iterable[bytes]]:
        self.get_calls.append((host, address, target, timeout_s))
        return self.status, self.headers, self.body  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://allowed.example", "https://allowed.example/"),
        ("https://allowed.example/", "https://allowed.example/"),
        ("https://allowed.example/data/file.nc", "https://allowed.example/data/file.nc"),
        ("https://allowed.example?a=1&b=2", "https://allowed.example/?a=1&b=2"),
        ("https://allowed.example/p/q?a=1&b=2", "https://allowed.example/p/q?a=1&b=2"),
        ("https://allowed.example/p?", "https://allowed.example/p"),
        ("https://allowed.example?", "https://allowed.example/"),
        ("HTTPS://ALLOWED.EXAMPLE/CasePath?Key=Val", "https://allowed.example/CasePath?Key=Val"),
        ("https://allowed.example:443", "https://allowed.example/"),
        ("https://allowed.example:443/x?q=1", "https://allowed.example/x?q=1"),
        ("HTTPS://ALLOWED.EXAMPLE:443/Path", "https://allowed.example/Path"),
        ("https://allowed.example/@user/!~ok", "https://allowed.example/@user/!~ok"),
        ("https://allowed.example?a=1/2", "https://allowed.example/?a=1/2"),
    ],
)
def test_check_url_returns_expected_canonical_form(raw_url: str, expected: str) -> None:
    """R11: check_url normalizes scheme, host case, default port 443, empty path, and query."""
    policy = _allowed_policy("allowed.example")
    assert check_url(raw_url, policy) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        123,
        b"https://allowed.example/",
        "",
        "https://allowed.example/caf\u00e9",
        "https://allowed.example/with space",
        " https://allowed.example/",
        "https://allowed.example/\n",
        "https://allowed.example/a\r\nb",
        "https://allowed.example/\t",
        "https://allowed.example/\x00",
        "https://allowed.example/\x7f",
        "https://allowed.example\\evil.example/",
        "https://allowed.example/a\\b",
    ],
)
def test_check_url_refusal_1_non_text_non_ascii_space_control_or_backslash(
    bad_url: object,
) -> None:
    """R11: check_url refuses non-text, empty, non-ASCII, space, control, and backslash URLs."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://allowed.example/",
        "HTTP://allowed.example/",
        "file:///etc/passwd",
        "ftp://allowed.example/file",
        "s3://bucket/key",
        "/vsicurl/https://allowed.example/data.tif",
        "/vsis3/bucket/data.tif",
        "https:allowed.example/",
        "https:/allowed.example/",
        "//allowed.example/",
    ],
)
def test_check_url_refusal_2_non_https_scheme_and_gdal_vsi(bad_url: str) -> None:
    """R11: check_url refuses http, file, ftp, s3, relative, and GDAL /vsi* paths."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://allowed.example@evil.example/",
        "https://user:pass@allowed.example/",
        "https://@allowed.example/",
        "https://allowed.example/#top",
        "https://allowed.example/#",
        "https://allowed.example/?a=1#frag",
        "https://allowed.example#x",
    ],
)
def test_check_url_refusal_3_userinfo_and_fragments(bad_url: str) -> None:
    """R11: check_url refuses userinfo and any fragment or '#' anywhere in the URL."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://allowed.example:80/",
        "https://allowed.example:8443/",
        "https://allowed.example:444/",
        "https://allowed.example:0/",
        "https://allowed.example:65536/",
        "https://allowed.example:-1/",
        "https://allowed.example:/",
        "https://allowed.example:0443/",
        "https://allowed.example:abc/",
        "https://allowed.example:443:443/",
    ],
)
def test_check_url_refusal_4_port_other_than_443(bad_url: str) -> None:
    """R11: check_url refuses any explicit port other than plain 443."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://2130706433/",  # decimal IPv4
        "https://134744072/",  # decimal public IPv4
        "https://127.0.0.1/",  # dotted IPv4 loopback
        "https://8.8.8.8/",  # dotted IPv4 public
        "https://0177.0.0.1/",  # octal dotted IPv4
        "https://127.1/",  # short dotted IPv4
        "https://[::1]/",  # bracketed IPv6 loopback
        "https://[2606:4700:4700::1111]/",  # bracketed IPv6 public
        "https://[::ffff:8.8.8.8]/",  # bracketed IPv4-mapped IPv6
        "https://0x7f000001/",  # hexadecimal IPv4
        "https://0x08080808/",  # hexadecimal public IPv4
        "https://localhost/",
        "https:///path",
        "https://.allowed.example/",
        "https://allowed.example./",
        "https://-bad.example/",
        "https://bad-.example/",
        "https://a_b.example/",
        "https://*.example/",
    ],
)
def test_check_url_refusal_5_addresses_and_invalid_host_names(bad_url: str) -> None:
    """R11: check_url refuses IP addresses in all forms and non-plain host names."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://allowed.example.evil.example/",
        "https://sub.allowed.example/",
        "https://other.example/",
        "https://notallowed.example/path",
    ],
)
def test_check_url_refusal_6_host_not_in_allow_list(bad_url: str) -> None:
    """R11: check_url requires an exact match in policy.network_hosts, rejecting subdomains."""
    policy = _allowed_policy("allowed.example")
    with pytest.raises(NetworkRefused):
        check_url(bad_url, policy)
    with pytest.raises(NetworkRefused):
        check_url("https://allowed.example/", default_policy())
    with pytest.raises(ValueError):
        check_url("https://allowed.example/", "not-a-policy")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "public_address",
    [
        "8.8.8.8",
        "93.184.216.34",
        "2606:4700:4700::1111",
        "2001:4860:4860::8888",
        "::ffff:8.8.8.8",
    ],
)
def test_check_address_accepts_public_ipv4_and_ipv6(public_address: str) -> None:
    """R11: check_address accepts public non-multicast IPv4, IPv6, and mapped public addresses."""
    assert check_address(public_address) is None


@pytest.mark.parametrize(
    "bad_address",
    [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.0.1",
        "127.0.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "224.0.0.1",
        "239.255.255.250",
        "255.255.255.255",
        "100.64.0.1",
        "192.0.2.1",
        "240.0.0.1",
        "::1",
        "::",
        "fe80::1",
        "fc00::1",
        "fd00::1",
        "ff02::1",
        "ff0e::1",
        "2001:db8::1",
        "2001:1::1",
        "2002:c000:0201::1",
        "3fff::1",
        "64:ff9b::1",
        "192.88.99.1",
        "::ffff:192.88.99.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:224.0.0.1",
        "not-an-address",
        "",
        "8.8.8.8/32",
        "allowed.example",
        " 8.8.8.8",
        12345,
        None,
    ],
)
def test_check_address_refuses_non_public_multicast_mapped_and_invalid(
    bad_address: object,
) -> None:
    """R11: check_address refuses private, loopback, link-local, multicast, mapped, and bad text."""
    with pytest.raises(NetworkRefused):
        check_address(bad_address)  # type: ignore[arg-type]


def test_fetch_plain_success_uses_first_resolved_address_and_checked_target() -> None:
    """R11: fetch connects to the first checked IP using the normalized host and target."""
    policy = _allowed_policy("allowed.example")
    payload = b"hello wildfire data"
    chunks = _CountingChunks((b"hello ", b"wildfire ", b"data"))
    transport = _FakeTransport(
        addresses=("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"),
        status=200,
        headers={"Content-Length": str(len(payload))},
        body=chunks,
    )
    got = fetch(
        "HTTPS://ALLOWED.EXAMPLE:443/api/v1?x=1",
        policy,
        max_bytes=100,
        timeout_s=12.5,
        transport=transport,
    )
    assert got == payload
    assert transport.resolve_calls == ["allowed.example"]
    assert transport.get_calls == [("allowed.example", "93.184.216.34", "/api/v1?x=1", 12.5)]
    assert chunks.consumed == 3

    # URL without path sends "/" as target, and empty body with Content-Length 0 succeeds
    transport_root = _FakeTransport(
        addresses=("93.184.216.34",),
        status=200,
        headers={"Content-Length": "0"},
        body=_CountingChunks(()),
    )
    assert fetch("https://allowed.example", policy, max_bytes=10, transport=transport_root) == b""
    assert transport_root.get_calls == [("allowed.example", "93.184.216.34", "/", 30.0)]


def test_fetch_step_1_wrong_arguments_raise_plain_value_error() -> None:
    """R11: fetch refuses wrong arguments with plain ValueError without touching the transport."""
    policy = _allowed_policy("allowed.example")
    url = "https://allowed.example/data"

    bad_kwargs: list[dict[str, object]] = [
        {"max_bytes": 0},
        {"max_bytes": -5},
        {"max_bytes": True},
        {"max_bytes": False},
        {"max_bytes": 10.0},
        {"max_bytes": "10"},
        {"max_bytes": None},
        {"max_bytes": 10, "timeout_s": 0},
        {"max_bytes": 10, "timeout_s": 0.0},
        {"max_bytes": 10, "timeout_s": -1.5},
        {"max_bytes": 10, "timeout_s": float("nan")},
        {"max_bytes": 10, "timeout_s": float("inf")},
        {"max_bytes": 10, "timeout_s": float("-inf")},
        {"max_bytes": 10, "timeout_s": True},
        {"max_bytes": 10, "timeout_s": False},
        {"max_bytes": 10, "timeout_s": "30"},
        {"max_bytes": 10, "timeout_s": None},
        {"max_bytes": 10, "timeout_s": 10**400},
        {"max_bytes": 10, "expected_sha256": ""},
        {"max_bytes": 10, "expected_sha256": "a" * 63},
        {"max_bytes": 10, "expected_sha256": "a" * 65},
        {"max_bytes": 10, "expected_sha256": "A" * 64},
        {"max_bytes": 10, "expected_sha256": "g" * 64},
        {"max_bytes": 10, "expected_sha256": 123},
    ]
    for kwargs in bad_kwargs:
        transport = _FakeTransport()
        with pytest.raises(ValueError) as exc_info:
            fetch(url, policy, transport=transport, **kwargs)  # type: ignore[arg-type]
        assert type(exc_info.value) is ValueError
        assert transport.resolve_calls == []
        assert transport.get_calls == []

    # Bad policy and bad transport
    t_unused = _FakeTransport()
    with pytest.raises(ValueError) as exc_pol:
        fetch(url, "not-a-policy", max_bytes=10, transport=t_unused)  # type: ignore[arg-type]
    assert type(exc_pol.value) is ValueError
    assert t_unused.resolve_calls == []

    with pytest.raises(ValueError) as exc_tr:
        fetch(url, policy, max_bytes=10, transport=object())  # type: ignore[arg-type]
    assert type(exc_tr.value) is ValueError


def test_fetch_step_2_and_3_refused_url_no_address_and_second_private_address() -> None:
    """R11: fetch sends nothing when URL is refused, resolution is empty, or any IP is private."""
    policy = _allowed_policy("allowed.example")

    # Refused URL -> transport never called
    for bad_url in (
        "https://evil.example/",
        "http://allowed.example/",
        "https://allowed.example@evil.example/",
        "https://allowed.example/#frag",
    ):
        t_url = _FakeTransport()
        with pytest.raises(NetworkRefused):
            fetch(bad_url, policy, max_bytes=100, transport=t_url)
        assert t_url.resolve_calls == []
        assert t_url.get_calls == []

    # No resolved addresses -> get never called
    t_empty = _FakeTransport(addresses=())
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_empty)
    assert t_empty.resolve_calls == ["allowed.example"]
    assert t_empty.get_calls == []

    # String instead of sequence -> get never called
    t_str = _FakeTransport(addresses="93.184.216.34")
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_str)
    assert t_str.get_calls == []

    # Private address second in list -> nothing sent
    for addr_list in (
        ("93.184.216.34", "10.0.0.1"),
        ("93.184.216.34", "169.254.169.254"),
        ("93.184.216.34", "::ffff:127.0.0.1"),
    ):
        t_priv = _FakeTransport(addresses=addr_list)
        with pytest.raises(NetworkRefused):
            fetch("https://allowed.example/", policy, max_bytes=100, transport=t_priv)
        assert t_priv.resolve_calls == ["allowed.example"]
        assert t_priv.get_calls == []


@pytest.mark.parametrize("status", [301, 302, 307, 308, 404, 500, 201, True])
def test_fetch_step_5_refuses_non_200_and_never_follows_redirects(status: object) -> None:
    """R11: fetch refuses redirects and non-200 statuses without reading body or re-requesting."""
    policy = _allowed_policy("allowed.example")
    chunks = _CountingChunks((b"should-not-be-read",))
    transport = _FakeTransport(
        addresses=("93.184.216.34",),
        status=status,
        headers={"Location": "https://allowed.example/next", "Content-Length": "18"},
        body=chunks,
    )
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/start", policy, max_bytes=100, transport=transport)
    assert transport.resolve_calls == ["allowed.example"]
    assert len(transport.get_calls) == 1
    assert not chunks.iterated
    assert chunks.consumed == 0


def test_fetch_step_6_content_length_checks_before_reading_body() -> None:
    """R11: fetch refuses oversized, duplicate, non-digit, and mismatched Content-Length headers."""
    policy = _allowed_policy("allowed.example")

    # Content-Length above max_bytes -> body not read
    chunks_over = _CountingChunks((b"a" * 11,))
    t_over = _FakeTransport(headers={"Content-Length": "11"}, body=chunks_over)
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=10, transport=t_over)
    assert not chunks_over.iterated

    # Content-Length given twice (dict case variants) -> body not read
    chunks_dup1 = _CountingChunks((b"12345",))
    t_dup1 = _FakeTransport(
        headers={"Content-Length": "5", "content-length": "5"}, body=chunks_dup1
    )
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=10, transport=t_dup1)
    assert not chunks_dup1.iterated

    # Content-Length given twice (HTTPMessage identical case) -> body not read
    msg = http.client.HTTPMessage()
    msg.add_header("Content-Length", "5")
    msg.add_header("Content-Length", "5")
    chunks_dup2 = _CountingChunks((b"12345",))
    t_dup2 = _FakeTransport(headers=msg, body=chunks_dup2)
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=10, transport=t_dup2)
    assert not chunks_dup2.iterated

    # Content-Length not digits -> body not read
    for bad_cl in ("", "abc", "-5", "+5", "5.0", " 5", "5 ", "5, 5", "\u0665", "9" * 5000):
        chunks_bad = _CountingChunks((b"12345",))
        t_bad = _FakeTransport(headers={"Content-Length": bad_cl}, body=chunks_bad)
        with pytest.raises(NetworkRefused):
            fetch("https://allowed.example/", policy, max_bytes=100, transport=t_bad)
        assert not chunks_bad.iterated

    # Content-Length different from actual body (body shorter)
    t_short = _FakeTransport(headers={"Content-Length": "10"}, body=_CountingChunks((b"12345",)))
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_short)

    # Content-Length different from actual body (body longer, stops early)
    chunks_long_cl = _CountingChunks((b"123", b"456", b"789", b"000"))
    t_long_cl = _FakeTransport(headers={"Content-Length": "5"}, body=chunks_long_cl)
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_long_cl)
    assert chunks_long_cl.consumed == 2


def test_fetch_step_6_body_limit_one_byte_over_and_early_stop_on_long_stream() -> None:
    """R11: fetch allows exact max_bytes, refuses one byte over, and stops early on long bodies."""
    policy = _allowed_policy("allowed.example")

    # Exact limit passes
    t_exact = _FakeTransport(body=_CountingChunks((b"a" * 6, b"b" * 4)))
    assert fetch("https://allowed.example/", policy, max_bytes=10, transport=t_exact) == (
        b"a" * 6 + b"b" * 4
    )

    # One byte over max_bytes refused
    t_one_over = _FakeTransport(body=_CountingChunks((b"a" * 10, b"b")))
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=10, transport=t_one_over)

    # Long body stops reading as soon as total > max_bytes
    many_chunks = _CountingChunks(tuple(b"x" * 40 for _ in range(1000)))
    t_long = _FakeTransport(body=many_chunks)
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_long)
    assert many_chunks.consumed == 3

    # Non-bytes chunk refused
    t_non_bytes = _FakeTransport(body=("not-bytes",))
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=100, transport=t_non_bytes)


def test_fetch_step_7_expected_sha256_match_and_mismatch() -> None:
    """R11: fetch accepts matching expected_sha256 and refuses mismatched body hashes."""
    policy = _allowed_policy("allowed.example")
    payload = b"verified-by-sha256-test-payload"
    good_hash = hashlib.sha256(payload).hexdigest()
    wrong_hash = hashlib.sha256(b"something-else").hexdigest()

    t_good = _FakeTransport(
        headers={"Content-Length": str(len(payload))},
        body=_CountingChunks((payload[:10], payload[10:])),
    )
    assert (
        fetch(
            "https://allowed.example/file",
            policy,
            max_bytes=100,
            expected_sha256=good_hash,
            transport=t_good,
        )
        == payload
    )

    t_bad = _FakeTransport(
        headers={"Content-Length": str(len(payload))},
        body=_CountingChunks((payload,)),
    )
    with pytest.raises(NetworkRefused) as exc_info:
        fetch(
            "https://allowed.example/file",
            policy,
            max_bytes=100,
            expected_sha256=wrong_hash,
            transport=t_bad,
        )
    assert good_hash in str(exc_info.value)
    assert wrong_hash in str(exc_info.value)


def test_fetch_fractional_timeout_exact_content_length_and_malformed_transport() -> None:
    """R11: fetch checks fractional timeout, exact Content-Length boundary, and bad transports."""
    policy = _allowed_policy("allowed.example")

    # 1. timeout_s between 0 and 1 (e.g. 0.5) is accepted and forwarded
    t_frac = _FakeTransport(body=_CountingChunks((b"ok",)))
    assert (
        fetch("https://allowed.example/t", policy, max_bytes=10, timeout_s=0.5, transport=t_frac)
        == b"ok"
    )
    assert t_frac.get_calls[0][3] == 0.5

    # 2. Content-Length equal to max_bytes succeeds; one above max_bytes is refused before reading
    t_eq = _FakeTransport(headers={"Content-Length": "10"}, body=_CountingChunks((b"0123456789",)))
    assert (
        fetch("https://allowed.example/eq", policy, max_bytes=10, transport=t_eq) == b"0123456789"
    )
    chunks_over = _CountingChunks((b"0123456789a",))
    t_over = _FakeTransport(headers={"Content-Length": "11"}, body=chunks_over)
    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/over", policy, max_bytes=10, transport=t_over)
    assert not chunks_over.iterated

    # 3. Transport missing either resolve or get is refused with ValueError
    class _OnlyResolve:
        def resolve(self, host: str) -> tuple[str, ...]:
            return ("93.184.216.34",)

    class _OnlyGet:
        def get(
            self, host: str, address: str, target: str, timeout_s: float
        ) -> tuple[int, dict[str, str], tuple[bytes, ...]]:
            return (200, {}, (b"x",))

    for partial in (_OnlyResolve(), _OnlyGet()):
        with pytest.raises(ValueError) as exc_partial:
            fetch("https://allowed.example/", policy, max_bytes=10, transport=partial)  # type: ignore[arg-type]
        assert not isinstance(exc_partial.value, NetworkRefused)

    # 4. resolve returning text instead of a sequence of addresses is refused
    class _TextResolveTransport(_FakeTransport):
        def resolve(self, host: str) -> str:  # type: ignore[override]
            return "93.184.216.34"

    with pytest.raises(NetworkRefused):
        fetch("https://allowed.example/", policy, max_bytes=10, transport=_TextResolveTransport())

    # 5. Headers not a mapping, non-text header name, and non-text Content-Length value refused
    for bad_headers in (
        "Content-Length: 2",
        b"Content-Length: 2",
        [("Content-Length", "2")],
        {123: "2"},
        {"Content-Length": 2},
    ):
        t_hdr = _FakeTransport(headers=bad_headers, body=_CountingChunks((b"ok",)))  # type: ignore[arg-type]
        with pytest.raises(NetworkRefused):
            fetch("https://allowed.example/", policy, max_bytes=10, transport=t_hdr)

    # 6. Body that is raw bytes, bytearray, or str in place of chunks of bytes is refused
    for bad_body in (b"ok", bytearray(b"ok"), "ok"):
        t_body = _FakeTransport(body=bad_body)  # type: ignore[arg-type]
        with pytest.raises(NetworkRefused):
            fetch("https://allowed.example/", policy, max_bytes=10, transport=t_body)
