"""Tests for licence, spend cap, and weights hash policy checks (rule R11)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from honua_fire.modelcards import CardInput, CardOutput, ModelCard, Period, Weights
from honua_fire.policy import (
    DEFAULT_LICENCES,
    Policy,
    PolicyError,
    check_spend,
    check_weights,
    default_policy,
    file_sha256,
    load_policy,
    parse_spend_cap,
)
from honua_fire.run import Area, Cost
from honua_fire.sources import Citation

_EXPECTED_DEFAULT_LICENCES = (
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc0-1.0",
    "isc",
    "mit",
    "noaa-nodd",
    "us-public-domain",
)


def _make_model_card(weights_sha256: str | None) -> ModelCard:
    citations = [
        Citation(
            field="inputs",
            url="https://example.com/model",
            read_on=date(2026, 1, 1),
            read_by="tester",
            says="Inputs documented.",
        ),
        Citation(
            field="outputs",
            url="https://example.com/model",
            read_on=date(2026, 1, 1),
            read_by="tester",
            says="Outputs documented.",
        ),
        Citation(
            field="training",
            url="https://example.com/model",
            read_on=date(2026, 1, 1),
            read_by="tester",
            says="Training period documented.",
        ),
        Citation(
            field="licence",
            url="https://example.com/model",
            read_on=date(2026, 1, 1),
            read_by="tester",
            says="Apache-2.0 licence.",
        ),
    ]
    if weights_sha256 is not None:
        citations.append(
            Citation(
                field="weights",
                url="https://example.com/weights",
                read_on=date(2026, 1, 1),
                read_by="tester",
                says="Weights checksum documented.",
            )
        )
    return ModelCard(
        id="demo_model",
        name="Demo Model",
        publisher="Example Org",
        version="1.0",
        inputs=(CardInput(source="era5", variables=("t2m",)),),
        outputs=CardOutput(
            variables=("t2m",),
            grid="0.25 deg",
            area=Area(west=-125.0, south=30.0, east=-110.0, north=45.0),
        ),
        lead=None,
        training=Period(start=date(2020, 1, 1), end=date(2022, 12, 31)),
        evaluated=None,
        licence="apache-2.0",
        weights=Weights(location="https://example.com/weights.bin", sha256=weights_sha256),
        citations=tuple(citations),
        notes=(),
    )


def test_default_policy_is_offline_free_and_permissive() -> None:
    """R11: default_policy allows only DEFAULT_LICENCES, no hosts, and zero spend."""
    policy = default_policy()
    assert DEFAULT_LICENCES == _EXPECTED_DEFAULT_LICENCES
    assert policy.licences_allowed == _EXPECTED_DEFAULT_LICENCES
    assert policy.network_hosts == ()
    assert policy.spend_cap_usd == 0.0
    assert type(policy.spend_cap_usd) is float
    with pytest.raises(ValueError):
        policy.spend_cap_usd = 5.0  # type: ignore[misc]


def test_policy_accepts_valid_boundary_hosts_and_licences() -> None:
    """R11: Policy accepts valid licences, boundary-length plain hosts, and non-negative caps."""
    max_label = "a" * 63
    max_host = f"{max_label}.{max_label}.{max_label}.{'b' * 61}"
    assert len(max_host) == 253
    policy = Policy(
        licences_allowed=("0bsd", "apache-2.0", "gpl-2.0+"),
        network_hosts=(
            "a.b",
            "123.example",
            "host.1a",
            "a-1.xn--p1ai",
            f"{max_label}.com",
            max_host,
        ),
        spend_cap_usd=25,
    )
    assert policy.spend_cap_usd == 25.0
    assert type(policy.spend_cap_usd) is float
    assert Policy(licences_allowed=(), network_hosts=(), spend_cap_usd=0.0).licences_allowed == ()


@pytest.mark.parametrize(
    "bad_licence",
    [
        "",
        "MIT",
        "apache_2",
        "-mit",
        ".mit",
        "+mit",
        "mit 2",
        "mit/2",
        "m\u00eft",
    ],
)
def test_policy_refuses_invalid_licence_identifiers(bad_licence: str) -> None:
    """R11: Policy refuses licence strings that do not match the allowed syntax."""
    with pytest.raises(ValueError):
        Policy(licences_allowed=(bad_licence,), network_hosts=(), spend_cap_usd=0.0)


def test_policy_refuses_duplicate_licence_and_duplicate_host() -> None:
    """R11: Policy refuses repeated licences and repeated network hosts."""
    with pytest.raises(ValueError):
        Policy(licences_allowed=("mit", "mit"), network_hosts=(), spend_cap_usd=0.0)
    with pytest.raises(ValueError):
        Policy(
            licences_allowed=("mit",),
            network_hosts=("api.example", "api.example"),
            spend_cap_usd=0.0,
        )


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "localhost",
        "example",
        "Api.Example",
        "b\u00fccher.example",
        f"{'a' * 64}.com",
        f"{'a' * 63}.{'a' * 63}.{'a' * 63}.{'b' * 62}",  # 254 chars
        "-a.example",
        "a-.example",
        "a.-b",
        "a.b-",
        ".a.example",
        "a.example.",
        "a..example",
        "127.0.0.1",
        "8.8.8.8",
        "host.123",
        "foo.0",
        "::1",
        "[::1]",
        "2130706433",
        "0x7f000001",
        "api.example:443",
        "*.example.com",
        "https://api.example",
        "api.example/v1",
        "a_b.example",
        "api.example ",
    ],
)
def test_policy_refuses_non_plain_host_names(bad_host: str) -> None:
    """R11: Policy refuses addresses, ports, wildcards, schemes, paths, and bad host names."""
    with pytest.raises(ValueError):
        Policy(licences_allowed=("mit",), network_hosts=(bad_host,), spend_cap_usd=0.0)


@pytest.mark.parametrize(
    "bad_cap",
    [
        -0.01,
        -1,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        False,
        "5",
        None,
        10**400,
    ],
)
def test_policy_refuses_invalid_spend_caps(bad_cap: object) -> None:
    """R11: Policy refuses negative, non-finite, boolean, text, None, or overflow spend caps."""
    with pytest.raises(ValueError):
        Policy(
            licences_allowed=("mit",),
            network_hosts=(),
            spend_cap_usd=bad_cap,  # type: ignore[arg-type]
        )


def test_policy_requires_all_fields_and_forbids_extra_keys() -> None:
    """R11: Policy requires all three fields and rejects unknown keys."""
    base: dict[str, Any] = {
        "licences_allowed": ("mit",),
        "network_hosts": ("api.example",),
        "spend_cap_usd": 10.0,
    }
    for missing in ("licences_allowed", "network_hosts", "spend_cap_usd"):
        doc = {k: v for k, v in base.items() if k != missing}
        with pytest.raises(ValueError):
            Policy(**doc)
    with pytest.raises(ValueError):
        Policy(**{**base, "extra_key": True})


def test_load_policy_from_json_and_yaml_and_refusals(tmp_path: Path) -> None:
    """R11: load_policy reads JSON and YAML and refuses extra keys, duplicate keys, and missing."""
    data = {
        "licences_allowed": ["apache-2.0", "mit"],
        "network_hosts": ["api.example", "data.example"],
        "spend_cap_usd": 12.5,
    }
    json_path = tmp_path / "policy.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    yaml_path = tmp_path / "policy.yaml"
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    expected = Policy(
        licences_allowed=("apache-2.0", "mit"),
        network_hosts=("api.example", "data.example"),
        spend_cap_usd=12.5,
    )
    assert load_policy(json_path) == expected
    assert load_policy(yaml_path) == expected

    # File with a further unknown key (JSON and YAML)
    extra_json = tmp_path / "extra.json"
    extra_json.write_text(json.dumps({**data, "proxy": "https://proxy.example"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(extra_json)

    extra_yaml = tmp_path / "extra.yaml"
    extra_yaml.write_text(yaml.safe_dump({**data, "unknown": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(extra_yaml)

    # File with a key given twice (JSON and YAML)
    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        '{"licences_allowed":["mit"],"network_hosts":[],"spend_cap_usd":0,"spend_cap_usd":5}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_policy(dup_json)

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        "licences_allowed:\n  - mit\nnetwork_hosts: []\nspend_cap_usd: 0\nspend_cap_usd: 5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_policy(dup_yaml)

    # Missing required field in file
    missing_json = tmp_path / "missing.json"
    missing_json.write_text('{"licences_allowed":["mit"],"network_hosts":[]}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(missing_json)

    # Unsupported suffix and missing file
    txt_path = tmp_path / "policy.txt"
    txt_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(txt_path)
    with pytest.raises(OSError):
        load_policy(tmp_path / "does_not_exist.json")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, 0.0),
        (5, 5.0),
        (1000, 1000.0),
        (10**308, 1e308),
        (0.0, 0.0),
        (0.5, 0.5),
        (12.75, 12.75),
        ("0", 0.0),
        ("00", 0.0),
        ("0.0", 0.0),
        ("5", 5.0),
        ("5.25", 5.25),
        ("123.456789", 123.456789),
        ("1" + "0" * 308, 1e308),
    ],
)
def test_parse_spend_cap_accepts_valid_numbers_and_decimal_text(
    raw: object, expected: float
) -> None:
    """R11: parse_spend_cap returns plain float for non-negative finite numbers and strict text."""
    result = parse_spend_cap(raw)
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        "false",
        "true",
        "yes",
        "",
        " 5",
        "5 ",
        "5\n",
        "\t5",
        "-1",
        "-0",
        "+5",
        "1e3",
        "1E3",
        "inf",
        "-inf",
        "nan",
        "NaN",
        "$5",
        ".5",
        "5.",
        "1.2.3",
        "1_000",
        "1,000",
        "\u0665",  # Arabic-Indic digit 5
        None,
        -1,
        -0.01,
        float("inf"),
        float("-inf"),
        float("nan"),
        10**400,
        "1" + "0" * 400,
        b"5",
        [5],
        {"cap": 5},
    ],
)
def test_parse_spend_cap_refuses_invalid_values_with_policy_error(bad_value: object) -> None:
    """R11: parse_spend_cap raises PolicyError for booleans, bad text, negatives, and overflow."""
    with pytest.raises(PolicyError):
        parse_spend_cap(bad_value)


def test_check_spend_boundaries_refusals_and_wrong_types() -> None:
    """R11: check_spend allows None and in-cap costs and reports all three amounts on refusal."""
    zero_policy = default_policy()
    assert check_spend(None, zero_policy) is None
    assert check_spend(Cost(estimate_usd=0.0, cap_usd=0.0), zero_policy) is None

    policy = Policy(licences_allowed=("mit",), network_hosts=(), spend_cap_usd=10.0)
    assert check_spend(None, policy) is None
    assert check_spend(Cost(estimate_usd=3.0, cap_usd=8.0), policy) is None
    assert check_spend(Cost(estimate_usd=10.0, cap_usd=10.0), policy) is None
    assert check_spend(Cost(estimate_usd=5.0, cap_usd=10.0), policy) is None
    assert check_spend(Cost(estimate_usd=8.0, cap_usd=8.0), policy) is None

    # Estimate above its own cap
    with pytest.raises(PolicyError) as exc_est:
        check_spend(Cost(estimate_usd=9.5, cap_usd=8.0), policy)
    msg_est = str(exc_est.value)
    assert "9.5" in msg_est and "8.0" in msg_est and "10.0" in msg_est

    # Cap above policy cap
    with pytest.raises(PolicyError) as exc_cap:
        check_spend(Cost(estimate_usd=4.0, cap_usd=12.5), policy)
    msg_cap = str(exc_cap.value)
    assert "4.0" in msg_cap and "12.5" in msg_cap and "10.0" in msg_cap

    # Both violated
    with pytest.raises(PolicyError) as exc_both:
        check_spend(Cost(estimate_usd=20.0, cap_usd=15.0), policy)
    msg_both = str(exc_both.value)
    assert "20.0" in msg_both and "15.0" in msg_both and "10.0" in msg_both

    # Wrong argument kinds
    with pytest.raises(ValueError):
        check_spend(None, "not-a-policy")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_spend({"estimate_usd": 0.0, "cap_usd": 0.0}, policy)  # type: ignore[arg-type]


def test_file_sha256_empty_and_multi_chunk_matches_hashlib(tmp_path: Path) -> None:
    """R11: file_sha256 matches hashlib on empty and multi-chunk files and refuses bad inputs."""
    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    assert file_sha256(empty_file) == hashlib.sha256(b"").hexdigest()

    # Larger than one 65536-byte read chunk
    payload = bytes((i * 37 + 13) % 256 for i in range(200_000))
    big_file = tmp_path / "weights.bin"
    big_file.write_bytes(payload)
    assert file_sha256(big_file) == hashlib.sha256(payload).hexdigest()

    with pytest.raises(OSError):
        file_sha256(tmp_path / "missing.bin")
    with pytest.raises(ValueError):
        file_sha256(str(big_file))  # type: ignore[arg-type]


def test_check_weights_no_hash_matching_mismatch_and_missing_file(tmp_path: Path) -> None:
    """R11: check_weights checks weights against model card and names both hashes on mismatch."""
    payload = b"model-weights-binary-payload-0123456789" * 2000
    expected_hash = hashlib.sha256(payload).hexdigest()
    other_hash = hashlib.sha256(b"other-weights").hexdigest()

    weights_path = tmp_path / "model.bin"
    weights_path.write_bytes(payload)

    # Card with no hash -> PolicyError
    card_no_hash = _make_model_card(None)
    with pytest.raises(PolicyError):
        check_weights(weights_path, card_no_hash)
    with pytest.raises(PolicyError):
        check_weights(tmp_path / "absent.bin", card_no_hash)

    # Matching hash -> returns digest
    card_match = _make_model_card(expected_hash)
    assert check_weights(weights_path, card_match) == expected_hash

    # Mismatched hash -> PolicyError naming both hashes
    card_other = _make_model_card(other_hash)
    with pytest.raises(PolicyError) as exc_mismatch:
        check_weights(weights_path, card_other)
    msg = str(exc_mismatch.value)
    assert expected_hash in msg
    assert other_hash in msg

    # Missing file -> OSError
    with pytest.raises(OSError):
        check_weights(tmp_path / "missing_weights.bin", card_match)

    # Wrong argument types -> ValueError
    with pytest.raises(ValueError):
        check_weights(str(weights_path), card_match)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_weights(weights_path, "not-a-card")  # type: ignore[arg-type]


def test_parse_spend_cap_refuses_huge_integer_with_policy_error() -> None:
    """R11: parse_spend_cap refuses whole numbers too large for float with PolicyError."""
    for huge in (10**309, 10**400, 1 << 2048):
        with pytest.raises(PolicyError):
            parse_spend_cap(huge)
