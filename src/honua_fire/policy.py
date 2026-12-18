"""Licence, spend cap, and weights hash policy checks (rule R11)."""

from __future__ import annotations

import hashlib
import math
import re
import warnings
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from honua_fire.contract import read_document
from honua_fire.modelcards import ModelCard
from honua_fire.run import Cost

__all__ = [
    "DEFAULT_LICENCES",
    "PolicyError",
    "Policy",
    "default_policy",
    "load_policy",
    "parse_spend_cap",
    "check_spend",
    "file_sha256",
    "check_weights",
]

DEFAULT_LICENCES = (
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

_LICENCE_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*", re.ASCII)
_HOST_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)
_ALL_DIGITS_RE = re.compile(r"[0-9]+", re.ASCII)
_SPEND_CAP_TEXT_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?", re.ASCII)
_MAX_HOST_LEN = 253
_READ_CHUNK = 65_536


class PolicyError(ValueError):
    """Raised when a policy, spend cap, or weights hash check is refused."""


def _is_plain_host_name(host: str) -> bool:
    """Return True when host satisfies the plain host name grammar."""
    if not isinstance(host, str) or not host or len(host) > _MAX_HOST_LEN:
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    if any(_HOST_LABEL_RE.fullmatch(label) is None for label in labels):
        return False
    return _ALL_DIGITS_RE.fullmatch(labels[-1]) is None


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


_catch = warnings.catch_warnings()
_catch.__enter__()
warnings.filterwarnings("ignore", r'Field name "register" in "Policy" shadows', UserWarning)


class Policy(_StrictModel):
    """Policy governing allowed licences, outbound host allow-list, spend cap, and register."""

    licences_allowed: tuple[str, ...]
    network_hosts: tuple[str, ...]
    spend_cap_usd: float
    register: str | None = None

    @field_validator("licences_allowed")
    @classmethod
    def _check_licences(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for licence in value:
            if _LICENCE_RE.fullmatch(licence) is None:
                raise ValueError(f"invalid licence identifier: {licence!r}")
            if licence in seen:
                raise ValueError(f"duplicate licence in policy: {licence!r}")
            seen.add(licence)
        return value

    @field_validator("network_hosts")
    @classmethod
    def _check_hosts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for host in value:
            if not _is_plain_host_name(host):
                raise ValueError(f"invalid host name in policy: {host!r}")
            if host in seen:
                raise ValueError(f"duplicate host in policy: {host!r}")
            seen.add(host)
        return value

    @field_validator("spend_cap_usd")
    @classmethod
    def _check_spend_cap(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"spend_cap_usd must be finite and non-negative, got {value!r}")
        return float(value)

    @field_validator("register")
    @classmethod
    def _check_register(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or not Path(value).is_absolute()):
            raise ValueError(f"register must be an absolute path, got {value!r}")
        return value


_catch.__exit__(None, None, None)


def default_policy() -> Policy:
    """Return the default offline, zero-spend, permissive-licence policy."""
    return Policy(
        licences_allowed=DEFAULT_LICENCES,
        network_hosts=(),
        spend_cap_usd=0.0,
    )


def load_policy(path: Path) -> Policy:
    """Load a Policy from a JSON or YAML file."""
    return Policy.model_validate_json(read_document(path))


def parse_spend_cap(value: object) -> float:
    """Parse a non-negative finite USD spend cap from a number or strict decimal text."""
    if isinstance(value, bool):
        raise PolicyError(f"spend cap must not be a boolean: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise PolicyError(f"spend cap must not be negative: {value!r}")
        try:
            return float(value)
        except OverflowError as exc:
            raise PolicyError("spend cap is too large for a float") from exc
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0.0:
            raise PolicyError(f"spend cap must be finite and non-negative: {value!r}")
        return value
    if isinstance(value, str):
        if _SPEND_CAP_TEXT_RE.fullmatch(value) is None:
            raise PolicyError(f"invalid spend cap text: {value!r}")
        result = float(value)
        if not math.isfinite(result):
            raise PolicyError("spend cap is too large for a float")
        return result
    raise PolicyError(f"spend cap must be a number or decimal text, got {type(value).__name__}")


def check_spend(cost: Cost | None, policy: Policy) -> None:
    """Check that a run's cost estimate and cap stay within the policy cap."""
    if not isinstance(policy, Policy):
        raise ValueError("policy must be a Policy")
    if cost is not None and not isinstance(cost, Cost):
        raise ValueError("cost must be a Cost or None")
    if cost is None:
        return
    if cost.estimate_usd <= cost.cap_usd and cost.cap_usd <= policy.spend_cap_usd:
        return
    raise PolicyError(
        f"spend refused: estimate_usd={cost.estimate_usd}, "
        f"cap_usd={cost.cap_usd}, policy_spend_cap_usd={policy.spend_cap_usd}"
    )


def file_sha256(path: Path) -> str:
    """Return the lower-case SHA-256 hex digest of a file, read in chunks."""
    if not isinstance(path, Path):
        raise ValueError("path must be a Path")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_READ_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_weights(path: Path, card: ModelCard) -> str:
    """Check a weights file digest against the SHA-256 stated on a ModelCard."""
    if not isinstance(path, Path):
        raise ValueError("path must be a Path")
    if not isinstance(card, ModelCard):
        raise ValueError("card must be a ModelCard")
    expected = card.weights.sha256
    if expected is None:
        raise PolicyError(f"model card {card.id!r} states no weights sha256")
    actual = file_sha256(path)
    if actual != expected:
        raise PolicyError(
            f"weights sha256 mismatch for {card.id!r}: got {actual}, expected {expected}"
        )
    return actual
