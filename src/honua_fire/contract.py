"""Frozen evaluation contracts and canonical digests (rule R1)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator, model_validator

from honua_fire.priorwork import PriorWork

__all__ = [
    "MAX_ALPHA",
    "SCHEMA_VERSION",
    "DEFAULT_ALPHA",
    "EXEMPTABLE_CHECKS",
    "Metric",
    "Rule",
    "TimingMode",
    "SplitKind",
    "Status",
    "Shape",
    "Entity",
    "Arms",
    "MetricSpec",
    "Decision",
    "Inference",
    "Timing",
    "Split",
    "Exemption",
    "Contract",
    "canonical_json",
    "sha256_hex",
    "min_clusters_floor",
    "cluster_digest",
    "read_document",
    "load_contract",
]

SCHEMA_VERSION: Literal["honua.fire.contract.v5"] = "honua.fire.contract.v5"
DEFAULT_ALPHA = 0.05
MAX_ALPHA = 0.10
EXEMPTABLE_CHECKS = ("split.label_canary",)

_NAMESPACE_RE = re.compile(r"[a-z][a-z0-9_]*")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_ALLOWED_SUFFIXES = frozenset({".json", ".yaml", ".yml"})
_YAML_STR_TAG = "tag:yaml.org,2002:str"


def _require_non_blank(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty or only spaces")
    return value


def _require_hex64(value: str, field_name: str) -> str:
    if _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be 64 lower-case hex characters")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class Metric(StrEnum):
    """Supported evaluation metrics."""

    RMSE = "rmse"
    MAE = "mae"
    AUROC = "auroc"
    BRIER = "brier"


class Rule(StrEnum):
    """Supported decision rules."""

    DIRECTIONAL = "directional"
    EQUIVALENCE = "equivalence"


class TimingMode(StrEnum):
    """Supported evaluation timing modes."""

    FORECAST = "forecast"
    HINDCAST = "hindcast"


class SplitKind(StrEnum):
    """Supported cluster split designs."""

    HOLDOUT = "holdout"
    LEAVE_ONE_CLUSTER_OUT = "leave_one_cluster_out"
    CLUSTER_FOLDS = "cluster_folds"


class Status(StrEnum):
    """Requested study status."""

    EXPLORATORY = "exploratory"
    CONFIRMATORY = "confirmatory"


class Shape(StrEnum):
    """Assumed null shape of cluster differences."""

    NORMAL = "normal"
    HEAVY_TAILED = "heavy_tailed"
    LEFT_SKEWED = "left_skewed"


class Entity(_StrictModel):
    """Namespace and description for scored units or clusters."""

    namespace: str
    description: str

    @field_validator("namespace")
    @classmethod
    def _check_namespace(cls, value: str) -> str:
        if _NAMESPACE_RE.fullmatch(value) is None:
            raise ValueError("namespace must match [a-z][a-z0-9_]*")
        return value

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str) -> str:
        return _require_non_blank(value, "description")


class Arms(_StrictModel):
    """Candidate and baseline arm names."""

    candidate: str
    baseline: str

    @field_validator("candidate", "baseline")
    @classmethod
    def _check_arm_name(cls, value: str) -> str:
        return _require_non_blank(value, "arm name")

    @model_validator(mode="after")
    def _check_distinct_arms(self) -> Arms:
        if self.candidate == self.baseline:
            raise ValueError("candidate and baseline arms must differ")
        return self


class MetricSpec(_StrictModel):
    """Metric choice and declared units."""

    name: Metric
    units: str

    @field_validator("units")
    @classmethod
    def _check_units(cls, value: str) -> str:
        return _require_non_blank(value, "units")


class Decision(_StrictModel):
    """Decision rule and pre-registered bar."""

    rule: Rule
    minimum_meaningful_effect: float | None = None
    equivalence_margin: float | None = None

    @model_validator(mode="after")
    def _check_rule_threshold(self) -> Decision:
        if self.rule == Rule.DIRECTIONAL:
            if self.equivalence_margin is not None:
                raise ValueError("equivalence_margin is forbidden under directional rule")
            if self.minimum_meaningful_effect is None:
                raise ValueError("minimum_meaningful_effect is required under directional rule")
            if not math.isfinite(self.minimum_meaningful_effect):
                raise ValueError("minimum_meaningful_effect must be finite")
            if self.minimum_meaningful_effect < 0.0:
                raise ValueError("minimum_meaningful_effect must be non-negative")
            return self
        if self.minimum_meaningful_effect is not None:
            raise ValueError("minimum_meaningful_effect is forbidden under equivalence rule")
        if self.equivalence_margin is None:
            raise ValueError("equivalence_margin is required under equivalence rule")
        if not math.isfinite(self.equivalence_margin):
            raise ValueError("equivalence_margin must be finite")
        if self.equivalence_margin <= 0.0:
            raise ValueError("equivalence_margin must be strictly positive")
        return self


class Inference(_StrictModel):
    """Statistical inference parameters."""

    alpha: float = DEFAULT_ALPHA
    family_size: int = 1
    min_clusters: int
    undefined_clusters_allowed: int = 0
    null_shape: Shape

    @model_validator(mode="after")
    def _check_inference(self) -> Inference:
        floor = min_clusters_floor(self.alpha, self.family_size)
        if self.alpha > MAX_ALPHA:
            raise ValueError(f"alpha ({self.alpha}) is above the largest allowed ({MAX_ALPHA})")
        if self.undefined_clusters_allowed < 0:
            raise ValueError("undefined_clusters_allowed must be non-negative")
        if self.min_clusters < floor:
            raise ValueError(f"min_clusters ({self.min_clusters}) is below the floor ({floor})")
        return self


class Timing(_StrictModel):
    """Forecast or hindcast timing declaration."""

    mode: TimingMode


class Split(_StrictModel):
    """Cluster split kind and digests of scored clusters and enrolment."""

    kind: SplitKind
    scored_clusters_digest: str
    enrolment_digest: str

    @field_validator("scored_clusters_digest", "enrolment_digest")
    @classmethod
    def _check_digest(cls, value: str, info: ValidationInfo) -> str:
        return _require_hex64(value, info.field_name or "digest")


class Exemption(_StrictModel):
    """Named check exemption with mandatory reason."""

    check: str
    reason: str

    @field_validator("check")
    @classmethod
    def _check_exemptable(cls, value: str) -> str:
        if value not in EXEMPTABLE_CHECKS:
            raise ValueError(f"check {value!r} cannot be exempted")
        return value

    @field_validator("reason")
    @classmethod
    def _check_reason(cls, value: str) -> str:
        return _require_non_blank(value, "reason")


def _same_leaf(left: object, right: object) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return bool(left == right)


def _diff_mappings(
    left: dict[str, object],
    right: dict[str, object],
    prefix: str,
    out: dict[str, tuple[object, object]],
) -> None:
    for key in sorted(set(left) | set(right)):
        path = f"{prefix}.{key}" if prefix else key
        lval = left.get(key)
        rval = right.get(key)
        if isinstance(lval, dict) and isinstance(rval, dict):
            _diff_mappings(lval, rval, path, out)
        elif not _same_leaf(lval, rval):
            out[path] = (lval, rval)


class Contract(_StrictModel):
    """Immutable evaluation contract (honua.fire.contract.v5)."""

    schema_version: Literal["honua.fire.contract.v5"]
    prior_work: PriorWork | None = None
    contract_id: str
    study_id: str
    question: str
    unit: Entity
    cluster: Entity
    arms: Arms
    metric: MetricSpec
    decision: Decision
    inference: Inference
    timing: Timing
    split: Split
    exempt: tuple[Exemption, ...] = ()
    status: Status = Status.EXPLORATORY
    synthetic: bool = False
    in_sample_ok: bool = False
    supersedes: str | None = None

    @field_validator("contract_id", "study_id", "question")
    @classmethod
    def _check_text_fields(cls, value: str) -> str:
        return _require_non_blank(value, "text field")

    @field_validator("supersedes")
    @classmethod
    def _check_supersedes(cls, value: str | None) -> str | None:
        if value is not None:
            return _require_hex64(value, "supersedes")
        return None

    @model_validator(mode="after")
    def _check_exemptions(self) -> Contract:
        seen: set[str] = set()
        for item in self.exempt:
            if item.check in seen:
                raise ValueError(f"duplicate exemption for check {item.check!r}")
            seen.add(item.check)
        if self.status == Status.CONFIRMATORY and self.exempt:
            raise ValueError("confirmatory contracts cannot exempt checks")
        if self.prior_work is None and not self.synthetic:
            raise ValueError("prior_work is required unless synthetic is true")
        return self

    @property
    def bar(self) -> float:
        """Threshold used by the contract's decision rule."""
        if self.decision.rule == Rule.DIRECTIONAL:
            assert self.decision.minimum_meaningful_effect is not None
            return self.decision.minimum_meaningful_effect
        assert self.decision.equivalence_margin is not None
        return self.decision.equivalence_margin

    @property
    def level(self) -> float:
        """Confidence level after family-size adjustment."""
        return 1.0 - self.inference.alpha / self.inference.family_size

    def canonical_json(self) -> str:
        """Return canonical JSON representation of this contract."""
        return canonical_json(self.model_dump(mode="json"))

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical JSON."""
        return sha256_hex(self.canonical_json())

    def diff(self, other: Contract) -> dict[str, tuple[object, object]]:
        """Return leaf-level field differences against another contract."""
        if not isinstance(other, Contract):
            raise ValueError("other must be a Contract")
        differences: dict[str, tuple[object, object]] = {}
        _diff_mappings(
            self.model_dump(mode="json"),
            other.model_dump(mode="json"),
            "",
            differences,
        )
        return differences


def canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value canonically (sorted keys, ASCII, no NaN)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_hex(data: bytes | str) -> str:
    """Compute the lower-case SHA-256 hex digest of bytes or UTF-8 text."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def min_clusters_floor(alpha: float, family_size: int) -> int:
    """Smallest integer n such that 2 ** (1 - n) <= alpha / family_size."""
    if isinstance(alpha, bool) or not isinstance(alpha, int | float):
        raise ValueError("alpha must be a real number")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    if isinstance(family_size, bool) or not isinstance(family_size, int):
        raise ValueError("family_size must be an integer")
    if family_size < 1:
        raise ValueError("family_size must be at least 1")
    threshold = alpha / family_size
    n = 1
    while 2.0 ** (1 - n) > threshold:
        n += 1
    return n


def cluster_digest(cluster_ids: Iterable[str]) -> str:
    """Return the canonical digest of the unique sorted cluster identifiers."""
    return sha256_hex(canonical_json(sorted(set(cluster_ids))))


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key!r}")
        out[key] = val
    return out


def _check_yaml_node(node: object, active: set[int]) -> None:
    nid = id(node)
    if nid in active:
        raise ValueError("cyclic YAML alias is not allowed")
    active.add(nid)
    try:
        if isinstance(node, yaml.MappingNode):
            seen: set[str] = set()
            for key_node, val_node in node.value:
                if not isinstance(key_node, yaml.ScalarNode) or key_node.tag != _YAML_STR_TAG:
                    raise ValueError(f"YAML mapping key must be text: {key_node!r}")
                if key_node.value in seen:
                    raise ValueError(f"duplicate key in YAML mapping: {key_node.value!r}")
                seen.add(key_node.value)
                _check_yaml_node(val_node, active)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                _check_yaml_node(item, active)
    finally:
        active.remove(nid)


def read_document(path: Path) -> str:
    """Read a JSON or YAML file strictly and return canonical JSON text."""
    if not isinstance(path, Path | str):
        raise ValueError("path must be a Path or str")
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise ValueError(f"unsupported document file suffix: {file_path.suffix!r}")
    text = file_path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            loaded: object = json.loads(text, object_pairs_hook=_unique_pairs)
        except RecursionError as exc:
            raise ValueError(f"JSON nesting is too deep: {exc}") from exc
    else:
        try:
            docs = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
            if len(docs) > 1:
                raise ValueError("YAML file must hold at most one document")
            if docs:
                _check_yaml_node(docs[0], set())
            loaded = yaml.safe_load(text)
        except (yaml.YAMLError, RecursionError) as exc:
            raise ValueError(f"invalid YAML document: {exc}") from exc
    try:
        return canonical_json(loaded)
    except (RecursionError, TypeError, ValueError) as exc:
        raise ValueError(f"document contains a value JSON cannot express: {exc}") from exc


def load_contract(path: Path) -> Contract:
    """Load a contract from a JSON or YAML file."""
    return Contract.model_validate_json(read_document(path))
