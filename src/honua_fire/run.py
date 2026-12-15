"""Run plans and run records describing what was planned and executed (rules R2, R3, R4, R9)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from honua_fire.contract import canonical_json, read_document, sha256_hex

__all__ = [
    "RUN_SCHEMA",
    "Area",
    "RunPlan",
    "Fold",
    "InputUse",
    "Cost",
    "RunRecord",
    "load_run_plan",
    "load_run_record",
]

RUN_SCHEMA: Literal["honua.fire.run.v2"] = "honua.fire.run.v2"

_CARD_ID_RE = re.compile(r"[a-z][a-z0-9_]*")
_VAR_RE = re.compile(r"[a-z][a-z0-9_]*")
_CLUSTER_ID_RE = re.compile(r"[a-z][a-z0-9_]*:\S+")
_LICENCE_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def _require_non_blank(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty or only spaces")
    return value


def _require_pattern(value: str, pattern: re.Pattern[str], label: str) -> str:
    if pattern.fullmatch(value) is None:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("timestamp must be timezone-aware with UTC offset zero")
    return value.astimezone(UTC)


def _sorted_unique_str(
    values: tuple[str, ...], pattern: re.Pattern[str], label: str
) -> tuple[str, ...]:
    for item in values:
        _require_pattern(item, pattern, label)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate entries in {label}")
    return tuple(sorted(values))


def _sorted_unique_nonneg_int(values: tuple[int, ...], label: str) -> tuple[int, ...]:
    for item in values:
        if item < 0:
            raise ValueError(f"{label} must be non-negative, got {item}")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate entries in {label}")
    return tuple(sorted(values))


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class Area(_StrictModel):
    """Geographic bounding box in degrees."""

    west: float
    south: float
    east: float
    north: float

    @model_validator(mode="after")
    def _check_bounds(self) -> Area:
        if self.west > self.east:
            raise ValueError("west must not exceed east")
        if self.south > self.north:
            raise ValueError("south must not exceed north")
        if self.west < -180.0 or self.east > 180.0:
            raise ValueError("longitude must lie between -180 and 180")
        if self.south < -90.0 or self.north > 90.0:
            raise ValueError("latitude must lie between -90 and 90")
        return self


class RunPlan(_StrictModel):
    """Declared plan for a model run, input to fit checks."""

    model_card: str | None
    model_inputs: tuple[str, ...]
    input_sources: tuple[str, ...]
    variables: tuple[str, ...]
    area: Area | None
    lead_hours: tuple[int, ...]
    valid_from: datetime
    valid_to: datetime

    @field_validator("model_card")
    @classmethod
    def _check_model_card(cls, value: str | None) -> str | None:
        return _require_pattern(value, _CARD_ID_RE, "model_card") if value is not None else None

    @field_validator("model_inputs", "input_sources")
    @classmethod
    def _check_sources(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _sorted_unique_str(value, _CARD_ID_RE, "source id")

    @field_validator("variables")
    @classmethod
    def _check_variables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _sorted_unique_str(value, _VAR_RE, "variables")

    @field_validator("lead_hours")
    @classmethod
    def _check_lead_hours(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        return _sorted_unique_nonneg_int(value, "lead_hours")

    @field_validator("valid_from", "valid_to")
    @classmethod
    def _check_times(cls, value: datetime) -> datetime:
        return _require_utc(value)

    @model_validator(mode="after")
    def _check_plan(self) -> RunPlan:
        if not self.input_sources:
            raise ValueError("input_sources must not be empty")
        if not set(self.model_inputs) <= set(self.input_sources):
            raise ValueError("model_inputs must be a subset of input_sources")
        if self.valid_to < self.valid_from:
            raise ValueError("valid_to must not be before valid_from")
        if self.model_card is None:
            if self.model_inputs or self.variables or self.lead_hours:
                raise ValueError(
                    "model_inputs, variables, and lead_hours must be empty without a model_card"
                )
        elif not self.model_inputs or not self.variables or self.area is None:
            raise ValueError(
                "model_inputs, variables, and area are required when model_card is given"
            )
        return self


class Fold(_StrictModel):
    """Clusters scored and clusters fitted on in one fold."""

    scored: tuple[str, ...]
    fitted_on: tuple[str, ...]
    labels_until: datetime | None

    @field_validator("scored")
    @classmethod
    def _check_scored(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("scored must not be empty")
        return _sorted_unique_str(value, _CLUSTER_ID_RE, "scored")

    @field_validator("fitted_on")
    @classmethod
    def _check_fitted_on(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _sorted_unique_str(value, _CLUSTER_ID_RE, "fitted_on")

    @field_validator("labels_until")
    @classmethod
    def _check_labels_until(cls, value: datetime | None) -> datetime | None:
        return _require_utc(value) if value is not None else None

    @model_validator(mode="after")
    def _check_fold(self) -> Fold:
        if self.labels_until is not None and not self.fitted_on:
            raise ValueError("labels_until must be None when fitted_on is empty")
        return self


class InputUse(_StrictModel):
    """Actual usage record for a single input data source."""

    source: str
    data_from: datetime
    data_to: datetime
    latest_offset_hours: float | None
    digest: str

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _require_pattern(value, _CARD_ID_RE, "source")

    @field_validator("data_from", "data_to")
    @classmethod
    def _check_times(cls, value: datetime) -> datetime:
        return _require_utc(value)

    @field_validator("digest")
    @classmethod
    def _check_digest(cls, value: str) -> str:
        return _require_pattern(value, _HEX64_RE, "digest")

    @model_validator(mode="after")
    def _check_range(self) -> InputUse:
        if self.data_to < self.data_from:
            raise ValueError("data_to must not be before data_from")
        return self


class Cost(_StrictModel):
    """Estimated spend and cost cap in USD."""

    estimate_usd: float
    cap_usd: float

    @model_validator(mode="after")
    def _check_non_negative(self) -> Cost:
        if self.estimate_usd < 0.0 or self.cap_usd < 0.0:
            raise ValueError("cost values must be non-negative")
        return self


class RunRecord(_StrictModel):
    """Immutable record of an executed run (honua.fire.run.v2)."""

    schema_version: Literal["honua.fire.run.v2"]
    run_id: str
    plan: RunPlan
    started_at: datetime
    finished_at: datetime
    code_version: str
    code_digest: str
    weights_sha256: str | None
    weights_licence: str | None
    fitted: bool
    label_version: str | None
    folds: tuple[Fold, ...]
    inputs: tuple[InputUse, ...]
    seed: int | None
    device: str
    synthetic: bool
    cost: Cost | None

    @field_validator("run_id", "code_version", "device")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        return _require_non_blank(value, "text field")

    @field_validator("label_version")
    @classmethod
    def _check_label_version(cls, value: str | None) -> str | None:
        return _require_non_blank(value, "label_version") if value is not None else None

    @field_validator("started_at", "finished_at")
    @classmethod
    def _check_times(cls, value: datetime) -> datetime:
        return _require_utc(value)

    @field_validator("code_digest")
    @classmethod
    def _check_code_digest(cls, value: str) -> str:
        return _require_pattern(value, _HEX64_RE, "code_digest")

    @field_validator("weights_sha256")
    @classmethod
    def _check_weights_sha256(cls, value: str | None) -> str | None:
        return _require_pattern(value, _HEX64_RE, "weights_sha256") if value is not None else None

    @field_validator("weights_licence")
    @classmethod
    def _check_weights_licence(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_pattern(value, _LICENCE_RE, "weights_licence")

    @field_validator("seed")
    @classmethod
    def _check_seed(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("seed must be non-negative")
        return value

    @field_validator("inputs")
    @classmethod
    def _check_inputs(cls, value: tuple[InputUse, ...]) -> tuple[InputUse, ...]:
        names = [item.source for item in value]
        if len(set(names)) != len(names):
            raise ValueError("inputs must not name the same source twice")
        return tuple(sorted(value, key=lambda item: item.source))

    @model_validator(mode="after")
    def _check_record(self) -> RunRecord:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not be before started_at")
        if self.plan.model_card is not None:
            if self.weights_sha256 is None or self.weights_licence is None:
                raise ValueError(
                    "weights_sha256 and weights_licence are required when model_card is given"
                )
        elif self.weights_sha256 is not None or self.weights_licence is not None:
            raise ValueError("weights_sha256 and weights_licence must be None without a model_card")
        if not self.folds:
            raise ValueError("folds must not be empty")
        seen_scored: set[str] = set()
        for fold in self.folds:
            overlap = seen_scored & set(fold.scored)
            if overlap:
                raise ValueError(f"clusters scored in multiple folds: {sorted(overlap)}")
            seen_scored.update(fold.scored)
        has_fitted = any(fold.fitted_on for fold in self.folds)
        if self.fitted and (self.label_version is None or not has_fitted):
            raise ValueError("fitted run requires label_version and at least one fitted_on entry")
        if not self.fitted and (self.label_version is not None or has_fitted):
            raise ValueError("unfitted run must not set label_version or fitted_on entries")
        return self

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical JSON representation."""
        return sha256_hex(canonical_json(self.model_dump(mode="json")))


def load_run_plan(path: Path) -> RunPlan:
    """Load a RunPlan from a JSON or YAML file."""
    return RunPlan.model_validate_json(read_document(path))


def load_run_record(path: Path) -> RunRecord:
    """Load a RunRecord from a JSON or YAML file."""
    return RunRecord.model_validate_json(read_document(path))
