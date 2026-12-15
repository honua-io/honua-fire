"""Pretrained model cards (rule R2)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from honua_fire.run import (
    _CARD_ID_RE,
    _HEX64_RE,
    _LICENCE_RE,
    _VAR_RE,
    Area,
    _require_non_blank,
    _require_pattern,
    _sorted_unique_str,
)
from honua_fire.sources import Citation, _load_cards_folder

__all__ = [
    "CardInput",
    "CardOutput",
    "LeadRange",
    "Period",
    "Weights",
    "ModelCard",
    "load_model_cards",
]

_MODEL_CITATION_FIELDS = frozenset(
    {"inputs", "outputs", "lead", "training", "evaluated", "licence", "weights"}
)
_REQUIRED_MODEL_CITATIONS = frozenset({"inputs", "outputs", "training", "licence"})


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class CardInput(_StrictModel):
    """Data source and variables a pretrained model expects as input."""

    source: str
    variables: tuple[str, ...]

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _require_pattern(value, _CARD_ID_RE, "input source")

    @field_validator("variables")
    @classmethod
    def _check_variables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("input variables must not be empty")
        return _sorted_unique_str(value, _VAR_RE, "input variables")


class CardOutput(_StrictModel):
    """Output variables, grid description, and bounding area of a model."""

    variables: tuple[str, ...]
    grid: str
    area: Area

    @field_validator("variables")
    @classmethod
    def _check_variables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("output variables must not be empty")
        return _sorted_unique_str(value, _VAR_RE, "output variables")

    @field_validator("grid")
    @classmethod
    def _check_grid(cls, value: str) -> str:
        return _require_non_blank(value, "grid")


class LeadRange(_StrictModel):
    """Supported forecast lead-hour range and step."""

    min_hours: int
    max_hours: int
    step_hours: int

    @model_validator(mode="after")
    def _check_range(self) -> LeadRange:
        if self.min_hours < 0:
            raise ValueError("min_hours must be non-negative")
        if self.step_hours < 1:
            raise ValueError("step_hours must be at least 1")
        if self.max_hours < self.min_hours:
            raise ValueError("max_hours must not be below min_hours")
        if (self.max_hours - self.min_hours) % self.step_hours != 0:
            raise ValueError("max_hours - min_hours must be a multiple of step_hours")
        return self


class Period(_StrictModel):
    """Inclusive date span."""

    start: date
    end: date

    @model_validator(mode="after")
    def _check_order(self) -> Period:
        if self.end < self.start:
            raise ValueError("period end must not be before start")
        return self


class Weights(_StrictModel):
    """Location and optional SHA-256 hash of model weights."""

    location: str
    sha256: str | None

    @field_validator("location")
    @classmethod
    def _check_location(cls, value: str) -> str:
        return _require_non_blank(value, "weights location")

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str | None) -> str | None:
        if value is not None:
            return _require_pattern(value, _HEX64_RE, "weights sha256")
        return None


class ModelCard(_StrictModel):
    """Publisher-stated specification for a pretrained model."""

    id: str
    name: str
    publisher: str
    version: str
    inputs: tuple[CardInput, ...]
    outputs: CardOutput
    lead: LeadRange | None
    training: Period
    evaluated: Period | None
    licence: str
    weights: Weights
    citations: tuple[Citation, ...]
    notes: tuple[str, ...]

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _require_pattern(value, _CARD_ID_RE, "model card id")

    @field_validator("name", "publisher", "version")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _require_non_blank(value, "model card text field")

    @field_validator("licence")
    @classmethod
    def _check_licence(cls, value: str) -> str:
        return _require_pattern(value, _LICENCE_RE, "licence")

    @field_validator("inputs")
    @classmethod
    def _check_inputs(cls, value: tuple[CardInput, ...]) -> tuple[CardInput, ...]:
        if not value:
            raise ValueError("model card inputs must not be empty")
        sources = [item.source for item in value]
        if len(set(sources)) != len(sources):
            raise ValueError("model card inputs must not name the same source twice")
        return value

    @field_validator("notes")
    @classmethod
    def _check_notes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for note in value:
            _require_non_blank(note, "note")
        return value

    @model_validator(mode="after")
    def _check_citations(self) -> ModelCard:
        cited = {item.field for item in self.citations}
        extra = sorted(cited - _MODEL_CITATION_FIELDS)
        if extra:
            raise ValueError(f"unsupported citation fields on model card: {extra}")
        missing = sorted(_REQUIRED_MODEL_CITATIONS - cited)
        if missing:
            raise ValueError(f"model card missing required citations: {missing}")
        if self.lead is not None and "lead" not in cited:
            raise ValueError("model card with lead range requires a citation for lead")
        if self.evaluated is not None and "evaluated" not in cited:
            raise ValueError("model card with evaluated period requires a citation for evaluated")
        if self.weights.sha256 is not None and "weights" not in cited:
            raise ValueError("model card with weights sha256 requires a citation for weights")
        return self


def load_model_cards(folder: Path | None = None) -> Mapping[str, ModelCard]:
    """Load model cards from the shipped folder or a specified directory."""
    return _load_cards_folder(folder, "model_cards", ModelCard)
