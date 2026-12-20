"""Source cards and inputs-present check (rules R2, R9, R11)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, Self, TypeVar

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import read_document
from honua_fire.predictions import PredictionSet
from honua_fire.run import (
    _CARD_ID_RE,
    _LICENCE_RE,
    RunRecord,
    _require_non_blank,
    _require_pattern,
)

__all__ = [
    "Citation",
    "SourceCard",
    "load_source_cards",
    "check_inputs_present",
]

_SOURCE_CITATION_FIELDS = frozenset({
    "licence", "delay_hours", "coverage", "grid",
    "cadence", "variables", "members", "attributes",
})


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class _CardWithId(Protocol):
    id: str

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray) -> Self: ...


_CardT = TypeVar("_CardT", bound=_CardWithId)


class Citation(_StrictModel):
    """Provenance citation for a card field."""

    field: str
    url: str
    read_on: date
    read_by: str
    says: str

    @field_validator("field", "read_by", "says")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _require_non_blank(value, "citation field")

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("citation url must start with 'https://'")
        return value


class SourceCard(_StrictModel):
    """Publisher-stated metadata for an external data source."""

    id: str
    name: str
    publisher: str
    kind: Literal["forecast", "analysis", "reanalysis", "observation", "static"]
    licence: str
    delay_hours: float | None
    citations: tuple[Citation, ...]
    notes: tuple[str, ...]

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _require_pattern(value, _CARD_ID_RE, "source card id")

    @field_validator("name", "publisher")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _require_non_blank(value, "source card text field")

    @field_validator("licence")
    @classmethod
    def _check_licence(cls, value: str) -> str:
        return _require_pattern(value, _LICENCE_RE, "licence")

    @field_validator("delay_hours")
    @classmethod
    def _check_delay(cls, value: float | None) -> float | None:
        if value is not None and value < 0.0:
            raise ValueError("delay_hours must be non-negative")
        return value

    @field_validator("notes")
    @classmethod
    def _check_notes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for note in value:
            _require_non_blank(note, "note")
        return value

    @model_validator(mode="after")
    def _check_citations(self) -> SourceCard:
        cited = {item.field for item in self.citations}
        extra = sorted(cited - _SOURCE_CITATION_FIELDS)
        if extra:
            raise ValueError(f"unsupported citation fields on source card: {extra}")
        if "licence" not in cited:
            raise ValueError("source card requires a citation for licence")
        if self.delay_hours is not None and "delay_hours" not in cited:
            raise ValueError("source card with delay_hours requires a citation for delay_hours")
        return self


def _load_cards_folder(
    folder: Path | None, default_subdir: str, model: type[_CardT]
) -> Mapping[str, _CardT]:
    if folder is not None and not isinstance(folder, Path | str):
        raise ValueError("folder must be a Path or str")
    target = (
        Path(__file__).resolve().parent / "data" / default_subdir
        if folder is None
        else Path(folder)
    )
    entries = sorted(target.iterdir(), key=lambda p: p.name)
    if not entries:
        raise ValueError(f"card folder is empty: {target}")
    cards: dict[str, _CardT] = {}
    for entry in entries:
        if not entry.is_file() or entry.suffix != ".yaml":
            raise ValueError(f"card folder entry must be a .yaml file: {entry.name!r}")
        card = model.model_validate_json(read_document(entry))
        if entry.stem != card.id:
            raise ValueError(f"card file name {entry.name!r} does not match card id {card.id!r}")
        cards[card.id] = card
    return MappingProxyType({cid: cards[cid] for cid in sorted(cards)})


def load_source_cards(folder: Path | None = None) -> Mapping[str, SourceCard]:
    """Load source cards from the shipped folder or a specified directory."""
    return _load_cards_folder(folder, "source_cards", SourceCard)


def check_inputs_present(record: RunRecord, predictions: PredictionSet) -> CheckResult:
    """Verify planned input sources, run id, and synthetic flag match record and predictions."""
    if not isinstance(record, RunRecord):
        raise ValueError("record must be a RunRecord")
    if not isinstance(predictions, PredictionSet):
        raise ValueError("predictions must be a PredictionSet")
    planned = set(record.plan.input_sources)
    used = {item.source for item in record.inputs}
    findings: list[str] = []
    missing = sorted(planned - used)
    if missing:
        findings.append(f"Planned input sources missing from record: {', '.join(missing)}.")
    extra = sorted(used - planned)
    if extra:
        findings.append(f"Record inputs not declared in plan: {', '.join(extra)}.")
    if record.run_id != predictions.run_id:
        findings.append(
            f"Run id mismatch: record has {record.run_id}, predictions have {predictions.run_id}."
        )
    if record.synthetic != predictions.synthetic:
        findings.append(
            f"Synthetic flag mismatch: record has {record.synthetic}, "
            f"predictions have {predictions.synthetic}."
        )
    if findings:
        return CheckResult(
            check="inputs.present", status=CheckStatus.FAIL, reason=" ".join(findings)
        )
    return CheckResult(check="inputs.present", status=CheckStatus.PASS)
