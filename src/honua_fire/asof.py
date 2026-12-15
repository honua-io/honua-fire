"""As-of time honesty check (rule R3)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, TimingMode
from honua_fire.predictions import PredictionSet
from honua_fire.run import InputUse, RunRecord
from honua_fire.sources import SourceCard

__all__ = ["check_asof"]


def _check_input_asof(
    inp: InputUse,
    latest_issued: datetime | None,
    sources: Mapping[str, SourceCard],
    fails: list[str],
    not_runs: list[str],
) -> None:
    card = sources.get(inp.source)
    if card is not None and not isinstance(card, SourceCard):
        raise ValueError(f"source entry for {inp.source!r} must be a SourceCard")
    if inp.latest_offset_hours is None:
        not_runs.append(f"Input source {inp.source} states no latest_offset_hours.")
    if card is None:
        not_runs.append(f"Source card {inp.source} was not found.")
    elif card.delay_hours is None:
        not_runs.append(f"Source card {inp.source} states no delay_hours.")
    if inp.latest_offset_hours is not None:
        if card is not None and card.delay_hours is not None:
            effective = inp.latest_offset_hours + card.delay_hours
            if effective > 0.0:
                fails.append(
                    f"Input source {inp.source} was not yet available at issue time "
                    f"(latest_offset_hours {inp.latest_offset_hours:g} + "
                    f"delay_hours {card.delay_hours:g} = {effective:g} hours)."
                )
        if latest_issued is not None:
            limit = latest_issued + timedelta(hours=inp.latest_offset_hours)
            if inp.data_to > limit:
                fails.append(
                    f"Input source {inp.source} data_to ({inp.data_to.isoformat()}) exceeds "
                    f"latest issued_at plus latest_offset_hours ({limit.isoformat()})."
                )


def check_asof(
    contract: Contract,
    predictions: PredictionSet,
    record: RunRecord,
    sources: Mapping[str, SourceCard],
) -> CheckResult:
    """Check forecast as-of causality against source delivery delays."""
    if not isinstance(contract, Contract):
        raise ValueError("contract must be a Contract")
    if not isinstance(predictions, PredictionSet):
        raise ValueError("predictions must be a PredictionSet")
    if not isinstance(record, RunRecord):
        raise ValueError("record must be a RunRecord")
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping")
    if contract.timing.mode == TimingMode.HINDCAST:
        return CheckResult(
            check="time.asof",
            status=CheckStatus.NOT_APPLICABLE,
            reason="Timing mode is hindcast; as-of causality check does not apply.",
        )
    fails: list[str] = []
    not_runs: list[str] = []
    latest_issued: datetime | None = None
    if "issued_at" not in predictions.table.column_names:
        fails.append("Predictions are missing the issued_at column required in forecast mode.")
    else:
        issued_vals: list[datetime] = predictions.table.column("issued_at").to_pylist()
        latest_issued = max(issued_vals)
    if not record.inputs:
        not_runs.append("Run record has no inputs.")
    else:
        for inp in record.inputs:
            _check_input_asof(inp, latest_issued, sources, fails, not_runs)
    if fails:
        return CheckResult(check="time.asof", status=CheckStatus.FAIL, reason=" ".join(fails))
    if not_runs:
        return CheckResult(check="time.asof", status=CheckStatus.NOT_RUN, reason=" ".join(not_runs))
    return CheckResult(check="time.asof", status=CheckStatus.PASS)
