"""As-of time honesty check (rule R3)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, TimingMode
from honua_fire.predictions import PredictionSet
from honua_fire.run import Fold, InputUse, RunRecord
from honua_fire.sources import SourceCard

__all__ = ["check_asof"]


def _check_input_asof(
    inp: InputUse,
    latest: datetime | None,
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
    if inp.latest_offset_hours is None:
        return
    if card is not None and card.delay_hours is not None:
        if (effective := inp.latest_offset_hours + card.delay_hours) > 0.0:
            fails.append(f"Input source {inp.source} unavailable at issue ({effective:g}h late).")
    if latest is not None:
        limit = latest + timedelta(hours=inp.latest_offset_hours)
        if inp.data_to > limit:
            fails.append(
                f"Input source {inp.source} data_to ({inp.data_to.isoformat()}) exceeds "
                f"latest issued_at + offset ({limit.isoformat()})."
            )


def _issued_bounds(
    predictions: PredictionSet,
) -> tuple[datetime, datetime, dict[str, datetime]] | None:
    if "issued_at" not in predictions.table.column_names:
        return None
    clusters: list[str] = predictions.table.column("cluster_id").to_pylist()
    issued: list[datetime] = predictions.table.column("issued_at").to_pylist()
    earliest: dict[str, datetime] = {}
    for cid, ts in zip(clusters, issued, strict=True):
        if cid not in earliest or ts < earliest[cid]:
            earliest[cid] = ts
    return min(issued), max(issued), earliest


def _check_fold_asof(
    fold: Fold,
    earliest_by_cluster: Mapping[str, datetime] | None,
    fails: list[str],
    not_runs: list[str],
) -> None:
    if not fold.fitted_on:
        return
    clusters = ", ".join(fold.scored)
    if fold.labels_until is None:
        not_runs.append(f"Fold scoring {clusters} has fitted_on entries and no labels_until.")
        return
    if earliest_by_cluster is None:
        return
    fold_issued = [earliest_by_cluster[c] for c in fold.scored if c in earliest_by_cluster]
    if not fold_issued:
        not_runs.append(f"Fold scoring {clusters} has no prediction rows to compare labels_until.")
        return
    if fold.labels_until > (earliest := min(fold_issued)):
        fails.append(
            f"Fold scoring {clusters} labels_until ({fold.labels_until.isoformat()}) "
            f"exceeds earliest issued_at ({earliest.isoformat()})."
        )


def _check_data_from(
    inputs: tuple[InputUse, ...], earliest_issued: datetime | None, fails: list[str]
) -> None:
    if earliest_issued is None:
        return
    for inp in inputs:
        if inp.latest_offset_hours is None:
            continue
        limit = earliest_issued + timedelta(hours=inp.latest_offset_hours)
        if inp.data_from > limit:
            fails.append(
                f"Input source {inp.source} data_from ({inp.data_from.isoformat()}) exceeds "
                f"earliest issued_at + offset ({limit.isoformat()})."
            )


def check_asof(
    contract: Contract,
    predictions: PredictionSet,
    record: RunRecord,
    sources: Mapping[str, SourceCard],
) -> CheckResult:
    """Check forecast as-of causality against source delivery delays and fold label times."""
    if not (
        isinstance(contract, Contract)
        and isinstance(predictions, PredictionSet)
        and isinstance(record, RunRecord)
        and isinstance(sources, Mapping)
    ):
        raise ValueError("invalid argument type for check_asof")
    if contract.timing.mode == TimingMode.HINDCAST:
        return CheckResult(
            check="time.asof", status=CheckStatus.NOT_APPLICABLE, reason="Timing mode is hindcast."
        )
    fails: list[str] = []
    not_runs: list[str] = []
    bounds = _issued_bounds(predictions)
    earliest_issued, latest_issued, earliest_by_cluster = (
        bounds if bounds is not None else (None, None, None)
    )
    if bounds is None:
        fails.append("Predictions are missing the issued_at column required in forecast mode.")
    if not record.inputs:
        not_runs.append("Run record has no inputs.")
    for inp in record.inputs:
        _check_input_asof(inp, latest_issued, sources, fails, not_runs)
    for fold in record.folds:
        _check_fold_asof(fold, earliest_by_cluster, fails, not_runs)
    _check_data_from(record.inputs, earliest_issued, fails)
    if fails:
        return CheckResult(check="time.asof", status=CheckStatus.FAIL, reason=" ".join(fails))
    if not_runs:
        return CheckResult(check="time.asof", status=CheckStatus.NOT_RUN, reason=" ".join(not_runs))
    return CheckResult(check="time.asof", status=CheckStatus.PASS)
