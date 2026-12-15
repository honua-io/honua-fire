"""Model fit and licence checks (rule R2)."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import date, datetime, timedelta

from honua_fire.claims import CheckResult, CheckStatus, Stamp
from honua_fire.contract import Contract
from honua_fire.modelcards import ModelCard, Period
from honua_fire.predictions import PredictionSet
from honua_fire.run import RunPlan, RunRecord
from honua_fire.sources import SourceCard

__all__ = ["check_fit", "check_fit_record"]


def _validate_common(
    contract: Contract,
    cards: Mapping[str, ModelCard],
    sources: Mapping[str, SourceCard],
    licences_allowed: Collection[str],
) -> set[str]:
    if not isinstance(contract, Contract):
        raise ValueError("contract must be a Contract")
    if not isinstance(cards, Mapping) or not isinstance(sources, Mapping):
        raise ValueError("cards and sources must be mappings")
    if isinstance(licences_allowed, str | bytes) or not isinstance(licences_allowed, Collection):
        raise ValueError("licences_allowed must be a collection of strings")
    if any(not isinstance(item, str) for item in licences_allowed):
        raise ValueError("licences_allowed entries must be strings")
    return set(licences_allowed)


def _overlaps(start: date, end: date, period: Period) -> bool:
    return start <= period.end and end >= period.start


def _check_lead(plan: RunPlan, card: ModelCard, fails: list[str], not_runs: list[str]) -> None:
    if card.lead is not None:
        bad = [
            str(h)
            for h in plan.lead_hours
            if h < card.lead.min_hours
            or h > card.lead.max_hours
            or (h - card.lead.min_hours) % card.lead.step_hours != 0
        ]
        if bad:
            fails.append(f"Model card {card.id} rejects lead hours: {', '.join(bad)}.")
    elif plan.lead_hours:
        asked = ", ".join(str(h) for h in plan.lead_hours)
        not_runs.append(f"Model card {card.id} states no lead range for lead hours: {asked}.")


def _plan_model_findings(
    contract: Contract, plan: RunPlan, card: ModelCard
) -> tuple[list[str], list[str], bool]:
    fails: list[str] = []
    not_runs: list[str] = []
    missing_vars = sorted(set(plan.variables) - set(card.outputs.variables))
    if missing_vars:
        fails.append(f"Model card {card.id} lacks variables: {', '.join(missing_vars)}.")
    plan_in, card_in = set(plan.model_inputs), {item.source for item in card.inputs}
    extra_in, missing_in = sorted(plan_in - card_in), sorted(card_in - plan_in)
    if extra_in or missing_in:
        parts = [
            *([f"unexpected {', '.join(extra_in)}"] if extra_in else []),
            *([f"missing {', '.join(missing_in)}"] if missing_in else []),
        ]
        fails.append(f"Model card {card.id} input sources mismatch: {'; '.join(parts)}.")
    a, b = plan.area, card.outputs.area
    assert a is not None
    if a.west < b.west or a.east > b.east or a.south < b.south or a.north > b.north:
        fails.append(f"Planned area lies outside model card {card.id} output area.")
    _check_lead(plan, card, fails, not_runs)
    in_training = _overlaps(plan.valid_from.date(), plan.valid_to.date(), card.training)
    if in_training and not contract.in_sample_ok:
        s, e = card.training.start.isoformat(), card.training.end.isoformat()
        fails.append(f"Scored span overlaps model card {card.id} training period {s} to {e}.")
    return fails, not_runs, in_training


def _finalize_model(
    plan: RunPlan, card: ModelCard, fails: list[str], not_runs: list[str], in_training: bool
) -> CheckResult:
    if fails:
        return CheckResult(check="fit.model", status=CheckStatus.FAIL, reason=" ".join(fails))
    if not_runs:
        return CheckResult(check="fit.model", status=CheckStatus.NOT_RUN, reason=" ".join(not_runs))
    notes: list[str] = []
    stamp: Stamp | None = None
    if in_training:
        stamp = Stamp.IN_SAMPLE
        start, end = card.training.start.isoformat(), card.training.end.isoformat()
        notes.append(
            f"Scored span overlaps model card {card.id} training period {start} to {end} "
            "(allowed by in_sample_ok)."
        )
    span_start, span_end = plan.valid_from.date(), plan.valid_to.date()
    if card.evaluated is not None and _overlaps(span_start, span_end, card.evaluated):
        ev_start, ev_end = card.evaluated.start.isoformat(), card.evaluated.end.isoformat()
        notes.append(
            f"Scored span overlaps model card {card.id} publisher evaluated period "
            f"{ev_start} to {ev_end}."
        )
    return CheckResult(
        check="fit.model", status=CheckStatus.PASS, reason=" ".join(notes), stamp=stamp
    )


def _licence_findings(
    plan: RunPlan, card: ModelCard | None, sources: Mapping[str, SourceCard], allowed: set[str]
) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    not_runs: list[str] = []
    if plan.model_card is not None:
        if card is None:
            not_runs.append(f"Model card {plan.model_card} was not found.")
        elif card.licence not in allowed:
            fails.append(f"Model card {card.id} licence {card.licence} is not allowed.")
    for source_id in plan.input_sources:
        src = sources.get(source_id)
        if src is None:
            not_runs.append(f"Source card {source_id} was not found.")
        else:
            if not isinstance(src, SourceCard):
                raise ValueError(f"source entry for {source_id!r} must be a SourceCard")
            if src.licence not in allowed:
                fails.append(f"Source card {src.id} licence {src.licence} is not allowed.")
    return fails, not_runs


def _record_additions(
    record: RunRecord,
    predictions: PredictionSet,
    card: ModelCard,
    m_fails: list[str],
    m_not_runs: list[str],
    lic_fails: list[str],
) -> None:
    plan = record.plan
    if card.weights.sha256 is None:
        m_not_runs.append(f"Model card {card.id} states no weights sha256.")
    elif record.weights_sha256 != card.weights.sha256:
        m_fails.append(
            f"Model card {card.id} weights sha256 {card.weights.sha256} "
            f"differs from record {record.weights_sha256}."
        )
    valids: list[datetime] = predictions.table.column("valid_at").to_pylist()
    if any(ts < plan.valid_from or ts > plan.valid_to for ts in valids):
        m_fails.append(
            f"Predictions for {card.id} fall outside planned span "
            f"{plan.valid_from.isoformat()} to {plan.valid_to.isoformat()}."
        )
    if "issued_at" in predictions.table.column_names and plan.lead_hours:
        max_lead = max(plan.lead_hours)
        max_delta = timedelta(hours=max_lead)
        issued: list[datetime] = predictions.table.column("issued_at").to_pylist()
        if any((val - iss) > max_delta for val, iss in zip(valids, issued, strict=True)):
            m_fails.append(f"Predictions for {card.id} exceed planned lead hour {max_lead}.")
    if record.weights_licence != card.licence:
        lic_fails.append(
            f"Model card {card.id} licence {card.licence} differs from record "
            f"weights licence {record.weights_licence}."
        )


def _evaluate_fit(
    contract: Contract,
    plan: RunPlan,
    cards: Mapping[str, ModelCard],
    sources: Mapping[str, SourceCard],
    licences_allowed: Collection[str],
    executed: tuple[RunRecord, PredictionSet] | None,
) -> tuple[CheckResult, CheckResult]:
    allowed = _validate_common(contract, cards, sources, licences_allowed)
    card = None if plan.model_card is None else cards.get(plan.model_card)
    if card is not None and not isinstance(card, ModelCard):
        raise ValueError(f"card entry for {plan.model_card!r} must be a ModelCard")
    lic_fails, lic_not_runs = _licence_findings(plan, card, sources, allowed)
    if plan.model_card is None:
        model_res = CheckResult(
            check="fit.model",
            status=CheckStatus.NOT_APPLICABLE,
            reason="Run plan uses no pretrained model card.",
        )
    elif card is None:
        model_res = CheckResult(
            check="fit.model",
            status=CheckStatus.NOT_RUN,
            reason=f"Model card {plan.model_card} was not found.",
        )
    else:
        m_fails, m_not_runs, in_training = _plan_model_findings(contract, plan, card)
        if executed is not None:
            _record_additions(executed[0], executed[1], card, m_fails, m_not_runs, lic_fails)
        model_res = _finalize_model(plan, card, m_fails, m_not_runs, in_training)
    if lic_fails:
        lic_res = CheckResult(
            check="fit.licence", status=CheckStatus.FAIL, reason=" ".join(lic_fails)
        )
    elif lic_not_runs:
        lic_res = CheckResult(
            check="fit.licence", status=CheckStatus.NOT_RUN, reason=" ".join(lic_not_runs)
        )
    else:
        lic_res = CheckResult(check="fit.licence", status=CheckStatus.PASS)
    return model_res, lic_res


def check_fit(
    contract: Contract,
    plan: RunPlan,
    cards: Mapping[str, ModelCard],
    sources: Mapping[str, SourceCard],
    licences_allowed: Collection[str],
) -> tuple[CheckResult, CheckResult]:
    """Check model fit and licences for a planned run."""
    if not isinstance(plan, RunPlan):
        raise ValueError("plan must be a RunPlan")
    return _evaluate_fit(contract, plan, cards, sources, licences_allowed, None)


def check_fit_record(
    contract: Contract,
    record: RunRecord,
    predictions: PredictionSet,
    cards: Mapping[str, ModelCard],
    sources: Mapping[str, SourceCard],
    licences_allowed: Collection[str],
) -> tuple[CheckResult, CheckResult]:
    """Check model fit and licences against an executed run record and predictions."""
    if not isinstance(record, RunRecord):
        raise ValueError("record must be a RunRecord")
    if not isinstance(predictions, PredictionSet):
        raise ValueError("predictions must be a PredictionSet")
    return _evaluate_fit(
        contract, record.plan, cards, sources, licences_allowed, (record, predictions)
    )
