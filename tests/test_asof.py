"""Tests for the as-of causality check (rule R3)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from prior_helper import example_prior_work

from honua_fire.asof import check_asof
from honua_fire.claims import CheckStatus
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
)
from honua_fire.predictions import PredictionSet, make_predictions
from honua_fire.run import RUN_SCHEMA, Fold, InputUse, RunPlan, RunRecord
from honua_fire.sources import Citation, SourceCard, load_source_cards

HEX_A = "a" * 64
HEX_B = "b" * 64


def _contract(mode: TimingMode = TimingMode.FORECAST) -> Contract:
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-asof",
        study_id="study-asof",
        question="Does candidate improve forecast error?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.RMSE, units="k"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=mode),
        split=Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=HEX_A, enrolment_digest=HEX_B),
        status=Status.EXPLORATORY,
    )


def _source(card_id: str, delay_hours: float | None = 5.25) -> SourceCard:
    cites = [
        Citation(
            field="licence",
            url="https://example.org/src",
            read_on=date(2026, 12, 14),
            read_by="tester",
            says="Open licence.",
        )
    ]
    if delay_hours is not None:
        cites.append(
            Citation(
                field="delay_hours",
                url="https://example.org/src",
                read_on=date(2026, 12, 14),
                read_by="tester",
                says="Delivery delay stated.",
            )
        )
    return SourceCard(
        id=card_id,
        name=f"Source {card_id}",
        publisher="Org",
        kind="forecast",
        licence="noaa-nodd",
        delay_hours=delay_hours,
        citations=tuple(cites),
        notes=(),
    )


def _preds(
    *, with_issued: bool = True, issued_times: list[datetime] | None = None
) -> PredictionSet:
    v1 = datetime(2024, 7, 2, 12, 0, tzinfo=UTC)
    v2 = datetime(2024, 7, 3, 12, 0, tzinfo=UTC)
    cols: dict[str, Any] = {
        "unit_id": ["raws:u1", "raws:u2"],
        "cluster_id": ["fire:1", "fire:2"],
        "arm": ["cand", "cand"],
        "valid_at": [v1, v2],
        "prediction": [1.0, 2.0],
    }
    if with_issued:
        cols["issued_at"] = issued_times or [
            datetime(2024, 7, 2, 0, 0, tzinfo=UTC),
            datetime(2024, 7, 3, 0, 0, tzinfo=UTC),
        ]
    return make_predictions(cols, units="k", synthetic=False, run_id="run-asof-1")


def _record(
    inputs: tuple[InputUse, ...],
    *,
    fitted: bool = False,
    folds: tuple[Fold, ...] | None = None,
) -> RunRecord:
    plan_sources = tuple(sorted({inp.source for inp in inputs})) or ("gfs",)
    plan = RunPlan(
        model_card=None,
        model_inputs=(),
        input_sources=plan_sources,
        variables=(),
        area=None,
        lead_hours=(),
        valid_from=datetime(2024, 7, 2, 0, 0, tzinfo=UTC),
        valid_to=datetime(2024, 7, 4, 0, 0, tzinfo=UTC),
    )
    use_folds = folds or (Fold(scored=("fire:1", "fire:2"), fitted_on=(), labels_until=None),)
    return RunRecord(
        schema_version=RUN_SCHEMA,
        run_id="run-asof-1",
        plan=plan,
        started_at=datetime(2024, 7, 4, 0, 0, tzinfo=UTC),
        finished_at=datetime(2024, 7, 4, 1, 0, tzinfo=UTC),
        code_version="0.3.0",
        code_digest=HEX_A,
        weights_sha256=None,
        weights_licence=None,
        fitted=fitted,
        label_version="labels-1" if fitted else None,
        folds=use_folds,
        inputs=inputs,
        seed=None,
        device="cpu",
        synthetic=False,
        cost=None,
    )


def test_hindcast_is_always_not_applicable() -> None:
    """R3: hindcast timing yields NOT_APPLICABLE regardless of inputs or missing issued_at."""
    ctr = _contract(TimingMode.HINDCAST)
    bad_preds = _preds(with_issued=False)
    late_input = InputUse(
        source="era5",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=datetime(2024, 7, 10, tzinfo=UTC),
        latest_offset_hours=24.0,
        digest=HEX_B,
    )
    res_late = check_asof(ctr, bad_preds, _record((late_input,)), {"era5": _source("era5", 120.0)})
    assert res_late.check == "time.asof"
    assert res_late.status == CheckStatus.NOT_APPLICABLE

    res_empty = check_asof(ctr, bad_preds, _record(()), {})
    assert res_empty.status == CheckStatus.NOT_APPLICABLE


def test_forecast_fail_conditions_1_to_3_and_exact_boundaries() -> None:
    """R3: forecast mode fails on each of conditions 1 to 3 and passes on exact zero/time bounds."""
    ctr = _contract(TimingMode.FORECAST)
    latest_issue = datetime(2024, 7, 3, 0, 0, tzinfo=UTC)
    preds = _preds(
        with_issued=True,
        issued_times=[datetime(2024, 7, 2, 0, 0, tzinfo=UTC), latest_issue],
    )
    sources = {"gfs": _source("gfs", delay_hours=5.25)}

    # Exact boundary: offset + delay == 0 AND data_to == latest_issued + offset -> PASS
    exact_data_to = latest_issue + timedelta(hours=-5.25)
    boundary_inp = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=exact_data_to,
        latest_offset_hours=-5.25,
        digest=HEX_B,
    )
    res_ok = check_asof(ctr, preds, _record((boundary_inp,)), sources)
    assert res_ok.check == "time.asof" and res_ok.status == CheckStatus.PASS

    # Condition 1: predictions missing issued_at -> FAIL
    res_no_iss = check_asof(ctr, _preds(with_issued=False), _record((boundary_inp,)), sources)
    assert res_no_iss.status == CheckStatus.FAIL
    assert "issued_at" in res_no_iss.reason

    # Condition 2: offset + delay > 0 alone -> FAIL naming source
    late_offset_inp = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=latest_issue + timedelta(hours=-5.24),
        latest_offset_hours=-5.24,
        digest=HEX_B,
    )
    res_delay = check_asof(ctr, preds, _record((late_offset_inp,)), sources)
    assert res_delay.status == CheckStatus.FAIL and "gfs" in res_delay.reason

    # Condition 3: data_to > latest_issued + latest_offset_hours alone -> FAIL naming source
    contradict_inp = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=exact_data_to + timedelta(seconds=1),
        latest_offset_hours=-5.25,
        digest=HEX_B,
    )
    res_contra = check_asof(ctr, preds, _record((contradict_inp,)), sources)
    assert res_contra.status == CheckStatus.FAIL and "gfs" in res_contra.reason


def test_forecast_all_four_not_run_cases_and_fail_before_not_run() -> None:
    """R3: check_asof reports NOT_RUN for all four gaps and puts FAIL before NOT_RUN."""
    ctr = _contract(TimingMode.FORECAST)
    latest_issue = datetime(2024, 7, 3, 0, 0, tzinfo=UTC)
    preds = _preds(
        with_issued=True,
        issued_times=[datetime(2024, 7, 2, 0, 0, tzinfo=UTC), latest_issue],
    )

    # 1. Record has no inputs
    r_no_inp = check_asof(ctr, preds, _record(()), {"gfs": _source("gfs", 5.25)})
    assert r_no_inp.status == CheckStatus.NOT_RUN

    # 2. Input has no latest_offset_hours
    no_off = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=datetime(2024, 7, 2, tzinfo=UTC),
        latest_offset_hours=None,
        digest=HEX_B,
    )
    r_no_off = check_asof(ctr, preds, _record((no_off,)), {"gfs": _source("gfs", 5.25)})
    assert r_no_off.status == CheckStatus.NOT_RUN and "gfs" in r_no_off.reason

    # 3. Input source has no source card
    valid_inp = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=latest_issue + timedelta(hours=-6.0),
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )
    r_no_card = check_asof(ctr, preds, _record((valid_inp,)), {})
    assert r_no_card.status == CheckStatus.NOT_RUN and "gfs" in r_no_card.reason

    # 4. Source card has no delay_hours
    r_no_delay = check_asof(ctr, preds, _record((valid_inp,)), {"gfs": _source("gfs", None)})
    assert r_no_delay.status == CheckStatus.NOT_RUN and "gfs" in r_no_delay.reason

    # FAIL before NOT_RUN: one source fails delay, another has no card -> FAIL naming failing source
    failing_inp = InputUse(
        source="hrrr",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=latest_issue + timedelta(hours=-1.0),
        latest_offset_hours=-1.0,
        digest=HEX_B,
    )
    r_fb = check_asof(
        ctr,
        preds,
        _record((failing_inp, valid_inp)),
        {"hrrr": _source("hrrr", 1.75)},
    )
    assert r_fb.status == CheckStatus.FAIL and "hrrr" in r_fb.reason

    # FAIL before NOT_RUN: missing issued_at + empty inputs -> FAIL
    r_fb2 = check_asof(ctr, _preds(with_issued=False), _record(()), {})
    assert r_fb2.status == CheckStatus.FAIL and "issued_at" in r_fb2.reason

    # FAIL before NOT_RUN: self-contradictory data_to beats missing source card on same input
    contra_missing = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=latest_issue + timedelta(hours=-5.0),
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )
    r_fb3 = check_asof(ctr, preds, _record((contra_missing,)), {})
    assert r_fb3.status == CheckStatus.FAIL and "gfs" in r_fb3.reason

    # Wrong argument types refused
    with pytest.raises(ValueError):
        check_asof("bad", preds, _record(()), {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_asof(ctr, "bad", _record(()), {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_asof(ctr, preds, "bad", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_asof(ctr, preds, _record(()), "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_asof(ctr, preds, _record((valid_inp,)), {"gfs": "bad"})  # type: ignore[dict-item]


def test_shipped_era5_card_fails_forecast_with_6_hour_old_data() -> None:
    """R3: shipped era5 card fails a forecast using ERA5 data only 6 hours older than issue."""
    ctr = _contract(TimingMode.FORECAST)
    sources = load_source_cards()
    issue_time = datetime(2024, 7, 3, 12, 0, tzinfo=UTC)
    preds = _preds(
        with_issued=True,
        issued_times=[datetime(2024, 7, 2, 12, 0, tzinfo=UTC), issue_time],
    )
    era5_inp = InputUse(
        source="era5",
        data_from=datetime(2024, 7, 1, 0, 0, tzinfo=UTC),
        data_to=issue_time + timedelta(hours=-6.0),
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )
    res = check_asof(ctr, preds, _record((era5_inp,)), sources)
    assert res.check == "time.asof"
    assert res.status == CheckStatus.FAIL
    assert "era5" in res.reason


def test_forecast_fold_labels_until_boundaries_not_run_and_precedence() -> None:
    """R3: check_asof enforces fold labels_until boundary, per-fold earliest issue, and NOT_RUN."""
    ctr = _contract(TimingMode.FORECAST)
    sources = {"gfs": _source("gfs", delay_hours=5.0)}
    issue_1 = datetime(2024, 7, 2, 0, 0, tzinfo=UTC)
    issue_2 = datetime(2024, 7, 5, 0, 0, tzinfo=UTC)
    # Deliberately put later issued_at first in fire:1 and earlier issued_at on fire:2's twin check
    preds = make_predictions(
        {
            "unit_id": ["raws:u1", "raws:u2", "raws:u3"],
            "cluster_id": ["fire:1", "fire:1", "fire:2"],
            "arm": ["cand", "cand", "cand"],
            "valid_at": [
                datetime(2024, 7, 3, 12, 0, tzinfo=UTC),
                datetime(2024, 7, 2, 12, 0, tzinfo=UTC),
                datetime(2024, 7, 5, 12, 0, tzinfo=UTC),
            ],
            "issued_at": [datetime(2024, 7, 3, 0, 0, tzinfo=UTC), issue_1, issue_2],
            "prediction": [1.0, 1.5, 2.0],
        },
        units="k",
        synthetic=False,
        run_id="run-asof-1",
    )
    ok_inp = InputUse(
        source="gfs",
        data_from=datetime(2024, 7, 1, tzinfo=UTC),
        data_to=issue_2 + timedelta(hours=-6.0),
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )

    # Boundary: labels_until == earliest issued_at of fold's scored clusters -> PASS
    fold_exact = Fold(scored=("fire:1", "fire:2"), fitted_on=("fire:train",), labels_until=issue_1)
    assert (
        check_asof(ctr, preds, _record((ok_inp,), fitted=True, folds=(fold_exact,)), sources).status
        == CheckStatus.PASS
    )

    # Boundary: one second later -> FAIL naming fold's scored clusters
    fold_late = Fold(
        scored=("fire:1", "fire:2"),
        fitted_on=("fire:train",),
        labels_until=issue_1 + timedelta(seconds=1),
    )
    res_late = check_asof(ctr, preds, _record((ok_inp,), fitted=True, folds=(fold_late,)), sources)
    assert res_late.status == CheckStatus.FAIL
    assert "fire:1" in res_late.reason and "fire:2" in res_late.reason

    # Two folds with different earliest forecasts: each compared with its own
    two_ok = (
        Fold(scored=("fire:1",), fitted_on=("fire:train",), labels_until=issue_1),
        Fold(
            scored=("fire:2",),
            fitted_on=("fire:train",),
            labels_until=issue_1 + timedelta(days=2),
        ),
    )
    assert (
        check_asof(ctr, preds, _record((ok_inp,), fitted=True, folds=two_ok), sources).status
        == CheckStatus.PASS
    )
    two_fail_second = (
        Fold(scored=("fire:1",), fitted_on=("fire:train",), labels_until=issue_1),
        Fold(
            scored=("fire:2",),
            fitted_on=("fire:train",),
            labels_until=issue_2 + timedelta(seconds=1),
        ),
    )
    res_second = check_asof(
        ctr, preds, _record((ok_inp,), fitted=True, folds=two_fail_second), sources
    )
    assert res_second.status == CheckStatus.FAIL
    assert "fire:2" in res_second.reason and "fire:1" not in res_second.reason

    # Added NOT_RUN 1: fold has fitted_on entries and no labels_until -> names fold clusters
    fold_missing_lu = Fold(
        scored=("fire:1", "fire:2"), fitted_on=("fire:train",), labels_until=None
    )
    res_nr1 = check_asof(
        ctr, preds, _record((ok_inp,), fitted=True, folds=(fold_missing_lu,)), sources
    )
    assert res_nr1.status == CheckStatus.NOT_RUN
    assert "fire:1" in res_nr1.reason and "fire:2" in res_nr1.reason

    # Added NOT_RUN 2: fold has labels_until and predictions hold no row of its scored clusters
    fold_unseen = Fold(scored=("fire:99",), fitted_on=("fire:train",), labels_until=issue_1)
    res_nr2 = check_asof(ctr, preds, _record((ok_inp,), fitted=True, folds=(fold_unseen,)), sources)
    assert res_nr2.status == CheckStatus.NOT_RUN
    assert "fire:99" in res_nr2.reason

    # FAIL before NOT_RUN: fold 0 late labels_until beats fold 1 missing labels_until + empty inputs
    fail_and_nr = (
        Fold(
            scored=("fire:1",),
            fitted_on=("fire:train",),
            labels_until=issue_1 + timedelta(seconds=1),
        ),
        Fold(scored=("fire:2",), fitted_on=("fire:train",), labels_until=None),
    )
    res_fb = check_asof(ctr, preds, _record((), fitted=True, folds=fail_and_nr), sources)
    assert res_fb.status == CheckStatus.FAIL and "fire:1" in res_fb.reason

    # Missing issued_at on fitted fold with labels_until fails cleanly without crashing
    res_no_iss = check_asof(
        ctr,
        _preds(with_issued=False),
        _record((ok_inp,), fitted=True, folds=(fold_exact,)),
        sources,
    )
    assert res_no_iss.status == CheckStatus.FAIL and "issued_at" in res_no_iss.reason

    # Multi-cluster fold where the second cluster (alphabetically) has the earlier issued_at
    preds_rev = make_predictions(
        {
            "unit_id": ["raws:u1", "raws:u2"],
            "cluster_id": ["fire:1", "fire:2"],
            "arm": ["cand", "cand"],
            "valid_at": [
                datetime(2024, 7, 5, 12, 0, tzinfo=UTC),
                datetime(2024, 7, 2, 12, 0, tzinfo=UTC),
            ],
            "issued_at": [issue_2, issue_1],
            "prediction": [1.0, 2.0],
        },
        units="k",
        synthetic=False,
        run_id="run-asof-1",
    )
    assert (
        check_asof(
            ctr, preds_rev, _record((ok_inp,), fitted=True, folds=(fold_late,)), sources
        ).status
        == CheckStatus.FAIL
    )

    # Hindcast stays NOT_APPLICABLE whatever the folds hold (late labels_until, missing, unseen)
    hindcast = _contract(TimingMode.HINDCAST)
    for folds_case in ((fold_late,), (fold_missing_lu,), (fold_unseen,)):
        res_h = check_asof(
            hindcast, preds, _record((ok_inp,), fitted=True, folds=folds_case), sources
        )
        assert res_h.status == CheckStatus.NOT_APPLICABLE

    # Unfitted run passes as before
    assert check_asof(ctr, preds, _record((ok_inp,), fitted=False), sources).status == (
        CheckStatus.PASS
    )


def test_forecast_rule_5_data_from_boundary_and_ordering() -> None:
    """R3: rule 5 fails if data_from exceeds earliest issued_at + offset and passes on equality."""
    ctr = _contract(TimingMode.FORECAST)
    earliest_issue = datetime(2024, 7, 2, 6, 0, tzinfo=UTC)
    latest_issue = datetime(2024, 7, 3, 6, 0, tzinfo=UTC)
    preds = _preds(with_issued=True, issued_times=[earliest_issue, latest_issue])
    sources = {"gfs": _source("gfs", delay_hours=5.25)}
    exact_needed = earliest_issue + timedelta(hours=-6.0)
    data_to_ok = latest_issue + timedelta(hours=-6.0)

    # Exact boundary: data_from == earliest_issued + latest_offset_hours -> PASS
    exact_inp = InputUse(
        source="gfs",
        data_from=exact_needed,
        data_to=data_to_ok,
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )
    assert check_asof(ctr, preds, _record((exact_inp,)), sources).status == CheckStatus.PASS

    # 1 microsecond later -> FAIL naming source
    late_start = InputUse(
        source="gfs",
        data_from=exact_needed + timedelta(microseconds=1),
        data_to=data_to_ok,
        latest_offset_hours=-6.0,
        digest=HEX_B,
    )
    res_late = check_asof(ctr, preds, _record((late_start,)), sources)
    assert res_late.check == "time.asof"
    assert res_late.status == CheckStatus.FAIL
    assert "gfs" in res_late.reason

    # Evaluated after rules 1 to 4 and listed with them in the reason
    fold_late = Fold(
        scored=("fire:1", "fire:2"),
        fitted_on=("fire:train",),
        labels_until=earliest_issue + timedelta(seconds=1),
    )
    res_both = check_asof(
        ctr, preds, _record((late_start,), fitted=True, folds=(fold_late,)), sources
    )
    assert res_both.status == CheckStatus.FAIL
    assert "fire:1" in res_both.reason and "gfs" in res_both.reason
    assert res_both.reason.index("fire:1") < res_both.reason.index("gfs")

    # Hindcast ignores rule 5 and stays NOT_APPLICABLE
    assert (
        check_asof(_contract(TimingMode.HINDCAST), preds, _record((late_start,)), sources).status
        == CheckStatus.NOT_APPLICABLE
    )
