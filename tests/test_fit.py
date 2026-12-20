"""Tests for model fit and licence checks (rule R2)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest
from prior_helper import example_prior_work

from honua_fire.claims import CheckStatus, Stamp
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
from honua_fire.fit import check_fit, check_fit_record
from honua_fire.modelcards import (
    CardInput,
    CardOutput,
    LeadRange,
    ModelCard,
    Period,
    Weights,
    load_model_cards,
)
from honua_fire.policy import Policy, default_policy
from honua_fire.predictions import PredictionSet, make_predictions
from honua_fire.run import RUN_SCHEMA, Area, Fold, InputUse, RunPlan, RunRecord
from honua_fire.sources import Citation, SourceCard, load_source_cards

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
DEFAULT_LEAD = LeadRange(min_hours=3, max_hours=15, step_hours=6)
DEFAULT_TRAIN = Period(start=date(2020, 1, 1), end=date(2022, 12, 31))
DEFAULT_EVAL = Period(start=date(2023, 1, 1), end=date(2023, 6, 30))


def _contract(*, in_sample_ok: bool = False) -> Contract:
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-fit",
        study_id="study-fit",
        question="Does candidate reduce error?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.RMSE, units="k"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=HEX_A, enrolment_digest=HEX_B),
        status=Status.EXPLORATORY,
        in_sample_ok=in_sample_ok,
    )


def _cite(field: str) -> Citation:
    return Citation(
        field=field,
        url="https://example.org/card",
        read_on=date(2026, 12, 14),
        read_by="tester",
        says=f"Documented {field}.",
    )


def _source(card_id: str, licence: str = "cc-by-4.0") -> SourceCard:
    return SourceCard(
        id=card_id,
        name=f"Source {card_id}",
        publisher="Org",
        kind="forecast",
        licence=licence,
        delay_hours=2.0,
        citations=(_cite("licence"), _cite("delay_hours")),
        notes=(),
    )


def _model_card(
    card_id: str = "demo_model",
    *,
    inputs: tuple[CardInput, ...] | None = None,
    out_vars: tuple[str, ...] = ("t2m", "u10m"),
    area: Area | None = None,
    lead: LeadRange | None = DEFAULT_LEAD,
    training: Period = DEFAULT_TRAIN,
    evaluated: Period | None = DEFAULT_EVAL,
    licence: str = "apache-2.0",
    weights_sha256: str | None = HEX_B,
) -> ModelCard:
    cites = [_cite("inputs"), _cite("outputs"), _cite("training"), _cite("licence")]
    if lead is not None:
        cites.append(_cite("lead"))
    if evaluated is not None:
        cites.append(_cite("evaluated"))
    if weights_sha256 is not None:
        cites.append(_cite("weights"))
    return ModelCard(
        id=card_id,
        name="Demo Model",
        publisher="Lab",
        version="v1",
        inputs=inputs or (CardInput(source="era5", variables=("t2m", "u10m")),),
        outputs=CardOutput(
            variables=out_vars,
            grid="demo grid",
            area=area or Area(west=-130.0, south=25.0, east=-70.0, north=50.0),
        ),
        lead=lead,
        training=training,
        evaluated=evaluated,
        licence=licence,
        weights=Weights(location="https://example.org/w", sha256=weights_sha256),
        citations=tuple(cites),
        notes=(),
    )


def _plan(**overrides: Any) -> RunPlan:
    base: dict[str, Any] = {
        "model_card": "demo_model",
        "model_inputs": ["era5"],
        "input_sources": ["era5"],
        "variables": ["t2m"],
        "area": {"west": -125.0, "south": 30.0, "east": -110.0, "north": 45.0},
        "lead_hours": [3, 9, 15],
        "valid_from": "2024-07-01T00:00:00Z",
        "valid_to": "2024-07-10T00:00:00Z",
    }
    base.update(overrides)
    return RunPlan.model_validate_json(json.dumps(base))


def _record(
    plan: RunPlan,
    *,
    weights_sha256: str | None = HEX_B,
    weights_licence: str | None = "apache-2.0",
) -> RunRecord:
    has_card = plan.model_card is not None
    return RunRecord(
        schema_version=RUN_SCHEMA,
        run_id="run-fit-1",
        plan=plan,
        started_at=datetime(2024, 7, 11, 0, 0, tzinfo=UTC),
        finished_at=datetime(2024, 7, 11, 1, 0, tzinfo=UTC),
        code_version="0.3.0",
        code_digest=HEX_A,
        weights_sha256=weights_sha256 if has_card else None,
        weights_licence=weights_licence if has_card else None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=("fire:1",), fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="era5",
                data_from=datetime(2024, 6, 20, tzinfo=UTC),
                data_to=datetime(2024, 6, 25, tzinfo=UTC),
                latest_offset_hours=-120.0,
                digest=HEX_C,
            ),
        ),
        seed=0,
        device="cpu",
        synthetic=False,
        cost=None,
    )


def _preds(valid_at: datetime, issued_at: datetime | None = None) -> PredictionSet:
    cols: dict[str, Any] = {
        "unit_id": ["raws:u1"],
        "cluster_id": ["fire:1"],
        "arm": ["cand"],
        "valid_at": [valid_at],
        "prediction": [1.5],
    }
    if issued_at is not None:
        cols["issued_at"] = [issued_at]
    return make_predictions(cols, units="k", synthetic=False, run_id="run-fit-1")


def test_fit_model_not_applicable_not_run_and_all_five_fail_conditions() -> None:
    """R2: fit.model handles NOT_APPLICABLE, unknown card, and fail conditions 1 to 5 boundaries."""
    ctr = _contract()
    card = _model_card()
    cards = {"demo_model": card}
    sources = {"era5": _source("era5"), "gfs": _source("gfs")}
    allowed = ("apache-2.0", "cc-by-4.0")

    # NOT_APPLICABLE when model_card is None
    plan_none = _plan(model_card=None, model_inputs=[], variables=[], area=None, lead_hours=[])
    m_na, l_na = check_fit(ctr, plan_none, cards, sources, allowed)
    assert m_na.check == "fit.model" and m_na.status == CheckStatus.NOT_APPLICABLE
    assert l_na.check == "fit.licence" and l_na.status == CheckStatus.PASS

    # NOT_RUN for unknown model card
    m_unk, l_unk = check_fit(ctr, _plan(model_card="unknown_model"), cards, sources, allowed)
    assert m_unk.status == CheckStatus.NOT_RUN and "unknown_model" in m_unk.reason
    assert l_unk.status == CheckStatus.NOT_RUN and "unknown_model" in l_unk.reason

    # Baseline PASS
    m_ok, l_ok = check_fit(ctr, _plan(), cards, sources, allowed)
    assert m_ok.status == CheckStatus.PASS and m_ok.stamp is None and m_ok.reason == ""
    assert l_ok.status == CheckStatus.PASS

    # FAIL 1: missing output variable
    m_var, _ = check_fit(ctr, _plan(variables=["t2m", "r2m"]), cards, sources, allowed)
    assert m_var.status == CheckStatus.FAIL and "r2m" in m_var.reason

    # FAIL 2: model_inputs mismatch (extra alone, missing alone, and swapped)
    m_inp, _ = check_fit(
        ctr, _plan(model_inputs=["gfs"], input_sources=["gfs"]), cards, sources, allowed
    )
    assert m_inp.status == CheckStatus.FAIL
    assert "gfs" in m_inp.reason and "era5" in m_inp.reason

    m_extra_only, _ = check_fit(
        ctr,
        _plan(model_inputs=["era5", "gfs"], input_sources=["era5", "gfs"]),
        cards,
        sources,
        allowed,
    )
    assert m_extra_only.status == CheckStatus.FAIL and "gfs" in m_extra_only.reason

    two_in_card = _model_card(
        inputs=(
            CardInput(source="era5", variables=("t2m",)),
            CardInput(source="gfs", variables=("t2m",)),
        )
    )
    m_miss_only, _ = check_fit(ctr, _plan(), {"demo_model": two_in_card}, sources, allowed)
    assert m_miss_only.status == CheckStatus.FAIL and "gfs" in m_miss_only.reason

    # FAIL 3: area exact equality passes; crossing each of four edges fails individually
    exact_area = {"west": -130.0, "south": 25.0, "east": -70.0, "north": 50.0}
    assert check_fit(ctr, _plan(area=exact_area), cards, sources, allowed)[0].status == (
        CheckStatus.PASS
    )
    for edge_patch in (
        {"west": -130.1},
        {"east": -69.9},
        {"south": 24.9},
        {"north": 50.1},
    ):
        bad_area = {**exact_area, **edge_patch}
        m_edge, _ = check_fit(ctr, _plan(area=bad_area), cards, sources, allowed)
        assert m_edge.status == CheckStatus.FAIL and "demo_model" in m_edge.reason

    # FAIL 4: lead hours with min_hours=3, max_hours=15, step_hours=6 (3 not a multiple of 6)
    assert check_fit(ctr, _plan(lead_hours=[3, 15]), cards, sources, allowed)[0].status == (
        CheckStatus.PASS
    )
    for bad_lead in (2, 16, 6):
        m_lead, _ = check_fit(ctr, _plan(lead_hours=[bad_lead]), cards, sources, allowed)
        assert m_lead.status == CheckStatus.FAIL and str(bad_lead) in m_lead.reason

    # FAIL 4 asymmetric remainder: min_hours=1, max_hours=7, step_hours=3 -> 4 passes, 3 fails
    asym_cards = {"demo_model": _model_card(lead=LeadRange(min_hours=1, max_hours=7, step_hours=3))}
    assert check_fit(ctr, _plan(lead_hours=[4]), asym_cards, sources, allowed)[0].status == (
        CheckStatus.PASS
    )
    m_asym_bad, _ = check_fit(ctr, _plan(lead_hours=[3]), asym_cards, sources, allowed)
    assert m_asym_bad.status == CheckStatus.FAIL and "3" in m_asym_bad.reason

    # FAIL 5: training period boundaries (2020-01-01 to 2022-12-31)
    # Ends day before start -> PASS; starts day after end -> PASS
    before_tr = _plan(valid_from="2019-12-20T00:00:00Z", valid_to="2019-12-31T23:59:59Z")
    after_tr = _plan(valid_from="2024-01-01T00:00:00Z", valid_to="2024-01-10T00:00:00Z")
    assert check_fit(ctr, before_tr, cards, sources, allowed)[0].status == CheckStatus.PASS
    assert check_fit(ctr, after_tr, cards, sources, allowed)[0].status == CheckStatus.PASS

    # Ends on first training day -> FAIL; starts on last training day -> FAIL
    hit_start = _plan(valid_from="2019-12-25T00:00:00Z", valid_to="2020-01-01T00:00:00Z")
    hit_end = _plan(valid_from="2022-12-31T00:00:00Z", valid_to="2023-01-05T00:00:00Z")
    for p_hit in (hit_start, hit_end):
        m_tr, _ = check_fit(ctr, p_hit, cards, sources, allowed)
        assert m_tr.status == CheckStatus.FAIL
        assert "2020-01-01" in m_tr.reason and "2022-12-31" in m_tr.reason


def test_fit_model_not_run_precedence_in_sample_evaluated_and_multi_fail() -> None:
    """R2: fit.model enforces FAIL before NOT_RUN, IN_SAMPLE stamp, evaluated note, and listing."""
    ctr = _contract(in_sample_ok=False)
    ctr_ins = _contract(in_sample_ok=True)
    sources = {"era5": _source("era5")}
    allowed = ("apache-2.0", "cc-by-4.0")

    # Card with no lead range: lead hours asked -> NOT_RUN; empty lead hours -> PASS
    no_lead_card = _model_card(lead=None)
    m_nr, _ = check_fit(ctr, _plan(lead_hours=[6]), {"demo_model": no_lead_card}, sources, allowed)
    assert m_nr.status == CheckStatus.NOT_RUN and "6" in m_nr.reason
    m_empty_lead, _ = check_fit(
        ctr, _plan(lead_hours=[]), {"demo_model": no_lead_card}, sources, allowed
    )
    assert m_empty_lead.status == CheckStatus.PASS

    # FAIL beats NOT_RUN (missing variable + card has no lead range with lead hours asked)
    m_fail_beats, _ = check_fit(
        ctr,
        _plan(variables=["r2m"], lead_hours=[6]),
        {"demo_model": no_lead_card},
        sources,
        allowed,
    )
    assert m_fail_beats.status == CheckStatus.FAIL and "r2m" in m_fail_beats.reason

    # IN_SAMPLE stamp under in_sample_ok=True, with both training ISO days
    card = _model_card()
    in_tr = _plan(valid_from="2022-06-01T00:00:00Z", valid_to="2022-06-10T00:00:00Z")
    m_ins, _ = check_fit(ctr_ins, in_tr, {"demo_model": card}, sources, allowed)
    assert m_ins.status == CheckStatus.PASS
    assert m_ins.stamp == Stamp.IN_SAMPLE
    assert "2020-01-01" in m_ins.reason and "2022-12-31" in m_ins.reason
    assert "2023-01-01" not in m_ins.reason

    # Note on publisher evaluated period only when span overlaps evaluated
    in_eval = _plan(valid_from="2023-06-30T00:00:00Z", valid_to="2023-07-05T00:00:00Z")
    m_eval, _ = check_fit(ctr, in_eval, {"demo_model": card}, sources, allowed)
    assert m_eval.status == CheckStatus.PASS and m_eval.stamp is None
    assert "2023-01-01" in m_eval.reason and "2023-06-30" in m_eval.reason
    assert "2020-01-01" not in m_eval.reason

    after_eval = _plan(valid_from="2023-07-01T00:00:00Z", valid_to="2023-07-05T00:00:00Z")
    m_no_eval, _ = check_fit(ctr, after_eval, {"demo_model": card}, sources, allowed)
    assert m_no_eval.status == CheckStatus.PASS and "2023-01-01" not in m_no_eval.reason

    # Multiple FAIL findings all appear in reason
    multi_plan = _plan(
        variables=["r2m"],
        lead_hours=[6],
        area={"west": -140.0, "south": 30.0, "east": -110.0, "north": 45.0},
    )
    m_multi, _ = check_fit(ctr, multi_plan, {"demo_model": card}, sources, allowed)
    assert m_multi.status == CheckStatus.FAIL
    assert "r2m" in m_multi.reason and "6" in m_multi.reason and "area" in m_multi.reason.lower()


def test_fit_licence_fail_not_run_precedence_and_exact_matching() -> None:
    """R2: fit.licence enforces exact licence names, FAIL before NOT_RUN, and card lookup."""
    ctr = _contract()
    card = _model_card(licence="apache-2.0")
    cards = {"demo_model": card}
    sources = {"era5": _source("era5", licence="cc-by-4.0")}

    # Disallowed model licence -> FAIL (exact case sensitivity tested with "Apache-2.0")
    _, l_mod = check_fit(ctr, _plan(), cards, sources, ("Apache-2.0", "cc-by-4.0"))
    assert l_mod.status == CheckStatus.FAIL
    assert "demo_model" in l_mod.reason and "apache-2.0" in l_mod.reason

    # Disallowed source licence -> FAIL
    _, l_src = check_fit(ctr, _plan(), cards, sources, ("apache-2.0",))
    assert l_src.status == CheckStatus.FAIL
    assert "era5" in l_src.reason and "cc-by-4.0" in l_src.reason

    # Missing source card -> NOT_RUN
    _, l_msrc = check_fit(ctr, _plan(), cards, {}, ("apache-2.0", "cc-by-4.0"))
    assert l_msrc.status == CheckStatus.NOT_RUN and "era5" in l_msrc.reason

    # Missing model card -> NOT_RUN
    _, l_mmod = check_fit(
        ctr, _plan(model_card="other"), cards, sources, ("apache-2.0", "cc-by-4.0")
    )
    assert l_mmod.status == CheckStatus.NOT_RUN and "other" in l_mmod.reason

    # FAIL before NOT_RUN (disallowed model licence + missing source card)
    _, l_fb1 = check_fit(ctr, _plan(), cards, {}, ("cc-by-4.0",))
    assert l_fb1.status == CheckStatus.FAIL and "apache-2.0" in l_fb1.reason

    # FAIL before NOT_RUN (missing model card + disallowed source licence)
    _, l_fb2 = check_fit(ctr, _plan(model_card="other"), cards, sources, ("apache-2.0",))
    assert l_fb2.status == CheckStatus.FAIL and "cc-by-4.0" in l_fb2.reason

    # Bare string for licences_allowed is refused
    with pytest.raises(ValueError):
        check_fit(ctr, _plan(), cards, sources, "apache-2.0")


def test_check_fit_record_added_conditions_and_boundaries() -> None:
    """R2: check_fit_record enforces weights hash, span, lead length, and weights licence match."""
    ctr = _contract()
    card = _model_card(weights_sha256=HEX_B)
    cards = {"demo_model": card}
    sources = {"era5": _source("era5")}
    allowed = ("apache-2.0", "cc-by-4.0", "mit")
    plan = _plan(
        lead_hours=[3, 9, 15],
        valid_from="2024-07-01T00:00:00Z",
        valid_to="2024-07-10T00:00:00Z",
    )
    ok_preds = _preds(
        datetime(2024, 7, 1, 15, 0, tzinfo=UTC),
        datetime(2024, 7, 1, 0, 0, tzinfo=UTC),
    )

    # Clean PASS with exact max lead (15h == max([3, 9, 15]))
    m_ok, l_ok = check_fit_record(ctr, _record(plan), ok_preds, cards, sources, allowed)
    assert m_ok.status == CheckStatus.PASS and l_ok.status == CheckStatus.PASS

    # Boundary valid_at == valid_from and valid_at == valid_to pass
    p_start = _preds(datetime(2024, 7, 1, 0, 0, tzinfo=UTC))
    p_end = _preds(datetime(2024, 7, 10, 0, 0, tzinfo=UTC))
    assert check_fit_record(ctr, _record(plan), p_start, cards, sources, allowed)[0].status == (
        CheckStatus.PASS
    )
    assert check_fit_record(ctr, _record(plan), p_end, cards, sources, allowed)[0].status == (
        CheckStatus.PASS
    )

    # 1. Weights hash differs -> FAIL
    m_sha, _ = check_fit_record(
        ctr, _record(plan, weights_sha256=HEX_C), ok_preds, cards, sources, allowed
    )
    assert m_sha.status == CheckStatus.FAIL and HEX_B in m_sha.reason and HEX_C in m_sha.reason

    # 2. Card states no weights hash -> NOT_RUN
    no_sha_cards = {"demo_model": _model_card(weights_sha256=None)}
    m_nosha, _ = check_fit_record(ctr, _record(plan), ok_preds, no_sha_cards, sources, allowed)
    assert m_nosha.status == CheckStatus.NOT_RUN and "demo_model" in m_nosha.reason

    # 3. Prediction valid_at before planned span and after planned span -> FAIL
    p_before = _preds(datetime(2024, 6, 30, 23, 59, 59, tzinfo=UTC))
    p_after = _preds(datetime(2024, 7, 10, 0, 0, 1, tzinfo=UTC))
    assert check_fit_record(ctr, _record(plan), p_before, cards, sources, allowed)[0].status == (
        CheckStatus.FAIL
    )
    assert check_fit_record(ctr, _record(plan), p_after, cards, sources, allowed)[0].status == (
        CheckStatus.FAIL
    )

    # 4. Lead longer than largest planned lead (15h + 1s > 15h) -> FAIL
    p_long_lead = _preds(
        datetime(2024, 7, 1, 15, 0, 1, tzinfo=UTC),
        datetime(2024, 7, 1, 0, 0, 0, tzinfo=UTC),
    )
    m_lead, _ = check_fit_record(ctr, _record(plan), p_long_lead, cards, sources, allowed)
    assert m_lead.status == CheckStatus.FAIL and "15" in m_lead.reason

    # 5. Record weights_licence differs from card licence (even though both allowed) -> FAIL
    _, l_diff = check_fit_record(
        ctr, _record(plan, weights_licence="mit"), ok_preds, cards, sources, allowed
    )
    assert l_diff.status == CheckStatus.FAIL
    assert "apache-2.0" in l_diff.reason and "mit" in l_diff.reason

    # FAIL beats NOT_RUN when card has no weights sha256 AND prediction is outside span
    m_fb_rec, _ = check_fit_record(ctr, _record(plan), p_before, no_sha_cards, sources, allowed)
    assert m_fb_rec.status == CheckStatus.FAIL

    # check_fit_record with model_card=None and unknown card, and empty lead_hours with issued_at
    plan_none = _plan(model_card=None, model_inputs=[], variables=[], area=None, lead_hours=[])
    assert check_fit_record(ctr, _record(plan_none), ok_preds, cards, sources, allowed)[
        0
    ].status == (CheckStatus.NOT_APPLICABLE)
    plan_unk = _plan(model_card="unknown_model")
    assert check_fit_record(ctr, _record(plan_unk), ok_preds, cards, sources, allowed)[
        0
    ].status == (CheckStatus.NOT_RUN)
    plan_no_leads = _plan(lead_hours=[])
    assert (
        check_fit_record(ctr, _record(plan_no_leads), p_long_lead, cards, sources, allowed)[
            0
        ].status
        == CheckStatus.PASS
    )

    # Wrong argument types refused in check_fit and check_fit_record
    for bad_call in (
        lambda: check_fit("bad", plan, cards, sources, allowed),  # type: ignore[arg-type]
        lambda: check_fit(ctr, "bad", cards, sources, allowed),  # type: ignore[arg-type]
        lambda: check_fit(ctr, plan, "bad", sources, allowed),  # type: ignore[arg-type]
        lambda: check_fit(ctr, plan, cards, "bad", allowed),  # type: ignore[arg-type]
        lambda: check_fit(ctr, plan, cards, sources, [123]),  # type: ignore[list-item]
        lambda: check_fit(ctr, plan, {"demo_model": "bad"}, sources, allowed),  # type: ignore[dict-item]
        lambda: check_fit(ctr, plan, cards, {"era5": "bad"}, allowed),  # type: ignore[dict-item]
        lambda: check_fit_record(ctr, "bad", ok_preds, cards, sources, allowed),  # type: ignore[arg-type]
        lambda: check_fit_record(ctr, _record(plan), "bad", cards, sources, allowed),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_shipped_cards_catch_the_two_real_project_mistakes() -> None:
    """R2: shipped cards refuse r2m from corrdiff_us_gefs_hrrr and gfs fed to fourcastnet3."""
    ctr = _contract()
    cards = load_model_cards()
    sources = load_source_cards()
    allowed = ("apache-2.0", "cc-by-4.0", "noaa-nodd", "nvidia-ai-foundation-models-community")

    # Mistake 1: r2m asked of corrdiff_us_gefs_hrrr
    plan_corrdiff = _plan(
        model_card="corrdiff_us_gefs_hrrr",
        model_inputs=["gefs"],
        input_sources=["gefs"],
        variables=["t2m", "r2m"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[],
        valid_from="2024-08-01T00:00:00Z",
        valid_to="2024-08-10T00:00:00Z",
    )
    m_cd, l_cd = check_fit(ctr, plan_corrdiff, cards, sources, allowed)
    assert m_cd.status == CheckStatus.FAIL
    assert "r2m" in m_cd.reason
    assert l_cd.status == CheckStatus.PASS

    # Mistake 2: gfs fed to fourcastnet3 (trained on era5)
    plan_fcn3 = _plan(
        model_card="fourcastnet3",
        model_inputs=["gfs"],
        input_sources=["gfs"],
        variables=["t2m", "u10m"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[6, 12],
        valid_from="2024-08-01T00:00:00Z",
        valid_to="2024-08-10T00:00:00Z",
    )
    m_fcn, l_fcn = check_fit(ctr, plan_fcn3, cards, sources, allowed)
    assert m_fcn.status == CheckStatus.FAIL
    assert "gfs" in m_fcn.reason and "era5" in m_fcn.reason
    assert l_fcn.status == CheckStatus.PASS


def test_aifs_single_1_1_training_years_and_lead_range() -> None:
    """R2: fit checks training years and lead range 6..240h for aifs_single_1_1."""
    ctr = _contract()
    cards = load_model_cards()
    sources = load_source_cards()
    allowed = ("cc-by-4.0",)

    plan_in_training = _plan(
        model_card="aifs_single_1_1",
        model_inputs=["era5"],
        input_sources=["era5"],
        variables=["t2m", "d2m", "tp06"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[6, 24],
        valid_from="2022-08-01T00:00:00Z",
        valid_to="2022-08-10T00:00:00Z",
    )
    m_in, l_in = check_fit(ctr, plan_in_training, cards, sources, allowed)
    assert m_in.status == CheckStatus.FAIL
    assert "1979-01-01" in m_in.reason and "2022-12-31" in m_in.reason
    assert l_in.status == CheckStatus.PASS

    plan_after_training = _plan(
        model_card="aifs_single_1_1",
        model_inputs=["era5"],
        input_sources=["era5"],
        variables=["t2m", "d2m", "tp06"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[6, 24, 240],
        valid_from="2023-08-01T00:00:00Z",
        valid_to="2023-08-10T00:00:00Z",
    )
    m_after, l_after = check_fit(ctr, plan_after_training, cards, sources, allowed)
    assert m_after.status == CheckStatus.PASS
    assert m_after.stamp is None
    assert m_after.reason == ""
    assert l_after.status == CheckStatus.PASS

    plan_lead_too_long = _plan(
        model_card="aifs_single_1_1",
        model_inputs=["era5"],
        input_sources=["era5"],
        variables=["t2m", "d2m", "tp06"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[246],
        valid_from="2023-08-01T00:00:00Z",
        valid_to="2023-08-10T00:00:00Z",
    )
    m_lead, l_lead = check_fit(ctr, plan_lead_too_long, cards, sources, allowed)
    assert m_lead.status == CheckStatus.FAIL
    assert "246" in m_lead.reason
    assert l_lead.status == CheckStatus.PASS


def test_aifs_single_1_1_weights_hash_in_check_fit_record() -> None:
    """R2: check_fit_record passes fit.model for AIFS card hash and fails for another hash."""
    ctr = _contract()
    cards = load_model_cards()
    sources = load_source_cards()
    allowed = ("cc-by-4.0",)
    card_sha = cards["aifs_single_1_1"].weights.sha256
    assert card_sha == "6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c"

    plan = _plan(
        model_card="aifs_single_1_1",
        model_inputs=["era5"],
        input_sources=["era5"],
        variables=["t2m", "d2m", "tp06"],
        area={"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0},
        lead_hours=[6, 24, 240],
        valid_from="2023-08-01T00:00:00Z",
        valid_to="2023-08-10T00:00:00Z",
    )
    preds = _preds(
        datetime(2023, 8, 2, 0, 0, tzinfo=UTC),
        datetime(2023, 8, 1, 0, 0, tzinfo=UTC),
    )

    rec_match = _record(plan, weights_sha256=card_sha, weights_licence="cc-by-4.0")
    m_match, l_match = check_fit_record(ctr, rec_match, preds, cards, sources, allowed)
    assert m_match.check == "fit.model"
    assert m_match.status == CheckStatus.PASS
    assert m_match.stamp is None
    assert m_match.reason == ""
    assert l_match.status == CheckStatus.PASS

    rec_other = _record(plan, weights_sha256=HEX_C, weights_licence="cc-by-4.0")
    m_other, l_other = check_fit_record(ctr, rec_other, preds, cards, sources, allowed)
    assert m_other.check == "fit.model"
    assert m_other.status == CheckStatus.FAIL
    assert card_sha in m_other.reason
    assert HEX_C in m_other.reason
    assert l_other.status == CheckStatus.PASS


def test_nifc_wfigs_licence_fails_default_policy_and_passes_when_named() -> None:
    """R11: nifc_wfigs fails fit.licence under default policy and passes when named."""
    ctr = _contract()
    cards = load_model_cards()
    sources = load_source_cards()
    plan = _plan(
        model_card=None,
        model_inputs=[],
        input_sources=["nifc_wfigs"],
        variables=[],
        area=None,
        lead_hours=[],
        valid_from="2024-08-01T00:00:00Z",
        valid_to="2024-08-10T00:00:00Z",
    )
    m_default, l_default = check_fit(ctr, plan, cards, sources, default_policy().licences_allowed)
    assert m_default.status == CheckStatus.NOT_APPLICABLE
    assert l_default.check == "fit.licence"
    assert l_default.status == CheckStatus.FAIL
    assert "nifc_wfigs" in l_default.reason
    assert "public-no-licence-stated" in l_default.reason

    explicit_policy = Policy(
        licences_allowed=("public-no-licence-stated",),
        network_hosts=(),
        spend_cap_usd=0.0,
    )
    m_allowed, l_allowed = check_fit(ctr, plan, cards, sources, explicit_policy.licences_allowed)
    assert m_allowed.status == CheckStatus.NOT_APPLICABLE
    assert l_allowed.check == "fit.licence"
    assert l_allowed.status == CheckStatus.PASS


def test_gem15_card_is_static_cc_by_and_allowed_by_default_policy() -> None:
    """R11: gem15 loads as static cc-by-4.0 and passes fit.licence under default policy."""
    ctr = _contract()
    cards = load_model_cards()
    sources = load_source_cards()
    card = sources["gem15"]
    assert card.kind == "static"
    assert card.licence == "cc-by-4.0"
    assert card.delay_hours is None
    allowed = default_policy().licences_allowed
    assert card.licence in allowed
    plan = _plan(
        model_card=None,
        model_inputs=[],
        input_sources=["gem15"],
        variables=[],
        area=None,
        lead_hours=[],
        valid_from="2024-08-01T00:00:00Z",
        valid_to="2024-08-10T00:00:00Z",
    )
    m_res, l_res = check_fit(ctr, plan, cards, sources, allowed)
    assert m_res.status == CheckStatus.NOT_APPLICABLE
    assert l_res.check == "fit.licence"
    assert l_res.status == CheckStatus.PASS
