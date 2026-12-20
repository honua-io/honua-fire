"""Tests for the verdict table, stamps, claim builder, and wording rules (rule R6)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from prior_helper import example_prior_work

from honua_fire.claims import (
    CLAIM_SCHEMA,
    REQUIRED_CHECKS,
    CheckResult,
    CheckStatus,
    Claim,
    Exposure,
    Stamp,
    Verdict,
    build_claim,
    decide,
    format_number,
)
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Exemption,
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
    cluster_digest,
)
from honua_fire.predictions import make_predictions, make_truth
from honua_fire.stats import Comparison, Interval, compare

DIGEST_A = "a" * 64


def _make_contract(
    *,
    rule: Rule = Rule.DIRECTIONAL,
    bar: float = 0.1,
    timing: TimingMode = TimingMode.FORECAST,
    status: Status = Status.CONFIRMATORY,
    exempt: tuple[Exemption, ...] = (),
    synthetic: bool = False,
    min_clusters: int = 6,
    undefined_allowed: int = 0,
    null_shape: Shape = Shape.NORMAL,
) -> Contract:
    decision = (
        Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar)
        if rule == Rule.DIRECTIONAL
        else Decision(rule=Rule.EQUIVALENCE, equivalence_margin=bar)
    )
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=None if synthetic else example_prior_work(),
        contract_id="ctr-r6",
        study_id="study-r6",
        question="Does candidate improve moisture error?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand_arm", baseline="base_arm"),
        metric=MetricSpec(name=Metric.RMSE, units="pct_moisture"),
        decision=decision,
        inference=Inference(
            alpha=0.05,
            family_size=1,
            min_clusters=min_clusters,
            undefined_clusters_allowed=undefined_allowed,
            null_shape=null_shape,
        ),
        timing=Timing(mode=timing),
        split=Split(
            kind=SplitKind.HOLDOUT, scored_clusters_digest=DIGEST_A, enrolment_digest=DIGEST_A
        ),
        exempt=exempt,
        status=status,
        synthetic=synthetic,
    )


def _all_pass(**overrides: CheckResult) -> list[CheckResult]:
    out = [CheckResult(check=name, status=CheckStatus.PASS) for name in REQUIRED_CHECKS]
    by_name = {c.check: c for c in out}
    by_name.update(overrides)
    return list(by_name.values())


def _make_comparison(
    contract: Contract,
    *,
    low: float | None = 0.2,
    high: float | None = 0.4,
    effect: float | None = 0.3,
    n_clusters: int = 8,
    undefined: tuple[str, ...] = (),
    synthetic: bool = False,
) -> Comparison:
    interval = (
        None
        if low is None or high is None
        else Interval(low=low, high=high, level=contract.level, method="paired_t")
    )
    return Comparison(
        contract_digest=contract.digest(),
        metric=contract.metric.name,
        units=contract.metric.units,
        candidate=contract.arms.candidate,
        baseline=contract.arms.baseline,
        clusters=(),
        undefined_clusters=undefined,
        n_clusters=n_clusters,
        effect=effect,
        interval=interval,
        wins=6,
        losses=2,
        ties=0,
        worst_cluster="fire:1",
        worst_difference=-0.05,
        leave_one_out_low=0.25,
        leave_one_out_high=0.35,
        sign_flip_p=0.03125,
        sign_flip_exact=True,
        synthetic=synthetic,
    )


def test_verdict_table_all_rows_and_boundaries() -> None:
    """R6: decide implements every row of SPEC section 5 with strict boundary inequalities."""
    c_dir = _make_contract(rule=Rule.DIRECTIONAL, bar=0.1)
    c_eq = _make_contract(rule=Rule.EQUIVALENCE, bar=0.1)

    # Row 1: FAIL check, even when exempted
    c_exempt = _make_contract(
        status=Status.EXPLORATORY,
        exempt=(Exemption(check="split.label_canary", reason="unfitted"),),
    )
    checks_fail = _all_pass(
        **{
            "split.label_canary": CheckResult(
                check="split.label_canary", status=CheckStatus.FAIL, reason="canary leaked"
            ),
            "fit.model": CheckResult(
                check="fit.model", status=CheckStatus.FAIL, reason="missing humidity"
            ),
        }
    )
    v, reasons = decide(c_exempt, checks_fail, _make_comparison(c_exempt))
    assert v == Verdict.INVALID_EVALUATION
    assert any("fit.model" in r for r in reasons)
    assert any("split.label_canary" in r for r in reasons)

    # Row 2: FORECAST_NO_TRUTH
    v, _ = decide(c_dir, _all_pass(), None, truth_available=False)
    assert v == Verdict.FORECAST_NO_TRUTH

    # Row 3: INSUFFICIENT_EVIDENCE (absent check, NOT_RUN, low clusters, undefined, no interval)
    missing_checks = [c for c in _all_pass() if c.check != "inputs.present"]
    v, reasons = decide(
        c_dir,
        missing_checks,
        _make_comparison(c_dir, n_clusters=4, undefined=("fire:u",), low=None, high=None),
    )
    assert v == Verdict.INSUFFICIENT_EVIDENCE
    assert any("inputs.present" in r for r in reasons)
    assert any("4" in r for r in reasons)
    assert any("undefined" in r.lower() for r in reasons)
    assert any("interval" in r.lower() for r in reasons)

    # NOT_APPLICABLE and exempted absent check do NOT trigger INSUFFICIENT_EVIDENCE
    checks_na = [
        c
        for c in _all_pass(
            **{
                "time.asof": CheckResult(
                    check="time.asof", status=CheckStatus.NOT_APPLICABLE, reason="hindcast"
                )
            }
        )
        if c.check != "split.label_canary"
    ]
    v, _ = decide(c_exempt, checks_na, _make_comparison(c_exempt, low=0.2, high=0.4))
    assert v == Verdict.SUPERIOR

    # Row 4: PRACTICALLY_EQUIVALENT and exact boundaries
    v, _ = decide(c_eq, _all_pass(), _make_comparison(c_eq, low=-0.09, high=0.09, effect=0.0))
    assert v == Verdict.PRACTICALLY_EQUIVALENT
    v, _ = decide(c_eq, _all_pass(), _make_comparison(c_eq, low=-0.1, high=0.05, effect=-0.02))
    assert v == Verdict.INCONCLUSIVE  # boundary low == -bar is NOT inside
    v, _ = decide(c_eq, _all_pass(), _make_comparison(c_eq, low=-0.05, high=0.1, effect=0.02))
    assert v == Verdict.INCONCLUSIVE  # boundary high == +bar is NOT inside
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=-0.05, high=0.05, effect=0.0))
    assert v == Verdict.INCONCLUSIVE  # directional rule never gives PRACTICALLY_EQUIVALENT

    # Row 5: SUPERIOR, INFERIOR, and exact boundaries
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=0.1001, high=0.3, effect=0.2))
    assert v == Verdict.SUPERIOR
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=0.1, high=0.3, effect=0.2))
    assert v == Verdict.INCONCLUSIVE  # boundary low == bar
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=-0.3, high=-0.1001, effect=-0.2))
    assert v == Verdict.INFERIOR
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=-0.3, high=-0.1, effect=-0.2))
    assert v == Verdict.INCONCLUSIVE  # boundary high == -bar

    # Row 6: INCONCLUSIVE (crossing zero or straddling bar)
    v, _ = decide(c_dir, _all_pass(), _make_comparison(c_dir, low=-0.05, high=0.25, effect=0.1))
    assert v == Verdict.INCONCLUSIVE


def test_verdict_row_precedence_order() -> None:
    """R6: earlier verdict rows take precedence over later ones."""
    c_dir = _make_contract()
    fail_checks = _all_pass(
        **{"fit.model": CheckResult(check="fit.model", status=CheckStatus.FAIL, reason="bad card")}
    )
    # Row 1 beats Row 2
    v, _ = decide(c_dir, fail_checks, None, truth_available=False)
    assert v == Verdict.INVALID_EVALUATION

    # Row 2 beats Row 3 (missing check + truth_available=False -> FORECAST_NO_TRUTH)
    v, _ = decide(c_dir, [], None, truth_available=False)
    assert v == Verdict.FORECAST_NO_TRUTH

    # Row 3 beats Row 5 (superior interval with NOT_RUN check -> INSUFFICIENT_EVIDENCE)
    not_run = _all_pass(
        **{
            "inputs.present": CheckResult(
                check="inputs.present", status=CheckStatus.NOT_RUN, reason="skipped"
            )
        }
    )
    v, _ = decide(c_dir, not_run, _make_comparison(c_dir, low=0.5, high=0.9, effect=0.7))
    assert v == Verdict.INSUFFICIENT_EVIDENCE


def test_decide_build_claim_and_check_result_refusals() -> None:
    """R6: invalid checks, duplicate checks, mismatched contracts, and bad flags are refused."""
    with pytest.raises(ValueError):
        CheckResult(check="not.a.real.check", status=CheckStatus.PASS)
    for status in (CheckStatus.FAIL, CheckStatus.NOT_RUN, CheckStatus.NOT_APPLICABLE):
        with pytest.raises(ValueError):
            CheckResult(check="fit.model", status=status, reason="  ")

    c_forecast = _make_contract(timing=TimingMode.FORECAST)
    c_hindcast = _make_contract(timing=TimingMode.HINDCAST)
    comp = _make_comparison(c_forecast)
    exp = Exposure(declared_before_look=True)

    # Duplicate check
    with pytest.raises(ValueError):
        decide(
            c_forecast,
            _all_pass() + [CheckResult(check="fit.model", status=CheckStatus.PASS)],
            comp,
        )
    # truth_available=True with comparison=None
    with pytest.raises(ValueError):
        decide(c_forecast, _all_pass(), None, truth_available=True)
    # truth_available=False with comparison given
    with pytest.raises(ValueError):
        decide(c_forecast, _all_pass(), comp, truth_available=False)
    # truth_available=False under hindcast
    with pytest.raises(ValueError):
        decide(c_hindcast, _all_pass(), None, truth_available=False)
    # Mismatched contract_digest
    with pytest.raises(ValueError):
        decide(c_hindcast, _all_pass(), comp, truth_available=True)
    # Empty run_id in build_claim
    with pytest.raises(ValueError):
        build_claim(c_forecast, _all_pass(), comp, exp, run_id="   ")


def test_stamps_order_conditions_and_does_not_show() -> None:
    """R6: stamps follow the exact order and each exploratory trigger is recorded in reasons."""
    # Pure CONFIRMATORY claim
    c_conf = _make_contract(status=Status.CONFIRMATORY, timing=TimingMode.FORECAST, synthetic=False)
    claim_conf = build_claim(
        c_conf,
        _all_pass(),
        _make_comparison(c_conf, low=0.2, high=0.4, effect=0.3),
        Exposure(declared_before_look=True, clusters_seen_before=()),
        run_id="run-conf",
    )
    assert claim_conf.schema_version == CLAIM_SCHEMA
    assert claim_conf.stamps == (Stamp.CONFIRMATORY,)
    assert len(claim_conf.does_not_show) >= 1

    # All 5 non-CONFIRMATORY stamps in exact order
    c_all = _make_contract(
        status=Status.EXPLORATORY,
        timing=TimingMode.HINDCAST,
        synthetic=False,
        exempt=(Exemption(check="split.label_canary", reason="unfitted"),),
    )
    checks_in_sample = _all_pass(
        **{
            "fit.model": CheckResult(
                check="fit.model", status=CheckStatus.PASS, stamp=Stamp.IN_SAMPLE
            )
        }
    )
    claim_all = build_claim(
        c_all,
        checks_in_sample,
        _make_comparison(c_all, low=0.2, high=0.4, effect=0.3, synthetic=True),
        Exposure(declared_before_look=False, clusters_seen_before=("fire:prior",)),
        run_id="run-all",
    )
    assert claim_all.stamps == (
        Stamp.EXPLORATORY,
        Stamp.SYNTHETIC,
        Stamp.HINDCAST,
        Stamp.IN_SAMPLE,
        Stamp.NO_LEAK_TEST,
    )
    assert any("exploratory" in r.lower() for r in claim_all.reasons)
    assert any("declared before" in r.lower() for r in claim_all.reasons)
    assert any("fire:prior" in r for r in claim_all.reasons)
    assert any("split.label_canary" in r for r in claim_all.reasons)
    for stamp in claim_all.stamps:
        assert any(stamp.value in entry for entry in claim_all.does_not_show)


def test_refused_verdicts_null_numeric_results_and_wording_properties() -> None:
    """R6: refused verdicts drop numbers while all eight wording properties hold across verdicts."""
    c_dir = _make_contract(status=Status.CONFIRMATORY, synthetic=True)
    exp = Exposure(declared_before_look=True)
    comp = _make_comparison(
        c_dir, low=0.2345, high=0.4567, effect=0.3456, n_clusters=8, undefined=("fire:u",)
    )

    # Refused verdicts (rows 1 to 3) carry no effect, interval, wins/losses/ties, or worst cluster
    refused_cases = [
        (
            Verdict.INVALID_EVALUATION,
            _all_pass(
                **{
                    "fit.model": CheckResult(
                        check="fit.model", status=CheckStatus.FAIL, reason="bad"
                    )
                }
            ),
            comp,
            True,
        ),
        (Verdict.FORECAST_NO_TRUTH, _all_pass(), None, False),
        (
            Verdict.INSUFFICIENT_EVIDENCE,
            _all_pass(
                **{
                    "inputs.present": CheckResult(
                        check="inputs.present", status=CheckStatus.NOT_RUN, reason="missing"
                    )
                }
            ),
            comp,
            True,
        ),
    ]
    for expected_verdict, checks, case_comp, truth_avail in refused_cases:
        claim = build_claim(
            c_dir, checks, case_comp, exp, run_id="run-ref", truth_available=truth_avail
        )
        assert claim.verdict == expected_verdict
        assert claim.effect is None
        assert claim.interval_low is None
        assert claim.interval_high is None
        assert claim.wins is None and claim.losses is None and claim.ties is None
        assert claim.worst_cluster is None and claim.worst_difference is None
        if case_comp is not None:
            assert claim.n_clusters == 8
            assert claim.undefined_clusters == ("fire:u",)
        else:
            assert claim.n_clusters is None
            assert claim.undefined_clusters == ()
        # Wording properties 1, 2, 4, 6, 7, 8
        assert claim.wording.startswith(f"{expected_verdict.value}:")
        assert "cand_arm" in claim.wording and "base_arm" in claim.wording
        assert "rmse" in claim.wording and "pct_moisture" in claim.wording
        for stamp in claim.stamps:
            assert stamp.value in claim.wording
        for reason in claim.reasons:
            assert reason in claim.wording
        for forbidden_num in (format_number(0.3456), format_number(0.2345), format_number(0.4567)):
            assert forbidden_num not in claim.wording
        assert "demonstration on synthetic data" in claim.wording
        assert claim.wording.endswith(f"[contract {c_dir.digest()[:12]} | run run-ref]")

    # Non-refused INCONCLUSIVE checks wording properties 1, 2, 3, 5, 6, 7, 8
    inc_comp = _make_comparison(c_dir, low=-0.05, high=0.15, effect=0.05, n_clusters=8)
    claim_inc_1 = build_claim(c_dir, _all_pass(), inc_comp, exp, run_id="run-inc")
    claim_inc_2 = build_claim(c_dir, _all_pass(), inc_comp, exp, run_id="run-inc")
    assert claim_inc_1.verdict == Verdict.INCONCLUSIVE
    assert claim_inc_1.wording == claim_inc_2.wording
    assert claim_inc_1.wording.startswith("INCONCLUSIVE:")
    assert format_number(0.05) in claim_inc_1.wording
    assert format_number(-0.05) in claim_inc_1.wording
    assert format_number(0.15) in claim_inc_1.wording
    assert f"{100 * c_dir.level:.4g}%" in claim_inc_1.wording
    assert "8 clusters" in claim_inc_1.wording
    assert "This does not show that the two are equivalent." in claim_inc_1.wording
    assert "demonstration on synthetic data" in claim_inc_1.wording
    assert claim_inc_1.wording.endswith(f"[contract {c_dir.digest()[:12]} | run run-inc]")

    # Check wording properties for PRACTICALLY_EQUIVALENT, SUPERIOR, and INFERIOR too
    c_eq = _make_contract(rule=Rule.EQUIVALENCE, bar=0.1, status=Status.CONFIRMATORY)
    for contract, low, high, eff, expected_v in (
        (c_eq, -0.04, 0.04, 0.0, Verdict.PRACTICALLY_EQUIVALENT),
        (c_dir, 0.2, 0.4, 0.3, Verdict.SUPERIOR),
        (c_dir, -0.4, -0.2, -0.3, Verdict.INFERIOR),
    ):
        cl = build_claim(
            contract,
            _all_pass(),
            _make_comparison(contract, low=low, high=high, effect=eff, n_clusters=8),
            exp,
            run_id="run-v",
        )
        assert cl.verdict == expected_v
        assert cl.wording.startswith(f"{expected_v.value}:")
        assert format_number(eff) in cl.wording
        assert format_number(low) in cl.wording
        assert format_number(high) in cl.wording
        assert f"{100 * contract.level:.4g}%" in cl.wording
        assert "8 clusters" in cl.wording
        assert cl.wording.endswith(f"[contract {contract.digest()[:12]} | run run-v]")

    # format_number checks
    assert format_number(0.12345) == "+0.1235"
    assert format_number(-0.005) == "-0.005"
    with pytest.raises(ValueError):
        format_number(float("nan"))


def test_decide_min_clusters_exact_boundary() -> None:
    """R6: decide accepts n_clusters equal to min_clusters and refuses one fewer."""
    contract = _make_contract(min_clusters=6, bar=0.1)
    v_exact, _ = decide(
        contract,
        _all_pass(),
        _make_comparison(contract, low=0.2, high=0.4, effect=0.3, n_clusters=6),
    )
    assert v_exact == Verdict.SUPERIOR

    v_below, reasons = decide(
        contract,
        _all_pass(),
        _make_comparison(contract, low=0.2, high=0.4, effect=0.3, n_clusters=5),
    )
    assert v_below == Verdict.INSUFFICIENT_EVIDENCE
    assert any("5" in r and "6" in r for r in reasons)

    # Defined below floor, defined + undefined >= floor, undefined within allowance -> floor only
    c_undef = _make_contract(min_clusters=6, undefined_allowed=2, bar=0.1)
    comp_undef = _make_comparison(
        c_undef, low=0.2, high=0.4, effect=0.3, n_clusters=5, undefined=("fire:u1", "fire:u2")
    )
    v_u, r_u = decide(c_undef, _all_pass(), comp_undef)
    assert v_u == Verdict.INSUFFICIENT_EVIDENCE
    assert len(r_u) == 1
    assert "5" in r_u[0] and "6" in r_u[0]
    assert "undefined" not in r_u[0].lower()


def test_decide_refuses_non_bool_truth_available() -> None:
    """R6: decide refuses truth_available passed as text or integer values."""
    contract = _make_contract()
    comp = _make_comparison(contract)
    for bad_flag in ("true", "false", 1, 0):
        with pytest.raises(ValueError):
            decide(contract, _all_pass(), comp, truth_available=bad_flag)  # type: ignore[arg-type]


def test_claim_checks_ordered_by_required_checks() -> None:
    """R6: Claim.checks stores results in REQUIRED_CHECKS order for full and partial subsets."""
    contract = _make_contract()
    comp = _make_comparison(contract)
    exp = Exposure(declared_before_look=True)

    reversed_all = list(reversed(_all_pass()))
    assert tuple(c.check for c in reversed_all) != REQUIRED_CHECKS
    claim_full = build_claim(contract, reversed_all, comp, exp, run_id="run-ord-1")
    assert tuple(c.check for c in claim_full.checks) == REQUIRED_CHECKS

    partial_shuffled = [
        CheckResult(check="ledger.recorded", status=CheckStatus.PASS),
        CheckResult(check="time.asof", status=CheckStatus.PASS),
        CheckResult(check="fit.model", status=CheckStatus.PASS),
    ]
    claim_partial = build_claim(contract, partial_shuffled, comp, exp, run_id="run-ord-2")
    assert tuple(c.check for c in claim_partial.checks) == (
        "fit.model",
        "time.asof",
        "ledger.recorded",
    )


def test_build_claim_synthetic_parameter_stamps_without_truth_and_preserves_default() -> None:
    """R6: build_claim stamps SYNTHETIC when synthetic=True without truth and refuses non-bool."""
    contract = _make_contract(timing=TimingMode.FORECAST, status=Status.CONFIRMATORY)
    exp = Exposure(declared_before_look=True)
    checks = _all_pass()

    claim_default = build_claim(contract, checks, None, exp, run_id="run-s1", truth_available=False)
    claim_false = build_claim(
        contract, checks, None, exp, run_id="run-s1", truth_available=False, synthetic=False
    )
    assert claim_default.model_dump(mode="json") == claim_false.model_dump(mode="json")
    assert Stamp.SYNTHETIC not in claim_default.stamps

    claim_syn = build_claim(
        contract, checks, None, exp, run_id="run-s1", truth_available=False, synthetic=True
    )
    assert claim_syn.verdict == Verdict.FORECAST_NO_TRUTH
    assert claim_syn.stamps == (Stamp.CONFIRMATORY, Stamp.SYNTHETIC)
    assert "demonstration on synthetic data" in claim_syn.wording
    assert any("SYNTHETIC" in entry for entry in claim_syn.does_not_show)

    for bad in (1, 0, "true", "false", None):
        with pytest.raises(ValueError):
            build_claim(
                contract,
                checks,
                None,
                exp,
                run_id="run-s1",
                truth_available=False,
                synthetic=bad,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("new_check", ("time.per_unit", "population.complete"))
def test_stage5d_missing_or_failed_new_required_checks(new_check: str) -> None:
    """R6: omitting or failing time.per_unit or population.complete yields expected verdicts."""
    contract = _make_contract(status=Status.CONFIRMATORY)
    comp = _make_comparison(contract)
    exp = Exposure(declared_before_look=True)

    # Missing the check -> INSUFFICIENT_EVIDENCE naming the check
    without_one = [c for c in _all_pass() if c.check != new_check]
    claim_missing = build_claim(contract, without_one, comp, exp, run_id="run-5d-miss")
    assert claim_missing.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert any(new_check in r for r in claim_missing.reasons)
    assert claim_missing.effect is None and claim_missing.interval_low is None

    # Failing the check -> INVALID_EVALUATION naming the check
    failed_one = _all_pass(
        **{
            new_check: CheckResult(
                check=new_check, status=CheckStatus.FAIL, reason=f"{new_check} failed in test"
            )
        }
    )
    claim_failed = build_claim(contract, failed_one, comp, exp, run_id="run-5d-fail")
    assert claim_failed.verdict == Verdict.INVALID_EVALUATION
    assert any(new_check in r for r in claim_failed.reasons)
    assert claim_failed.effect is None and claim_failed.interval_low is None


def test_stage5e_missing_or_failed_design_check() -> None:
    """R6: omitting design.error_rate gives INSUFFICIENT_EVIDENCE and failing gives INVALID."""
    contract = _make_contract(status=Status.CONFIRMATORY)
    comp = _make_comparison(contract)
    exp = Exposure(declared_before_look=True)

    without_design = [c for c in _all_pass() if c.check != "design.error_rate"]
    claim_missing = build_claim(contract, without_design, comp, exp, run_id="run-5e-miss")
    assert claim_missing.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert any("design.error_rate" in r for r in claim_missing.reasons)
    assert claim_missing.effect is None and claim_missing.interval_low is None

    failed_design = _all_pass(
        **{
            "design.error_rate": CheckResult(
                check="design.error_rate",
                status=CheckStatus.FAIL,
                reason="design failed",
            )
        }
    )
    claim_failed = build_claim(contract, failed_design, comp, exp, run_id="run-5e-fail")
    assert claim_failed.verdict == Verdict.INVALID_EVALUATION
    assert any("design.error_rate" in r for r in claim_failed.reasons)
    assert claim_failed.effect is None and claim_failed.interval_low is None


@pytest.mark.parametrize(
    ("rule", "bar", "equal_diff", "tweaked_first", "expected_after"),
    [
        (Rule.DIRECTIONAL, 0.1, 0.5, 0.55, Verdict.SUPERIOR),
        (Rule.DIRECTIONAL, 0.1, -0.5, -0.55, Verdict.INFERIOR),
        (Rule.EQUIVALENCE, 0.5, 0.0, 0.02, Verdict.PRACTICALLY_EQUIVALENT),
    ],
)
def test_stage5e_zero_width_interval_is_insufficient_evidence(
    rule: Rule,
    bar: float,
    equal_diff: float,
    tweaked_first: float,
    expected_after: Verdict,
) -> None:
    """R6: six equal cluster differences yield INSUFFICIENT_EVIDENCE until one difference varies."""
    clusters = [f"fire:c{i}" for i in range(6)]
    units = [f"raws:u{i}" for i in range(6)]
    decision = (
        Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar)
        if rule == Rule.DIRECTIONAL
        else Decision(rule=Rule.EQUIVALENCE, equivalence_margin=bar)
    )
    contract = Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-zero-width",
        study_id="study-zero-width",
        question="Does cand beat base?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=decision,
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=DIGEST_A,
        ),
        status=Status.CONFIRMATORY,
    )
    t_valid = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    truth = make_truth(
        {"unit_id": units, "cluster_id": clusters, "truth": [10.0] * 6},
        units="pct",
        synthetic=False,
        label_version="lbl-zw",
    )

    def _preds_with_diffs(diffs: list[float]) -> Claim:
        # MAE orientation: diff = base_err - cand_err. Set cand_err = 1.0, base_err = 1.0 + d.
        cand_p = [10.0 + 1.0 for _ in diffs]
        base_p = [10.0 + 1.0 + d for d in diffs]
        preds = make_predictions(
            {
                "unit_id": units + units,
                "cluster_id": clusters + clusters,
                "arm": ["cand"] * 6 + ["base"] * 6,
                "valid_at": [t_valid] * 12,
                "prediction": cand_p + base_p,
            },
            units="pct",
            synthetic=False,
            run_id="run-zw",
        )
        comp = compare(contract, preds, truth)
        return build_claim(
            contract, _all_pass(), comp, Exposure(declared_before_look=True), run_id="run-zw"
        )

    claim_equal = _preds_with_diffs([equal_diff] * 6)
    assert claim_equal.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert claim_equal.effect is None
    assert claim_equal.interval_low is None
    assert claim_equal.interval_high is None
    assert claim_equal.wins is None and claim_equal.losses is None and claim_equal.ties is None
    assert claim_equal.worst_cluster is None and claim_equal.worst_difference is None
    assert any("zero width" in r.lower() or "spread" in r.lower() for r in claim_equal.reasons)

    claim_varied = _preds_with_diffs([tweaked_first] + [equal_diff] * 5)
    assert claim_varied.verdict == expected_after
    assert claim_varied.effect is not None
    assert claim_varied.interval_low is not None and claim_varied.interval_high is not None
    assert claim_varied.interval_low < claim_varied.interval_high


def test_stage5e_null_shape_in_claim_wording_does_not_show_and_v1_refused() -> None:
    """R6: deciding wordings and every does_not_show state null_shape; v1 claim JSON is refused."""
    exp = Exposure(declared_before_look=True)
    deciding_cases = (
        (Rule.DIRECTIONAL, 0.1, 0.2, 0.4, 0.3, Verdict.SUPERIOR, Shape.NORMAL),
        (Rule.DIRECTIONAL, 0.1, -0.4, -0.2, -0.3, Verdict.INFERIOR, Shape.HEAVY_TAILED),
        (Rule.EQUIVALENCE, 0.5, -0.1, 0.1, 0.0, Verdict.PRACTICALLY_EQUIVALENT, Shape.NORMAL),
        (Rule.DIRECTIONAL, 0.1, -0.05, 0.2, 0.075, Verdict.INCONCLUSIVE, Shape.HEAVY_TAILED),
    )
    for rule, bar, low, high, effect, expected_verdict, shape in deciding_cases:
        ctr = _make_contract(rule=rule, bar=bar, null_shape=shape)
        comp = _make_comparison(ctr, low=low, high=high, effect=effect)
        claim = build_claim(ctr, _all_pass(), comp, exp, run_id="run-shape")
        phrase = f"assumed shape of cluster differences: {shape.value}"
        assert claim.verdict == expected_verdict
        assert claim.schema_version == "honua.fire.claim.v3"
        assert claim.null_shape == shape
        assert phrase in claim.wording
        assert any(
            phrase in entry and "assumption" in entry.lower() and "not tested" in entry.lower()
            for entry in claim.does_not_show
        )

    # All three non-deciding verdicts also carry null_shape and state it in does_not_show
    ctr_skew = _make_contract(null_shape=Shape.LEFT_SKEWED)
    phrase_skew = "assumed shape of cluster differences: left_skewed"
    claim_invalid = build_claim(
        ctr_skew,
        _all_pass(
            **{
                "design.error_rate": CheckResult(
                    check="design.error_rate", status=CheckStatus.FAIL, reason="left_skewed failed"
                )
            }
        ),
        _make_comparison(ctr_skew),
        exp,
        run_id="run-inv",
    )
    claim_no_truth = build_claim(
        ctr_skew, _all_pass(), None, exp, run_id="run-nt", truth_available=False
    )
    claim_insuff = build_claim(
        ctr_skew,
        _all_pass(),
        _make_comparison(ctr_skew, low=0.3, high=0.3, effect=0.3),
        exp,
        run_id="run-ins",
    )
    for claim in (claim_invalid, claim_no_truth, claim_insuff):
        assert claim.null_shape == Shape.LEFT_SKEWED
        assert any(
            phrase_skew in entry and "assumption" in entry.lower() and "not tested" in entry.lower()
            for entry in claim.does_not_show
        )

    # Claim v1 JSON is refused
    dumped = claim_invalid.model_dump(mode="json")
    dumped["schema_version"] = "honua.fire.claim.v1"
    with pytest.raises(ValueError):
        Claim.model_validate(dumped)


@pytest.mark.parametrize("n_clusters", [6, 11])
@pytest.mark.parametrize(
    ("rule", "bar"),
    [
        (Rule.DIRECTIONAL, 0.5),
        (Rule.EQUIVALENCE, 2.0),
    ],
)
def test_stage5b_interval_without_width_up_to_rounding_is_insufficient_evidence(
    n_clusters: int,
    rule: Rule,
    bar: float,
) -> None:
    """R6: equal gains up to float rounding on non-integer truths give INSUFFICIENT_EVIDENCE."""
    clusters = [f"fire:c{i:02d}" for i in range(n_clusters)]
    units = [f"raws:u{i:02d}" for i in range(n_clusters)]
    decision = (
        Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar)
        if rule == Rule.DIRECTIONAL
        else Decision(rule=Rule.EQUIVALENCE, equivalence_margin=bar)
    )
    contract = Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id=f"ctr-ulp-{n_clusters}-{rule.value}",
        study_id="study-ulp",
        question="Does cand beat base when every cluster gains one point?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=decision,
        inference=Inference(
            alpha=0.05, family_size=1, min_clusters=n_clusters, null_shape=Shape.NORMAL
        ),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=DIGEST_A,
        ),
        status=Status.CONFIRMATORY,
    )
    t_valid = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    truth_vals = [0.1 * (i + 1) + 0.37 for i in range(n_clusters)]
    cand_vals = [v + 0.3 for v in truth_vals]
    base_vals = [v + 1.3 for v in truth_vals]
    truth = make_truth(
        {"unit_id": units, "cluster_id": clusters, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl-ulp",
    )
    preds = make_predictions(
        {
            "unit_id": units + units,
            "cluster_id": clusters + clusters,
            "arm": ["cand"] * n_clusters + ["base"] * n_clusters,
            "valid_at": [t_valid] * (2 * n_clusters),
            "prediction": cand_vals + base_vals,
        },
        units="pct",
        synthetic=False,
        run_id="run-ulp",
    )
    comp = compare(contract, preds, truth)
    assert comp.interval is not None
    assert comp.effect is not None
    width = comp.interval.high - comp.interval.low
    assert width > 0.0
    assert width <= 1e-9 * max(1.0, abs(comp.effect))

    verdict, reasons = decide(contract, _all_pass(), comp)
    assert verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert any("spread" in r.lower() or "width" in r.lower() for r in reasons)

    claim = build_claim(
        contract, _all_pass(), comp, Exposure(declared_before_look=True), run_id="run-ulp"
    )
    assert claim.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert claim.effect is None and claim.interval_low is None and claim.interval_high is None


def test_stage5b_interval_width_tolerance_boundary_and_effect_scaling() -> None:
    """R6: interval width tolerance decides just above threshold and scales with abs(effect)."""
    # 1. Small/unit effect (|effect| <= 1): threshold is 1e-9 * 1.0 = 1e-9
    ctr_dir = _make_contract(rule=Rule.DIRECTIONAL, bar=0.1)
    ctr_eq = _make_contract(rule=Rule.EQUIVALENCE, bar=1.0)
    for ctr, expected_decided in (
        (ctr_dir, Verdict.SUPERIOR),
        (ctr_eq, Verdict.PRACTICALLY_EQUIVALENT),
    ):
        eff = 0.5
        tol = 1e-9 * max(1.0, abs(eff))
        # Use low=0.0, high=tol when checking exact <= equality so float subtraction is exact
        exact_tol = _make_comparison(ctr_eq, low=0.0, high=tol, effect=eff)
        below_tol = _make_comparison(ctr, low=eff - 0.4 * tol, high=eff + 0.4 * tol, effect=eff)
        above_tol = _make_comparison(ctr, low=eff - 0.6 * tol, high=eff + 0.6 * tol, effect=eff)
        assert decide(ctr_eq, _all_pass(), exact_tol)[0] == Verdict.INSUFFICIENT_EVIDENCE
        assert decide(ctr, _all_pass(), below_tol)[0] == Verdict.INSUFFICIENT_EVIDENCE
        assert decide(ctr, _all_pass(), above_tol)[0] == expected_decided

    # 2. Sub-unit effect (|effect| = 1e-3): floor max(1.0, abs(effect)) keeps tol at 1e-9
    ctr_eq_small = _make_contract(rule=Rule.EQUIVALENCE, bar=0.1)
    eff_small = 1e-3
    within_floor = _make_comparison(
        ctr_eq_small, low=eff_small - 4e-10, high=eff_small + 4e-10, effect=eff_small
    )
    above_floor = _make_comparison(
        ctr_eq_small, low=eff_small - 6e-10, high=eff_small + 6e-10, effect=eff_small
    )
    assert decide(ctr_eq_small, _all_pass(), within_floor)[0] == Verdict.INSUFFICIENT_EVIDENCE
    assert decide(ctr_eq_small, _all_pass(), above_floor)[0] == Verdict.PRACTICALLY_EQUIVALENT

    # 3. Large positive and negative effects (|effect| = 1e6): tol scales to 1e-3
    for eff_big, expected in ((1e6, Verdict.SUPERIOR), (-1e6, Verdict.INFERIOR)):
        tol_big = 1e-9 * abs(eff_big)
        assert tol_big == pytest.approx(1e-3)
        within_scaled = _make_comparison(
            ctr_dir, low=eff_big - 0.4 * tol_big, high=eff_big + 0.4 * tol_big, effect=eff_big
        )
        above_scaled = _make_comparison(
            ctr_dir, low=eff_big - 0.6 * tol_big, high=eff_big + 0.6 * tol_big, effect=eff_big
        )
        assert decide(ctr_dir, _all_pass(), within_scaled)[0] == Verdict.INSUFFICIENT_EVIDENCE
        assert decide(ctr_dir, _all_pass(), above_scaled)[0] == expected


def test_stage6c_claim_carries_loo_and_sign_flip_on_result_and_none_when_refused() -> None:
    """R6: claims with a result copy LOO and sign-flip from comparison; refused claims set None."""
    exp = Exposure(declared_before_look=True)
    deciding_cases = (
        (Rule.DIRECTIONAL, 0.1, 0.2, 0.4, 0.3, 0.21, 0.39, 0.015625, True),
        (Rule.DIRECTIONAL, 0.1, -0.4, -0.2, -0.3, -0.39, -0.21, 0.00012, False),
        (Rule.EQUIVALENCE, 0.5, -0.1, 0.1, 0.0, -0.04, 0.05, 0.875, True),
        (Rule.DIRECTIONAL, 0.1, -0.05, 0.2, 0.075, 0.02, 0.14, 0.25, False),
    )
    for rule, bar, low, high, eff, loo_lo, loo_hi, sf_p, sf_exact in deciding_cases:
        ctr = _make_contract(rule=rule, bar=bar)
        comp = _make_comparison(ctr, low=low, high=high, effect=eff).model_copy(
            update={
                "leave_one_out_low": loo_lo,
                "leave_one_out_high": loo_hi,
                "sign_flip_p": sf_p,
                "sign_flip_exact": sf_exact,
            }
        )
        claim = build_claim(ctr, _all_pass(), comp, exp, run_id="run-6c")
        assert claim.schema_version == CLAIM_SCHEMA == "honua.fire.claim.v3"
        assert claim.leave_one_out_low == comp.leave_one_out_low == loo_lo
        assert claim.leave_one_out_high == comp.leave_one_out_high == loo_hi
        assert claim.sign_flip_p == comp.sign_flip_p == sf_p
        assert claim.sign_flip_exact is comp.sign_flip_exact is sf_exact
        assert Claim.model_validate_json(claim.model_dump_json()) == claim

    # All three refused verdict rows clear the four v17 fields to None
    ctr_ref = _make_contract()
    comp_valid = _make_comparison(ctr_ref)
    claim_invalid = build_claim(
        ctr_ref,
        _all_pass(
            **{
                "fit.licence": CheckResult(
                    check="fit.licence", status=CheckStatus.FAIL, reason="disallowed licence"
                )
            }
        ),
        comp_valid,
        exp,
        run_id="run-inv-6c",
    )
    claim_no_truth = build_claim(
        ctr_ref, _all_pass(), None, exp, run_id="run-nt-6c", truth_available=False
    )
    claim_insuff = build_claim(
        ctr_ref,
        _all_pass(),
        _make_comparison(ctr_ref, n_clusters=4),
        exp,
        run_id="run-ins-6c",
    )
    claim_zero_width = build_claim(
        ctr_ref,
        _all_pass(),
        _make_comparison(ctr_ref, low=0.3, high=0.3, effect=0.3),
        exp,
        run_id="run-zw-6c",
    )
    for refused in (claim_invalid, claim_no_truth, claim_insuff, claim_zero_width):
        assert refused.schema_version == "honua.fire.claim.v3"
        assert refused.leave_one_out_low is None
        assert refused.leave_one_out_high is None
        assert refused.sign_flip_p is None
        assert refused.sign_flip_exact is None

    # Schema v2 claim JSON is refused both with and without the v17 fields
    dumped_v2_with_fields = claim_invalid.model_dump(mode="json")
    dumped_v2_with_fields["schema_version"] = "honua.fire.claim.v2"
    with pytest.raises(ValueError):
        Claim.model_validate(dumped_v2_with_fields)
    dumped_v2_legacy = {
        k: v
        for k, v in dumped_v2_with_fields.items()
        if k not in {"leave_one_out_low", "leave_one_out_high", "sign_flip_p", "sign_flip_exact"}
    }
    with pytest.raises(ValueError):
        Claim.model_validate(dumped_v2_legacy)
