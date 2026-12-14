"""Tests for E5 Mosquito calibration canary, typed biostatistics, and statistical decision rules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from honua_fire.checks.leakage_canary import (
    StageTrace,
    hash_array_canonical,
    run_leakage_canary,
)
from honua_fire.contracts import (
    CheckFamily,
    CheckResult,
    CheckStatus,
    ClaimState,
    default_applicability_matrix,
)
from honua_fire.metrics.typed_metrics import (
    TypedRate,
    assert_metric_kind,
    compute_binary_confusion_metrics,
    compute_triage_metrics,
    evaluate_claim_decision,
    kish_effective_sample_size,
    paired_cluster_bootstrap_equal,
    paired_cluster_bootstrap_pooled,
)
from honua_fire.studies.e5_mosquito import (
    DEFAULT_FIXTURE_DIR,
    HISTORICAL_REQUIRED_FILES,
    load_e5_fixture,
    run_e5_fixture_demo,
    run_e5_historical_mosquito,
    write_e5_fixture,
)

# ---------------------------------------------------------------------------
# 1. E5 Flagship Demonstration (Distributable Fixture: Faulty vs Clean)
# ---------------------------------------------------------------------------


def test_e5_fixture_has_zero_workstation_paths_and_valid_integrity(tmp_path: Path) -> None:
    """Public E5 fixture must contain zero workstation paths and verify SHA-256."""
    manifest_path = DEFAULT_FIXTURE_DIR / "fixture_manifest.json"
    csv_path = DEFAULT_FIXTURE_DIR / "structures.csv"
    assert manifest_path.exists()
    assert csv_path.exists()

    forbidden_patterns = [
        r"/home/",
        r"/Users/",
        r"[A-Za-z]:\\",
        r"research_v2",
        r"antigravity-cli",
    ]
    for path in (manifest_path, csv_path):
        text = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert re.search(pat, text) is None, f"Forbidden path pattern {pat!r} found in {path.name}"

    df, manifest = load_e5_fixture(DEFAULT_FIXTURE_DIR)
    assert manifest["license"] == "Apache-2.0"
    assert manifest["origin"] == "synthetic_reconstruction"
    assert len(df) == manifest["n_rows"]

    # Tampering with 1 byte must fail SHA-256 verification
    tampered_dir = tmp_path / "tampered_fixture"
    write_e5_fixture(tampered_dir)
    tampered_csv = tampered_dir / "structures.csv"
    tampered_csv.write_text(tampered_csv.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_e5_fixture(tampered_dir)


def test_e5_fixture_faulty_detects_leakage_with_bit_exact_scores_and_clean_passes() -> None:
    """Faulty flat-LOFO changes held-out decisions with bit-exact scores -> LABEL_LEAKAGE_DETECTED.

    Clean nested-LOFO excludes the outer held-out incident before peer fitting -> 0 changes -> PASS.
    """
    result = run_e5_fixture_demo(DEFAULT_FIXTURE_DIR)
    assert result.source_kind == "synthetic_fixture"
    assert result.challenge_passed is True
    assert result.faulty is not None
    assert result.clean is not None

    # Faulty flat-LOFO: bit-exact held-out scores, changed peer threshold & held-out decisions
    fc = result.faulty.canary
    assert fc.status == CheckStatus.FAIL
    assert fc.code == "LABEL_LEAKAGE_DETECTED"
    assert fc.determinism_verified is True
    assert fc.cache_invalidated is True
    assert fc.scoring_labels_sealed is True
    assert fc.held_out_scores_bit_exact is True
    assert fc.held_out_scores_max_abs_diff == 0.0
    assert fc.n_scores_changed == 0
    assert fc.n_decisions_changed > 0
    assert len(fc.changed_unit_ids) == fc.n_decisions_changed
    assert "blindspot_gate_thr" in fc.thresholds_changed
    assert fc.first_affected_stage == "peer_crossfit_scores"
    assert result.faulty.claim_decision.state == ClaimState.INVALID_EVALUATION

    # Clean nested-LOFO control: bit-exact invariant across all stages
    cc = result.clean.canary
    assert cc.status == CheckStatus.PASS
    assert cc.code == "PASS"
    assert cc.determinism_verified is True
    assert cc.held_out_scores_bit_exact is True
    assert cc.held_out_scores_max_abs_diff == 0.0
    assert cc.n_scores_changed == 0
    assert cc.n_eligibility_changed == 0
    assert cc.n_abstentions_changed == 0
    assert cc.n_decisions_changed == 0
    assert cc.thresholds_changed == {}
    assert cc.first_affected_stage is None

    # FOR and FNR carry distinct explicit denominators
    fm = result.faulty.triage_metrics
    assert fm.false_omission_rate.kind == "FOR"
    assert fm.false_negative_rate.kind == "FNR"
    assert fm.false_omission_rate.denominator == fm.n_auto_clear
    assert fm.false_negative_rate.denominator == fm.n_destroyed
    assert fm.false_omission_rate.denominator != fm.false_negative_rate.denominator

    # Reviewer-readable explanation covers both arms and limitations
    md = result.explanation_markdown
    assert "LABEL_LEAKAGE_DETECTED" in md
    assert "faulty_flat_lofo" in md
    assert "clean_nested_lofo" in md
    assert "What This Does Not Show" in md


def test_e5_historical_missing_archive_marked_unresolved(tmp_path: Path) -> None:
    """When historical archive files are absent, historical replay must be explicitly unresolved."""
    result = run_e5_historical_mosquito(tmp_path)
    assert result.source_kind == "historical_archive"
    assert result.historical_replay_resolved is False
    assert result.replay_scope == "unresolved_missing_archive"
    assert result.missing_inputs == list(HISTORICAL_REQUIRED_FILES)
    assert result.faulty is None
    assert result.clean is None
    assert result.challenge_passed is False
    assert "UNRESOLVED" in result.explanation_markdown


# ---------------------------------------------------------------------------
# 2. G4 Leakage Canary Core Edge Cases
# ---------------------------------------------------------------------------


def test_leakage_canary_detects_nondeterministic_pipeline() -> None:
    """Canary runs baseline twice first and fails with NONDETERMINISTIC_PIPELINE on drift."""
    df = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "incident_id": ["tr", "tr", "te", "te"],
            "y_dest": [True, False, True, False],
            "is_bin": [True, True, True, True],
        }
    )
    counter = {"n": 0}

    def nondet_pipeline(data: pd.DataFrame, te_mask: np.ndarray, cache: dict[str, Any]) -> StageTrace:
        counter["n"] += 1
        uids = data.loc[te_mask, "unit_id"].tolist()
        actions = ["auto_clear", "review"] if counter["n"] == 1 else ["review", "review"]
        return StageTrace(
            unit_ids=uids,
            held_out_scores=[0.1, 0.9],
            thresholds={"thr": 0.5},
            eligibility_mask=[True, False],
            abstention_mask=[a == "review" for a in actions],
            final_actions=actions,
        )

    res = run_leakage_canary(df, nondet_pipeline, group_col="incident_id", held_out_group="te")
    assert res.status == CheckStatus.FAIL
    assert res.code == "NONDETERMINISTIC_PIPELINE"
    assert res.determinism_verified is False


def test_leakage_canary_triggers_on_discrete_decision_change_with_identical_scores() -> None:
    """Any discrete action change triggers LABEL_LEAKAGE_DETECTED even with bit-exact scores."""
    df = pd.DataFrame(
        {
            "unit_id": ["tr1", "tr2", "te1", "te2"],
            "incident_id": ["tr", "tr", "te", "te"],
            "y_dest": [True, False, True, False],
            "is_bin": [True, True, True, True],
        }
    )

    def leaky_decision_only(data: pd.DataFrame, te_mask: np.ndarray, cache: dict[str, Any]) -> StageTrace:
        uids = data.loc[te_mask, "unit_id"].tolist()
        leaked_flag = bool(data.loc[te_mask, "y_dest"].iloc[0])
        actions = ["auto_clear" if leaked_flag else "review", "review"]
        return StageTrace(
            unit_ids=uids,
            held_out_scores=[0.15, 0.85],
            thresholds={"thr": 0.5},
            eligibility_mask=[True, False],
            abstention_mask=[a == "review" for a in actions],
            final_actions=actions,
            stage_digests={
                "held_out_scores": hash_array_canonical([0.15, 0.85]),
                "final_actions": hash_array_canonical(actions),
            },
        )

    res = run_leakage_canary(df, leaky_decision_only, group_col="incident_id", held_out_group="te")
    assert res.status == CheckStatus.FAIL
    assert res.code == "LABEL_LEAKAGE_DETECTED"
    assert res.held_out_scores_bit_exact is True
    assert res.n_scores_changed == 0
    assert res.n_decisions_changed == 1
    assert res.changed_unit_ids == ["te1"]
    assert res.first_affected_stage == "final_actions"

    # Integration with default ApplicabilityMatrix for e5_mosquito
    matrix = default_applicability_matrix("e5_mosquito")
    check_res = res.to_check_result("g4_leakage_label_canary")
    eval_out = matrix.evaluate(
        [
            CheckResult(check_id="g1_inputs_rights_and_schema", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS),
            CheckResult(check_id="g3_availability_incident_split", family=CheckFamily.G3_AVAILABILITY, status=CheckStatus.PASS),
            check_res,
            CheckResult(check_id="g5_comparison_decision_alignment", family=CheckFamily.G5_COMPARISON, status=CheckStatus.PASS),
            CheckResult(check_id="g6_interpretation_typed_for_fnr", family=CheckFamily.G6_INTERPRETATION, status=CheckStatus.PASS),
        ]
    )
    assert eval_out.passed is False
    assert "g4_leakage_label_canary" in eval_out.failed_required


def test_leakage_canary_stable_id_alignment_ignores_row_reordering() -> None:
    """Reordering held-out rows inside StageTrace must not cause a false positive."""
    df = pd.DataFrame(
        {
            "unit_id": ["tr1", "tr2", "te_a", "te_b"],
            "incident_id": ["tr", "tr", "te", "te"],
            "y_dest": [True, False, True, False],
            "is_bin": [True, True, True, True],
        }
    )
    calls = {"n": 0}

    def reordered_clean(data: pd.DataFrame, te_mask: np.ndarray, cache: dict[str, Any]) -> StageTrace:
        calls["n"] += 1
        if calls["n"] % 2 == 1:
            return StageTrace(
                unit_ids=["te_a", "te_b"],
                held_out_scores=[0.1, 0.9],
                thresholds={"thr": 0.5},
                eligibility_mask=[True, False],
                abstention_mask=[False, True],
                final_actions=["auto_clear", "review"],
            )
        return StageTrace(
            unit_ids=["te_b", "te_a"],
            held_out_scores=[0.9, 0.1],
            thresholds={"thr": 0.5},
            eligibility_mask=[False, True],
            abstention_mask=[True, False],
            final_actions=["review", "auto_clear"],
        )

    res = run_leakage_canary(df, reordered_clean, group_col="incident_id", held_out_group="te")
    assert res.status == CheckStatus.PASS
    assert res.code == "PASS"
    assert res.n_decisions_changed == 0


# ---------------------------------------------------------------------------
# 3. Typed Biostatistics: FOR vs FNR, Explicit Denominators, Zero Denominator
# ---------------------------------------------------------------------------


def test_for_vs_fnr_denominators_and_swap_guard() -> None:
    """FOR = FN/(FN+TN) and FNR = FN/(FN+TP) have distinct denominators and reject swaps."""
    # Construct exact counts: TP=12, FP=5, TN=27, FN=3 -> n_pred_neg=30, n_pos=15
    y_true = np.array([True] * 12 + [False] * 5 + [False] * 27 + [True] * 3)
    y_pred = np.array([True] * 12 + [True] * 5 + [False] * 27 + [False] * 3)

    bm = compute_binary_confusion_metrics(y_true, y_pred)
    assert bm.false_omission_rate.kind == "FOR"
    assert bm.false_omission_rate.numerator == 3
    assert bm.false_omission_rate.denominator == 30
    assert bm.false_omission_rate.value == pytest.approx(0.10)

    assert bm.false_negative_rate.kind == "FNR"
    assert bm.false_negative_rate.numerator == 3
    assert bm.false_negative_rate.denominator == 15
    assert bm.false_negative_rate.value == pytest.approx(0.20)
    assert bm.false_omission_rate.value != bm.false_negative_rate.value

    # Guard must reject FOR/FNR swaps
    assert assert_metric_kind(bm.false_omission_rate, "FOR").kind == "FOR"
    assert assert_metric_kind(bm.false_negative_rate, "FNR").kind == "FNR"
    with pytest.raises(ValueError, match="Metric kind mismatch"):
        assert_metric_kind(bm.false_negative_rate, "FOR")
    with pytest.raises(ValueError, match="Metric kind mismatch"):
        assert_metric_kind(bm.false_omission_rate, "FNR")


def test_zero_denominator_returns_none_never_zero() -> None:
    """Undefined rates with denominator=0 MUST be None, never 0.0."""
    # Case A: zero auto-cleared structures (all routed to review) -> FOR is None!
    tm_no_clear = compute_triage_metrics(
        y_destroyed=[True, False, True],
        auto_clear=[False, False, False],
        auto_flag=[False, False, False],
        review=[True, True, True],
    )
    assert tm_no_clear.false_omission_rate.denominator == 0
    assert tm_no_clear.false_omission_rate.value is None
    assert tm_no_clear.flag_precision.denominator == 0
    assert tm_no_clear.flag_precision.value is None
    assert tm_no_clear.false_negative_rate.denominator == 2
    assert tm_no_clear.false_negative_rate.value == 0.0
    assert tm_no_clear.abstention_rate.value == 1.0

    # Case B: zero destroyed structures -> FNR is None!
    tm_no_dest = compute_triage_metrics(
        y_destroyed=[False, False, False],
        auto_clear=[True, True, False],
        auto_flag=[False, False, False],
        review=[False, False, True],
    )
    assert tm_no_dest.false_negative_rate.denominator == 0
    assert tm_no_dest.false_negative_rate.value is None
    assert tm_no_dest.false_omission_rate.denominator == 2
    assert tm_no_dest.false_omission_rate.value == 0.0

    # Direct construction of TypedRate with denominator=0 and value=0.0 must raise!
    with pytest.raises(ValidationError):
        TypedRate(
            name="illegal_zero_for",
            kind="FOR",
            numerator=0,
            denominator=0,
            numerator_label="fn",
            denominator_label="auto_clear",
            value=0.0,
        )


def test_triage_metrics_excluding_unknown_and_any_damage() -> None:
    """Verify FOR excluding inaccessible rows and any-damage FOR denominators."""
    tm = compute_triage_metrics(
        y_destroyed=[True, False, False, False, True],
        auto_clear=[True, True, True, False, False],
        auto_flag=[False, False, False, False, True],
        review=[False, False, False, True, False],
        y_any_damage=[True, True, False, False, True],
        unknown_mask=[False, False, True, False, False],
    )
    assert tm.false_omission_rate.numerator == 1
    assert tm.false_omission_rate.denominator == 3
    assert tm.n_unknown_in_auto_clear == 1
    assert tm.false_omission_rate_excluding_unknown is not None
    assert tm.false_omission_rate_excluding_unknown.numerator == 1
    assert tm.false_omission_rate_excluding_unknown.denominator == 2
    assert tm.false_omission_rate_any_damage is not None
    assert tm.false_omission_rate_any_damage.numerator == 2
    assert tm.false_omission_rate_any_damage.denominator == 3
    assert tm.auto_decision_coverage.numerator == 4
    assert tm.auto_decision_coverage.denominator == 5


# ---------------------------------------------------------------------------
# 4. Paired Cluster Bootstrap (Equal-Cluster & Pooled Nonlinear)
# ---------------------------------------------------------------------------


def test_paired_cluster_bootstrap_equal_oriented_and_deterministic() -> None:
    """Lower-is-better RMSE improvement orients positive while preserving native diffs."""
    cids = [f"ep_{i:02d}" for i in range(10)]
    base_rmse = [4.0, 3.8, 3.5, 4.2, 3.9, 3.6, 4.1, 3.7, 3.4, 4.0]
    cand_rmse = [2.9, 2.7, 2.8, 3.1, 2.9, 2.8, 3.0, 2.7, 2.6, 2.9]

    r1 = paired_cluster_bootstrap_equal(
        cids,
        cand_rmse,
        base_rmse,
        metric_name="rmse",
        units="percentage_points",
        higher_is_better=False,
        n_bootstrap=500,
        seed=12345,
    )
    r2 = paired_cluster_bootstrap_equal(
        cids,
        cand_rmse,
        base_rmse,
        metric_name="rmse",
        units="percentage_points",
        higher_is_better=False,
        n_bootstrap=500,
        seed=12345,
    )
    assert r1 == r2
    assert r1.native_diff is not None and r1.native_diff < 0.0
    assert r1.oriented_effect is not None and r1.oriented_effect == pytest.approx(-r1.native_diff)
    assert r1.oriented_ci_low is not None and r1.oriented_ci_low > 0.0
    assert r1.wins == 10 and r1.losses == 0 and r1.ties == 0
    assert r1.effective_sample_size == pytest.approx(10.0)


def test_paired_cluster_bootstrap_pooled_recomputes_nonlinear_metric() -> None:
    """Pooled nonlinear RMSE recomputes inside every cluster resample with Kish N_eff."""
    # Unequal cluster sizes: 1 large cluster (60 rows) + 5 small clusters (8 rows each)
    cluster_ids = ["big"] * 60 + [f"s{k}" for k in range(5) for _ in range(8)]
    rng = np.random.default_rng(7)
    y_true = rng.normal(10.0, 2.0, size=len(cluster_ids))
    base_pred = y_true + rng.normal(0.0, 2.0, size=len(cluster_ids))
    cand_pred = y_true + rng.normal(0.0, 1.0, size=len(cluster_ids))

    def rmse(y: np.ndarray, p: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y - p) ** 2)))

    res = paired_cluster_bootstrap_pooled(
        cluster_ids,
        y_true,
        cand_pred,
        base_pred,
        rmse,
        metric_name="pooled_rmse",
        units="percentage_points",
        higher_is_better=False,
        n_bootstrap=400,
        seed=99,
    )
    assert res.aggregation == "pooled_nonlinear"
    assert res.n_clusters == 6
    assert res.effective_sample_size < 6.0  # Kish N_eff penalizes unequal cluster sizes
    assert res.effective_sample_size == pytest.approx(
        kish_effective_sample_size([60, 8, 8, 8, 8, 8])
    )
    assert res.oriented_effect is not None and res.oriented_effect > 0.0
    assert res.oriented_ci_low is not None and res.oriented_ci_low > 0.0


# ---------------------------------------------------------------------------
# 5. Exact Plan v4 Section 4 Ordered Statistical Decision Rules
# ---------------------------------------------------------------------------


def test_decision_rules_zero_crossing_ci_is_inconclusive_never_equivalent() -> None:
    """Zero-crossing CI under directional rule MUST emit INCONCLUSIVE, never PRACTICALLY_EQUIVALENT."""
    dec = evaluate_claim_decision(
        claim_id="e2_hrrr_plus_goes_vs_hrrr",
        required_checks={"g3_availability": CheckStatus.PASS, "g4_leakage": CheckStatus.PASS},
        has_observed_truth=True,
        oriented_effect=-0.005,
        ci_low=-0.165,
        ci_high=0.391,
        primary_rule="directional",
        decision_threshold=0.0,
        n_independent_units=8,
        min_independent_units=5,
        is_exploratory=True,
    )
    assert dec.state == ClaimState.INCONCLUSIVE
    assert "Exploratory" in dec.statement
    assert "never establishes practical equivalence" in dec.statement


def test_decision_rules_practically_equivalent_requires_prespecified_margin() -> None:
    """PRACTICALLY_EQUIVALENT fires ONLY with primary_rule='equivalence' and prespecified margin."""
    eq_pass = evaluate_claim_decision(
        claim_id="eq_pass",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=0.004,
        ci_low=-0.015,
        ci_high=0.022,
        primary_rule="equivalence",
        equivalence_margin=0.05,
        n_independent_units=12,
        min_independent_units=5,
    )
    assert eq_pass.state == ClaimState.PRACTICALLY_EQUIVALENT
    assert eq_pass.equivalence_margin == 0.05

    # Interval extends outside margin -> INCONCLUSIVE (not equivalent!)
    eq_fail = evaluate_claim_decision(
        claim_id="eq_fail",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=0.004,
        ci_low=-0.015,
        ci_high=0.060,
        primary_rule="equivalence",
        equivalence_margin=0.05,
        n_independent_units=12,
        min_independent_units=5,
    )
    assert eq_fail.state == ClaimState.INCONCLUSIVE

    # Equivalence rule without prespecified positive margin -> INVALID_EVALUATION
    eq_missing_margin = evaluate_claim_decision(
        claim_id="eq_no_margin",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=0.0,
        ci_low=-0.01,
        ci_high=0.01,
        primary_rule="equivalence",
        equivalence_margin=None,
        n_independent_units=12,
        min_independent_units=5,
    )
    assert eq_missing_margin.state == ClaimState.INVALID_EVALUATION
    assert "equivalence_rule_requires_prespecified_positive_margin" in eq_missing_margin.blocking_reasons


def test_decision_rules_superior_inferior_and_threshold() -> None:
    """SUPERIOR/INFERIOR require CI wholly beyond +/-decision_threshold."""
    sup = evaluate_claim_decision(
        claim_id="dir_sup",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=0.04,
        ci_low=0.015,
        ci_high=0.065,
        primary_rule="directional",
        decision_threshold=0.0,
        n_independent_units=15,
        min_independent_units=5,
        is_exploratory=True,
    )
    assert sup.state == ClaimState.SUPERIOR
    assert "Exploratory" in sup.statement

    # Same interval with a stricter minimum meaningful effect (0.02) -> INCONCLUSIVE
    below_mme = evaluate_claim_decision(
        claim_id="dir_mme",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=0.04,
        ci_low=0.015,
        ci_high=0.065,
        primary_rule="directional",
        decision_threshold=0.02,
        n_independent_units=15,
        min_independent_units=5,
    )
    assert below_mme.state == ClaimState.INCONCLUSIVE

    inf = evaluate_claim_decision(
        claim_id="dir_inf",
        required_checks={"g4": CheckStatus.PASS},
        oriented_effect=-0.05,
        ci_low=-0.09,
        ci_high=-0.01,
        primary_rule="directional",
        decision_threshold=0.0,
        n_independent_units=15,
        min_independent_units=5,
    )
    assert inf.state == ClaimState.INFERIOR


def test_decision_rules_strict_ordering_and_blocking_reason_retention() -> None:
    """Verify exact order: INVALID_EVALUATION > FORECAST_NO_TRUTH > INSUFFICIENT_EVIDENCE."""
    # Rule 1 wins over missing truth and missing inputs, while retaining ALL blocking reasons
    r1 = evaluate_claim_decision(
        claim_id="order_r1",
        required_checks={"g4_leakage": CheckStatus.FAIL, "g3_clock": CheckStatus.NOT_RUN},
        protocol_violations=["comparator_swapped"],
        has_observed_truth=False,
        missing_evidence_reasons=["causal_chips_absent"],
    )
    assert r1.state == ClaimState.INVALID_EVALUATION
    assert "required_check_failed:g4_leakage" in r1.blocking_reasons
    assert "protocol_violation:comparator_swapped" in r1.blocking_reasons
    assert "no_observed_truth" in r1.blocking_reasons
    assert "required_check_not_run:g3_clock" in r1.blocking_reasons
    assert "causal_chips_absent" in r1.blocking_reasons

    # Rule 2: valid checks + prospective scenario with no observed truth -> FORECAST_NO_TRUTH
    r2 = evaluate_claim_decision(
        claim_id="maui_forecast",
        required_checks={"g1": CheckStatus.PASS, "g3": CheckStatus.PASS},
        has_observed_truth=False,
    )
    assert r2.state == ClaimState.FORECAST_NO_TRUTH

    # Rule 3: two incidents (Eaton <-> Palisades) < min_independent_units=5 -> INSUFFICIENT_EVIDENCE
    r3 = evaluate_claim_decision(
        claim_id="e3_two_incidents",
        required_checks={"g1": CheckStatus.PASS, "g3": CheckStatus.PASS},
        has_observed_truth=True,
        oriented_effect=0.05,
        ci_low=0.02,
        ci_high=0.08,
        n_independent_units=2,
        min_independent_units=5,
    )
    assert r3.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert "insufficient_independent_units:2<5" in r3.blocking_reasons


def test_e5_fixture_manifest_json_serializable_roundtrip() -> None:
    """Verify E5PairedRunResult serializes cleanly to strict JSON without NaN."""
    result = run_e5_fixture_demo(DEFAULT_FIXTURE_DIR)
    payload = json.dumps(result.model_dump(mode="json"), allow_nan=False)
    decoded = json.loads(payload)
    assert decoded["study_id"] == "E5"
    assert decoded["challenge_passed"] is True
    assert decoded["faulty"]["canary"]["code"] == "LABEL_LEAKAGE_DETECTED"
    assert decoded["clean"]["canary"]["code"] == "PASS"


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.020000000000000004, 0.04, ClaimState.INCONCLUSIVE),
        (-0.04, -0.020000000000000004, ClaimState.INCONCLUSIVE),
        (np.nextafter(0.020000000000000004, np.inf), 0.04, ClaimState.SUPERIOR),
        (-0.04, np.nextafter(-0.020000000000000004, -np.inf), ClaimState.INFERIOR),
    ],
)
def test_directional_roundoff_at_nonzero_margin(low: float, high: float, expected: ClaimState) -> None:
    decision = evaluate_claim_decision(
        claim_id="mme_boundary", required_checks={"g4": CheckStatus.PASS},
        oriented_effect=(low + high) / 2, ci_low=low, ci_high=high, decision_threshold=0.02,
        n_independent_units=15, min_independent_units=5,
    )
    assert decision.state == expected
    assert (decision.ci_low, decision.ci_high) == (low, high)
