"""Tests for M3 studies: E6 Golden Behave Physics & Spread, E3 Eaton<->Palisades, and E4 Pre-Fire."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from honua_fire.checks.physics_golden import (
    BEHAVE_GOLDEN_REFERENCES,
    BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES,
    E6_REFERENCE_SELECTION_RATIONALE,
    FINNEY_EQ13_LB_REFERENCES,
    UREG,
    E6PhysicsSpec,
    E6RotationSpec,
    GoldenReferenceCase,
    anderson_length_to_breadth,
    build_e6_reference_contract,
    check_behave_golden_values,
    check_behave_held_out_diagnostics,
    check_cardinal_wind_rotation_symmetry,
    check_finney_length_to_breadth,
    evaluate_behave_surface_point,
    extract_e6_physics_spec,
    run_physics_challenge_suite,
    simulate_symmetric_spread_2d,
    verify_e6_suite_matches_contract,
)
from honua_fire.contracts import (
    CheckSeverity,
    CheckStatus,
    ClaimState,
    ContractMismatchError,
    EvidenceLevel,
)
from honua_fire.studies.e3_eaton_palisades import (
    E3_REQUIRED_FILES,
    assert_e3_matched_pairing,
    build_e3_transfer_contract,
    evaluate_e3_statewide_claim,
    run_e3_study,
    run_e3_synthetic_demo,
)
from honua_fire.studies.e4_prefire_gap import (
    E4_REQUIRED_FILES,
    run_e4_study,
    run_e4_synthetic_demo,
)
from honua_fire.studies.e6_physics_and_spread import (
    CALIFORNIA_8FIRE_SLUGS,
    DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD,
    E6_REQUIRED_FILES,
    assert_e6_arm_binding,
    run_e6_study,
    run_e6_synthetic_spread_audit,
    verify_e6_report_matches_contract,
)

# ---------------------------------------------------------------------------
# 1. E6: Golden Behave Physics, 4-Cardinal Rotation Symmetry, Orthogonal Faults
# ---------------------------------------------------------------------------


def test_e6_golden_behave_clean_passes_independent_references() -> None:
    """Clean pyrothermel/pint evaluator must match published Anderson (1982) INT-122 tables non-circularly."""
    res = check_behave_golden_values(fault="none")
    assert res.status == CheckStatus.PASS
    assert res.n_cases == len(BEHAVE_GOLDEN_REFERENCES) == 6
    assert res.n_passed == res.n_cases
    assert res.max_ros_rel_error <= 0.22
    assert res.max_flame_length_rel_error <= 0.08

    # Anti-circularity proof: none of the published INT-122 table values equal round(pyrothermel, 2),
    # passing the exact explicit *_pct moisture values used in production (RH-13).
    for ref in BEHAVE_GOLDEN_REFERENCES:
        assert ref.dead_1h_pct == 8.0
        assert ref.live_woody_pct == 100.0
        out = evaluate_behave_surface_point(
            ref.fuel_model,
            midflame_wind_mps=ref.midflame_wind_mps,
            dead_moisture_class=ref.dead_moisture_class,
            live_moisture_class=ref.live_moisture_class,
            dead_1h_pct=ref.dead_1h_pct,
            dead_10h_pct=ref.dead_10h_pct,
            dead_100h_pct=ref.dead_100h_pct,
            live_herb_pct=ref.live_herb_pct,
            live_woody_pct=ref.live_woody_pct,
            slope_deg=ref.slope_deg,
        )
        ros_ch_h = float((out["ros_mps"] * UREG("m / s")).to("chain / hour").magnitude)
        fl_ft = float((out["flame_length_m"] * UREG("m")).to("ft").magnitude)
        assert not (
            round(ros_ch_h, 2) == ref.expected_ros_ch_per_h
            and round(fl_ft, 2) == ref.expected_flame_length_ft
        ), f"Circular rounded reference detected on {ref.case_id}"

    # Verify explicit custom moisture percentages vs D2L2 preset differ cleanly on FM1.
    fm1_wind_mps = float((5.0 * UREG("mi / hour")).to("m / s").magnitude)
    fm1_int122 = evaluate_behave_surface_point(
        "1",
        midflame_wind_mps=fm1_wind_mps,
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
    )
    fm1_d2l2 = evaluate_behave_surface_point(
        "1",
        midflame_wind_mps=fm1_wind_mps,
        dead_moisture_class=2,
        live_moisture_class=2,
    )
    ros_int122 = float((fm1_int122["ros_mps"] * UREG("m / s")).to("chain / hour").magnitude)
    ros_d2l2 = float((fm1_d2l2["ros_mps"] * UREG("m / s")).to("chain / hour").magnitude)
    assert ros_int122 == pytest.approx(81.08, abs=0.1)
    assert ros_d2l2 == pytest.approx(93.89, abs=0.1)


def test_e6_rh13_moisture_hygiene_and_empty_reference_fail_closed() -> None:
    """RH-13: reject mixed/partial moisture inputs, keep omitted==None consistent, fail on 0/0."""
    fm1_wind_mps = float((5.0 * UREG("mi / hour")).to("m / s").magnitude)

    # Omitted moisture args and explicit (None, None) must agree identically (no 93.89 vs 81.08 drift).
    omitted = evaluate_behave_surface_point("1", midflame_wind_mps=fm1_wind_mps)
    explicit_none = evaluate_behave_surface_point(
        "1",
        midflame_wind_mps=fm1_wind_mps,
        dead_moisture_class=None,
        live_moisture_class=None,
    )
    ros_omitted = float((omitted["ros_mps"] * UREG("m / s")).to("chain / hour").magnitude)
    ros_none = float((explicit_none["ros_mps"] * UREG("m / s")).to("chain / hour").magnitude)
    assert ros_omitted == pytest.approx(81.08, abs=0.1)
    assert ros_none == pytest.approx(ros_omitted, abs=1e-12)

    # Mixing preset classes with explicit percentages must raise ValueError.
    with pytest.raises(ValueError, match="Cannot mix moisture preset classes"):
        evaluate_behave_surface_point(
            "1",
            midflame_wind_mps=fm1_wind_mps,
            dead_moisture_class=3,
            live_moisture_class=1,
            dead_1h_pct=8.0,
            dead_10h_pct=8.0,
            dead_100h_pct=8.0,
            live_herb_pct=100.0,
            live_woody_pct=100.0,
        )

    # Partial preset or partial custom percentages must raise ValueError.
    with pytest.raises(ValueError, match="dead_moisture_class"):
        evaluate_behave_surface_point("1", midflame_wind_mps=fm1_wind_mps, dead_moisture_class=2)
    with pytest.raises(ValueError, match="all five"):
        evaluate_behave_surface_point("1", midflame_wind_mps=fm1_wind_mps, dead_1h_pct=8.0)

    # GoldenReferenceCase rejects mixed or missing moisture inputs.
    with pytest.raises(ValueError, match="cannot mix"):
        GoldenReferenceCase(
            case_id="bad_mixed",
            source_citation="test",
            fuel_model="1",
            dead_moisture_class=2,
            live_moisture_class=2,
            dead_1h_pct=8.0,
            dead_10h_pct=8.0,
            dead_100h_pct=8.0,
            live_herb_pct=100.0,
            live_woody_pct=100.0,
            midflame_wind_mph=5.0,
            expected_ros_ch_per_h=78.0,
            expected_flame_length_ft=4.0,
        )

    # Empty reference set must fail closed (0/0 must NEVER pass).
    empty_res = check_behave_golden_values(references=())
    assert empty_res.status == CheckStatus.FAIL
    assert empty_res.n_cases == 0
    assert empty_res.n_passed == 0
    assert "0/0" in empty_res.summary

    with pytest.raises(ValueError, match="empty reference list"):
        build_e6_reference_contract(references=())


def test_e6_reference_contract_freezes_per_case_tolerances_and_publishes_held_out_fm7() -> None:
    """Finding 3: mutating any scoring input (incl. FM1 tolerance) MUST change contract.sha256(); FM7 published honestly."""
    base_contract = build_e6_reference_contract()
    assert base_contract.population.coverage_policy == E6_REFERENCE_SELECTION_RATIONALE
    assert base_contract.decision.thresholds["selection_rationale"] == E6_REFERENCE_SELECTION_RATIONALE
    assert base_contract.decision.thresholds["per_case_tolerances"]["anderson1982_fm1_int122"]["ros_rel_tol"] == 0.06
    assert base_contract.inference.equivalence_margin == 0.15

    # Mutating FM1's spread tolerance from 6% to 3% MUST change contract.sha256() and fail FM1 (5/6).
    fm1_tighter = BEHAVE_GOLDEN_REFERENCES[0].model_copy(update={"ros_rel_tol": 0.03})
    mutated_refs = (fm1_tighter, *BEHAVE_GOLDEN_REFERENCES[1:])
    mutated_contract = build_e6_reference_contract(references=mutated_refs)
    assert mutated_contract.sha256() != base_contract.sha256()
    diffs = base_contract.diff(mutated_contract)
    assert "decision.thresholds.per_case_tolerances.anderson1982_fm1_int122.ros_rel_tol" in diffs

    mutated_golden = check_behave_golden_values(references=mutated_refs)
    assert mutated_golden.status == CheckStatus.FAIL
    assert mutated_golden.n_passed == 5

    # Mutating equivalence margin or selection rationale also changes digest.
    assert build_e6_reference_contract(equivalence_margin=0.10).sha256() != base_contract.sha256()
    assert (
        build_e6_reference_contract(selection_rationale="custom_rationale").sha256()
        != base_contract.sha256()
    )

    # Held-out FM7 diagnostic (INT-122 p. 10: 20 ch/h, 5 ft vs pyrothermel ~26.12 ch/h, 5.58 ft)
    # must be published transparently as FAIL (+30.61% ROS / +11.63% FL).
    assert len(BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES) == 1
    fm7 = check_behave_held_out_diagnostics()
    assert fm7.status == CheckStatus.FAIL
    assert fm7.n_cases == 1
    assert fm7.n_passed == 0
    assert fm7.cases[0].fuel_model == "7"
    assert fm7.cases[0].ros_signed_rel_error == pytest.approx(0.3061, abs=0.005)
    assert fm7.cases[0].flame_length_signed_rel_error == pytest.approx(0.1163, abs=0.005)
    assert fm7.to_check_result(severity=CheckSeverity.DIAGNOSTIC).severity == CheckSeverity.DIAGNOSTIC


def test_e6_finney_eq13_absolute_length_to_breadth_in_mps_before_symmetry() -> None:
    """Finding 5: Finney (1998) RMRS-RP-4 Eq. 13 must evaluate U directly in m/s (NOT mph)."""
    # Independent absolute L/B reference points BEFORE symmetry checks.
    assert anderson_length_to_breadth(0.0) == pytest.approx(1.0, abs=1e-9)
    assert anderson_length_to_breadth(2.2352) == pytest.approx(1.59015, abs=1e-5)
    assert anderson_length_to_breadth(5.0) == pytest.approx(3.19217, abs=1e-5)
    assert anderson_length_to_breadth(10.0) == pytest.approx(8.0, abs=1e-9)
    with pytest.raises(ValueError, match="non-negative"):
        anderson_length_to_breadth(-0.5)

    lb_check = check_finney_length_to_breadth()
    assert lb_check.status == CheckStatus.PASS
    assert lb_check.n_cases == len(FINNEY_EQ13_LB_REFERENCES) == 4
    assert lb_check.n_passed == 4
    assert check_finney_length_to_breadth(references=()).status == CheckStatus.FAIL

    # With m/s Eq. 13 (L/B = 1.59015), 0-deg flat footprint is 59 burned cells (not 48 from mph bug).
    sim0 = simulate_symmetric_spread_2d(wind_direction_deg=0.0)
    assert sim0["burned_cells"] == 59.0
    assert sim0["length_to_breadth"] == pytest.approx(1.59015, abs=1e-5)


def test_e6_cardinal_wind_rotation_symmetry_clean_passes() -> None:
    """Clean 2D symmetric spread must be exact under 0, 90, 180, and 270 deg wind rotations."""
    res = check_cardinal_wind_rotation_symmetry(fault="none")
    assert res.status == CheckStatus.PASS
    assert res.min_mask_iou == 1.0
    assert res.max_phi_abs_diff < 1e-9
    assert [c.angle_deg for c in res.comparisons] == [90, 180, 270]

    faulty = check_cardinal_wind_rotation_symmetry(fault="ns_upwind_stencil")
    assert faulty.status == CheckStatus.FAIL
    assert faulty.min_mask_iou == pytest.approx(0.4217, abs=1e-3)


def test_e6_orthogonal_fault_injections_caught_for_intended_reasons() -> None:
    """Speed-unit mph bug fails golden while passing rotation; N-S stencil bug fails rotation while passing golden."""
    suite = run_physics_challenge_suite()
    assert suite.suite_passed is True

    # Clean control passes both
    assert suite.clean.golden.status == CheckStatus.PASS
    assert suite.clean.rotation.status == CheckStatus.PASS
    assert suite.clean.overall_status == CheckStatus.PASS

    # Speed-unit mph fault: symmetric (rot PASS), wrong ROS (golden FAIL)
    assert suite.fault_speed_unit_mph.rotation.status == CheckStatus.PASS
    assert suite.fault_speed_unit_mph.golden.status == CheckStatus.FAIL
    assert suite.fault_speed_unit_mph.golden.max_ros_rel_error > 0.30
    assert suite.fault_speed_unit_mph.overall_status == CheckStatus.FAIL

    # North-south upwind stencil fault: point ROS right (golden PASS), rotated grid wrong (rot FAIL)
    assert suite.fault_ns_upwind_stencil.golden.status == CheckStatus.PASS
    assert suite.fault_ns_upwind_stencil.rotation.status == CheckStatus.FAIL
    assert suite.fault_ns_upwind_stencil.rotation.min_mask_iou < 0.90
    assert suite.fault_ns_upwind_stencil.overall_status == CheckStatus.FAIL


def test_e6_arm_binding_refuses_misattribution_and_synthetic_spread_separates_evaluations() -> None:
    """E6 must bind 8-fire HH full_perimeter strictly and treat 3x area warning as diagnostic."""
    # Exact match passes
    assert_e6_arm_binding(
        arm_id="full_perimeter",
        weather_arm="HH",
        cohort_slugs=CALIFORNIA_8FIRE_SLUGS,
    )
    # Swapping arm, weather product, or cohort raises ContractMismatchError
    with pytest.raises(ContractMismatchError):
        assert_e6_arm_binding(
            arm_id="goes_only",
            weather_arm="HH",
            cohort_slugs=CALIFORNIA_8FIRE_SLUGS,
        )
    with pytest.raises(ContractMismatchError):
        assert_e6_arm_binding(
            arm_id="full_perimeter",
            weather_arm="GG",
            cohort_slugs=CALIFORNIA_8FIRE_SLUGS,
        )
    with pytest.raises(ContractMismatchError):
        assert_e6_arm_binding(
            arm_id="full_perimeter",
            weather_arm="HH",
            cohort_slugs=CALIFORNIA_8FIRE_SLUGS[:4],
        )

    syn = run_e6_synthetic_spread_audit()
    assert syn.reference_cases.suite_passed is True
    assert syn.historical_spread.resolved is True
    assert syn.point_calculation_establishes_forecast_skill is False
    assert syn.maui_excluded_from_california_totals is True
    assert syn.historical_spread.diagnostic_area_warning_threshold == DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD
    assert syn.historical_spread.diagnostic_area_warning_severity == CheckSeverity.DIAGNOSTIC.value
    assert "full_perimeter" in syn.historical_spread.arm_summaries
    assert syn.historical_spread.arm_summaries["goes_only"].vs_rot180 is not None
    assert syn.historical_spread.arm_summaries["goes_only"].vs_uniform_collar is not None


def test_e6_missing_archive_preserves_reference_cases_and_marks_spread_unresolved(tmp_path: Path) -> None:
    """Missing archive leaves E6 reference cases intact while marking historical spread unresolved."""
    res = run_e6_study(tmp_path)
    assert res.reference_cases.suite_passed is True
    assert res.historical_spread.resolved is False
    assert res.historical_spread.missing_inputs == list(E6_REQUIRED_FILES)


def test_e6_single_typed_physics_spec_drives_both_contract_hashing_and_execution(
    tmp_path: Path,
) -> None:
    """Astra Finding 5: contract and runner must execute from the same E6PhysicsSpec and fail closed on conflicts."""
    strict_refs = (
        BEHAVE_GOLDEN_REFERENCES[0].model_copy(update={"ros_rel_tol": 0.03}),
        *BEHAVE_GOLDEN_REFERENCES[1:],
    )
    spec = E6PhysicsSpec(
        references=strict_refs,
        held_out_references=(),
        rotation=E6RotationSpec(midflame_wind_mps=5.0),
    )
    contract = build_e6_reference_contract(spec=spec)
    contract_from_kwargs = build_e6_reference_contract(
        references=strict_refs,
        rotation_midflame_wind_mps=5.0,
        held_out_references=(),
    )
    assert contract.sha256() == contract_from_kwargs.sha256()

    # Round-trip decode from EvaluationContract reproduces identical scoring spec.
    decoded = extract_e6_physics_spec(contract)
    assert decoded.canonical_scoring_dict() == spec.canonical_scoring_dict()

    # Both (references=None, reference_contract=contract) and (references=strict_refs, reference_contract=contract)
    # MUST execute the exact contract settings (FM1 tol=0.03, wind=5.0 m/s, 0 held-out cases) and agree identically!
    report_from_contract = run_e6_study(tmp_path, reference_contract=contract)
    report_with_matching_refs = run_e6_study(
        tmp_path, references=strict_refs, reference_contract=contract
    )
    for report in (report_from_contract, report_with_matching_refs):
        suite = report.reference_cases
        assert suite.reference_contract_sha256 == contract.sha256()
        assert suite.clean.golden.cases[0].ros_rel_tol == pytest.approx(0.03, abs=1e-12)
        assert suite.clean.golden.n_passed == 5
        assert suite.clean.golden.status == CheckStatus.FAIL
        assert suite.clean.rotation.midflame_wind_mps == pytest.approx(5.0, abs=1e-12)
        assert suite.clean.rotation.status == CheckStatus.PASS
        assert suite.held_out_diagnostics.n_cases == 0
        assert suite.held_out_diagnostics.status == CheckStatus.NOT_APPLICABLE
        assert suite.suite_passed is False
        verify_e6_report_matches_contract(report, contract)

    # Conflicting explicit override arguments alongside reference_contract MUST raise ValueError immediately.
    with pytest.raises(ValueError, match="conflict"):
        run_e6_study(tmp_path, references=BEHAVE_GOLDEN_REFERENCES, reference_contract=contract)
    with pytest.raises(ValueError, match="conflict"):
        run_e6_study(tmp_path, rotation_midflame_wind_mps=2.2352, reference_contract=contract)
    with pytest.raises(ValueError, match="conflict"):
        run_e6_study(
            tmp_path,
            held_out_references=BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES,
            reference_contract=contract,
        )
    with pytest.raises(ValueError, match="conflict"):
        run_physics_challenge_suite(spec=E6PhysicsSpec(), contract=contract)
    with pytest.raises(ValueError, match="conflict"):
        build_e6_reference_contract(spec=spec, rotation_midflame_wind_mps=2.2352)

    # Report/suite executed under default contract must fail closed when checked against strict contract.
    default_report = run_e6_study(tmp_path)
    with pytest.raises(ValueError, match="do not match reference EvaluationContract"):
        verify_e6_report_matches_contract(default_report, contract)
    with pytest.raises(ValueError, match="do not match reference EvaluationContract"):
        verify_e6_suite_matches_contract(default_report.reference_cases, contract)

    # Tampering with contract internal consistency (truth_hash or per_case_tolerances) fails closed.
    bad_hash_contract = contract.model_copy(
        update={"population": contract.population.model_copy(update={"truth_hash": "0" * 64})}
    )
    with pytest.raises(ValueError, match="truth_hash"):
        extract_e6_physics_spec(bad_hash_contract)
    tampered_tols = dict(contract.decision.thresholds)
    tampered_tols["per_case_tolerances"] = {
        **tampered_tols["per_case_tolerances"],
        "anderson1982_fm1_int122": {"ros_rel_tol": 0.99, "flame_length_rel_tol": 0.06},
    }
    bad_tol_contract = contract.model_copy(
        update={"decision": contract.decision.model_copy(update={"thresholds": tampered_tols})}
    )
    with pytest.raises(ValueError, match="per_case_tolerances"):
        extract_e6_physics_spec(bad_tol_contract)


# ---------------------------------------------------------------------------
# 2. E3: Eaton <-> Palisades Bidirectional Transfer & n=2 Generalization Guard
# ---------------------------------------------------------------------------


def test_e3_synthetic_keeps_both_directions_visible_and_refuses_statewide_equivalence() -> None:
    """E3 keeps Eaton->Palisades & Palisades->Eaton visible and refuses statewide claims from n=2."""
    res = run_e3_synthetic_demo()
    assert res.resolved is True
    assert res.evidence_level == EvidenceLevel.L1_INTEGRITY
    assert res.n_incidents == 2
    assert res.statewide_equivalence_allowed is False
    assert res.statewide_claim_decision.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert "insufficient_independent_units:2<5" in res.statewide_claim_decision.blocking_reasons

    families = {v.family for v in res.variants}
    assert {"dnbr", "boosted_trees", "cnn", "clay", "prithvi_20m", "spectral_fusion_clay"} <= families
    for v in res.variants:
        assert v.eaton_to_palisades_auc > 0.0
        assert v.palisades_to_eaton_auc > 0.0
    assert res.controls is not None
    assert res.controls.shift_100m_control_passed is True
    assert res.controls.shift_100m_auc_drop is not None and res.controls.shift_100m_auc_drop > 0.05

    # Even with a generous equivalence margin, n=2 must remain INSUFFICIENT_EVIDENCE
    forced_eq = evaluate_e3_statewide_claim(
        claim_id="e3_forced_eq",
        descriptive_diff=0.0005,
        n_incidents=2,
        min_independent_units=5,
        primary_rule="equivalence",
        equivalence_margin=0.05,
    )
    assert forced_eq.state == ClaimState.INSUFFICIENT_EVIDENCE


def test_e3_refuses_mismatched_endpoint_or_imagery_pairing() -> None:
    """Pairing E3 variants across mismatched endpoints or imagery raises ContractMismatchError."""
    c1 = build_e3_transfer_contract(endpoint="overall_Q12_vs_Q34", imagery_product="s2_jan2025")
    c2 = build_e3_transfer_contract(endpoint="Q2_vs_Q4", imagery_product="s2_jan2025")
    c3 = build_e3_transfer_contract(endpoint="overall_Q12_vs_Q34", imagery_product="naip_2025")

    assert_e3_matched_pairing(c1, build_e3_transfer_contract(endpoint="overall_Q12_vs_Q34", imagery_product="s2_jan2025"))
    with pytest.raises(ContractMismatchError):
        assert_e3_matched_pairing(c1, c2)
    with pytest.raises(ContractMismatchError):
        assert_e3_matched_pairing(c1, c3)


def test_e3_missing_archive_marked_unresolved(tmp_path: Path) -> None:
    res = run_e3_study(tmp_path)
    assert res.resolved is False
    assert res.missing_inputs == list(E3_REQUIRED_FILES)
    assert res.statewide_claim_decision.state == ClaimState.INSUFFICIENT_EVIDENCE


# ---------------------------------------------------------------------------
# 3. E4: Pre-Fire Geometry, Edge-Gap, Canopy Transfer & Missingness Audit
# ---------------------------------------------------------------------------


def test_e4_synthetic_trains_2021_22_evals_2024_25_and_exposes_missingness() -> None:
    """E4 synthetic demo fits 2021-22 -> 2024-25, flags confounded missingness, and reports sensitivity."""
    res = run_e4_synthetic_demo()
    assert res.resolved is True
    assert res.evidence_level == EvidenceLevel.L3_MODEL_REPLAY
    assert res.train_years == (2021, 2022)
    assert res.eval_years == (2024, 2025)
    assert res.input_audit is not None
    assert res.input_audit.canopy_cutoff_clean is True
    assert "zone0_canopy_cover" in res.input_audit.nodata_target_leakage_flagged_features
    assert len(res.input_audit.missing_lidar_incidents) == 2

    # All four conceptual feature tiers present
    assert set(res.arm_mean_auroc_new_fold.keys()) >= {
        "building_density",
        "geometry_alone",
        "geometry_plus_edge_gap",
        "geometry_plus_canopy_lf",
        "geometry_plus_canopy_3dep",
    }
    assert res.missingness_sensitivity is not None
    assert res.missingness_sensitivity.all_new_fires_n == 8
    assert res.missingness_sensitivity.lidar_only_fires_n == 6
    assert "sampled" in res.population_scope.lower()

    # Check prioritization delta and claim decisions are populated
    comp_ids = {c.comparison_id for c in res.comparisons}
    assert {"edge_gap_vs_geometry", "canopy_3dep_vs_geometry", "canopy_3dep_vs_lf_only"} <= comp_ids


def test_e4_missing_archive_marked_unresolved(tmp_path: Path) -> None:
    res = run_e4_study(tmp_path)
    assert res.resolved is False
    assert res.missing_inputs == list(E4_REQUIRED_FILES)


# ---------------------------------------------------------------------------
# 4. Hygiene & Optional Real Local Archive Integration (via FIRE_ARCHIVE)
# ---------------------------------------------------------------------------


def test_m3_modules_contain_zero_hardcoded_workstation_paths() -> None:
    """All M3 source and test files must contain zero workstation absolute paths."""
    repo_root = Path(__file__).resolve().parents[1]
    files = [
        repo_root / "src/honua_fire/checks/physics_golden.py",
        repo_root / "src/honua_fire/studies/e3_eaton_palisades.py",
        repo_root / "src/honua_fire/studies/e4_prefire_gap.py",
        repo_root / "src/honua_fire/studies/e6_physics_and_spread.py",
        Path(__file__).resolve(),
    ]
    pat = re.compile(r"/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|[A-Za-z]:\\")
    for fpath in files:
        text = fpath.read_text(encoding="utf-8")
        # Exclude this regex literal line itself when scanning test file
        cleaned = "\n".join(line for line in text.splitlines() if "re.compile(" not in line)
        assert pat.search(cleaned) is None, f"Workstation path found in {fpath.name}"


def test_m3_optional_local_archive_reconciliation() -> None:
    """When FIRE_ARCHIVE is set locally, reconcile archived E3, E4, and E6 cleanly offline."""
    archive_env = os.environ.get("FIRE_ARCHIVE")
    if not archive_env or not Path(archive_env).exists():
        pytest.skip("FIRE_ARCHIVE not set; skipping optional local California archive replay.")

    archive_root = Path(archive_env)

    # E6 historical 8-fire HH full_perimeter binding (0.2550 / 8.69) + L1_INTEGRITY summary discipline
    e6 = run_e6_study(archive_root)
    assert e6.reference_cases.suite_passed is True
    assert e6.historical_spread.resolved is True
    assert e6.historical_spread.evidence_level == EvidenceLevel.L1_INTEGRITY
    assert e6.historical_spread.bound_baseline_mean_dice == pytest.approx(0.2550, abs=0.0005)
    assert e6.historical_spread.bound_baseline_mean_area_ratio == pytest.approx(8.69, abs=0.02)
    assert e6.historical_spread.wave1_reconciliation is not None
    assert e6.historical_spread.wave1_reconciliation.reconciled is True
    gated = e6.historical_spread.arm_summaries["viirs_only_gated"]
    assert gated.claim_vs_rot180 is not None
    assert gated.claim_vs_rot180.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert "spread_perimeter_masks_not_archived_L1_summary_only" in gated.claim_vs_rot180.blocking_reasons

    # E3 Eaton <-> Palisades (30,378 roofs, n=2 statewide claim blocked)
    e3 = run_e3_study(archive_root)
    assert e3.resolved is True
    assert e3.n_roofs_total == 30378
    assert e3.statewide_claim_decision.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert e3.controls is not None and e3.controls.shift_100m_control_passed is True

    # E4 pre-fire (8 new fires, 2 missing-LiDAR incidents, target-dependent NoData flagged)
    e4 = run_e4_study(archive_root)
    assert e4.resolved is True
    assert e4.evidence_level == EvidenceLevel.L2_METRIC_REPLAY
    assert e4.input_audit is not None
    assert e4.input_audit.canopy_cutoff_clean is True
    assert e4.input_audit.lf_ch_div10_verified is True
    assert e4.input_audit.missing_lidar_incidents == ["Borel", "Nixon"]
    assert "zone0_canopy_cover" in e4.input_audit.nodata_target_leakage_flagged_features
    assert e4.missingness_sensitivity is not None
    assert e4.missingness_sensitivity.all_new_fires_n == 8
    assert e4.missingness_sensitivity.lidar_only_fires_n == 6
