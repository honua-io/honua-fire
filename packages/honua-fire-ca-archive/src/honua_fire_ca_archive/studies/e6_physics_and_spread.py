"""E6: Physical Reference Benchmarks & Historical 8-Fire Active-Front Spread Audit.

Implements Plan v4 Section 3 (E6) by strictly separating two independent evaluations:
1. Reference cases (``PhysicsChallengeSuiteResult``):
   - Six selected INT-122 cases (exploratory regression check) from USDA Forest Service
     Anderson (1982, GTR INT-122) at 5 mi/h midflame wind, 8% dead moisture, 100% live
     moisture, 0% slope, with all case IDs, parameters, units, conditions, per-case
     tolerances, selection rationale, aggregate statistic, and equivalence margin frozen
     in ``EvaluationContract`` via ``build_e6_reference_contract`` BEFORE scoring.
   - Transparent held-out fuel-model scope diagnostic (FM7, Anderson 1982 INT-122 p. 10)
     published honestly even though it exceeds the 6-case exploratory tolerances.
   - Independent absolute Finney (1998, RMRS-RP-4 Eq. 13) length-to-breadth checks in m/s
     followed by 4-cardinal (0, 90, 180, 270 deg) wind-rotation symmetry on a symmetric grid.
   - Paired clean + injected ``mph`` speed-unit error + injected N-S upwind stencil error.
2. Historical spread audit (``E6HistoricalSpreadAudit``):
   - Reconciles ``p4_active_front/results.json`` (Wave-1 primary 3-fire + soft-collar
     falsification controls) with ``w2_active_front_v2/results.json`` (Wave-2 8-fire
     HH/GG/CC active-front study).
   - Binds mean growth Dice ``0.2550`` and mean area ratio ``8.69`` strictly to the
     8-fire HH ``full_perimeter`` arm only via an immutable ``EvaluationContract``
     (refuses misattribution to other arms/cohorts).
   - Evaluates candidate arms against both 180-deg rotated and uniform-collar controls
     with fixed-seed paired cluster bootstrap across the 8 fires.
   - Reports per-fire results, fallback use, and the diagnostic ``3x`` area-ratio warning
     (explicitly treated as a diagnostic threshold, never operational certification).
   - Explicitly states that a correct point calculation cannot establish forecast skill
     and keeps Maui strictly outside California evidence totals.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.checks.physics_golden import (
    BEHAVE_GOLDEN_REFERENCES as BEHAVE_GOLDEN_REFERENCES,
)
from honua_fire.checks.physics_golden import (
    BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES as BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES,
)
from honua_fire.checks.physics_golden import (
    E6_REFERENCE_SELECTION_RATIONALE as E6_REFERENCE_SELECTION_RATIONALE,
)
from honua_fire.checks.physics_golden import (
    FINNEY_EQ13_LB_REFERENCES as FINNEY_EQ13_LB_REFERENCES,
)
from honua_fire.checks.physics_golden import (
    E6PhysicsSpec as E6PhysicsSpec,
)
from honua_fire.checks.physics_golden import (
    E6RotationSpec as E6RotationSpec,
)
from honua_fire.checks.physics_golden import (
    FinneyLBReferenceCase,
    GoldenReferenceCase,
    PhysicsChallengeSuiteResult,
    run_physics_challenge_suite,
)
from honua_fire.checks.physics_golden import (
    build_e6_reference_contract as build_e6_reference_contract,
)
from honua_fire.checks.physics_golden import (
    extract_e6_physics_spec as extract_e6_physics_spec,
)
from honua_fire.checks.physics_golden import (
    verify_e6_suite_matches_contract as verify_e6_suite_matches_contract,
)
from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    sha256_canonical,
)
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    PairedClusterBootstrapResult,
    evaluate_claim_decision,
    paired_cluster_bootstrap_equal,
)

E6_REQUIRED_FILES: tuple[str, ...] = (
    "p4_active_front/results.json",
    "w2_active_front_v2/results.json",
)

# NIFC IR windows from the archived Wave-2 case metadata. Freeze their UTC
# endpoints independently of the result files so shifted dates fail closed.
_IR_WINDOWS_UTC = {
    "boone": ("2024-09-04T20:14:00Z", "2024-09-05T20:15:00Z"),
    "hill": ("2024-07-16T18:47:29Z", "2024-07-17T19:45:00Z"),
    "tennant": ("2021-06-29T23:05:00Z", "2021-06-30T23:30:00Z"),
    "boise": ("2024-08-10T05:29:11Z", "2024-08-11T10:30:00Z"),
    "shelly": ("2024-07-09T05:10:00Z", "2024-07-10T07:59:00Z"),
    "basin": ("2024-06-30T02:45:00Z", "2024-07-01T00:45:00Z"),
    "line": ("2024-09-29T14:23:00Z", "2024-09-30T15:30:42Z"),
    "park": ("2024-07-28T17:30:00Z", "2024-07-29T11:08:22Z"),
}
CALIFORNIA_8FIRE_SLUGS: tuple[str, ...] = tuple(_IR_WINDOWS_UTC)
DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD = 3.0


def _window_hours(slug: str) -> float:
    initial, target = _IR_WINDOWS_UTC[slug]
    duration = datetime.fromisoformat(target) - datetime.fromisoformat(initial)
    return round(duration.total_seconds() / 3600, 3)


def _validate_ir_windows(cases: dict[str, Any]) -> None:
    for slug, endpoints in _IR_WINDOWS_UTC.items():
        case = cases[slug]
        meta = case.get("meta", {})
        if (
            (meta.get("initial_map"), meta.get("target_map")) != endpoints
            or case.get("duration_h") != _window_hours(slug)
        ):
            raise ValueError(f"E6 {slug} IR map timestamps or duration differ from the frozen window.")


def build_e6_spread_contract(
    *,
    arm_id: str,
    weather_arm: str = "HH",
    cohort_slugs: tuple[str, ...] = CALIFORNIA_8FIRE_SLUGS,
    comparator_id: str = "full_perimeter",
    truth_hash: str = "archive_w2_active_front_v2",
) -> EvaluationContract:
    """Create an immutable EvaluationContract binding an E6 spread arm strictly to its scope."""
    return EvaluationContract(
        contract_id=f"e6_spread_{weather_arm}_{arm_id}_vs_{comparator_id}_{len(cohort_slugs)}fires",
        study_id="E6",
        population=PopulationContract(
            task="fire_spread_physics",
            endpoint="growth_dice_and_area_ratio",
            label_version="nifc_ir_perimeter_pairs_v2",
            ordered_unit_ids=cohort_slugs,
            truth_hash=truth_hash,
            eligible_roster=cohort_slugs,
            exclusions={"maui_lahaina": "Non-California scenario excluded from CA evidence totals"},
            missing_data_rules="fallback_to_full_perimeter_when_thermal_insufficient",
            coverage_policy="all_eligible_california_fire_windows",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario=f"california_historical_spread_{len(cohort_slugs)}fires",
            prediction_origin_per_unit="initial_map_utc " + ", ".join(
                f"{slug}={_IR_WINDOWS_UTC[slug][0]}" for slug in cohort_slugs
            ),
            cutoff="initial_map_utc",
            horizon="growth to target_map_utc " + ", ".join(
                f"{slug}={_window_hours(slug):.3f}h ({_IR_WINDOWS_UTC[slug][1]})"
                for slug in cohort_slugs
            ),
            product_vintage=f"weather_arm_{weather_arm}",
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            folds="independent_fire_windows",
            incident_groups=cohort_slugs,
            spatial_buffers="fire_domain_isolated",
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version="wave2_active_front_v2",
            operating_budget="single_deterministic_spread_integration",
            thresholds={"diagnostic_area_ratio_warning": DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD},
            fallback_policy="explicit_branch_tracking",
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="growth_dice_v1",
            units="dice_coefficient",
            direction=MetricDirection.HIGHER_IS_BETTER,
            weights="equal_fire",
            aggregation="equal_fire_mean",
            resampling_unit="fire_window",
            seed=20261213,
            n_bootstrap=2000,
            interval_method="paired_cluster_bootstrap",
            test_family="directional",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=(
                "g2_physics_behave_golden",
                "g2_physics_wind_rotation_symmetry",
                "g5_comparison_controls_and_arm_binding",
                "g6_interpretation_diagnostic_thresholds",
            ),
            required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features={"arm_id": arm_id, "weather_arm": weather_arm},
    )


def assert_e6_arm_binding(
    *,
    arm_id: str,
    weather_arm: str,
    cohort_slugs: tuple[str, ...],
    expected_arm_id: str = "full_perimeter",
    expected_weather_arm: str = "HH",
    expected_cohort_slugs: tuple[str, ...] = CALIFORNIA_8FIRE_SLUGS,
) -> None:
    """Refuse misattributing an arm's historical reference values to a different arm/weather/cohort."""
    expected_contract = build_e6_spread_contract(
        arm_id=expected_arm_id,
        weather_arm=expected_weather_arm,
        cohort_slugs=expected_cohort_slugs,
        comparator_id=expected_arm_id,
    )
    actual_contract = build_e6_spread_contract(
        arm_id=arm_id,
        weather_arm=weather_arm,
        cohort_slugs=cohort_slugs,
        comparator_id=arm_id,
    )
    expected_contract.assert_comparable(actual_contract)


class PerFireSpreadRecord(BaseModel):
    """Per-fire metrics, fallback state, and diagnostic 3x area warning."""

    model_config = ConfigDict(frozen=True)

    fire_slug: str
    cohort: str
    arm_id: str
    weather_arm: str
    dice: float
    area_ratio: float
    precision: float | None = None
    recall: float | None = None
    fallback_branch: str
    used_fallback: bool
    area_ratio_warning_3x: bool
    rot180_dice: float | None = None
    uniform_collar_dice: float | None = None


class E6ArmSpreadSummary(BaseModel):
    """Aggregated 8-fire HH summary for one spread arm with control comparisons and 3x diagnostic."""

    model_config = ConfigDict(frozen=True)

    arm_id: str
    weather_arm: str
    n_fires: int
    mean_dice: float
    mean_area_ratio: float
    n_fires_exceeding_3x_area: int
    frac_fires_exceeding_3x_area: float
    mean_dice_within_3x_subset: float | None
    n_fires_using_fallback: int
    per_fire: list[PerFireSpreadRecord]
    vs_rot180: PairedClusterBootstrapResult | None = None
    vs_uniform_collar: PairedClusterBootstrapResult | None = None
    claim_vs_rot180: ClaimDecision | None = None
    claim_vs_uniform_collar: ClaimDecision | None = None


class E6Wave1Reconciliation(BaseModel):
    """Reconciliation summary connecting Wave-1 p4_active_front to Wave-2 active_front_v2."""

    model_config = ConfigDict(frozen=True)

    p4_primary_3fire_hh_full_perimeter_dice: float
    p4_primary_3fire_hh_full_perimeter_area_ratio: float
    p4_soft_collar_hh_dice: float
    p4_uniform_collar_hh_dice: float
    p4_rot180_soft_collar_hh_dice: float
    p4_boone_hh_dice: float
    w2_parity_live_boone_hh_dice: float | None = None
    w2_parity_wave1_ref_dice: float | None = None
    w2_parity_abs_diff: float | None = None
    reconciled: bool


class E6HistoricalSpreadAudit(BaseModel):
    """Historical active-front spread evaluation (strictly separated from point reference cases)."""

    model_config = ConfigDict(frozen=True)

    resolved: bool
    evidence_level: EvidenceLevel
    missing_inputs: list[str] = Field(default_factory=list)
    input_digests: dict[str, str] = Field(default_factory=dict)
    bound_baseline_contract_sha256: str | None = None
    bound_baseline_arm: str = "HH:full_perimeter:8fires"
    bound_baseline_mean_dice: float | None = None
    bound_baseline_mean_area_ratio: float | None = None
    diagnostic_area_warning_threshold: float = DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD
    diagnostic_area_warning_severity: str = CheckSeverity.DIAGNOSTIC.value
    diagnostic_area_warning_note: str = (
        "Proposed 3x area-ratio threshold is a diagnostic flag only until justified for a task; "
        "it does not certify operational readiness."
    )
    wave1_reconciliation: E6Wave1Reconciliation | None = None
    arm_summaries: dict[str, E6ArmSpreadSummary] = Field(default_factory=dict)
    maui_excluded_from_california_totals: bool = True
    point_calculation_establishes_forecast_skill: bool = False
    check_results: list[CheckResult] = Field(default_factory=list)


class E6StudyResult(BaseModel):
    """Complete E6 output separating (1) independent reference cases and (2) historical spread."""

    model_config = ConfigDict(frozen=True)

    study_id: str = "E6"
    reference_cases: PhysicsChallengeSuiteResult
    historical_spread: E6HistoricalSpreadAudit
    point_calculation_establishes_forecast_skill: bool = False
    maui_excluded_from_california_totals: bool = True
    caveats: list[str] = Field(default_factory=list)


def _wave1_reconciliation(p4: dict[str, Any], part1: dict[str, Any]) -> E6Wave1Reconciliation:
    """Cross-check archived and live Boone HH Dice before attributing parity."""
    p4_b = p4["part_b_active_front_experiment"]
    p4_fp_hh = p4_b["primary_3fire_summary"]["full_perimeter"]["arms"]["HH"]
    p4_soft_hh = p4_b["soft_collar_falsification_controls"]["summary_primary_3fire"]["HH"]
    archived = float(p4_b["cases"]["boone"]["initializations"]["full_perimeter"]["arms"]["HH"]["dice"])
    summary = float(p4_fp_hh["per_fire_dice"]["boone"])
    imported = float(part1["cases"]["boone"]["ladder"]["full_perimeter"]["HH"]["dice"])
    parity = part1.get("wave1_parity_check") or {}
    live = parity.get("live_boone_HH_dice")
    reported_ref = parity.get("wave1_ref_dice")
    # The comparison is against the original Wave-1 case, never a cached difference.
    parity_diff = abs(float(live) - archived) if live is not None else None
    reconciled = (
        parity_diff is not None
        and parity_diff < 1e-4
        and 0.0 <= live <= 1.0
        and 0.0 <= archived <= 1.0
        and archived == summary == imported == reported_ref
        and parity.get("abs_diff") == round(parity_diff, 6)
    )

    return E6Wave1Reconciliation(
        p4_boone_hh_dice=archived,
        w2_parity_live_boone_hh_dice=live,
        w2_parity_wave1_ref_dice=reported_ref,
        p4_primary_3fire_hh_full_perimeter_dice=float(p4_fp_hh["mean_dice"]),
        p4_primary_3fire_hh_full_perimeter_area_ratio=float(p4_fp_hh["mean_area_ratio"]),
        p4_soft_collar_hh_dice=float(p4_soft_hh["viirs_soft_frp_collar_mean3"]),
        p4_uniform_collar_hh_dice=float(p4_soft_hh["uniform_collar_matched_mean3"]),
        p4_rot180_soft_collar_hh_dice=float(p4_soft_hh["rotated_soft_collar_180_mean3"]),
        w2_parity_abs_diff=parity_diff,
        reconciled=reconciled,
    )


def _evaluate_spread_from_dicts(
    p4: dict[str, Any],
    w2: dict[str, Any],
    *,
    input_digests: dict[str, str],
) -> E6HistoricalSpreadAudit:
    part1 = w2["part1_active_front_v2"]
    cases = part1["cases"]
    fire_slugs = tuple(s for s in CALIFORNIA_8FIRE_SLUGS if s in cases)
    if len(fire_slugs) != len(CALIFORNIA_8FIRE_SLUGS):
        raise ValueError(
            f"Expected all 8 California fires {CALIFORNIA_8FIRE_SLUGS}, found {fire_slugs}."
        )

    _validate_ir_windows(cases)

    truth_hash = sha256_canonical(input_digests)
    baseline_contract = build_e6_spread_contract(
        arm_id="full_perimeter",
        weather_arm="HH",
        cohort_slugs=fire_slugs,
        comparator_id="full_perimeter",
        truth_hash=truth_hash,
    )

    wave1_rec = _wave1_reconciliation(p4, part1)
    reconciled = wave1_rec.reconciled
    parity_status = CheckStatus.PASS if reconciled else CheckStatus.FAIL
    arms_to_audit = (
        "full_perimeter",
        "viirs_only_raw",
        "viirs_only_gated",
        "goes_only",
        "goes_plus_viirs_active",
        "goes_plus_viirs_soft",
    )

    arm_summaries: dict[str, E6ArmSpreadSummary] = {}
    for arm_id in arms_to_audit:
        per_fire: list[PerFireSpreadRecord] = []
        cand_dices: list[float] = []
        rot_dices: list[float] = []
        uni_dices: list[float] = []
        has_controls = True

        for slug in fire_slugs:
            c = cases[slug]
            ladder = c["ladder"]
            arm_entry = ladder[arm_id]["HH"]
            dice = float(arm_entry["dice"])
            area_ratio = float(arm_entry["area_ratio"])

            # Determine fallback usage transparently
            gv_branch = str(c.get("gv_branch", "unknown"))
            if arm_id == "viirs_only_gated":
                used_fallback = not bool(c.get("viirs_dense_fresh", False))
            elif arm_id == "goes_only":
                used_fallback = not bool(c.get("goes_sufficient", False))
            elif arm_id in ("goes_plus_viirs_active", "goes_plus_viirs_soft"):
                used_fallback = "fallback" in gv_branch.lower() or not (
                    bool(c.get("viirs_dense_fresh", False)) or bool(c.get("goes_sufficient", False))
                )
            else:
                used_fallback = False

            rot_key = f"{arm_id}__rot180"
            uni_key = f"{arm_id}__uniform_collar"
            rot_val: float | None = None
            uni_val: float | None = None
            if rot_key in ladder and "HH" in ladder[rot_key]:
                rot_val = float(ladder[rot_key]["HH"]["dice"])
                rot_dices.append(rot_val)
            else:
                has_controls = False
            if uni_key in ladder and "HH" in ladder[uni_key]:
                uni_val = float(ladder[uni_key]["HH"]["dice"])
                uni_dices.append(uni_val)
            else:
                has_controls = False

            cand_dices.append(dice)
            per_fire.append(
                PerFireSpreadRecord(
                    fire_slug=slug,
                    cohort=str(c.get("cohort", "california")),
                    arm_id=arm_id,
                    weather_arm="HH",
                    dice=dice,
                    area_ratio=area_ratio,
                    precision=float(arm_entry["precision"]) if "precision" in arm_entry else None,
                    recall=float(arm_entry["recall"]) if "recall" in arm_entry else None,
                    fallback_branch=gv_branch,
                    used_fallback=used_fallback,
                    area_ratio_warning_3x=area_ratio > DIAGNOSTIC_AREA_RATIO_WARNING_THRESHOLD,
                    rot180_dice=rot_val,
                    uniform_collar_dice=uni_val,
                )
            )

        mean_dice = float(np.mean([r.dice for r in per_fire]))
        mean_ar = float(np.mean([r.area_ratio for r in per_fire]))
        exceed_3x = [r for r in per_fire if r.area_ratio_warning_3x]
        within_3x = [r.dice for r in per_fire if not r.area_ratio_warning_3x]
        mean_within_3x = float(np.mean(within_3x)) if within_3x else None
        n_fallback = sum(1 for r in per_fire if r.used_fallback)

        vs_rot: PairedClusterBootstrapResult | None = None
        vs_uni: PairedClusterBootstrapResult | None = None
        claim_rot: ClaimDecision | None = None
        claim_uni: ClaimDecision | None = None
        if has_controls and len(rot_dices) == len(fire_slugs) and len(uni_dices) == len(fire_slugs):
            vs_rot = paired_cluster_bootstrap_equal(
                list(fire_slugs),
                cand_dices,
                rot_dices,
                metric_name="growth_dice_vs_rot180",
                units="dice",
                higher_is_better=True,
                n_bootstrap=baseline_contract.inference.n_bootstrap,
                seed=baseline_contract.inference.seed,
                alpha=baseline_contract.inference.alpha,
            )
            vs_uni = paired_cluster_bootstrap_equal(
                list(fire_slugs),
                cand_dices,
                uni_dices,
                metric_name="growth_dice_vs_uniform_collar",
                units="dice",
                higher_is_better=True,
                n_bootstrap=baseline_contract.inference.n_bootstrap,
                seed=baseline_contract.inference.seed,
                alpha=baseline_contract.inference.alpha,
            )
            # Per Plan v4 Sec 2 ("A results JSON alone supports an attributed historical summary at most")
            # and Sec 8 ("Do not count historical summary imports as reruns"), L1_INTEGRITY imports from
            # results.json carry an explicit missing_evidence_reason so claims stay INSUFFICIENT_EVIDENCE
            # until row/perimeter-level L2 replay artifacts exist, while preserving paired diagnostics.
            l1_reason = ["spread_perimeter_masks_not_archived_L1_summary_only"]
            claim_rot = evaluate_claim_decision(
                claim_id=f"e6_hh_{arm_id}_vs_rot180",
                required_checks={"g5_controls": parity_status},
                missing_evidence_reasons=l1_reason,
                oriented_effect=vs_rot.oriented_effect,
                ci_low=vs_rot.oriented_ci_low,
                ci_high=vs_rot.oriented_ci_high,
                primary_rule="directional",
                n_independent_units=len(fire_slugs),
                min_independent_units=5,
                is_exploratory=True,
            )
            claim_uni = evaluate_claim_decision(
                claim_id=f"e6_hh_{arm_id}_vs_uniform_collar",
                required_checks={"g5_controls": parity_status},
                missing_evidence_reasons=l1_reason,
                oriented_effect=vs_uni.oriented_effect,
                ci_low=vs_uni.oriented_ci_low,
                ci_high=vs_uni.oriented_ci_high,
                primary_rule="directional",
                n_independent_units=len(fire_slugs),
                min_independent_units=5,
                is_exploratory=True,
            )

        arm_summaries[arm_id] = E6ArmSpreadSummary(
            arm_id=arm_id,
            weather_arm="HH",
            n_fires=len(per_fire),
            mean_dice=round(mean_dice, 6),
            mean_area_ratio=round(mean_ar, 4),
            n_fires_exceeding_3x_area=len(exceed_3x),
            frac_fires_exceeding_3x_area=round(len(exceed_3x) / len(per_fire), 4),
            mean_dice_within_3x_subset=round(mean_within_3x, 6) if mean_within_3x is not None else None,
            n_fires_using_fallback=n_fallback,
            per_fire=per_fire,
            vs_rot180=vs_rot,
            vs_uniform_collar=vs_uni,
            claim_vs_rot180=claim_rot,
            claim_vs_uniform_collar=claim_uni,
        )

    fp_summary = arm_summaries["full_perimeter"]
    checks = [
        CheckResult(
            check_id="g5_comparison_controls_and_arm_binding",
            family=CheckFamily.G5_COMPARISON,
            status=parity_status,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Bound 8-fire HH full_perimeter baseline (mean Dice={fp_summary.mean_dice:.4f}, "
                f"mean area_ratio={fp_summary.mean_area_ratio:.2f}) strictly to contract "
                f"{baseline_contract.sha256()[:12]}; Wave-1 parity reconciled={reconciled}."
            ),
        ),
        CheckResult(
            check_id="g6_interpretation_diagnostic_thresholds",
            family=CheckFamily.G6_INTERPRETATION,
            status=CheckStatus.FAIL if fp_summary.n_fires_exceeding_3x_area > 0 else CheckStatus.PASS,
            severity=CheckSeverity.DIAGNOSTIC,
            reason=(
                f"Diagnostic 3x area-ratio warning triggered on "
                f"{fp_summary.n_fires_exceeding_3x_area}/{fp_summary.n_fires} fires "
                f"(mean area ratio {fp_summary.mean_area_ratio:.2f}x); advisory diagnostic only."
            ),
        ),
    ]

    return E6HistoricalSpreadAudit(
        resolved=True,
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        missing_inputs=[],
        input_digests=input_digests,
        bound_baseline_contract_sha256=baseline_contract.sha256(),
        bound_baseline_arm="HH:full_perimeter:8fires",
        bound_baseline_mean_dice=fp_summary.mean_dice,
        bound_baseline_mean_area_ratio=fp_summary.mean_area_ratio,
        wave1_reconciliation=wave1_rec,
        arm_summaries=arm_summaries,
        check_results=checks,
    )


def e6_reference_outputs(
    ref_suite: PhysicsChallengeSuiteResult,
    ref_contract: EvaluationContract,
) -> tuple[PairedClusterBootstrapResult, pd.DataFrame, dict[str, Any]]:
    """Derive all reference metrics and case-level rows from the executed physics suite."""
    golden = ref_suite.clean.golden
    rotation = ref_suite.clean.rotation
    finney_lb = ref_suite.finney_lb_check
    held_out = ref_suite.held_out_diagnostics
    case_ids = tuple(c.case_id for c in golden.cases)
    rel_errs = [float(c.ros_rel_error) for c in golden.cases]
    zeros = [0.0 for _ in golden.cases]

    pb_ref = paired_cluster_bootstrap_equal(
        cluster_ids=case_ids,
        candidate_values=rel_errs,
        baseline_values=zeros,
        metric_name="behave_ros_relative_error",
        units="relative_error",
        higher_is_better=False,
        n_bootstrap=ref_contract.inference.n_bootstrap,
        alpha=ref_contract.inference.alpha,
        seed=int(ref_contract.inference.seed),
    )
    ref_aligned = pd.DataFrame(
        [
            {
                "unit_id": c.case_id,
                "cluster_id": c.case_id,
                "candidate_value": float(c.ros_rel_error),
                "baseline_value": 0.0,
                "score": float(c.observed_ros_mps),
                "decision": "pass" if c.passed else "fail",
            }
            for c in golden.cases
        ]
    )

    metrics = {
        "paired_bootstrap": pb_ref.model_dump(mode="json"),
        "golden_summary": {
            "n_cases": golden.n_cases,
            "n_passed": golden.n_passed,
            "max_ros_rel_error": golden.max_ros_rel_error,
            "max_flame_length_rel_error": golden.max_flame_length_rel_error,
        },
        "finney_eq13_lb_check": {
            "status": finney_lb.status.value,
            "n_cases": finney_lb.n_cases,
            "n_passed": finney_lb.n_passed,
            "summary": finney_lb.summary,
        },
        "held_out_diagnostics": {
            "status": held_out.status.value,
            "n_cases": held_out.n_cases,
            "n_passed": held_out.n_passed,
            "max_ros_rel_error": held_out.max_ros_rel_error,
            "max_flame_length_rel_error": held_out.max_flame_length_rel_error,
            "summary": held_out.summary,
            "cases": [c.model_dump(mode="json") for c in held_out.cases],
        },
        "rotation_symmetry": {
            "min_mask_iou": rotation.min_mask_iou,
            "max_phi_abs_diff": rotation.max_phi_abs_diff,
            "status": rotation.status.value,
        },
        "orthogonal_fault_suite": {
            "suite_passed": ref_suite.suite_passed,
            "mph_fault_golden_status": ref_suite.fault_speed_unit_mph.golden.status.value,
            "mph_fault_rotation_status": ref_suite.fault_speed_unit_mph.rotation.status.value,
            "stencil_fault_golden_status": ref_suite.fault_ns_upwind_stencil.golden.status.value,
            "stencil_fault_rotation_status": ref_suite.fault_ns_upwind_stencil.rotation.status.value,
        },
        "point_calculation_establishes_forecast_skill": False,
        "coverage_summary": (
            f"{golden.n_passed}/{golden.n_cases} selected INT-122 cases PASS "
            f"(max ROS err {100.0 * golden.max_ros_rel_error:.2f}%), 4-cardinal IoU={rotation.min_mask_iou:.4f}; "
            f"held-out FM7 diagnostic: {held_out.n_passed}/{held_out.n_cases}"
        ),
    }
    return pb_ref, ref_aligned, metrics


def verify_e6_report_matches_contract(
    report: E6StudyResult,
    contract: EvaluationContract,
    *,
    check_contract_digest: bool = True,
) -> E6PhysicsSpec:
    """Fail closed if an E6StudyResult's executed physics settings differ from reference contract."""
    return verify_e6_suite_matches_contract(
        report.reference_cases,
        contract,
        check_contract_digest=check_contract_digest,
    )


def read_e6_historical_spread(archive_root: Path) -> E6HistoricalSpreadAudit:
    """Hash and evaluate the same bytes for both historical summaries."""
    raw = {rel: (archive_root / rel).read_bytes() for rel in E6_REQUIRED_FILES}
    digests = {rel: hashlib.sha256(payload).hexdigest() for rel, payload in raw.items()}
    p4, w2 = (json.loads(raw[rel]) for rel in E6_REQUIRED_FILES)
    return _evaluate_spread_from_dicts(p4, w2, input_digests=digests)


def run_e6_study(
    archive_root: Path | str | None = None,
    *,
    spec: E6PhysicsSpec | None = None,
    references: tuple[GoldenReferenceCase, ...] | None = None,
    reference_contract: EvaluationContract | None = None,
    rotation_fuel_model: str | None = None,
    rotation_midflame_wind_mps: float | None = None,
    rotation_moisture_preset: tuple[int, int] | None = None,
    rotation_grid_size: int | None = None,
    rotation_cell_size_m: float | None = None,
    rotation_duration_s: float | None = None,
    rotation_phi_atol: float | None = None,
    rotation_min_iou: float | None = None,
    held_out_references: tuple[GoldenReferenceCase, ...] | None = None,
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] | None = None,
) -> E6StudyResult:
    """Run both independent E6 evaluations: (1) reference cases and (2) historical spread.

    Executes the reference physics suite directly from the single typed ``E6PhysicsSpec``
    decoded from ``reference_contract`` (or freshly frozen before scoring when omitted).
    Any explicit override argument that conflicts with ``reference_contract`` raises
    ``ValueError`` immediately (fail closed).
    """
    ref_suite = run_physics_challenge_suite(
        spec=spec,
        references=references,
        contract=reference_contract,
        rotation_fuel_model=rotation_fuel_model,
        rotation_midflame_wind_mps=rotation_midflame_wind_mps,
        rotation_moisture_preset=rotation_moisture_preset,
        rotation_grid_size=rotation_grid_size,
        rotation_cell_size_m=rotation_cell_size_m,
        rotation_duration_s=rotation_duration_s,
        rotation_phi_atol=rotation_phi_atol,
        rotation_min_iou=rotation_min_iou,
        held_out_references=held_out_references,
        finney_lb_references=finney_lb_references,
    )

    resolved_root: Path | None
    if archive_root is not None:
        resolved_root = Path(archive_root)
    else:
        env_root = os.environ.get("FIRE_ARCHIVE")
        resolved_root = Path(env_root) if env_root else None

    missing: list[str] = []
    if resolved_root is None or not resolved_root.exists():
        missing = list(E6_REQUIRED_FILES)
    else:
        for rel in E6_REQUIRED_FILES:
            if not (resolved_root / rel).exists():
                missing.append(rel)

    if missing or resolved_root is None:
        spread_audit = E6HistoricalSpreadAudit(
            resolved=False,
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            missing_inputs=missing,
            check_results=[
                CheckResult(
                    check_id="g5_comparison_controls_and_arm_binding",
                    family=CheckFamily.G5_COMPARISON,
                    status=CheckStatus.NOT_RUN,
                    severity=CheckSeverity.REQUIRED,
                    reason=f"Missing local archive files for E6 historical spread: {missing}",
                )
            ],
        )
    else:
        spread_audit = read_e6_historical_spread(resolved_root)

    return E6StudyResult(
        reference_cases=ref_suite,
        historical_spread=spread_audit,
        point_calculation_establishes_forecast_skill=False,
        maui_excluded_from_california_totals=True,
        caveats=[
            "Reference cases (six selected INT-122 cases exploratory regression check + Finney Eq. 13 m/s L/B + 4-cardinal rotation symmetry) and historical spread skill are strictly separated.",
            "A correct point calculation or symmetric kernel cannot establish operational forecast skill.",
            f"Held-out fuel-model scope diagnostic: {ref_suite.held_out_diagnostics.summary}",
            "The proposed 3x area-ratio threshold is recorded as a DIAGNOSTIC check only until justified for a specific operational decision.",
            "Maui scenarios are kept strictly outside California evidence totals.",
        ],
    )


def run_e6_synthetic_spread_audit() -> E6StudyResult:
    """Offline deterministic E6 spread audit using synthetic 8-fire records (zero archive needed)."""
    rng = np.random.default_rng(20261213)
    cases: dict[str, Any] = {}
    for idx, slug in enumerate(CALIFORNIA_8FIRE_SLUGS):
        fp_dice = float(round(0.20 + 0.04 * (idx % 4), 4))
        fp_ar = float(round(2.1 + 1.8 * (idx % 5), 3))
        v_dice = float(round(fp_dice + 0.015 + rng.normal(0.0, 0.01), 4))
        g_dice = float(round(fp_dice + 0.05 + rng.normal(0.0, 0.015), 4))
        cases[slug] = {
            "cohort": "synthetic_california",
            "meta": {"initial_map": _IR_WINDOWS_UTC[slug][0], "target_map": _IR_WINDOWS_UTC[slug][1]},
            "duration_h": _window_hours(slug),
            "gv_branch": "goes_plus_viirs" if idx % 3 != 0 else "fallback_full_perimeter",
            "viirs_dense_fresh": idx % 2 == 0,
            "goes_sufficient": idx % 3 != 0,
            "ladder": {
                "full_perimeter": {"HH": {"dice": fp_dice, "area_ratio": fp_ar}},
                "viirs_only_raw": {"HH": {"dice": v_dice, "area_ratio": max(1.2, fp_ar * 0.7)}},
                "viirs_only_raw__rot180": {"HH": {"dice": max(0.05, v_dice - 0.02), "area_ratio": fp_ar * 0.7}},
                "viirs_only_raw__uniform_collar": {"HH": {"dice": v_dice + 0.01, "area_ratio": fp_ar * 0.7}},
                "viirs_only_gated": {"HH": {"dice": v_dice + 0.005, "area_ratio": max(1.2, fp_ar * 0.8)}},
                "viirs_only_gated__rot180": {"HH": {"dice": max(0.05, v_dice - 0.02), "area_ratio": fp_ar * 0.8}},
                "viirs_only_gated__uniform_collar": {"HH": {"dice": v_dice, "area_ratio": fp_ar * 0.8}},
                "goes_only": {"HH": {"dice": g_dice, "area_ratio": max(1.1, fp_ar * 0.55)}},
                "goes_only__rot180": {"HH": {"dice": max(0.05, g_dice - 0.06), "area_ratio": fp_ar * 0.6}},
                "goes_only__uniform_collar": {"HH": {"dice": max(0.05, g_dice - 0.03), "area_ratio": fp_ar * 0.6}},
                "goes_plus_viirs_active": {"HH": {"dice": v_dice + 0.01, "area_ratio": max(1.2, fp_ar * 0.65)}},
                "goes_plus_viirs_active__rot180": {"HH": {"dice": max(0.05, v_dice - 0.01), "area_ratio": fp_ar * 0.65}},
                "goes_plus_viirs_active__uniform_collar": {"HH": {"dice": v_dice + 0.012, "area_ratio": fp_ar * 0.65}},
                "goes_plus_viirs_soft": {"HH": {"dice": v_dice + 0.02, "area_ratio": max(1.2, fp_ar * 0.85)}},
                "goes_plus_viirs_soft__rot180": {"HH": {"dice": v_dice + 0.019, "area_ratio": fp_ar * 0.85}},
                "goes_plus_viirs_soft__uniform_collar": {"HH": {"dice": v_dice + 0.015, "area_ratio": fp_ar * 0.85}},
            },
        }
    p4_syn = {
        "part_b_active_front_experiment": {
            "cases": {
                "boone": {"initializations": {"full_perimeter": {"arms": {"HH": {"dice": 0.20}}}}}
            },
            "primary_3fire_summary": {
                "full_perimeter": {"arms": {"HH": {
                    "mean_dice": 0.35, "mean_area_ratio": 4.5, "per_fire_dice": {"boone": 0.20}
                }}}
            },
            "soft_collar_falsification_controls": {
                "summary_primary_3fire": {
                    "HH": {
                        "viirs_soft_frp_collar_mean3": 0.38,
                        "uniform_collar_matched_mean3": 0.37,
                        "rotated_soft_collar_180_mean3": 0.38,
                    }
                }
            },
        }
    }
    w2_syn = {
        "part1_active_front_v2": {
            "wave1_parity_check": {
                "live_boone_HH_dice": 0.20,
                "wave1_ref_dice": 0.20,
                "abs_diff": 0.0,
            },
            "cases": cases,
        }
    }
    ref_suite = run_physics_challenge_suite()
    spread_audit = _evaluate_spread_from_dicts(
        p4_syn, w2_syn, input_digests={"synthetic": "synthetic_e6_v1"}
    )
    return E6StudyResult(
        reference_cases=ref_suite,
        historical_spread=spread_audit,
        point_calculation_establishes_forecast_skill=False,
        maui_excluded_from_california_totals=True,
    )
