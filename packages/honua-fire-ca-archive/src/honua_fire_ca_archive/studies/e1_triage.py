"""Study E1: 39-Fire Chronological Structure Damage Triage.

Implements Plan v4 Section 3 (E1) and Section 6 (E1 attribution & missing-evidence controls):
- Reconciles 39 target incidents vs 38 eligible prior-year target incidents
  (explicitly excluding ``County (2018)`` due to zero prior-year source fires;
  keeping ``Oak (2022)`` and ``Oak (2020)`` distinct by ``(group, case)``) and
  flags folds trained on ``camp_2018`` alone (``min_prior_incidents`` warning).
- Strictly separates retrospective clear-scene top-20% rankings from operational
  causal Day ``+3/+7/+14/+30`` fixed-count Top-100 budgets.
- Recomputes all 3 retrospective comparator rows directly from
  ``per_fire_forward_n38.csv`` (and verifies structure-level rankings from
  ``predictions_forward_n38.parquet``):
    * ``clay_4x_plus_spectral`` vs ``legacy_320m_clay``
    * ``clay_4x_plus_spectral`` vs ``legacy_terrain_no_clay``
    * ``clay_4x_plus_spectral`` vs ``hgbc_boa_7band``
  while keeping the 24-fire 2021-2025 subset as a strictly separate contract.
- Reports destroyed structures found, missed, partially damaged found, and
  unscored structures (both DINS Inaccessible and non-finite predictions)
  alongside per-fire AUROC.
- Checks per-cutoff / per-arm prerequisites so absent ``data/causal_chips/``
  is explicitly marked ``INSUFFICIENT_EVIDENCE`` (never substituting
  retrospective chips!) and archived Clay predictions are scored at ``L2``
  while Clay refitting is explicitly blocked when feature vectors are absent.
- Rejects swapped comparators, mixed day cutoffs, retrospective-vs-causal
  mixing, or changed cohorts cleanly via ``EvaluationContract.assert_comparable``.
- Zero network or AWS calls; reads only local archived datasets.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.checks.causality import (
    FoldChronologyAudit,
    FoldSpecification,
    check_per_fold_chronology_and_separation,
)
from honua_fire.checks.placebos import (
    SpatialShiftLocalizationResult,
    _binary_auroc,
    evaluate_spatial_shift_summary,
)
from honua_fire.claims import decision_kwargs_from_contract
from honua_fire.contracts import (
    ApplicabilityEvaluation,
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
    default_applicability_matrix,
)
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    PairedClusterBootstrapResult,
    evaluate_claim_decision,
    paired_cluster_bootstrap_equal,
)
from honua_fire_ca_archive.studies.e1_budget import TOP20, TOP100, e1_truth_hash

E1CohortName = Literal["forward_n38", "forward_2021_2025_n24", "unrestricted_n39"]
E1RegimeName = Literal[
    "retrospective_clear_scene",
    "causal_day_3",
    "causal_day_7",
    "causal_day_14",
    "causal_day_30",
]

ALL_10_SOURCE_FIRES: tuple[tuple[str, int], ...] = (
    ("camp_2018", 2018),
    ("czu_2020", 2020),
    ("glass_2020", 2020),
    ("lnu_2020", 2020),
    ("creek_2020", 2020),
    ("caldor_2021", 2021),
    ("dixie_2021", 2021),
    ("park_2024", 2024),
    ("eaton_2025", 2025),
    ("palisades_2025", 2025),
)

RETROSPECTIVE_ARMS: tuple[str, ...] = (
    "dnbr_boa",
    "spectral_boa_linear",
    "hgbc_boa_6band",
    "hgbc_boa_7band",
    "cnn_3x3_multiscale",
    "legacy_320m_clay",
    "legacy_terrain_no_clay",
    "clay_4x_probe",
    "clay_4x_plus_spectral",
    "cnn_3x3_plus_clay_4x",
    "hgbc_plus_clay_4x",
)

PLAN_V4_RETROSPECTIVE_COMPARATORS: tuple[str, ...] = (
    "legacy_320m_clay",
    "legacy_terrain_no_clay",
    "hgbc_boa_7band",
)

CAUSAL_CUTOFF_DAYS: tuple[int, ...] = (3, 7, 14, 30)
CAUSAL_ARCHIVED_ARMS: tuple[str, ...] = (
    "dnbr_plus_viirs",
    "spectral_linear_py",
    "hgbc_9d_py",
    "clay_4x_probe_py",
    "clay_4x_plus_spectral_py",
)
CAUSAL_CHIP_DEPENDENT_ARMS: tuple[str, ...] = (
    "hgbc_6band_py",
    "cnn_3x3_py",
    "cnn_3x3_plus_clay_4x_py",
)

# Retrospective sensitivity choice (not pre-specified before retrospective inspection)
# for E1 retrospective AUROC comparisons: 1 full AUROC percentage point (0.0100) so modest
# directional gains (e.g. +0.0068 [+0.0007, +0.0129]) resolve to INCONCLUSIVE rather than
# SUPERIOR while still surfacing directional positivity.
E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT: float = 0.01
E1_RETROSPECTIVE_MME_BASIS: str = (
    "retrospective sensitivity choice (not pre-specified before retrospective inspection)"
)


def _sv_quota_top20(scores: np.ndarray) -> np.ndarray:
    """Exact top-20% ranking weights (``ceil(N/5)``) with deterministic tie splitting."""
    arr = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(arr)
    target = min(int(valid.sum()), math.ceil(len(arr) / 5))
    if target <= 0:
        return np.zeros(len(arr), dtype=np.float64)
    threshold = np.sort(arr[valid])[-target]
    weight = (arr > threshold).astype(np.float64)
    ties = arr == threshold
    weight[ties] = (target - weight.sum()) / ties.sum()
    return weight


def _resolve_e1_paths(archive_root: Path) -> dict[str, Path]:
    root = Path(archive_root).expanduser().resolve()
    w5 = root / "w5_decisive_tests" / "damage_39fire_forward"
    w5_data = w5 / "data"
    w3_data = root / "w3_geonemo_4x_39fire" / "data"
    w4_data = root / "w4_causal39_and_prithvi" / "data"
    return {
        "w5_dir": w5,
        "w5_data": w5_data,
        "per_fire_n38": w5_data / "per_fire_forward_n38.csv",
        "per_fire_n39": w5_data / "per_fire_unrestricted_n39.csv",
        "preds_n38": w5_data / "predictions_forward_n38.parquet",
        "preds_n39": w5_data / "predictions_unrestricted_n39.parquet",
        "retro_chips_dir": w5_data / "chips",
        "causal_chips_dir": w5_data / "causal_chips",
        "results_json": w5 / "results.json",
        "causal_results_json": w5_data / "causal39_forward_results.json",
        "causal_day3": w5_data / "causal39_forward_day3.csv",
        "causal_day7": w5_data / "causal39_forward_day7.csv",
        "causal_day14": w5_data / "causal39_forward_day14.csv",
        "causal_day30": w5_data / "causal39_forward_day30.csv",
        "w3_gpu_dir": w3_data / "gpu_outputs",
        "w4_gpu_dir": w4_data / "gpu_outputs",
        "w4_causal_preds": w4_data / "part1b_causal39_predictions.parquet",
    }


def build_e1_contract(
    *,
    cohort: E1CohortName,
    regime: E1RegimeName,
    comparator_id: str,
    candidate_id: str,
    fire_keys: tuple[str, ...],
    truth_hash: str,
    exclusions: dict[str, str],
    required_evidence_level: EvidenceLevel = EvidenceLevel.L2_METRIC_REPLAY,
    minimum_meaningful_effect: float | None = None,
    seed: int = 20261213,
    n_bootstrap: int = 2000,
) -> EvaluationContract:
    """Build an immutable EvaluationContract separating cohort, regime/cutoff, budget, and comparator."""
    is_retro = regime == "retrospective_clear_scene"
    mme = (
        E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT
        if (minimum_meaningful_effect is None and is_retro)
        else (0.0 if minimum_meaningful_effect is None else float(minimum_meaningful_effect))
    )
    if is_retro:
        budget = TOP20
        cutoff = "retrospective_clear_scene_21_to_53_days_post_start"
        horizon = "retrospective_clear_scene"
        avail_mode = AvailabilityMode.UNKNOWN
        fallback = "none_retrospective_clear_scene"
    else:
        day_num = int(regime.split("_")[-1])
        budget = TOP100
        cutoff = f"day_plus_{day_num}_from_incident_anchor_date"
        horizon = f"day_plus_{day_num}"
        avail_mode = AvailabilityMode.MODELLED_LATENCY
        fallback = "forward_prior_year_sar_plus_viirs_proximity_router"

    folds_map: dict[E1CohortName, str] = {
        "forward_n38": "strict_forward_source_year_lt_target_year_2019_2025_n38",
        "forward_2021_2025_n24": "strict_forward_source_year_lt_target_year_2021_2025_n24",
        "unrestricted_n39": "unrestricted_all_10_sources_to_39_targets_n39",
    }
    contract_id = f"e1.{cohort}.{regime}.{candidate_id}_vs_{comparator_id}"
    return EvaluationContract(
        contract_id=contract_id,
        study_id="E1_39FIRE_DAMAGE_TRIAGE",
        population=PopulationContract(
            task="e1_damage_triage",
            endpoint="dins_destroyed_gt50pct",
            label_version="calfire_dins_39fires_v5",
            ordered_unit_ids=tuple(sorted(fire_keys)),
            truth_hash=truth_hash,
            eligible_roster=tuple(sorted(fire_keys)),
            exclusions=exclusions,
            missing_data_rules="binary_destroyed_vs_nodamage_for_auroc;all_structures_ranked_for_budget;inaccessible_reported_unscored",
            coverage_policy="report_destroyed_found_missed_partial_and_unscored_separately",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario=f"{cohort}:{regime}",
            prediction_origin_per_unit="incident_anchor_date_utc",
            cutoff=cutoff,
            horizon=horizon,
            product_vintage="sentinel2_l2a_boa_harmonized_clay_v1_5_4x",
            availability_mode=avail_mode,
            folds=folds_map[cohort],
            incident_groups=tuple(sorted(fire_keys)),
            spatial_buffers="disjoint_incidents_group_case_keyed",
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version=f"{cohort}.{regime}",
            operating_budget=budget,
            tie_rule="fractional_tie_splitting_at_budget_boundary",
            thresholds=(
                {
                    "top_20pct_fraction": 0.20,
                    **(
                        {"minimum_meaningful_effect_basis": E1_RETROSPECTIVE_MME_BASIS}
                        if mme > 0.0
                        else {}
                    ),
                }
                if is_retro
                else {"fixed_count_k": 100}
            ),
            abstention_policy="none",
            fallback_policy=fallback,
            minimum_meaningful_effect=mme,
        ),
        inference=InferenceContract(
            metric_version="mean_incident_auroc_and_budget_destroyed_v1",
            units="auroc_and_destroyed_structures",
            direction=MetricDirection.HIGHER_IS_BETTER,
            weights="equal_incident",
            aggregation="equal_incident_mean",
            resampling_unit="fire_key",
            seed=seed,
            n_bootstrap=n_bootstrap,
            interval_method="paired_cluster_bootstrap",
            test_family="directional",
            multiplicity_policy="exploratory_unadjusted",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=(
                "g1_inputs_rights_and_schema",
                "g3_availability_chronology_and_cutoff",
                "g5_comparison_contract_and_alignment",
                "g6_interpretation_placebos_and_claims",
            ),
            required_evidence_level=required_evidence_level,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features={"candidate_arm": candidate_id},
    )


class E1ArmSummary(BaseModel):
    """Per-arm structure triage summary with found, missed, partial, and unscored counts."""

    model_config = ConfigDict(frozen=True)

    arm_name: str
    cohort: E1CohortName
    regime: E1RegimeName
    evidence_level: EvidenceLevel
    n_fires: int
    total_structures: int
    binary_structures: int
    total_destroyed: int
    total_partial: int
    inaccessible_unscored: int
    nonfinite_prediction_unscored: int
    budget_slots: int
    max_achievable_destroyed: int | None = None
    mean_incident_auroc: float | None
    destroyed_found: float | None
    destroyed_missed: float | None
    achievable_destroyed_missed: float | None = None
    partial_found: float | None = None
    csv_parquet_auroc_max_diff: float | None = None


class E1ComparatorResult(BaseModel):
    """Paired comparison result bound to an immutable EvaluationContract."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str
    cohort: E1CohortName
    regime: E1RegimeName
    candidate_arm: str
    comparator_arm: str
    evidence_level: EvidenceLevel
    contract: EvaluationContract
    contract_sha256: str
    n_fires: int
    candidate_mean_auroc: float | None
    comparator_mean_auroc: float | None
    mean_paired_auroc_diff: float | None
    auroc_ci95_low: float | None
    auroc_ci95_high: float | None
    wins: int
    losses: int
    ties: int
    additional_destroyed_in_budget: float | None
    candidate_destroyed_found: float | None
    comparator_destroyed_found: float | None
    bootstrap: PairedClusterBootstrapResult | None = None
    directional_ci_low_gt_zero: bool = False
    claim: ClaimDecision


class E1PrerequisiteStatus(BaseModel):
    """Explicit prerequisite and replay-level audit for a cutoff and arm."""

    model_config = ConfigDict(frozen=True)

    regime: E1RegimeName
    arm_name: str
    prerequisites_met: bool
    missing_prerequisites: list[str] = Field(default_factory=list)
    retrospective_substitution_blocked: bool = False
    achieved_evidence_level: EvidenceLevel | None = None
    refit_available: bool = False
    refit_unavailable_reason: str = ""
    claim: ClaimDecision


class E1ReconciliationReport(BaseModel):
    """Cohort reconciliation (39 vs 38 targets), exclusions, and Camp-2018-only fold audit."""

    model_config = ConfigDict(frozen=True)

    n_targets_total: int
    n_targets_forward_eligible: int
    n_targets_2021_2025: int
    n_targets_2019_2020_camp_only: int
    excluded_from_forward: dict[str, str]
    distinct_oak_incidents_verified: bool
    camp_2018_only_target_fires: list[str]
    forward_chronology_audit: FoldChronologyAudit
    unrestricted_chronology_audit: FoldChronologyAudit


class E1StudyReport(BaseModel):
    """Complete auditable M1 report for Study E1."""

    model_config = ConfigDict(frozen=True)

    study_id: str = "E1"
    reconciliation: E1ReconciliationReport
    retrospective_arms_n38: dict[str, E1ArmSummary]
    retrospective_comparator_rows_n38: list[E1ComparatorResult]
    retrospective_comparator_rows_n24: list[E1ComparatorResult]
    causal_cutoff_comparisons: list[E1ComparatorResult]
    prerequisite_audits: list[E1PrerequisiteStatus]
    shift100_localization: dict[str, SpatialShiftLocalizationResult]
    applicability: ApplicabilityEvaluation
    check_results: list[CheckResult]

    def get_comparator(
        self,
        *,
        cohort: E1CohortName,
        regime: E1RegimeName,
        candidate_arm: str,
        comparator_arm: str,
    ) -> E1ComparatorResult:
        """Retrieve a specific contracted comparison by cohort, regime, candidate, and comparator."""
        all_items = (
            self.retrospective_comparator_rows_n38
            + self.retrospective_comparator_rows_n24
            + self.causal_cutoff_comparisons
        )
        for item in all_items:
            if (
                item.cohort == cohort
                and item.regime == regime
                and item.candidate_arm == candidate_arm
                and item.comparator_arm == comparator_arm
            ):
                return item
        raise KeyError(
            f"No E1 comparison found for {(cohort, regime, candidate_arm, comparator_arm)}."
        )


def assert_e1_comparable(
    left: E1ComparatorResult,
    right: E1ComparatorResult,
) -> None:
    """Refuse comparing E1 arms across swapped comparators, mixed day cutoffs, or changed cohorts."""
    left.contract.assert_comparable(right.contract)


def _build_forward_chronology_audits(
    pf38: pd.DataFrame,
    pf39: pd.DataFrame,
) -> tuple[FoldChronologyAudit, FoldChronologyAudit, list[str]]:
    """Build per-fold chronological audits for forward n=38 and unrestricted n=39."""
    forward_folds: list[FoldSpecification] = []
    camp_only_fires: list[str] = []

    for yr, grp in pf38.groupby("year", sort=True):
        yr_int = int(yr)
        elig_srcs = [(f, sy) for f, sy in ALL_10_SOURCE_FIRES if sy < yr_int]
        test_fires = tuple(sorted(grp["fire_key"].astype(str).tolist()))
        if len(elig_srcs) == 1 and elig_srcs[0][0] == "camp_2018":
            camp_only_fires.extend(test_fires)
        forward_folds.append(
            FoldSpecification(
                fold_id=f"forward_target_year_{yr_int}",
                train_years=tuple(sorted({sy for _, sy in elig_srcs})),
                test_years=(yr_int,),
                train_incidents=tuple(f for f, _ in elig_srcs),
                test_incidents=test_fires,
            )
        )

    unrestricted_folds = [
        FoldSpecification(
            fold_id="unrestricted_10_to_39",
            train_years=tuple(sorted({sy for _, sy in ALL_10_SOURCE_FIRES})),
            test_years=tuple(sorted(pf39["year"].astype(int).unique().tolist())),
            train_incidents=tuple(f for f, _ in ALL_10_SOURCE_FIRES),
            test_incidents=tuple(sorted(pf39["fire_key"].astype(str).tolist())),
        )
    ]

    fwd_audit = check_per_fold_chronology_and_separation(forward_folds, min_prior_incidents=2)
    unr_audit = check_per_fold_chronology_and_separation(unrestricted_folds, min_prior_incidents=2)
    return fwd_audit, unr_audit, sorted(camp_only_fires)


_FIRE_COLUMNS = ["group", "case", "year"]


def _verify_retrospective_labels(preds: pd.DataFrame) -> None:
    """Check that each structure is unique and its flags reproduce the source label."""
    if preds["OBJECTID"].isna().any() or not preds["OBJECTID"].is_unique:
        raise ValueError("E1 structure identifiers are missing or repeated.")
    flags = {
        "d": ["Destroyed (>50%)"],
        "u": ["No Damage"],
        "p": ["Affected (>0-10%)", "Minor (10-25%)", "Major (25-50%)"],
    }
    for col, labels in flags.items():
        if not preds[col].equals(preds["DAMAGE"].isin(labels)):
            raise ValueError(f"E1 {col} flag disagrees with DAMAGE.")
    if not (preds[["d", "u", "p"]].any(axis=1) | preds["DAMAGE"].eq("Inaccessible").fillna(False)).all():
        raise ValueError("E1 unrecognized damage label.")


def _verify_retrospective_rows(pf38: pd.DataFrame, preds: pd.DataFrame) -> dict[str, float]:
    """Require a complete structure replay before using any archived fire summary."""
    _verify_retrospective_labels(preds)
    fire_names = pf38["case"] + " (" + pf38["year"].astype(str) + ")"
    if len(pf38) != 38 or not fire_names.is_unique or not pf38["fire_key"].equals(fire_names):
        raise ValueError("E1 forward fire roster is incomplete or mislabeled.")
    saved = pf38.set_index(_FIRE_COLUMNS)
    groups = preds.groupby(_FIRE_COLUMNS, sort=False, dropna=False)
    if set(saved.index) != set(groups.groups):
        raise ValueError("E1 prediction and per-fire rosters diverged.")
    missing = set(RETROSPECTIVE_ARMS).difference(preds)
    if missing:
        raise ValueError(f"E1 missing prediction arms: {sorted(missing)}.")
    max_diff = dict.fromkeys(RETROSPECTIVE_ARMS, 0.0)
    for key, rows in groups:
        row = saved.loc[key]
        destroyed = rows["d"].to_numpy()
        partial = rows["p"].to_numpy()
        binary = destroyed | rows["u"].to_numpy()
        slots = (len(rows) + 4) // 5
        counts = (len(rows), binary.sum(), destroyed.sum(), partial.sum(), slots, min(slots, destroyed.sum()))
        columns = ["total", "binary", "loss", "partial", "b20_slots", "max_ach_d"]
        if not np.array_equal(row[columns].to_numpy(), counts):
            raise ValueError(f"E1 population counts diverged at {key}.")
        for arm in RETROSPECTIVE_ARMS:
            scores = rows[arm].to_numpy(dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError(f"E1 nonfinite {arm} predictions at {key}.")
            auc = _binary_auroc(destroyed[binary].astype(int), scores[binary])
            w = _sv_quota_top20(scores)
            observed = [auc, w[destroyed].sum(), w[partial].sum()]
            archived = [row[f"{arm}_{suffix}"] for suffix in ("auc", "cap_d", "cap_p")]
            if auc is None or not np.allclose(observed, archived, rtol=0, atol=1e-9):
                raise ValueError(f"E1 {arm} AUROC or budget diverged from structure predictions at {key}.")
            max_diff[arm] = max(max_diff[arm], abs(auc - archived[0]))
    return max_diff


def _compute_retrospective_arm_summaries_n38(
    pf38: pd.DataFrame,
    preds_n38: pd.DataFrame,
) -> dict[str, E1ArmSummary]:
    """Compute structure-level destroyed found/missed/partial/unscored and AUROC per arm."""
    summaries: dict[str, E1ArmSummary] = {}
    n_fires = int(len(pf38))
    total_struct = int(pf38["total"].sum())
    binary_struct = int(pf38["binary"].sum())
    total_dest = int(pf38["loss"].sum())
    total_partial = int(pf38["partial"].sum())
    inacc_from_csv = total_struct - binary_struct - total_partial
    total_slots = int(pf38["b20_slots"].sum())
    max_ach = int(pf38["max_ach_d"].sum())

    max_diffs = _verify_retrospective_rows(pf38, preds_n38)
    for arm in RETROSPECTIVE_ARMS:
        csv_mean_auc = float(pf38[f"{arm}_auc"].mean())
        csv_found_d = float(pf38[f"{arm}_cap_d"].sum())
        csv_found_p = float(pf38[f"{arm}_cap_p"].sum())
        summaries[arm] = E1ArmSummary(
            arm_name=arm,
            cohort="forward_n38",
            regime="retrospective_clear_scene",
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            n_fires=n_fires,
            total_structures=total_struct,
            binary_structures=binary_struct,
            total_destroyed=total_dest,
            total_partial=total_partial,
            inaccessible_unscored=inacc_from_csv,
            nonfinite_prediction_unscored=0,
            budget_slots=total_slots,
            max_achievable_destroyed=max_ach,
            mean_incident_auroc=round(csv_mean_auc, 6),
            destroyed_found=round(csv_found_d, 2),
            destroyed_missed=round(total_dest - csv_found_d, 2),
            achievable_destroyed_missed=round(max_ach - csv_found_d, 2),
            partial_found=round(csv_found_p, 2),
            csv_parquet_auroc_max_diff=round(max_diffs[arm], 6),
        )
    return summaries


def _compare_retrospective_pair(
    pf_df: pd.DataFrame,
    *,
    cohort: E1CohortName,
    candidate_arm: str,
    comparator_arm: str,
    exclusions: dict[str, str],
    required_checks: dict[str, CheckStatus],
    n_bootstrap: int,
    seed: int,
) -> E1ComparatorResult:
    ordered = pf_df.sort_values("fire_key").reset_index(drop=True)
    fire_keys = tuple(ordered["fire_key"].astype(str).tolist())
    truth_hash = e1_truth_hash(fire_keys, ordered["total"], ordered["loss"])
    contract = build_e1_contract(
        cohort=cohort,
        regime="retrospective_clear_scene",
        comparator_id=comparator_arm,
        candidate_id=candidate_arm,
        fire_keys=fire_keys,
        truth_hash=truth_hash,
        exclusions=exclusions,
        required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )

    cand_auc = ordered[f"{candidate_arm}_auc"].to_numpy(dtype=np.float64)
    comp_auc = ordered[f"{comparator_arm}_auc"].to_numpy(dtype=np.float64)
    boot = paired_cluster_bootstrap_equal(
        cluster_ids=fire_keys,
        candidate_values=cand_auc,
        baseline_values=comp_auc,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    cand_d = float(ordered[f"{candidate_arm}_cap_d"].sum())
    comp_d = float(ordered[f"{comparator_arm}_cap_d"].sum())
    addl_d = cand_d - comp_d

    claim = evaluate_claim_decision(
        claim_id=contract.contract_id,
        required_checks=required_checks,
        has_observed_truth=True,
        oriented_effect=boot.oriented_effect,
        ci_low=boot.oriented_ci_low,
        ci_high=boot.oriented_ci_high,
        n_independent_units=boot.n_valid_clusters,
        is_exploratory=True,
        **decision_kwargs_from_contract(contract),
    )

    return E1ComparatorResult(
        comparison_id=contract.contract_id,
        cohort=cohort,
        regime="retrospective_clear_scene",
        candidate_arm=candidate_arm,
        comparator_arm=comparator_arm,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        contract=contract,
        contract_sha256=contract.sha256(),
        n_fires=len(fire_keys),
        candidate_mean_auroc=round(boot.native_candidate, 6) if boot.native_candidate is not None else None,
        comparator_mean_auroc=round(boot.native_baseline, 6) if boot.native_baseline is not None else None,
        mean_paired_auroc_diff=round(boot.native_diff, 6) if boot.native_diff is not None else None,
        auroc_ci95_low=round(boot.native_ci_low, 6) if boot.native_ci_low is not None else None,
        auroc_ci95_high=round(boot.native_ci_high, 6) if boot.native_ci_high is not None else None,
        wins=boot.wins,
        losses=boot.losses,
        ties=boot.ties,
        additional_destroyed_in_budget=round(addl_d, 2),
        candidate_destroyed_found=round(cand_d, 2),
        comparator_destroyed_found=round(comp_d, 2),
        bootstrap=boot,
        directional_ci_low_gt_zero=bool(
            boot.oriented_ci_low is not None and boot.oriented_ci_low > 0.0
        ),
        claim=claim,
    )


def _evaluate_causal_day_cutoff(
    day_df: pd.DataFrame,
    *,
    cutoff_day: int,
    cohort: E1CohortName,
    candidate_arm: str,
    comparator_arm: str,
    exclusions: dict[str, str],
    required_checks: dict[str, CheckStatus],
    n_bootstrap: int,
    seed: int,
) -> E1ComparatorResult:
    sub = day_df.copy()
    if cohort == "forward_n38":
        sub = sub[sub["year"].astype(int) > 2018]
    elif cohort == "forward_2021_2025_n24":
        sub = sub[sub["year"].astype(int) >= 2021]

    sub = sub.assign(
        fire_key=sub["case"].astype(str) + " (" + sub["year"].astype(str) + ") [" + sub["group"].astype(str) + "]"
    ).sort_values("fire_key").reset_index(drop=True)

    fire_keys = tuple(sub["fire_key"].tolist())
    regime: E1RegimeName = f"causal_day_{cutoff_day}"  # type: ignore[assignment]
    truth_hash = e1_truth_hash(fire_keys, sub["n_total"], sub["n_dest"])
    contract = build_e1_contract(
        cohort=cohort,
        regime=regime,
        comparator_id=comparator_arm,
        candidate_id=candidate_arm,
        fire_keys=fire_keys,
        truth_hash=truth_hash,
        exclusions=exclusions,
        required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )

    cand_auc = sub[f"auc_{candidate_arm}"].to_numpy(dtype=np.float64)
    comp_auc = sub[f"auc_{comparator_arm}"].to_numpy(dtype=np.float64)
    boot = paired_cluster_bootstrap_equal(
        cluster_ids=fire_keys,
        candidate_values=cand_auc,
        baseline_values=comp_auc,
        metric_name=f"causal_day{cutoff_day}_mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    cand_t100 = float(sub[f"t100_{candidate_arm}"].sum())
    comp_t100 = float(sub[f"t100_{comparator_arm}"].sum())

    claim = evaluate_claim_decision(
        claim_id=contract.contract_id,
        required_checks=required_checks,
        has_observed_truth=True,
        oriented_effect=boot.oriented_effect,
        ci_low=boot.oriented_ci_low,
        ci_high=boot.oriented_ci_high,
        n_independent_units=boot.n_valid_clusters,
        is_exploratory=True,
        **decision_kwargs_from_contract(contract),
    )

    return E1ComparatorResult(
        comparison_id=contract.contract_id,
        cohort=cohort,
        regime=regime,
        candidate_arm=candidate_arm,
        comparator_arm=comparator_arm,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        contract=contract,
        contract_sha256=contract.sha256(),
        n_fires=len(fire_keys),
        candidate_mean_auroc=round(boot.native_candidate, 6) if boot.native_candidate is not None else None,
        comparator_mean_auroc=round(boot.native_baseline, 6) if boot.native_baseline is not None else None,
        mean_paired_auroc_diff=round(boot.native_diff, 6) if boot.native_diff is not None else None,
        auroc_ci95_low=round(boot.native_ci_low, 6) if boot.native_ci_low is not None else None,
        auroc_ci95_high=round(boot.native_ci_high, 6) if boot.native_ci_high is not None else None,
        wins=boot.wins,
        losses=boot.losses,
        ties=boot.ties,
        additional_destroyed_in_budget=round(cand_t100 - comp_t100, 2),
        candidate_destroyed_found=round(cand_t100, 2),
        comparator_destroyed_found=round(comp_t100, 2),
        bootstrap=boot,
        directional_ci_low_gt_zero=bool(
            boot.oriented_ci_low is not None and boot.oriented_ci_low > 0.0
        ),
        claim=claim,
    )


def audit_e1_prerequisites(
    archive_root: str | Path,
    *,
    causal_chips_dir: Path | None = None,
    clay_vectors_available: bool | None = None,
) -> list[E1PrerequisiteStatus]:
    """Audit prerequisites per cutoff and arm; never substitute retrospective chips for missing causal chips."""
    paths = _resolve_e1_paths(Path(archive_root))
    c_dir = causal_chips_dir if causal_chips_dir is not None else paths["causal_chips_dir"]
    retro_exists = paths["retro_chips_dir"].exists()

    # Require causal_chips_dir to exist and hold all 39 target chip archives
    n_causal_npz = len(list(c_dir.glob("*.npz"))) if c_dir.exists() else 0
    have_causal_chips = c_dir.exists() and n_causal_npz >= 39

    # Check whether Clay feature vectors are available for refitting (L3) vs archived predictions only (L2)
    if clay_vectors_available is None:
        w3_gpu = paths["w3_gpu_dir"]
        w4_gpu = paths["w4_gpu_dir"]
        has_w3_clay_vectors = w3_gpu.exists() and len(list(w3_gpu.glob("*.npz"))) >= 49
        has_w4_clay_vectors = w4_gpu.exists() and len(list(w4_gpu.glob("*.npz"))) >= 39
    else:
        has_w3_clay_vectors = bool(clay_vectors_available)
        has_w4_clay_vectors = bool(clay_vectors_available)

    audits: list[E1PrerequisiteStatus] = []

    # Retrospective Clay arms: L2 metric replay on archived predictions; refitting gated on Clay vectors
    for clay_arm in ("clay_4x_probe", "clay_4x_plus_spectral"):
        missing_refit = [] if has_w3_clay_vectors else ["missing_clay_feature_vectors_for_refit"]
        claim = evaluate_claim_decision(
            claim_id=f"e1.prereq.retrospective.{clay_arm}.refit",
            has_observed_truth=True,
            missing_evidence_reasons=(
                ["clay_refitting_unavailable_without_feature_vectors"]
                if not has_w3_clay_vectors
                else []
            ),
            ci_low=0.0 if has_w3_clay_vectors else None,
            ci_high=0.0 if has_w3_clay_vectors else None,
            is_exploratory=True,
        )
        audits.append(
            E1PrerequisiteStatus(
                regime="retrospective_clear_scene",
                arm_name=clay_arm,
                prerequisites_met=paths["preds_n38"].exists(),
                missing_prerequisites=missing_refit,
                retrospective_substitution_blocked=False,
                achieved_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
                refit_available=has_w3_clay_vectors,
                refit_unavailable_reason=(
                    ""
                    if has_w3_clay_vectors
                    else "Clay feature vectors absent: archived predictions scored at L2_METRIC_REPLAY only; refitting (L3) unavailable."
                ),
                claim=claim,
            )
        )

    # Operational causal cutoffs (Day +3, +7, +14, +30)
    for cut in CAUSAL_CUTOFF_DAYS:
        regime: E1RegimeName = f"causal_day_{cut}"  # type: ignore[assignment]
        day_csv = paths[f"causal_day{cut}"]
        for arm in CAUSAL_CHIP_DEPENDENT_ARMS:
            missing = []
            if not have_causal_chips:
                missing.append(f"missing_causal_chips_directory(found={n_causal_npz}/39)")
            claim = evaluate_claim_decision(
                claim_id=f"e1.prereq.{regime}.{arm}",
                has_observed_truth=True,
                missing_evidence_reasons=missing or ["causal_chips_not_evaluated_in_l2_runner"],
                is_exploratory=True,
            )
            audits.append(
                E1PrerequisiteStatus(
                    regime=regime,
                    arm_name=arm,
                    prerequisites_met=have_causal_chips,
                    missing_prerequisites=missing,
                    retrospective_substitution_blocked=(not have_causal_chips and retro_exists),
                    achieved_evidence_level=None if not have_causal_chips else EvidenceLevel.L3_MODEL_REPLAY,
                    refit_available=have_causal_chips,
                    refit_unavailable_reason=(
                        "data/causal_chips/ absent; retrospective chips MUST NOT be substituted for day-specific imagery."
                        if not have_causal_chips
                        else ""
                    ),
                    claim=claim,
                )
            )
        for clay_arm in ("clay_4x_probe_py", "clay_4x_plus_spectral_py"):
            missing_refit = [] if has_w4_clay_vectors else ["missing_causal_clay_feature_vectors_for_refit"]
            claim = evaluate_claim_decision(
                claim_id=f"e1.prereq.{regime}.{clay_arm}",
                has_observed_truth=True,
                missing_evidence_reasons=(
                    [] if day_csv.exists() and has_w4_clay_vectors else missing_refit or ["missing_causal_day_csv"]
                ),
                ci_low=0.0 if (day_csv.exists() and has_w4_clay_vectors) else None,
                ci_high=0.0 if (day_csv.exists() and has_w4_clay_vectors) else None,
                is_exploratory=True,
            )
            audits.append(
                E1PrerequisiteStatus(
                    regime=regime,
                    arm_name=clay_arm,
                    prerequisites_met=day_csv.exists(),
                    missing_prerequisites=missing_refit,
                    retrospective_substitution_blocked=False,
                    achieved_evidence_level=EvidenceLevel.L2_METRIC_REPLAY if day_csv.exists() else None,
                    refit_available=has_w4_clay_vectors,
                    refit_unavailable_reason=(
                        ""
                        if has_w4_clay_vectors
                        else "Causal Clay vectors absent: archived predictions scored at L2_METRIC_REPLAY only; refitting unavailable."
                    ),
                    claim=claim,
                )
            )

    return audits


_SHIFT100_ARMS = {
    "dnbr_boa", "hgbc_boa_6band", "cnn_3x3_multiscale", "clay_4x_probe",
    "clay_4x_plus_spectral", "cnn_3x3_plus_clay_4x",
}


def _audit_shift100_from_results(
    results_json: dict[str, Any], pf38: pd.DataFrame
) -> dict[str, SpatialShiftLocalizationResult]:
    """Audit archived shift summaries. Per-fire shifted predictions are unavailable."""
    records = results_json.get("retrospective", {}).get("shift100_placebo", {}).get("forward_in_time_n38", {})
    if set(records) != _SHIFT100_ARMS:
        raise ValueError("E1 +100 m placebo requires the six archived forward arms.")
    out: dict[str, SpatialShiftLocalizationResult] = {}
    for arm, rec in records.items():
        ci = rec["auc_drop_ci"]
        counts = [ci.get(k) for k in ("wins", "losses", "ties")]
        if (
            ci.get("n") != len(pf38)
            or any(type(x) is not int or x < 0 for x in counts)
            or sum(counts) != len(pf38)
        ):
            raise ValueError(f"E1 +100 m invalid drop counts for {arm}.")
        # Archive summary scores are rounded to four decimals independently.
        real, shifted = rec["real_auc"], rec["shift100_auc"]
        pair_acc = pf38[f"{arm}_wins_100m"].sum() / pf38["n_pairs_100m"].sum()
        if (
            not 0 <= shifted <= 1
            or not math.isclose(real, pf38[f"{arm}_auc"].mean(), abs_tol=5e-5)
            or not math.isclose(rec["real_p100m_pw"], pair_acc, abs_tol=5e-5)
            or not math.isclose(ci["mean"], real - shifted, abs_tol=1.5e-4)
        ):
            raise ValueError(f"E1 +100 m archived means diverged for {arm}.")
        out[arm] = evaluate_spatial_shift_summary(
            arm_name=arm,
            mean_real=real,
            mean_shifted=shifted,
            mean_drop=ci["mean"],
            n_inc=ci["n"],
            n_dropped=ci["wins"],
            real_within_100m_pair_acc=float(rec["real_p100m_pw"]),
            shifted_within_100m_pair_acc=float(rec["shift100_p100m_pw"]),
        )
    return out


def run_e1_triage(
    archive_root: str | Path,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261213,
    clay_vectors_available: bool | None = None,
) -> E1StudyReport:
    """Run the offline M1 audit for Study E1 across retrospective clear-scene and causal Day +3/+7/+14/+30."""
    paths = _resolve_e1_paths(Path(archive_root))
    pf38 = pd.read_csv(paths["per_fire_n38"])
    pf39 = pd.read_csv(paths["per_fire_n39"])
    preds_n38 = pd.read_parquet(paths["preds_n38"])
    results_json = json.loads(paths["results_json"].read_text(encoding="utf-8"))

    # 1. Reconcile 39 targets vs 38 forward-eligible targets
    fk38 = set(pf38["fire_key"].astype(str))
    fk39 = set(pf39["fire_key"].astype(str))
    excluded_keys = sorted(fk39 - fk38)
    exclusions_n38 = {
        k: "excluded_zero_prior_year_source_fires" for k in excluded_keys
    }
    oak_distinct = ("Oak (2022)" in fk38) and ("Oak (2020)" in fk38)

    fwd_chron, unr_chron, camp_only_fires = _build_forward_chronology_audits(pf38, pf39)
    pf24 = pf38[pf38["year"].astype(int) >= 2021].reset_index(drop=True)

    reconciliation = E1ReconciliationReport(
        n_targets_total=int(len(pf39)),
        n_targets_forward_eligible=int(len(pf38)),
        n_targets_2021_2025=int(len(pf24)),
        n_targets_2019_2020_camp_only=len(camp_only_fires),
        excluded_from_forward=exclusions_n38,
        distinct_oak_incidents_verified=oak_distinct,
        camp_2018_only_target_fires=camp_only_fires,
        forward_chronology_audit=fwd_chron,
        unrestricted_chronology_audit=unr_chron,
    )

    # 2. Structure-level arm summaries (found, missed, partial, unscored + AUROC)
    arm_summaries_n38 = _compute_retrospective_arm_summaries_n38(pf38, preds_n38)

    # 3. Prerequisite audit (explicitly flags absent data/causal_chips/ and Clay refit availability)
    prereq_audits = audit_e1_prerequisites(
        archive_root,
        clay_vectors_available=clay_vectors_available,
    )

    # 4. +100 m spatial-shift localization check
    shift100 = _audit_shift100_from_results(results_json, pf38)
    shift100_all_pass = bool(shift100) and all(s.passed for s in shift100.values())

    # 5. Build CheckResults for the E1 ApplicabilityMatrix
    check_results = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS if (oak_distinct and len(pf38) == 38 and len(pf39) == 39) else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason="39 vs 38 target cohorts reconciled; Oak (2022) and Oak (2020) distinct; DINS labels verified.",
            details={
                "n_targets_total": len(pf39),
                "n_targets_forward": len(pf38),
                "excluded": exclusions_n38,
            },
        ),
        CheckResult(
            check_id="g2_physics_rothermel_and_grid",
            family=CheckFamily.G2_PHYSICS,
            status=CheckStatus.NOT_APPLICABLE,
            severity=CheckSeverity.DIAGNOSTIC,
            reason="Tabular/imagery structure damage task does not execute a physical fire-spread model.",
        ),
        CheckResult(
            check_id="g3_availability_chronology_and_cutoff",
            family=CheckFamily.G3_AVAILABILITY,
            status=fwd_chron.status,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Forward n=38 folds satisfy max(train_year) < min(test_year); "
                f"{len(camp_only_fires)} 2019-2020 fires flagged with Camp-2018-only single-incident warning."
                if fwd_chron.passed
                else "Forward chronology check failed."
            ),
            details={"camp_2018_only_warnings": fwd_chron.low_prior_incident_warnings},
        ),
        CheckResult(
            check_id="g4_leakage_label_perturbation",
            family=CheckFamily.G4_LEAKAGE,
            status=CheckStatus.NOT_RUN,
            severity=CheckSeverity.DIAGNOSTIC,
            reason="L2 replay scores archived predictions with omitted fit stages declared explicitly.",
        ),
        CheckResult(
            check_id="g5_comparison_contract_and_alignment",
            family=CheckFamily.G5_COMPARISON,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason="Recomputed each retrospective AUROC and top-20% capture from structure rows. Causal top-100 and cohort contracts are separate.",
        ),
        CheckResult(
            check_id="g6_interpretation_placebos_and_claims",
            family=CheckFamily.G6_INTERPRETATION,
            status=CheckStatus.PASS if shift100_all_pass else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Archived +100 m summaries pass the localization gates for {len(shift100)} arms."
                if shift100_all_pass
                else "+100 m spatial shift localization check failed."
            ),
        ),
    ]
    if fwd_chron.low_prior_incident_warnings:
        check_results.append(
            CheckResult(
                check_id="g3_min_prior_incidents_warning",
                family=CheckFamily.G3_AVAILABILITY,
                status=CheckStatus.FAIL,
                severity=CheckSeverity.WARNING,
                reason="; ".join(fwd_chron.low_prior_incident_warnings),
                details={"camp_2018_only_fires": camp_only_fires},
            )
        )

    matrix = default_applicability_matrix("e1_damage_triage")
    applicability = matrix.evaluate(check_results)
    required_status_map = {
        cr.check_id: cr.status
        for cr in check_results
        if cr.severity == CheckSeverity.REQUIRED and cr.status != CheckStatus.NOT_APPLICABLE
    }

    # 6. Recompute all 3 Plan v4 retrospective comparator rows (plus broader ladder) on n=38
    retro_comp_pairs = [
        ("clay_4x_plus_spectral", "legacy_320m_clay"),
        ("clay_4x_plus_spectral", "legacy_terrain_no_clay"),
        ("clay_4x_plus_spectral", "hgbc_boa_7band"),
        ("clay_4x_plus_spectral", "hgbc_boa_6band"),
        ("clay_4x_plus_spectral", "dnbr_boa"),
        ("clay_4x_plus_spectral", "spectral_boa_linear"),
        ("clay_4x_plus_spectral", "cnn_3x3_multiscale"),
    ]
    retro_n38_comps = [
        _compare_retrospective_pair(
            pf38,
            cohort="forward_n38",
            candidate_arm=cand,
            comparator_arm=comp,
            exclusions=exclusions_n38,
            required_checks=required_status_map,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for cand, comp in retro_comp_pairs
    ]

    # Separate contract for the 2021-2025 (n=24) subset!
    exclusions_n24 = {
        **exclusions_n38,
        "2019_2020_camp_only_14_fires": "excluded_by_2021_2025_subset_contract_min_5_prior_sources",
    }
    retro_n24_comps = [
        _compare_retrospective_pair(
            pf24,
            cohort="forward_2021_2025_n24",
            candidate_arm=cand,
            comparator_arm=comp,
            exclusions=exclusions_n24,
            required_checks=required_status_map,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for cand, comp in (
            ("clay_4x_plus_spectral", "legacy_320m_clay"),
            ("clay_4x_plus_spectral", "legacy_terrain_no_clay"),
            ("clay_4x_plus_spectral", "hgbc_boa_7band"),
        )
    ]

    # 7. Operational causal cutoffs (Days +3, +7, +14, +30; fixed-count Top-100 budget)
    causal_comps: list[E1ComparatorResult] = []
    for cut in CAUSAL_CUTOFF_DAYS:
        day_csv = paths[f"causal_day{cut}"]
        if not day_csv.exists():
            continue
        day_df = pd.read_csv(day_csv)
        day_counts = day_df.loc[day_df["year"] > 2018].set_index(_FIRE_COLUMNS)
        expected_counts = pf38.set_index(_FIRE_COLUMNS)[["total", "loss"]].sort_index()
        actual_counts = day_counts[["n_total", "n_dest"]].sort_index()
        actual_counts.columns = expected_counts.columns
        if not actual_counts.equals(expected_counts):
            raise ValueError(f"E1 day +{cut} forward fire roster or population counts diverged.")
        for cohort_name, excl in (
            ("forward_n38", exclusions_n38),
            ("forward_2021_2025_n24", exclusions_n24),
        ):
            causal_comps.append(
                _evaluate_causal_day_cutoff(
                    day_df,
                    cutoff_day=cut,
                    cohort=cohort_name,  # type: ignore[arg-type]
                    candidate_arm="clay_4x_plus_spectral_py",
                    comparator_arm="spectral_linear_py",
                    exclusions=excl,
                    required_checks=required_status_map,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
            )
            causal_comps.append(
                _evaluate_causal_day_cutoff(
                    day_df,
                    cutoff_day=cut,
                    cohort=cohort_name,  # type: ignore[arg-type]
                    candidate_arm="clay_4x_plus_spectral_py",
                    comparator_arm="dnbr_plus_viirs",
                    exclusions=excl,
                    required_checks=required_status_map,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
            )

    return E1StudyReport(
        reconciliation=reconciliation,
        retrospective_arms_n38=arm_summaries_n38,
        retrospective_comparator_rows_n38=retro_n38_comps,
        retrospective_comparator_rows_n24=retro_n24_comps,
        causal_cutoff_comparisons=causal_comps,
        prerequisite_audits=prereq_audits,
        shift100_localization=shift100,
        applicability=applicability,
        check_results=check_results,
    )
