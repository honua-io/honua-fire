"""E4: Pre-Fire Building Geometry, Edge-Gap, and Canopy Transfer Audit.

Implements Plan v4 Section 3 (E4):
- Uses ``p3_prefire_gap/`` (``prefire_vulnerability_note.md``, ``data/edge_gaps.parquet``,
  ``data/canopy.parquet``, ``data/canopy_audit.json``, ``data/scored_15m_C100.parquet``,
  ``data/operational_bridge_roster.csv``) via configurable archive root / ``FIRE_ARCHIVE``.
- Verifies building footprints, pre-fire canopy acquisition years (strictly ``< fire_year``),
  spatial join coverage (``edge_gaps`` <-> ``canopy``), LANDFIRE ``CH / 10`` decimeter scaling,
  and target-dependent missingness via ``honua_fire.governance.audit_nodata_target_leakage``.
- Evaluates 2021-22 train -> 2024-25 forward transfer comparing:
  (1) building density / CRPS baseline, (2) geometry alone, (3) geometry + edge gap,
  and (4) geometry + canopy (separating LiDAR-with-missingness-indicator vs LANDFIRE-only).
- Exposes missing-data indicator effects and incident-exclusion sensitivity (all 8 new
  2024-25 fires vs 6 LiDAR-covered fires excluding Borel & Nixon), reports per-incident
  AUROC and prioritization change at predeclared top-20% inspection budget, and restricts
  claims strictly to the sampled residential population and endpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import rankdata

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
from honua_fire.governance import audit_nodata_target_leakage
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    PairedClusterBootstrapResult,
    evaluate_claim_decision,
    paired_cluster_bootstrap_equal,
)
from honua_fire_ca_archive.studies.e5_mosquito import fit_l2_logistic, predict_l2_logistic

E4_REQUIRED_FILES: tuple[str, ...] = (
    "p3_prefire_gap/prefire_vulnerability_note.md",
    "p3_prefire_gap/data/edge_gaps.parquet",
    "p3_prefire_gap/data/canopy.parquet",
    "p3_prefire_gap/data/canopy_audit.json",
    "p3_prefire_gap/data/scored_15m_C100.parquet",
    "p3_prefire_gap/data/operational_bridge_roster.csv",
)

E4_CORE_ARMS: tuple[tuple[str, str, str], ...] = (
    ("building_density", "arm0_crps", "Building density / CRPS baseline"),
    ("geometry_alone", "arm1_focal", "Focal building geometry alone"),
    ("geometry_plus_edge_gap", "arm3_edge_gap", "Geometry + nearest edge gap"),
    ("geometry_plus_canopy_lf", "arm4_lf_only", "Geometry + edge gap + LANDFIRE canopy (no LiDAR indicator)"),
    ("geometry_plus_canopy_3dep", "arm4_canopy_3dep", "Geometry + edge gap + 3DEP LiDAR canopy (with has_lidar indicator)"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return u / (n_pos * n_neg)


def _top_fraction_capture(y_true: np.ndarray, scores: np.ndarray, budget_frac: float = 0.20) -> tuple[float, float]:
    """Tie-aware top-budget-fraction capture returning (captured_destroyed_count, recall_rate)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    n_pos = int(np.sum(y))
    if n == 0 or n_pos == 0:
        return 0.0, float("nan")
    valid = np.flatnonzero(np.isfinite(s))
    if len(valid) == 0:
        return 0.0, 0.0
    k = max(1, min(int(round(budget_frac * n)), len(valid)))
    vals = s[valid]
    order = np.argsort(-vals, kind="mergesort")
    cut = vals[order[k - 1]]
    above = valid[vals > cut]
    ties = valid[vals == cut]
    w = np.zeros(n, dtype=np.float64)
    w[above] = 1.0
    rem = k - len(above)
    if rem > 0 and len(ties) > 0:
        w[ties] = rem / len(ties)
    captured = float(np.sum(w[y]))
    return captured, captured / n_pos


def build_e4_contract(
    *,
    fold_name: str,
    incident_names: tuple[str, ...],
    comparator_id: str = "geometry_alone",
    budget_frac: float = 0.20,
    truth_hash: str = "e4_prefire_eval",
    exclusions: dict[str, str] | None = None,
) -> EvaluationContract:
    """Create an immutable EvaluationContract scoped to E4's sampled population & endpoint."""
    return EvaluationContract(
        contract_id=f"e4_prefire_{fold_name}_vs_{comparator_id}_top{int(budget_frac * 100)}",
        study_id="E4",
        population=PopulationContract(
            task="e4_prefire",
            endpoint="binary_structure_destroyed_15m_linked_residences",
            label_version="dins_15m_linked_residences_v1",
            ordered_unit_ids=incident_names,
            truth_hash=truth_hash,
            eligible_roster=incident_names,
            exclusions=dict(exclusions or {}),
            missing_data_rules="expose_lidar_missingness_indicator_and_subset_sensitivity",
            coverage_policy="sampled_15m_linked_residential_population_only",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario=f"train_2021_2022_eval_2024_2025_{fold_name}",
            prediction_origin_per_unit="pre_fire_static_cutoff",
            cutoff="strictly_pre_fire_year",
            horizon="pre_ignition_vulnerability",
            product_vintage="microsoft_footprints_3dep_lidar_lf2016_pre_fire",
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            folds="temporal_2021_2022_to_2024_2025",
            incident_groups=incident_names,
            spatial_buffers="incident_disjoint_new_vs_repeat_separated",
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version="e4_prefire_v1",
            operating_budget=f"top_{int(budget_frac * 100)}pct_structures_per_incident",
            thresholds={"budget_fraction": budget_frac},
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="per_incident_auroc_and_top20_capture",
            units="auroc",
            direction=MetricDirection.HIGHER_IS_BETTER,
            weights="equal_incident",
            aggregation="equal_incident_mean",
            resampling_unit="incident",
            seed=20261213,
            interval_method="paired_cluster_bootstrap",
            test_family="directional",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=(
                "g1_inputs_rights_and_schema",
                "g3_availability_chronology_and_cutoff",
                "g5_comparison_contract_and_alignment",
                "g6_interpretation_placebos_and_claims",
            ),
            required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
    )


class E4PerIncidentArmMetric(BaseModel):
    """Per-incident AUROC and predeclared budget capture for one E4 arm."""

    model_config = ConfigDict(frozen=True)

    incident: str
    year: int
    fold: str
    n_structures: int
    n_destroyed: int
    has_lidar_frac: float
    auroc: float | None
    top_budget_captured: float
    top_budget_recall: float | None


class E4ArmComparison(BaseModel):
    """Paired incident-level comparison of a candidate arm vs comparator at AUROC and budget."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str
    cohort_name: str
    candidate_arm: str
    comparator_arm: str
    n_incidents: int
    auroc_bootstrap: PairedClusterBootstrapResult
    top_budget_recall_bootstrap: PairedClusterBootstrapResult
    total_extra_destroyed_captured: float
    claim_decision: ClaimDecision


class E4InputAndCutoffAudit(BaseModel):
    """Pre-fire cutoff, footprint/canopy spatial join, LANDFIRE scaling, and missingness audit."""

    model_config = ConfigDict(frozen=True)

    n_canopy_rows: int
    n_edge_gap_rows: int
    n_spatial_join_matched: int
    spatial_join_match_rate: float
    n_fires_audited_for_canopy_year: int
    n_post_or_same_year_canopy_items_excluded: int
    canopy_cutoff_clean: bool
    lf_ch_div10_verified: bool
    nodata_target_leakage_flagged_features: list[str]
    nodata_audit_summary: dict[str, Any]
    missing_lidar_incidents: list[str]


class E4MissingnessSensitivity(BaseModel):
    """Exposes how missing-data indicators and incident exclusions shift canopy arm performance."""

    model_config = ConfigDict(frozen=True)

    all_new_fires_n: int
    lidar_only_fires_n: int
    excluded_no_lidar_incidents: list[str]
    canopy_3dep_mean_auroc_all_new: float
    canopy_3dep_mean_auroc_lidar_only: float
    canopy_lf_only_mean_auroc_all_new: float
    canopy_lf_only_mean_auroc_lidar_only: float
    missing_indicator_auroc_shift_all_new: float
    exclusion_auroc_shift_3dep: float


class E4StudyResult(BaseModel):
    """Complete E4 pre-fire geometry/edge-gap/canopy transfer audit result."""

    model_config = ConfigDict(frozen=True)

    study_id: str = "E4"
    resolved: bool
    evidence_level: EvidenceLevel
    train_years: tuple[int, ...] = (2021, 2022)
    eval_years: tuple[int, ...] = (2024, 2025)
    budget_fraction: float = 0.20
    population_scope: str = (
        "Sampled 15 m building-footprint-linked residential structures only; "
        "do not generalize beyond linked residential cohorts or pre-fire binary destruction endpoint."
    )
    input_digests: dict[str, str] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    contract_sha256: str | None = None
    input_audit: E4InputAndCutoffAudit | None = None
    per_incident_by_arm: dict[str, list[E4PerIncidentArmMetric]] = Field(default_factory=dict)
    arm_mean_auroc_new_fold: dict[str, float] = Field(default_factory=dict)
    arm_mean_top20_recall_new_fold: dict[str, float] = Field(default_factory=dict)
    comparisons: list[E4ArmComparison] = Field(default_factory=list)
    missingness_sensitivity: E4MissingnessSensitivity | None = None
    operational_bridge_summary: dict[str, Any] = Field(default_factory=dict)
    check_results: list[CheckResult] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


def _evaluate_e4_dataframe(
    df_eval: pd.DataFrame,
    *,
    arm_col_map: dict[str, str],
    input_audit: E4InputAndCutoffAudit,
    evidence_level: EvidenceLevel,
    input_digests: dict[str, str],
    bridge_summary: dict[str, Any] | None = None,
    budget_frac: float = 0.20,
) -> E4StudyResult:
    """Evaluate E4 arms on a 2024-25 forward evaluation DataFrame."""
    new_df = df_eval[df_eval["fold"] == "new"].copy()
    new_cases = sorted(new_df["case"].astype(str).unique().tolist())
    repeat_cases = sorted(df_eval[df_eval["fold"] == "repeat"]["case"].astype(str).unique().tolist())

    exclusions = {c: "Separated into repeat-fire fold (not pooled into primary 8-fire new fold)" for c in repeat_cases}
    contract = build_e4_contract(
        fold_name="new",
        incident_names=tuple(new_cases),
        comparator_id="geometry_alone",
        budget_frac=budget_frac,
        truth_hash=sha256_canonical(input_digests),
        exclusions=exclusions,
    )

    per_incident_by_arm: dict[str, list[E4PerIncidentArmMetric]] = {}
    arm_mean_auroc: dict[str, float] = {}
    arm_mean_top20: dict[str, float] = {}

    for arm_name, col_name in arm_col_map.items():
        if col_name not in df_eval.columns:
            continue
        recs: list[E4PerIncidentArmMetric] = []
        for (fold_val, inc_name), g in df_eval.groupby(["fold", "case"], sort=True):
            y = g["label"].to_numpy(dtype=bool)
            s = g[col_name].to_numpy(dtype=np.float64)
            auc = _auc_score(y, s)
            cap, rec = _top_fraction_capture(y, s, budget_frac=budget_frac)
            recs.append(
                E4PerIncidentArmMetric(
                    incident=str(inc_name),
                    year=int(g["year"].iloc[0]),
                    fold=str(fold_val),
                    n_structures=int(len(g)),
                    n_destroyed=int(np.sum(y)),
                    has_lidar_frac=round(float(g["has_lidar"].mean()), 4),
                    auroc=round(float(auc), 6) if np.isfinite(auc) else None,
                    top_budget_captured=round(float(cap), 4),
                    top_budget_recall=round(float(rec), 6) if np.isfinite(rec) else None,
                )
            )
        per_incident_by_arm[arm_name] = recs
        new_aucs = [r.auroc for r in recs if r.fold == "new" and r.auroc is not None]
        new_recs = [r.top_budget_recall for r in recs if r.fold == "new" and r.top_budget_recall is not None]
        if new_aucs:
            arm_mean_auroc[arm_name] = round(float(np.mean(new_aucs)), 6)
        if new_recs:
            arm_mean_top20[arm_name] = round(float(np.mean(new_recs)), 6)

    def _run_pair_comp(
        comp_id: str,
        cohort_name: str,
        cand_arm: str,
        base_arm: str,
        allowed_incidents: list[str],
    ) -> E4ArmComparison | None:
        if cand_arm not in per_incident_by_arm or base_arm not in per_incident_by_arm:
            return None
        cand_map = {r.incident: r for r in per_incident_by_arm[cand_arm] if r.incident in allowed_incidents}
        base_map = {r.incident: r for r in per_incident_by_arm[base_arm] if r.incident in allowed_incidents}
        common = sorted(set(cand_map.keys()) & set(base_map.keys()))
        if not common:
            return None

        c_auc = [cand_map[k].auroc if cand_map[k].auroc is not None else float("nan") for k in common]
        b_auc = [base_map[k].auroc if base_map[k].auroc is not None else float("nan") for k in common]
        c_rec = [
            cand_map[k].top_budget_recall if cand_map[k].top_budget_recall is not None else float("nan")
            for k in common
        ]
        b_rec = [
            base_map[k].top_budget_recall if base_map[k].top_budget_recall is not None else float("nan")
            for k in common
        ]
        extra_dest = float(
            sum(cand_map[k].top_budget_captured - base_map[k].top_budget_captured for k in common)
        )

        boot_auc = paired_cluster_bootstrap_equal(
            common,
            c_auc,
            b_auc,
            metric_name="auroc",
            units="auroc",
            higher_is_better=True,
            n_bootstrap=2000,
            seed=20261213,
        )
        boot_rec = paired_cluster_bootstrap_equal(
            common,
            c_rec,
            b_rec,
            metric_name=f"top{int(budget_frac * 100)}_recall",
            units="recall",
            higher_is_better=True,
            n_bootstrap=2000,
            seed=20261213,
        )
        decision = evaluate_claim_decision(
            claim_id=f"e4_{cohort_name}_{comp_id}",
            required_checks={
                "g3_availability_chronology_and_cutoff": (
                    CheckStatus.PASS if input_audit.canopy_cutoff_clean else CheckStatus.FAIL
                ),
            },
            oriented_effect=boot_auc.oriented_effect,
            ci_low=boot_auc.oriented_ci_low,
            ci_high=boot_auc.oriented_ci_high,
            primary_rule="directional",
            n_independent_units=boot_auc.n_valid_clusters,
            min_independent_units=5,
            is_exploratory=True,
        )
        return E4ArmComparison(
            comparison_id=comp_id,
            cohort_name=cohort_name,
            candidate_arm=cand_arm,
            comparator_arm=base_arm,
            n_incidents=len(common),
            auroc_bootstrap=boot_auc,
            top_budget_recall_bootstrap=boot_rec,
            total_extra_destroyed_captured=round(extra_dest, 3),
            claim_decision=decision,
        )

    lidar_new_cases = sorted(
        inc for inc in new_cases if inc not in set(input_audit.missing_lidar_incidents)
    )
    comparisons: list[E4ArmComparison] = []
    pair_specs = (
        ("geometry_vs_density", "new_all", "geometry_alone", "building_density", new_cases),
        ("edge_gap_vs_geometry", "new_all", "geometry_plus_edge_gap", "geometry_alone", new_cases),
        ("canopy_3dep_vs_geometry", "new_all", "geometry_plus_canopy_3dep", "geometry_alone", new_cases),
        ("canopy_3dep_vs_edge_gap", "new_all", "geometry_plus_canopy_3dep", "geometry_plus_edge_gap", new_cases),
        ("canopy_3dep_vs_lf_only", "new_all", "geometry_plus_canopy_3dep", "geometry_plus_canopy_lf", new_cases),
        ("canopy_3dep_vs_geometry_lidar_only", "new_lidar_only", "geometry_plus_canopy_3dep", "geometry_alone", lidar_new_cases),
    )
    for comp_id, cohort_name, cand_arm, base_arm, inc_list in pair_specs:
        c_obj = _run_pair_comp(comp_id, cohort_name, cand_arm, base_arm, inc_list)
        if c_obj is not None:
            comparisons.append(c_obj)

    # Missing-data indicator & incident-exclusion sensitivity
    sensitivity: E4MissingnessSensitivity | None = None
    if (
        "geometry_plus_canopy_3dep" in per_incident_by_arm
        and "geometry_plus_canopy_lf" in per_incident_by_arm
    ):
        c3_all = [
            r.auroc for r in per_incident_by_arm["geometry_plus_canopy_3dep"]
            if r.fold == "new" and r.auroc is not None
        ]
        c3_lid = [
            r.auroc for r in per_incident_by_arm["geometry_plus_canopy_3dep"]
            if r.fold == "new" and r.incident in lidar_new_cases and r.auroc is not None
        ]
        clf_all = [
            r.auroc for r in per_incident_by_arm["geometry_plus_canopy_lf"]
            if r.fold == "new" and r.auroc is not None
        ]
        clf_lid = [
            r.auroc for r in per_incident_by_arm["geometry_plus_canopy_lf"]
            if r.fold == "new" and r.incident in lidar_new_cases and r.auroc is not None
        ]
        if c3_all and c3_lid and clf_all and clf_lid:
            m3_all = float(np.mean(c3_all))
            m3_lid = float(np.mean(c3_lid))
            mlf_all = float(np.mean(clf_all))
            mlf_lid = float(np.mean(clf_lid))
            sensitivity = E4MissingnessSensitivity(
                all_new_fires_n=len(new_cases),
                lidar_only_fires_n=len(lidar_new_cases),
                excluded_no_lidar_incidents=list(input_audit.missing_lidar_incidents),
                canopy_3dep_mean_auroc_all_new=round(m3_all, 6),
                canopy_3dep_mean_auroc_lidar_only=round(m3_lid, 6),
                canopy_lf_only_mean_auroc_all_new=round(mlf_all, 6),
                canopy_lf_only_mean_auroc_lidar_only=round(mlf_lid, 6),
                missing_indicator_auroc_shift_all_new=round(m3_all - mlf_all, 6),
                exclusion_auroc_shift_3dep=round(m3_lid - m3_all, 6),
            )

    checks = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS if input_audit.lf_ch_div10_verified else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Footprint-canopy spatial join {input_audit.n_spatial_join_matched}/"
                f"{input_audit.n_edge_gap_rows} ({100.0 * input_audit.spatial_join_match_rate:.1f}%); "
                f"LANDFIRE CH/10 scaling verified={input_audit.lf_ch_div10_verified}."
            ),
        ),
        CheckResult(
            check_id="g3_availability_chronology_and_cutoff",
            family=CheckFamily.G3_AVAILABILITY,
            status=CheckStatus.PASS if input_audit.canopy_cutoff_clean else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Pre-fire canopy year cutoff verified across {input_audit.n_fires_audited_for_canopy_year} "
                f"incidents; target-dependent missingness flagged on "
                f"{input_audit.nodata_target_leakage_flagged_features}."
            ),
        ),
        CheckResult(
            check_id="g3_missingness_target_leakage_warning",
            family=CheckFamily.G3_AVAILABILITY,
            status=(
                CheckStatus.FAIL
                if input_audit.nodata_target_leakage_flagged_features
                else CheckStatus.PASS
            ),
            severity=CheckSeverity.WARNING,
            reason=(
                f"Target-dependent missingness detected on {input_audit.nodata_target_leakage_flagged_features} "
                f"(LiDAR-absent incidents: {input_audit.missing_lidar_incidents}); sensitivity reported."
            ),
        ),
    ]

    return E4StudyResult(
        resolved=True,
        evidence_level=evidence_level,
        budget_fraction=budget_frac,
        input_digests=input_digests,
        missing_inputs=[],
        contract_sha256=contract.sha256(),
        input_audit=input_audit,
        per_incident_by_arm=per_incident_by_arm,
        arm_mean_auroc_new_fold=arm_mean_auroc,
        arm_mean_top20_recall_new_fold=arm_mean_top20,
        comparisons=comparisons,
        missingness_sensitivity=sensitivity,
        operational_bridge_summary=dict(bridge_summary or {}),
        check_results=checks,
        caveats=[
            "Claims are strictly restricted to the sampled 15 m building-footprint-linked residential population and binary destruction endpoint.",
            "3DEP LiDAR coverage is absent on a subset of incidents (e.g. Borel, Nixon), creating target-dependent missingness that must be exposed via LiDAR-only subset sensitivity and LANDFIRE-only controls.",
            "Repeat-fire fold (Park, Eaton, Palisades) is kept strictly separated from the primary 8-fire new evaluation fold.",
        ],
    )


def run_e4_study(archive_root: Path | str | None = None) -> E4StudyResult:
    """Audit E4 pre-fire geometry, edge-gap, and canopy transfer from local archive (zero network)."""
    resolved_root: Path | None
    if archive_root is not None:
        resolved_root = Path(archive_root)
    else:
        env_root = os.environ.get("FIRE_ARCHIVE")
        resolved_root = Path(env_root) if env_root else None

    missing: list[str] = []
    if resolved_root is None or not resolved_root.exists():
        missing = list(E4_REQUIRED_FILES)
    else:
        for rel in E4_REQUIRED_FILES:
            if not (resolved_root / rel).exists():
                missing.append(rel)

    if missing or resolved_root is None:
        return E4StudyResult(
            resolved=False,
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            missing_inputs=missing,
            check_results=[
                CheckResult(
                    check_id="g1_inputs_rights_and_schema",
                    family=CheckFamily.G1_INPUTS,
                    status=CheckStatus.NOT_RUN,
                    severity=CheckSeverity.REQUIRED,
                    reason=f"Missing local E4 archive files: {missing}",
                )
            ],
            caveats=["Historical E4 archive inputs were unavailable; marked unresolved."],
        )

    digests = {rel: _sha256_file(resolved_root / rel) for rel in E4_REQUIRED_FILES}
    data_dir = resolved_root / "p3_prefire_gap" / "data"

    edge_gaps = pd.read_parquet(data_dir / "edge_gaps.parquet")
    canopy = pd.read_parquet(data_dir / "canopy.parquet")
    canopy_audit = json.loads((data_dir / "canopy_audit.json").read_text(encoding="utf-8"))
    scored = pd.read_parquet(data_dir / "scored_15m_C100.parquet")
    bridge = pd.read_csv(data_dir / "operational_bridge_roster.csv")

    matched_ids = len(set(edge_gaps["building_id"]).intersection(set(canopy["building_id"])))
    fires_meta = canopy_audit.get("fires", [])
    n_post_excl = sum(int(f.get("hag_excl_post_or_same", 0)) for f in fires_meta)
    # Confirm every fire's pre_years are strictly < fire_year
    cutoff_clean = True
    for f in fires_meta:
        fy = int(f["fire_year"])
        for py in f.get("hag_pre_years", []):
            if int(py) >= fy:
                cutoff_clean = False

    lf_audit = canopy_audit.get("lf2016_ch_scaling_audit", {})
    lf_div10_ok = (
        float(lf_audit.get("rmse_div10_vs_lidar_m", 999.0))
        < float(lf_audit.get("rmse_raw_vs_lidar_m", 0.0))
    )

    new_df = scored[scored["fold"] == "new"].copy()
    audit_cols = [
        c
        for c in ("zone0_canopy_cover", "ring5_30_canopy_cover", "edge_gap_m", "lf_ch_m_0")
        if c in new_df.columns
    ]
    nodata_res = audit_nodata_target_leakage(
        new_df,
        feature_cols=audit_cols,
        target_col="label",
    )
    flagged_feats = sorted(str(f) for f in nodata_res.get("leaking_features", []))
    missing_lidar_incidents = sorted(
        str(inc)
        for inc, grp in new_df.groupby("case")
        if float(grp["has_lidar"].mean()) < 0.5
    )

    input_audit = E4InputAndCutoffAudit(
        n_canopy_rows=int(len(canopy)),
        n_edge_gap_rows=int(len(edge_gaps)),
        n_spatial_join_matched=int(matched_ids),
        spatial_join_match_rate=round(matched_ids / max(len(edge_gaps), 1), 6),
        n_fires_audited_for_canopy_year=len(fires_meta),
        n_post_or_same_year_canopy_items_excluded=n_post_excl,
        canopy_cutoff_clean=cutoff_clean,
        lf_ch_div10_verified=lf_div10_ok,
        nodata_target_leakage_flagged_features=flagged_feats,
        nodata_audit_summary={
            "passed": bool(nodata_res.get("passed", True)),
            "flagged": not bool(nodata_res.get("passed", True)),
            "n_features": len(audit_cols),
            "leaking_features": flagged_feats,
        },
        missing_lidar_incidents=missing_lidar_incidents,
    )

    # Summarize operational bridge roster (inside_perimeter scope, predeclared seats_20 / seats_100)
    br_in = bridge[bridge["scope"] == "inside_perimeter"]
    bridge_summary = {
        "n_rows": int(len(bridge)),
        "n_cases": int(bridge["case"].nunique()),
        "cutoffs": sorted(int(c) for c in bridge["cutoff"].unique().tolist()),
        "inside_perimeter_mean_frac_unreliable": (
            round(float(br_in["frac_unreliable"].mean()), 4) if len(br_in) else None
        ),
    }

    arm_col_map = {arm_name: col_name for arm_name, col_name, _ in E4_CORE_ARMS}
    return _evaluate_e4_dataframe(
        scored,
        arm_col_map=arm_col_map,
        input_audit=input_audit,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        input_digests=digests,
        bridge_summary=bridge_summary,
        budget_frac=0.20,
    )


def run_e4_synthetic_demo(seed: int = 20261213) -> E4StudyResult:
    """Offline 2021-22 train -> 2024-25 eval E4 demonstration (L3_MODEL_REPLAY, zero archive)."""
    rng = np.random.default_rng(seed)

    def _make_cohort(incidents: list[tuple[str, int, str, bool, float]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for inc_name, yr, fold, has_lid, base_shift in incidents:
            n = 120
            density = rng.normal(0.0, 1.0, size=n)
            focal_area = rng.normal(0.0, 1.0, size=n)
            edge_gap = rng.normal(0.0, 1.0, size=n)
            lf_canopy = rng.normal(0.0, 1.0, size=n)
            lidar_canopy = np.where(has_lid, lf_canopy + rng.normal(0.0, 0.35, size=n), np.nan)

            # Higher base destruction on non-LiDAR incident simulates confounded missingness!
            logit = (
                -0.8
                + base_shift
                + 0.20 * density
                + 0.45 * focal_area
                - 0.70 * edge_gap
                + 0.35 * lf_canopy
            )
            p = 1.0 / (1.0 + np.exp(-logit))
            y = rng.random(n) < p
            for i in range(n):
                rows.append(
                    {
                        "case": inc_name,
                        "year": yr,
                        "fold": fold,
                        "label": bool(y[i]),
                        "has_lidar": 1.0 if has_lid else 0.0,
                        "density": float(density[i]),
                        "focal_area": float(focal_area[i]),
                        "edge_gap_m": float(edge_gap[i]),
                        "lf_ch_m_0": float(lf_canopy[i]),
                        "zone0_canopy_cover": float(lidar_canopy[i]),
                    }
                )
        return pd.DataFrame(rows)

    train_df = _make_cohort(
        [
            ("SynTrain_2021_A", 2021, "train", True, 0.0),
            ("SynTrain_2021_B", 2021, "train", False, 0.8),
            ("SynTrain_2022_C", 2022, "train", True, -0.1),
            ("SynTrain_2022_D", 2022, "train", True, 0.1),
            ("SynTrain_2022_E", 2022, "train", False, 0.7),
        ]
    )
    eval_df = _make_cohort(
        [
            ("SynEval_2024_1", 2024, "new", True, 0.0),
            ("SynEval_2024_2", 2024, "new", False, 1.1),
            ("SynEval_2024_3", 2024, "new", True, -0.2),
            ("SynEval_2024_4", 2024, "new", True, 0.1),
            ("SynEval_2024_5", 2024, "new", True, -0.1),
            ("SynEval_2025_6", 2025, "new", True, 0.0),
            ("SynEval_2025_7", 2025, "new", False, 0.9),
            ("SynEval_2025_8", 2025, "new", True, 0.05),
        ]
    )

    # Fit 2021-22 -> predict 2024-25 for each arm
    arm_features = {
        "building_density": ["density"],
        "geometry_alone": ["density", "focal_area"],
        "geometry_plus_edge_gap": ["density", "focal_area", "edge_gap_m"],
        "geometry_plus_canopy_lf": ["density", "focal_area", "edge_gap_m", "lf_ch_m_0"],
        "geometry_plus_canopy_3dep": [
            "density",
            "focal_area",
            "edge_gap_m",
            "lf_ch_m_0",
            "zone0_canopy_cover",
            "has_lidar",
        ],
    }
    arm_col_map: dict[str, str] = {}
    y_tr = train_df["label"].to_numpy(dtype=int)
    for arm_name, cols in arm_features.items():
        model = fit_l2_logistic(train_df[cols].to_numpy(dtype=np.float64), y_tr, l2=1.0)
        score_col = f"score_{arm_name}"
        eval_df[score_col] = predict_l2_logistic(model, eval_df[cols].to_numpy(dtype=np.float64))
        arm_col_map[arm_name] = score_col

    nodata_res = audit_nodata_target_leakage(
        eval_df,
        feature_cols=["zone0_canopy_cover", "edge_gap_m", "lf_ch_m_0"],
        target_col="label",
    )
    flagged_feats = sorted(str(f) for f in nodata_res.get("leaking_features", []))
    missing_lidar_incidents = sorted(
        str(inc)
        for inc, grp in eval_df.groupby("case")
        if float(grp["has_lidar"].mean()) < 0.5
    )

    input_audit = E4InputAndCutoffAudit(
        n_canopy_rows=int(len(train_df) + len(eval_df)),
        n_edge_gap_rows=int(len(train_df) + len(eval_df)),
        n_spatial_join_matched=int(len(train_df) + len(eval_df)),
        spatial_join_match_rate=1.0,
        n_fires_audited_for_canopy_year=13,
        n_post_or_same_year_canopy_items_excluded=0,
        canopy_cutoff_clean=True,
        lf_ch_div10_verified=True,
        nodata_target_leakage_flagged_features=flagged_feats,
        nodata_audit_summary={
            "passed": bool(nodata_res.get("passed", True)),
            "flagged": not bool(nodata_res.get("passed", True)),
            "n_features": 3,
            "leaking_features": flagged_feats,
        },
        missing_lidar_incidents=missing_lidar_incidents,
    )

    return _evaluate_e4_dataframe(
        eval_df,
        arm_col_map=arm_col_map,
        input_audit=input_audit,
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        input_digests={"synthetic": f"synthetic_e4_seed_{seed}"},
        bridge_summary={"synthetic": True},
        budget_frac=0.20,
    )
