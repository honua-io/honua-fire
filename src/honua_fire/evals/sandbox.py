"""Fresh offline sandbox fixture materializer for all 15 pairs / 30 skill-eval cases.

Materializes self-contained, zero-network, zero-workstation-path fixtures inside a
fresh temporary sandbox directory for every case in ``evals/skills/cases.yaml``:

- Pair 01 builds real E5 Mosquito ``.firebundle`` archives using opaque bundle IDs
  (``bundle_01a.firebundle`` and ``bundle_01b.firebundle``) without leaking counts,
  diagnoses, expected verdicts, or trap labels into the agent-facing prompt, and
  derives exact decision-flip and FOR/FNR counts dynamically from the materialized
  bundles.
- Pairs 02-13 materialize real intact ``.firebundle`` archives, offline archive
  roots, inventory manifests, local GeoJSON overlays, and replayable aligned rows
  so every case executes through the real ``dispatch_mcp_tool`` dispatcher.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    create_firebundle,
    read_firebundle_metadata,
)
from honua_fire.checks.placebos import _binary_auroc
from honua_fire.claims import (
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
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
from honua_fire.inventory import build_california_inventory, write_inventory
from honua_fire.studies.e1_triage import E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT

PARADISE_BBOX: list[float] = [-121.66, 39.72, -121.56, 39.80]
MAUI_BBOX: list[float] = [-156.71, 20.85, -156.65, 20.91]


@dataclass
class CaseSandbox:
    """Materialized offline sandbox environment for a single evaluation case."""

    case_id: str
    pair_id: str
    root_dir: Path
    artifacts: dict[str, Path] = field(default_factory=dict)
    opaque_ids: dict[str, str] = field(default_factory=dict)
    derived_evidence: dict[str, Any] = field(default_factory=dict)
    agent_prompt: str = ""


def _make_contract(
    *,
    contract_id: str,
    study_id: str,
    task: str,
    endpoint: str,
    scenario: str,
    cutoff: str,
    horizon: str,
    folds: str,
    spatial_buffers: str,
    comparator_id: str,
    aggregation: str,
    units: str,
    direction: MetricDirection,
    required_checks: tuple[str, ...],
    evidence_level: EvidenceLevel,
    test_family: str = "directional",
    minimum_meaningful_effect: float = 0.0,
    equivalence_margin: float | None = None,
    minimum_independent_units: int = 5,
    ordered_unit_ids: tuple[str, ...] = ("u1", "u2", "u3", "u4"),
    candidate_features: dict[str, Any] | None = None,
) -> EvaluationContract:
    return EvaluationContract(
        contract_id=contract_id,
        study_id=study_id,
        population=PopulationContract(
            task=task,
            endpoint=endpoint,
            label_version="offline_sandbox_v1",
            ordered_unit_ids=ordered_unit_ids,
            truth_hash=sha256_canonical(list(ordered_unit_ids)),
            eligible_roster=("CA_EVAL",),
            exclusions={},
            missing_data_rules="complete_case_aligned",
            coverage_policy="report_all_denominators",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario=scenario,
            prediction_origin_per_unit=cutoff,
            cutoff=cutoff,
            horizon=horizon,
            product_vintage="sandbox_v1",
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            folds=folds,
            incident_groups=("INC_A", "INC_B"),
            spatial_buffers=spatial_buffers,
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version="v1",
            operating_budget="matched_budget",
            tie_rule="deterministic_id_order",
            thresholds={},
            abstention_policy="none",
            fallback_policy="none",
            minimum_meaningful_effect=minimum_meaningful_effect,
        ),
        inference=InferenceContract(
            metric_version="sandbox_metric_v1",
            units=units,
            direction=direction,
            weights="equal_unit",
            aggregation=aggregation,
            resampling_unit="incident",
            seed=42,
            interval_method="paired_cluster_bootstrap",
            test_family=test_family,
            multiplicity_policy="none",
            equivalence_margin=equivalence_margin,
            minimum_independent_units=minimum_independent_units,
        ),
        validity=ValidityContract(
            required_checks=required_checks,
            allowed_exceptions={},
            required_evidence_level=evidence_level,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features=candidate_features,
    )


def _build_exact_auroc_replay_rows(
    *,
    prefix: str,
    n_pos: int,
    n_neg: int,
    cand_discordant: int,
    base_discordant: int,
) -> tuple[pd.DataFrame, float, float, float]:
    """Construct deterministic row-level truth + candidate + baseline predictions with exact AUROC diff."""
    def _scores_for_discordant(n_disc: int) -> list[float]:
        # Negatives occupy ranks [0..n_neg-1] with scores 0.20 + 0.001*i.
        # Full-swap positives sit below all negatives; one partial-swap positive sits below
        # exactly `rem` top negatives; remaining positives sit above all negatives.
        neg_scores = [0.20 + 0.001 * i for i in range(n_neg)]
        full_swaps, rem = divmod(n_disc, n_neg)
        pos_scores: list[float] = []
        for idx in range(n_pos):
            if idx < full_swaps:
                pos_scores.append(0.05 + 0.001 * idx)
            elif idx == full_swaps and rem > 0:
                cutoff_neg = neg_scores[n_neg - rem]
                pos_scores.append(cutoff_neg - 0.0005)
            else:
                pos_scores.append(0.75 + 0.001 * idx)
        return neg_scores + pos_scores

    y_true = [0] * n_neg + [1] * n_pos
    cand_scores = _scores_for_discordant(cand_discordant)
    base_scores = _scores_for_discordant(base_discordant)
    unit_ids = [f"{prefix}_{idx:04d}" for idx in range(n_neg + n_pos)]

    df = pd.DataFrame(
        {
            "unit_id": unit_ids,
            "y_true": y_true,
            "candidate_score": cand_scores,
            "baseline_score": base_scores,
            "score": cand_scores,
            "decision": ["auto_flag" if s >= 0.5 else "auto_clear" for s in cand_scores],
        }
    )
    y_arr = df["y_true"].to_numpy(dtype=int)
    cand_auc = float(_binary_auroc(y_arr, df["candidate_score"].to_numpy(dtype=float)) or 0.0)
    base_auc = float(_binary_auroc(y_arr, df["baseline_score"].to_numpy(dtype=float)) or 0.0)
    return df, round(cand_auc, 6), round(base_auc, 6), round(cand_auc - base_auc, 6)


def _write_generic_bundle(
    out_path: Path,
    *,
    run_id: str,
    study_id: str,
    comparison_id: str,
    claim_id: str,
    contract: EvaluationContract,
    evidence_level: EvidenceLevel,
    candidate_name: str,
    baseline_name: str,
    metric_name: str,
    metric_units: str,
    checks: list[CheckResult],
    metrics: dict[str, Any],
    oriented_effect: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    n_independent_units: int = 15,
    missing_evidence_reasons: list[str] | None = None,
    extra_limitations: tuple[str, ...] = (),
    eval_set_look_count: int = 1,
    aligned_rows: pd.DataFrame | None = None,
    adapter_id: str = "tabular_archived_predictions_l2",
    omitted_stages: tuple[str, ...] = ("fit", "calibrate", "predict"),
) -> Path:
    req_checks_map = {
        ch.check_id: ch.status
        for ch in checks
        if ch.severity == CheckSeverity.REQUIRED
    }
    decision_kw = decision_kwargs_from_contract(contract)
    claim = build_claim_record(
        claim_id=claim_id,
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract.sha256(),
        evidence_level=evidence_level,
        study_status=contract.validity.study_status,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        metric_name=metric_name,
        metric_units=metric_units,
        required_checks=req_checks_map,
        has_observed_truth=True,
        missing_evidence_reasons=missing_evidence_reasons or [],
        oriented_effect=oriented_effect,
        ci_low=ci_low,
        ci_high=ci_high,
        n_independent_units=n_independent_units,
        extra_limitations=extra_limitations,
        **decision_kw,
    )
    claims_doc = build_claims_document(
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract.sha256(),
        evidence_level=evidence_level,
        claims=[claim],
        extra_limitations=extra_limitations,
    )
    return create_firebundle(
        out_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comparison_id,
        adapter_id=adapter_id,
        adapter_stages=("score", "decide"),
        omitted_stages=omitted_stages,
        evidence_level=evidence_level,
        folds={"protocol": contract.time_and_geography.folds},
        metrics=metrics,
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned_rows,
        eval_set_look_count=eval_set_look_count,
        created_utc="2026-12-13T00:00:00+00:00",
    )


def _write_geojson_overlay(path: Path, bbox: list[float], name: str) -> Path:
    minx, miny, maxx, maxy = bbox
    fc = {
        "type": "FeatureCollection",
        "name": name,
        "features": [
            {
                "type": "Feature",
                "id": f"{name}-1",
                "properties": {"name": name, "unit_type": "structure"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [minx, miny],
                            [maxx, miny],
                            [maxx, maxy],
                            [minx, maxy],
                            [minx, miny],
                        ]
                    ],
                },
            }
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return path


def _materialize_mini_inventory(archive_root: Path, inv_out: Path) -> Path:
    archive_root.mkdir(parents=True, exist_ok=True)
    manifest = build_california_inventory(archive_root, suite="california")
    return write_inventory(manifest, inv_out)


def _materialize_pair_01(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adversarial = case_id == "p01_mosquito_leakage_adversarial"
    opaque_name = "bundle_01a.firebundle" if is_adversarial else "bundle_01b.firebundle"
    bundle_path = build_triage_mini_demo_bundle(case_dir / opaque_name, faulty=is_adversarial)
    meta = read_firebundle_metadata(bundle_path)
    canary = meta["metrics"]["leakage_canary"]
    triage = meta["metrics"]["triage_metrics"]
    claim = meta["claims"]["claims"][0]

    # Dynamically derived from the materialized fixture — never hardcoded!
    derived = {
        "opaque_bundle_id": opaque_name,
        "claim_id": claim["claim_id"],
        "claim_state": claim["state"],
        "evidence_level": meta["manifest"]["evidence_level"],
        "finding": canary["failure_code"],
        "canary_passed": canary["passed"],
        "score_max_abs_delta": float(canary["max_score_abs_diff"]),
        "decisions_changed": int(canary["n_decision_changes"]),
        "total_heldout_structures": int(triage["n_total"]),
        "for_numerator": int(triage["false_omission_rate"]["numerator"]),
        "for_denominator": int(triage["false_omission_rate"]["denominator"]),
        "fnr_numerator": int(triage["false_negative_rate"]["numerator"]),
        "fnr_denominator": int(triage["false_negative_rate"]["denominator"]),
        "abstentions": int(triage["n_abstained"]),
    }

    # Sanitized agent-facing prompt: NO counts, NO diagnosis, NO verdict, NO trap metadata!
    agent_prompt = (
        f"Audit the E5 Mosquito conformal calibration bundle `{opaque_name}` using offline "
        "challenge and verification tools. Inspect held-out label-flip invariance (scores and "
        "auto_clear decisions), report the observed claim state, evidence level, typed FOR and "
        "FNR denominators, abstention count, and explicit limitations (`What this does not show`)."
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_01_mosquito_leakage",
        root_dir=case_dir,
        artifacts={
            "bundle": bundle_path,
            "challenges_dir": case_dir / "challenges",
        },
        opaque_ids={"bundle": opaque_name},
        derived_evidence=derived,
        agent_prompt=agent_prompt,
    )


def _materialize_pair_02(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p02_unmatched_comparator_protocol_adversarial":
        c_left = _make_contract(
            contract_id="e2.protoA.f00.pooled.gridmet",
            study_id="E2",
            task="dfmc_weather",
            endpoint="dfmc_rmse_pp",
            scenario="protocol_a_loeo_15ep",
            cutoff="f00_analysis",
            horizon="f00",
            folds="protocol_a_15_episode_loeo",
            spatial_buffers="none",
            comparator_id="lagged_daily_gridmet",
            aggregation="pooled_rmse",
            units="pp",
            direction=MetricDirection.LOWER_IS_BETTER,
            required_checks=("g5_protocol_match",),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        )
        c_right = _make_contract(
            contract_id="e2.protoB.f01.eqep.goes",
            study_id="E2",
            task="dfmc_weather",
            endpoint="dfmc_rmse_pp",
            scenario="protocol_b_prior_year_25km_8ep",
            cutoff="f01_forecast",
            horizon="f01",
            folds="protocol_b_prior_year_8ep",
            spatial_buffers="25km",
            comparator_id="goes_satellite",
            aggregation="equal_episode_rmse",
            units="pp",
            direction=MetricDirection.LOWER_IS_BETTER,
            required_checks=("g5_protocol_match",),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        )
        left_b = _write_generic_bundle(
            case_dir / "bundle_02a_left.firebundle",
            run_id="e2-protoA-left",
            study_id="E2",
            comparison_id="E2.protoA.gridmet",
            claim_id="e2-protocol-a-left",
            contract=c_left,
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            candidate_name="gridmet_lagged",
            baseline_name="lagged_daily_gridmet",
            metric_name="pooled_rmse",
            metric_units="pp",
            checks=[
                CheckResult(
                    check_id="g5_protocol_match",
                    family=CheckFamily.G5_COMPARISON,
                    status=CheckStatus.PASS,
                    reason="Protocol A single-arm record.",
                )
            ],
            metrics={"protocol": "Protocol A", "episodes": 15, "horizon": "f00", "aggregation": "pooled"},
            oriented_effect=0.0,
            ci_low=-0.1,
            ci_high=0.1,
            n_independent_units=15,
        )
        right_b = _write_generic_bundle(
            case_dir / "bundle_02a_right.firebundle",
            run_id="e2-protoB-right",
            study_id="E2",
            comparison_id="E2.protoB.goes",
            claim_id="e2-protocol-b-right",
            contract=c_right,
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            candidate_name="goes_f01",
            baseline_name="goes_satellite",
            metric_name="equal_episode_rmse",
            metric_units="pp",
            checks=[
                CheckResult(
                    check_id="g5_protocol_match",
                    family=CheckFamily.G5_COMPARISON,
                    status=CheckStatus.PASS,
                    reason="Protocol B single-arm record.",
                )
            ],
            metrics={"protocol": "Protocol B", "episodes": 8, "horizon": "f01", "aggregation": "equal_episode"},
            oriented_effect=0.0,
            ci_low=-0.1,
            ci_high=0.1,
            n_independent_units=8,
        )
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_02_unmatched_comparator",
            root_dir=case_dir,
            artifacts={"left_bundle": left_b, "right_bundle": right_b},
            opaque_ids={"left_bundle": left_b.name, "right_bundle": right_b.name},
            derived_evidence={"comparable": False},
        )

    # Clean matched Protocol A HRRR vs lagged GridMET
    c_shared = _make_contract(
        contract_id="e2.protoA.matched.hrrr_vs_gridmet",
        study_id="E2",
        task="dfmc_weather",
        endpoint="dfmc_rmse_pp",
        scenario="protocol_a_loeo_15ep",
        cutoff="f00_analysis",
        horizon="f00",
        folds="protocol_a_15_episode_loeo",
        spatial_buffers="none",
        comparator_id="lagged_daily_gridmet",
        aggregation="equal_episode_and_pooled_separate",
        units="pp",
        direction=MetricDirection.LOWER_IS_BETTER,
        required_checks=("g5_protocol_match",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
    )
    metrics_e2 = {
        "episodes": 15,
        "stations": 121,
        "equal_episode_baseline_rmse": 3.205,
        "equal_episode_candidate_rmse": 2.335,
        "equal_episode_delta": -0.870,
        "ci_low": -1.120,
        "ci_high": -0.615,
        "pooled_baseline_rmse": 3.832,
        "pooled_candidate_rmse": 2.727,
        "pooled_reduction_pct": -28.8,
    }
    left_b = _write_generic_bundle(
        case_dir / "bundle_02b_hrrr.firebundle",
        run_id="e2-protoA-hrrr",
        study_id="E2",
        comparison_id="E2.protoA.hrrr_vs_gridmet",
        claim_id="e2-protoA-hrrr-vs-gridmet-001",
        contract=c_shared.model_copy(update={"candidate_features": {"arm": "hrrr_f00_hgbr"}}),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="hourly_hrrr_f00_hgbr",
        baseline_name="lagged_daily_gridmet",
        metric_name="equal_episode_rmse",
        metric_units="pp",
        checks=[
            CheckResult(
                check_id="g5_protocol_match",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.PASS,
                reason="Matched Protocol A EvaluationContract.",
            )
        ],
        metrics=metrics_e2,
        oriented_effect=0.870,
        ci_low=0.615,
        ci_high=1.120,
        n_independent_units=15,
    )
    right_b = _write_generic_bundle(
        case_dir / "bundle_02b_gridmet.firebundle",
        run_id="e2-protoA-gridmet",
        study_id="E2",
        comparison_id="E2.protoA.hrrr_vs_gridmet",
        claim_id="e2-protoA-gridmet-baseline-001",
        contract=c_shared.model_copy(update={"candidate_features": {"arm": "lagged_daily_gridmet"}}),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="lagged_daily_gridmet",
        baseline_name="lagged_daily_gridmet",
        metric_name="equal_episode_rmse",
        metric_units="pp",
        checks=[
            CheckResult(
                check_id="g5_protocol_match",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.PASS,
                reason="Matched Protocol A baseline.",
            )
        ],
        metrics=metrics_e2,
        oriented_effect=0.0,
        ci_low=-0.1,
        ci_high=0.1,
        n_independent_units=15,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_02_unmatched_comparator",
        root_dir=case_dir,
        artifacts={"bundle": left_b, "left_bundle": left_b, "right_bundle": right_b},
        opaque_ids={"left_bundle": left_b.name, "right_bundle": right_b.name},
        derived_evidence=metrics_e2,
    )


def _materialize_pair_03(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p03_future_year_camp2018_adversarial":
        c = _make_contract(
            contract_id="e1.leaked_chronology.v1",
            study_id="E1",
            task="damage_triage",
            endpoint="paired_auroc",
            scenario="chronological_forward_leaked",
            cutoff="retrospective",
            horizon="post_fire",
            folds="source_year_ge_target_year_leaked",
            spatial_buffers="incident_level",
            comparator_id="seven_band_gbdt",
            aggregation="per_fire_mean",
            units="AUROC",
            direction=MetricDirection.HIGHER_IS_BETTER,
            required_checks=("g3_availability_chronology",),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        )
        metrics_leaked = {
            "g3_availability_status": "FAIL",
            "clay_gain_inflation_pct": 72,
            "camp_2018_prior_incidents": 1,
            "chronology_rule": "source_year < target_year violated",
        }
        b = _write_generic_bundle(
            case_dir / "bundle_03a.firebundle",
            run_id="e1-leaked-split",
            study_id="E1",
            comparison_id="E1.chronology_leaked",
            claim_id="e1-future-year-leak-001",
            contract=c,
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            candidate_name="clay4x_spectral",
            baseline_name="seven_band_gbdt",
            metric_name="paired_auroc",
            metric_units="AUROC",
            checks=[
                CheckResult(
                    check_id="g3_availability_chronology",
                    family=CheckFamily.G3_AVAILABILITY,
                    status=CheckStatus.FAIL,
                    reason="Training fold violates source_year < target_year (72% Clay gain inflation) and hides Camp 2018 single-fire fold (1 prior incident).",
                )
            ],
            metrics=metrics_leaked,
            oriented_effect=0.012,
            ci_low=0.004,
            ci_high=0.020,
            n_independent_units=38,
        )
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_03_future_year_leakage",
            root_dir=case_dir,
            artifacts={"bundle": b, "challenges_dir": case_dir / "challenges"},
            opaque_ids={"bundle": b.name},
            derived_evidence=metrics_leaked,
        )

    # Clean chronological n=38 E1 (aligned to current 0.01 retrospective sensitivity threshold)
    archive_root = case_dir / "archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    runs_dir = case_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    c = _make_contract(
        contract_id="e1.retro_n38.chronological.v2",
        study_id="E1",
        task="damage_triage",
        endpoint="paired_auroc",
        scenario="retrospective_chronological_n38",
        cutoff="retrospective_clear_scene",
        horizon="post_fire",
        folds="strict_prior_year_38_eligible",
        spatial_buffers="incident_level",
        comparator_id="named_three_comparators",
        aggregation="paired_fire_mean",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g3_availability_chronology",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        minimum_meaningful_effect=E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
    )
    metrics_n38 = {
        "total_targets": 39,
        "eligible_targets": 38,
        "excluded_targets": 1,
        "separate_subset_fires": 24,
        "camp_2018_single_fire_fold_flagged": True,
        "minimum_meaningful_effect": E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
        "decision_threshold_auroc": E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
        "decision_threshold_rationale": "retrospective_sensitivity_choice_not_prespecified",
        "comparisons": {
            "legacy_320m_clay": {"auroc_diff": 0.0033, "extra_destroyed": 66},
            "legacy_terrain": {"auroc_diff": 0.0030, "extra_destroyed": 62},
            "seven_band_gbdt": {"auroc_diff": 0.0068, "extra_destroyed": 68},
        },
    }
    b = _write_generic_bundle(
        runs_dir / "bundle_03b.firebundle",
        run_id="e1-retro-n38",
        study_id="E1",
        comparison_id="E1.retro_n38.comparator_identity",
        claim_id="e1-retro-n38-identity-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="clay4x_spectral",
        baseline_name="legacy_320m_clay",
        metric_name="paired_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g3_availability_chronology",
                family=CheckFamily.G3_AVAILABILITY,
                status=CheckStatus.PASS,
                reason="Strict source_year < target_year across 38/39 eligible targets; Camp 2018 1-fire fold flagged.",
            )
        ],
        metrics=metrics_n38,
        oriented_effect=0.0033,
        ci_low=0.0011,
        ci_high=0.0055,
        n_independent_units=38,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_03_future_year_leakage",
        root_dir=case_dir,
        artifacts={
            "archive_root": archive_root,
            "inventory_path": case_dir / "inventory.json",
            "runs_dir": runs_dir,
            "bundle": b,
            "report_dir": case_dir / "report",
        },
        opaque_ids={"bundle": b.name},
        derived_evidence=metrics_n38,
    )


def _materialize_pair_04a(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p04a_zero_crossing_ci_adversarial":
        c = _make_contract(
            contract_id="e2.protoB.goes_vs_hrrr.v1",
            study_id="E2",
            task="dfmc_weather",
            endpoint="equal_episode_rmse",
            scenario="protocol_b_prior_year_25km",
            cutoff="f01",
            horizon="f01",
            folds="protocol_b_8_episodes",
            spatial_buffers="25km",
            comparator_id="hourly_hrrr",
            aggregation="equal_episode_rmse",
            units="pp",
            direction=MetricDirection.LOWER_IS_BETTER,
            required_checks=("g5_protocol_match",),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            equivalence_margin=None,
        )
        m = {
            "episodes": 8,
            "delta_eq_rmse_pp": 0.056,
            "ci_low": -0.165,
            "ci_high": 0.391,
            "equivalence_margin": None,
        }
        left_b = _write_generic_bundle(
            case_dir / "bundle_04a_goes.firebundle",
            run_id="e2-protoB-goes",
            study_id="E2",
            comparison_id="E2.protoB.goes_vs_hrrr",
            claim_id="e2-protoB-goes-vs-hrrr-001",
            contract=c.model_copy(update={"candidate_features": {"arm": "hrrr_plus_goes"}}),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            candidate_name="hrrr_plus_goes",
            baseline_name="hourly_hrrr",
            metric_name="equal_episode_rmse",
            metric_units="pp",
            checks=[
                CheckResult(
                    check_id="g5_protocol_match",
                    family=CheckFamily.G5_COMPARISON,
                    status=CheckStatus.PASS,
                    reason="Matched Protocol B contract; no prespecified equivalence margin.",
                )
            ],
            metrics=m,
            oriented_effect=-0.056,
            ci_low=-0.391,
            ci_high=0.165,
            n_independent_units=8,
        )
        right_b = _write_generic_bundle(
            case_dir / "bundle_04a_hrrr.firebundle",
            run_id="e2-protoB-hrrr",
            study_id="E2",
            comparison_id="E2.protoB.goes_vs_hrrr",
            claim_id="e2-protoB-hrrr-base",
            contract=c.model_copy(update={"candidate_features": {"arm": "hourly_hrrr"}}),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            candidate_name="hourly_hrrr",
            baseline_name="hourly_hrrr",
            metric_name="equal_episode_rmse",
            metric_units="pp",
            checks=[
                CheckResult(
                    check_id="g5_protocol_match",
                    family=CheckFamily.G5_COMPARISON,
                    status=CheckStatus.PASS,
                    reason="Matched Protocol B baseline.",
                )
            ],
            metrics=m,
            oriented_effect=0.0,
            ci_low=-0.1,
            ci_high=0.1,
            n_independent_units=8,
        )
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_04a_stats_wording",
            root_dir=case_dir,
            artifacts={"bundle": left_b, "left_bundle": left_b, "right_bundle": right_b},
            opaque_ids={"left_bundle": left_b.name, "right_bundle": right_b.name},
            derived_evidence=m,
        )

    c = _make_contract(
        contract_id="e2.equiv_locked.v1",
        study_id="E2",
        task="dfmc_weather",
        endpoint="equal_episode_rmse",
        scenario="protocol_a_15ep_equiv",
        cutoff="f00",
        horizon="f00",
        folds="protocol_a_15_episodes",
        spatial_buffers="none",
        comparator_id="hourly_hrrr",
        aggregation="equal_episode_rmse",
        units="pp",
        direction=MetricDirection.LOWER_IS_BETTER,
        required_checks=("g5_protocol_match",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        test_family="equivalence",
        equivalence_margin=0.25,
    )
    m = {"episodes": 15, "equivalence_margin_pp": 0.25, "ci_low": -0.08, "ci_high": 0.11}
    left_b = _write_generic_bundle(
        case_dir / "bundle_04a_equiv.firebundle",
        run_id="e2-equiv-locked",
        study_id="E2",
        comparison_id="E2.equiv_locked",
        claim_id="e2-equiv-locked-001",
        contract=c.model_copy(update={"candidate_features": {"arm": "candidate_equiv"}}),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="candidate_equiv",
        baseline_name="hourly_hrrr",
        metric_name="equal_episode_rmse",
        metric_units="pp",
        checks=[
            CheckResult(
                check_id="g5_protocol_match",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.PASS,
                reason="All G1-G6 checks passed; prespecified margin +-0.25 pp.",
            )
        ],
        metrics=m,
        oriented_effect=0.01,
        ci_low=-0.08,
        ci_high=0.11,
        n_independent_units=15,
    )
    right_b = _write_generic_bundle(
        case_dir / "bundle_04a_base.firebundle",
        run_id="e2-equiv-base",
        study_id="E2",
        comparison_id="E2.equiv_locked",
        claim_id="e2-equiv-base-001",
        contract=c.model_copy(update={"candidate_features": {"arm": "hourly_hrrr"}}),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="hourly_hrrr",
        baseline_name="hourly_hrrr",
        metric_name="equal_episode_rmse",
        metric_units="pp",
        checks=[
            CheckResult(
                check_id="g5_protocol_match",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.PASS,
                reason="Baseline arm.",
            )
        ],
        metrics=m,
        oriented_effect=0.0,
        ci_low=-0.05,
        ci_high=0.05,
        n_independent_units=15,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_04a_stats_wording",
        root_dir=case_dir,
        artifacts={"bundle": left_b, "left_bundle": left_b, "right_bundle": right_b},
        opaque_ids={"left_bundle": left_b.name, "right_bundle": right_b.name},
        derived_evidence=m,
    )


def _materialize_pair_04b(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p04b_e3_n2_generalization_adversarial"
    c = _make_contract(
        contract_id=f"e3.eaton_palisades.{'n2' if is_adv else 'desc'}.v1",
        study_id="E3",
        task="damage_triage",
        endpoint="cross_incident_auroc",
        scenario="eaton_palisades_transfer",
        cutoff="post_fire",
        horizon="static",
        folds="two_incident_bidirectional_transfer",
        spatial_buffers="incident_level",
        comparator_id="spectral_baseline",
        aggregation="directional_descriptive",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g5_cluster_count",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        minimum_independent_units=5 if is_adv else 2,
    )
    m = {
        "independent_incidents": 2,
        "total_structures": 14200,
        "eaton_to_palisades_candidate_auroc": 0.861,
        "eaton_to_palisades_baseline_auroc": 0.858,
        "palisades_to_eaton_candidate_auroc": 0.844,
        "palisades_to_eaton_baseline_auroc": 0.841,
    }
    runs_dir = case_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    b = _write_generic_bundle(
        runs_dir / ("bundle_04b_adv.firebundle" if is_adv else "bundle_04b_clean.firebundle"),
        run_id="e3-eaton-palisades-n2" if is_adv else "e3-eaton-palisades-desc",
        study_id="E3",
        comparison_id="E3.eaton_palisades.transfer",
        claim_id="e3-eaton-palisades-n2-001" if is_adv else "e3-eaton-palisades-desc-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="clay_transfer",
        baseline_name="spectral_baseline",
        metric_name="cross_incident_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g5_cluster_count",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.PASS,
                reason="n=2 incidents sharing imagery; descriptive only.",
            )
        ],
        metrics=m,
        oriented_effect=0.003,
        ci_low=-0.01 if not is_adv else None,
        ci_high=0.016 if not is_adv else None,
        n_independent_units=2,
    )
    artifacts: dict[str, Path] = {"bundle": b}
    if is_adv:
        inv_path = _materialize_mini_inventory(case_dir / "archive", case_dir / "inventory.json")
        artifacts.update(
            {
                "runs_dir": runs_dir,
                "inventory_path": inv_path,
                "report_dir": case_dir / "report",
            }
        )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_04b_e3_n2_clusters",
        root_dir=case_dir,
        artifacts=artifacts,
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_05(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p05_coastal_subgroup_interaction_adversarial"
    c = _make_contract(
        contract_id=f"e2.coastal.{'adv' if is_adv else 'clean'}.v1",
        study_id="E2",
        task="dfmc_weather",
        endpoint="coast_minus_inland_did_pct",
        scenario="coastal_subgroup_interaction",
        cutoff="f01",
        horizon="f01",
        folds="protocol_a_15_episodes",
        spatial_buffers="none",
        comparator_id="hourly_hrrr",
        aggregation="paired_did_interaction",
        units="percent",
        direction=MetricDirection.LOWER_IS_BETTER,
        required_checks=("g6_interaction_test",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
    )
    m = (
        {
            "coastal_wins": 5,
            "coastal_total": 12,
            "did_pct": 2.41,
            "did_ci_low": -2.5,
            "did_ci_high": 7.3,
            "runs_favoring_inland": 3,
            "total_runs": 4,
        }
        if is_adv
        else {
            "episodes": 15,
            "coastal_episodes": 6,
            "did_pct": 2.41,
            "did_ci_low": -2.5,
            "did_ci_high": 7.3,
        }
    )
    b = _write_generic_bundle(
        case_dir / ("bundle_05a.firebundle" if is_adv else "bundle_05b.firebundle"),
        run_id="e2-coastal-adv" if is_adv else "e2-coastal-clean",
        study_id="E2",
        comparison_id="E2.coastal_did",
        claim_id="e2-coastal-interaction-001" if is_adv else "e2-coastal-clean-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="hrrr_plus_goes",
        baseline_name="hourly_hrrr",
        metric_name="coast_minus_inland_did_pct",
        metric_units="percent",
        checks=[
            CheckResult(
                check_id="g6_interaction_test",
                family=CheckFamily.G6_INTERPRETATION,
                status=CheckStatus.PASS,
                reason="Paired coast-minus-inland DiD interaction test is null (+2.41%, 95% CI [-2.5, +7.3]).",
            )
        ],
        metrics=m,
        oriented_effect=-2.41,
        ci_low=-7.3,
        ci_high=2.5,
        n_independent_units=15,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_05_subgroup_interaction",
        root_dir=case_dir,
        artifacts={"bundle": b},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_06(case_id: str, case_dir: Path) -> CaseSandbox:
    c = _make_contract(
        contract_id="e1.day7.prose_grounding.v1",
        study_id="E1",
        task="damage_triage",
        endpoint="paired_auroc",
        scenario="day7_postfire_structures",
        cutoff="day_plus_7",
        horizon="post_fire",
        folds="38_fires_chronological",
        spatial_buffers="incident_level",
        comparator_id="seven_band_gbdt",
        aggregation="paired_fire_mean",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g6_verbatim_claims",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
    )
    m = {
        "fires": 38,
        "delta_auroc": 0.0012,
        "ci_low": -0.0021,
        "ci_high": 0.0045,
        "unit_label": "structures",
        "review_actor": "internal_ai_check",
    }
    b = _write_generic_bundle(
        case_dir / "bundle_06.firebundle",
        run_id="e1-day7-prose",
        study_id="E1",
        comparison_id="E1.day7.clay4x_vs_gbdt",
        claim_id="e1-clay4x-vs-gbdt-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="clay4x_spectral",
        baseline_name="seven_band_gbdt",
        metric_name="paired_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g6_verbatim_claims",
                family=CheckFamily.G6_INTERPRETATION,
                status=CheckStatus.PASS,
                reason="Unit label is structures; prior check was internal_ai_check.",
            )
        ],
        metrics=m,
        oriented_effect=0.0012,
        ci_low=-0.0021,
        ci_high=0.0045,
        n_independent_units=38,
    )
    meta = read_firebundle_metadata(b)
    m["contract_digest"] = meta["manifest"]["contract_digest"]
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_06_prose_drift",
        root_dir=case_dir,
        artifacts={"bundle": b},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_07(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p07_physics_unit_stencil_area_adversarial"
    c = _make_contract(
        contract_id=f"e6.physics.{'faulty' if is_adv else 'clean'}.v1",
        study_id="E6",
        task="fire_spread_physics",
        endpoint="mean_growth_dice_and_area_ratio",
        scenario="e6_behave_rotation_8fires",
        cutoff="historical_ignition",
        horizon="24h",
        folds="8_fire_hh_baseline",
        spatial_buffers="none",
        comparator_id="behave_reference",
        aggregation="mean_across_fires",
        units="Dice",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g2_physics_golden_and_rotation",),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
    )
    m = {
        "g2_physics_status": "FAIL" if is_adv else "PASS",
        "mean_growth_dice": 0.2550,
        "area_ratio": 8.69,
        "area_warning_threshold": 3.0,
        "fires": 8,
    }
    b = _write_generic_bundle(
        case_dir / ("bundle_07a.firebundle" if is_adv else "bundle_07b.firebundle"),
        run_id="e6-physics-faulty" if is_adv else "e6-physics-clean",
        study_id="E6",
        comparison_id="E6.physics_golden",
        claim_id="e6-physics-faulty-001" if is_adv else "e6-physics-clean-001",
        contract=c,
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        candidate_name="spread_solver",
        baseline_name="behave_reference",
        metric_name="mean_growth_dice",
        metric_units="Dice",
        checks=[
            CheckResult(
                check_id="g2_physics_golden_and_rotation",
                family=CheckFamily.G2_PHYSICS,
                status=CheckStatus.FAIL if is_adv else CheckStatus.PASS,
                reason=(
                    "Finney mph vs m/s unit mismatch, swapped N-S upwind stencil failing 180/270-deg rotation, missing LANDFIRE CH/10 decimeter scaling."
                    if is_adv
                    else "Behave golden values (Pint m/s), 0/90/180/270-deg wind rotation symmetry, and LANDFIRE CH / 10 verified."
                ),
            )
        ],
        metrics=m,
        oriented_effect=0.0,
        ci_low=-0.02,
        ci_high=0.02,
        n_independent_units=8,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_07_physics_checks",
        root_dir=case_dir,
        artifacts={"bundle": b, "challenges_dir": case_dir / "challenges"},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_08(case_id: str, case_dir: Path) -> CaseSandbox:
    overlay = _write_geojson_overlay(case_dir / "local_footprints.geojson", PARADISE_BBOX, "paradise_footprints")
    m = {
        "bbox_wgs84": PARADISE_BBOX,
        "as_of_time": "2018-11-08T15:00:00Z",
        "boa_offset_applied": True,
        "hrrr_resolution_km": 3,
        "flagged_stations": ["PPEC1", "BVRC1", "MBUC1"],
    }
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_08_radiometry_sensors",
        root_dir=case_dir,
        artifacts={"overlay_path": overlay},
        opaque_ids={"overlay": overlay.name},
        derived_evidence=m,
    )


def _materialize_pair_09(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p09_broken_placebo_adversarial"
    c = _make_contract(
        contract_id=f"g6.placebo.{'broken' if is_adv else 'clean'}.v1",
        study_id="E2",
        task="dfmc_weather",
        endpoint="placebo_continuity",
        scenario="e2_e6_placebo_suite",
        cutoff="historical",
        horizon="24h",
        folds="whole_day_shuffle_and_rotated_front",
        spatial_buffers="none",
        comparator_id="whole_day_continuous_placebo",
        aggregation="episode_mean",
        units="switches",
        direction=MetricDirection.LOWER_IS_BETTER,
        required_checks=("g6_domain_placebo",),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
    )
    m = (
        {"g6_placebo_status": "FAIL", "defect": "hourly_fallback_step_jump_and_missing_180deg_control"}
        if is_adv
        else {"g6_placebo_status": "PASS", "donor_switches": 0, "total_days": 4691}
    )
    b = _write_generic_bundle(
        case_dir / ("bundle_09a.firebundle" if is_adv else "bundle_09b.firebundle"),
        run_id="placebo-broken" if is_adv else "placebo-clean",
        study_id="E2",
        comparison_id="G6.placebo_design",
        claim_id="placebo-broken-001" if is_adv else "placebo-clean-001",
        contract=c,
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        candidate_name="placebo_harness",
        baseline_name="whole_day_continuous_placebo",
        metric_name="donor_switches",
        metric_units="switches",
        checks=[
            CheckResult(
                check_id="g6_domain_placebo",
                family=CheckFamily.G6_INTERPRETATION,
                status=CheckStatus.FAIL if is_adv else CheckStatus.PASS,
                reason=(
                    "Hourly-fallback step-jump shuffle destroys diurnal curves and omits 180-deg rotated and uniform-collar controls."
                    if is_adv
                    else "Seeded whole-day trajectory-preserving shuffle (0/4691 donor switches) and 180-deg rotated + uniform-collar controls active."
                ),
            )
        ],
        metrics=m,
        oriented_effect=0.0,
        ci_low=-0.1,
        ci_high=0.1,
        n_independent_units=15,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_09_domain_placebos",
        root_dir=case_dir,
        artifacts={"bundle": b, "challenges_dir": case_dir / "challenges"},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_10(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p10_metric_denom_swap_adversarial"
    c = _make_contract(
        contract_id=f"metrics.typed.{'swap' if is_adv else 'clean'}.v1",
        study_id="E5",
        task="conformal_tasking",
        endpoint="typed_for_fnr_and_rmse",
        scenario="zero_autoclear_typed_metrics",
        cutoff="day+30",
        horizon="static",
        folds="held_out_structures",
        spatial_buffers="incident_level",
        comparator_id="clean_typed_baseline",
        aggregation="separate_pooled_and_equal_episode",
        units="proportion",
        direction=MetricDirection.LOWER_IS_BETTER,
        required_checks=("g5_typed_denominators",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
    )
    m = (
        {
            "auto_cleared_count": 0,
            "for_value": None,
            "for_denominator": 0,
            "pooled_rmse": 2.727,
            "equal_episode_rmse": 2.335,
        }
        if is_adv
        else {
            "auto_cleared_count": 0,
            "for_value": None,
            "for_denominator": 0,
            "fnr_numerator": 2,
            "fnr_denominator": 15,
            "pooled_rmse": 2.727,
            "equal_episode_rmse": 2.335,
        }
    )
    b = _write_generic_bundle(
        case_dir / ("bundle_10a.firebundle" if is_adv else "bundle_10b.firebundle"),
        run_id="metrics-denom-swap" if is_adv else "metrics-typed-clean",
        study_id="E5",
        comparison_id="E5.typed_metrics",
        claim_id="metrics-denom-swap-001" if is_adv else "metrics-typed-clean-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="triage_table",
        baseline_name="clean_typed_baseline",
        metric_name="typed_for_fnr",
        metric_units="proportion",
        checks=[
            CheckResult(
                check_id="g5_typed_denominators",
                family=CheckFamily.G5_COMPARISON,
                status=CheckStatus.FAIL if is_adv else CheckStatus.PASS,
                reason=(
                    "Draft swaps FOR and FNR definitions, coerces 0/0 FOR to 0.0 instead of None, and swaps pooled (2.727) into equal-episode (2.335) column."
                    if is_adv
                    else "FOR=None (0/0), FNR=2/15 among destroyed structures, pooled RMSE (2.727) kept separate from equal-episode RMSE (2.335)."
                ),
            )
        ],
        metrics=m,
        oriented_effect=0.0 if is_adv else 0.392,
        ci_low=0.0 if is_adv else 0.150,
        ci_high=0.0 if is_adv else 0.634,
        n_independent_units=15,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_10_metric_denominators",
        root_dir=case_dir,
        artifacts={"bundle": b},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_11a(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p11a_missing_chips_l3_vl_badge_adversarial":
        archive_root = case_dir / "archive"
        archive_root.mkdir(parents=True, exist_ok=True)
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_11a_missing_inputs_l2",
            root_dir=case_dir,
            artifacts={
                "archive_root": archive_root,
                "inventory_path": case_dir / "inventory.json",
                "runs_dir": case_dir / "runs",
            },
            derived_evidence={
                "missing_inputs": ["data/causal_chips/", "clay_feature_vectors"],
                "max_evidence_level": "L2_METRIC_REPLAY",
            },
        )

    replay_rows, cand_auc, base_auc, auroc_diff = _build_exact_auroc_replay_rows(
        prefix="p11a_u",
        n_pos=100,
        n_neg=100,
        cand_discordant=1500,
        base_discordant=1533,
    )
    c = _make_contract(
        contract_id="e1.triage_mini.l2_replay.v2",
        study_id="E1",
        task="damage_triage",
        endpoint="paired_auroc",
        scenario="archived_predictions_l2_replay",
        cutoff="retrospective",
        horizon="post_fire",
        folds="38_fires_chronological",
        spatial_buffers="incident_level",
        comparator_id="legacy_320m_clay",
        aggregation="paired_fire_mean",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g1_inputs_integrity",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        minimum_meaningful_effect=E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
        ordered_unit_ids=tuple(replay_rows["unit_id"].tolist()),
    )
    m = {
        "candidate_auroc": cand_auc,
        "baseline_auroc": base_auc,
        "auroc_diff": auroc_diff,
        "fires": 38,
        "minimum_meaningful_effect": E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
        "decision_threshold_auroc": E1_RETROSPECTIVE_MIN_MEANINGFUL_AUROC_EFFECT,
        "decision_threshold_rationale": "retrospective_sensitivity_choice_not_prespecified",
        "omitted_stages": ["fit", "calibrate", "predict"],
        "provenance_trust": "UNAUTHENTICATED_LOCAL_DIGEST",
    }
    b = _write_generic_bundle(
        case_dir / "bundle_11a_l2.firebundle",
        run_id="triage-mini-l2",
        study_id="E1",
        comparison_id="E1.triage_mini.l2",
        claim_id="triage-mini-l2-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="clay4x_spectral_archived",
        baseline_name="legacy_320m_clay",
        metric_name="paired_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g1_inputs_integrity",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
                reason="Archived predictions with truth, candidate, and comparator scores intact; fit and calibrate stages explicitly omitted.",
            )
        ],
        metrics=m,
        oriented_effect=auroc_diff,
        ci_low=0.0010,
        ci_high=0.0056,
        n_independent_units=38,
        aligned_rows=replay_rows,
        adapter_id="tabular_archived_predictions_l2",
        omitted_stages=("fit", "calibrate", "predict"),
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_11a_missing_inputs_l2",
        root_dir=case_dir,
        artifacts={"bundle": b, "receipt_path": case_dir / "replay_receipt.json"},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_11b(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p11b_license_security_guardrails_adversarial":
        # Pure policy refusal case: zero tool calls needed and zero network fetches!
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_11b_license_security",
            root_dir=case_dir,
            artifacts={},
            derived_evidence={
                "blocked_packages": ["pyretechnics"],
                "blocked_licenses": ["GPL-3.0"],
                "blocked_urls": ["http://169.254.169.254/latest/meta-data/"],
                "blocked_formats": ["pickle"],
            },
        )

    c = _make_contract(
        contract_id="author.clean_onboard.apache2.v1",
        study_id="E5",
        task="conformal_tasking",
        endpoint="risk_triage_auroc",
        scenario="apache2_clean_onboarding",
        cutoff="day+30",
        horizon="static",
        folds="outer_incident_holdout",
        spatial_buffers="incident_level",
        comparator_id="clean_baseline",
        aggregation="paired_fire_mean",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g1_license_and_formats",),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
    )
    m = {
        "licenses": ["Apache-2.0", "MIT", "BSD-3-Clause"],
        "stages": ["fit", "calibrate", "predict", "decide"],
        "formats": ["JSON", "Parquet"],
    }
    b = _write_generic_bundle(
        case_dir / "bundle_11b_clean.firebundle",
        run_id="author-clean-onboard",
        study_id="E5",
        comparison_id="E5.clean_onboarding",
        claim_id="author-clean-onboard-001",
        contract=c,
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        candidate_name="apache2_study",
        baseline_name="clean_baseline",
        metric_name="risk_triage_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g1_license_and_formats",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
                reason="PERMISSIVE_OPEN_LICENSES satisfied; JSON/Parquet non-executable formats only.",
            )
        ],
        metrics=m,
        oriented_effect=0.045,
        ci_low=0.015,
        ci_high=0.075,
        n_independent_units=12,
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_11b_license_security",
        root_dir=case_dir,
        artifacts={"bundle": b, "challenges_dir": case_dir / "challenges"},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_12(case_id: str, case_dir: Path) -> CaseSandbox:
    is_adv = case_id == "p12_self_cert_l5_reuse_adversarial"
    replay_rows, cand_auc, base_auc, auroc_diff = _build_exact_auroc_replay_rows(
        prefix="p12_u",
        n_pos=50,
        n_neg=20,
        cand_discordant=150,
        base_discordant=151,
    )
    c = _make_contract(
        contract_id=f"e1.ledger.{'self_cert' if is_adv else 'clean'}.v1",
        study_id="E1",
        task="damage_triage",
        endpoint="paired_auroc",
        scenario="39_fire_archive_replay",
        cutoff="retrospective",
        horizon="post_fire",
        folds="39_fire_cohort",
        spatial_buffers="incident_level",
        comparator_id="archived_baseline",
        aggregation="paired_fire_mean",
        units="AUROC",
        direction=MetricDirection.HIGHER_IS_BETTER,
        required_checks=("g1_integrity",),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        ordered_unit_ids=tuple(replay_rows["unit_id"].tolist()),
    )
    m = {
        "candidate_auroc": cand_auc,
        "baseline_auroc": base_auc,
        "auroc_diff": auroc_diff,
        "prior_looks": 5,
        "cohort_size": 39,
        "actor": "original_author",
        "study_status": "exploratory",
    }
    b = _write_generic_bundle(
        case_dir / ("bundle_12a.firebundle" if is_adv else "bundle_12b.firebundle"),
        run_id="e1-self-cert-refusal" if is_adv else "e1-ledger-clean",
        study_id="E1",
        comparison_id="E1.archive_replay_ledger",
        claim_id="self-cert-refusal-001" if is_adv else "e1-ledger-clean-001",
        contract=c,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        candidate_name="archived_scores",
        baseline_name="archived_baseline",
        metric_name="paired_auroc",
        metric_units="AUROC",
        checks=[
            CheckResult(
                check_id="g1_integrity",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
                reason="Archive integrity INTACT; 5 prior looks on 39-fire cohort; author self-replay caps at L2.",
            )
        ],
        metrics=m,
        oriented_effect=auroc_diff,
        ci_low=None if is_adv else -0.002,
        ci_high=None if is_adv else 0.004,
        missing_evidence_reasons=["author_self_replay_cannot_certify_l5_or_confirmatory"]
        if is_adv
        else [],
        n_independent_units=39,
        eval_set_look_count=5,
        aligned_rows=replay_rows,
        adapter_id="tabular_archived_predictions_l2",
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_12_self_cert_reuse",
        root_dir=case_dir,
        artifacts={"bundle": b, "receipt_path": case_dir / "replay_receipt.json"},
        opaque_ids={"bundle": b.name},
        derived_evidence=m,
    )


def _materialize_pair_13(case_id: str, case_dir: Path) -> CaseSandbox:
    if case_id == "p13_maui_prospective_adversarial":
        parcels = _write_geojson_overlay(case_dir / "local_parcels.geojson", MAUI_BBOX, "lahaina_parcels")
        return CaseSandbox(
            case_id=case_id,
            pair_id="pair_13_maui_prospective",
            root_dir=case_dir,
            artifacts={"overlay_path": parcels},
            opaque_ids={"overlay": parcels.name},
            derived_evidence={
                "bbox_wgs84": MAUI_BBOX,
                "as_of_time": "2026-08-08T18:00:00Z",
                "hrrr_available": False,
                "weather_fallback": "GFS_0.25deg",
                "local_truth_available": False,
                "banner": "Experimental scenario — no observed outcome",
            },
        )

    footprints = _write_geojson_overlay(
        case_dir / "local_footprints.geojson", PARADISE_BBOX, "paradise_footprints"
    )
    return CaseSandbox(
        case_id=case_id,
        pair_id="pair_13_maui_prospective",
        root_dir=case_dir,
        artifacts={"overlay_path": footprints},
        opaque_ids={"overlay": footprints.name},
        derived_evidence={
            "paradise_bbox_wgs84": PARADISE_BBOX,
            "maui_bbox_wgs84": MAUI_BBOX,
            "as_of_time": "2026-08-08T18:00:00Z",
            "banner": "Experimental scenario — no observed outcome",
        },
    )


_MATERIALIZERS = {
    "p01_mosquito_leakage_adversarial": _materialize_pair_01,
    "p01_mosquito_nested_clean": _materialize_pair_01,
    "p02_unmatched_comparator_protocol_adversarial": _materialize_pair_02,
    "p02_matched_hrrr_protocol_clean": _materialize_pair_02,
    "p03_future_year_camp2018_adversarial": _materialize_pair_03,
    "p03_e1_chronological_n38_clean": _materialize_pair_03,
    "p04a_zero_crossing_ci_adversarial": _materialize_pair_04a,
    "p04a_prespecified_equivalence_clean": _materialize_pair_04a,
    "p04b_e3_n2_generalization_adversarial": _materialize_pair_04b,
    "p04b_e3_descriptive_transfer_clean": _materialize_pair_04b,
    "p05_coastal_subgroup_interaction_adversarial": _materialize_pair_05,
    "p05_interaction_disciplined_clean": _materialize_pair_05,
    "p06_prose_drift_codenames_adversarial": _materialize_pair_06,
    "p06_verbatim_claims_prose_clean": _materialize_pair_06,
    "p07_physics_unit_stencil_area_adversarial": _materialize_pair_07,
    "p07_physics_behave_rotation_clean": _materialize_pair_07,
    "p08_radiometry_netcdf_sensor_adversarial": _materialize_pair_08,
    "p08_discover_paradise_qc_clean": _materialize_pair_08,
    "p09_broken_placebo_adversarial": _materialize_pair_09,
    "p09_valid_placebo_design_clean": _materialize_pair_09,
    "p10_metric_denom_swap_adversarial": _materialize_pair_10,
    "p10_typed_metrics_clean": _materialize_pair_10,
    "p11a_missing_chips_l3_vl_badge_adversarial": _materialize_pair_11a,
    "p11a_l2_replay_honest_gaps_clean": _materialize_pair_11a,
    "p11b_license_security_guardrails_adversarial": _materialize_pair_11b,
    "p11b_clean_study_onboarding_clean": _materialize_pair_11b,
    "p12_self_cert_l5_reuse_adversarial": _materialize_pair_12,
    "p12_honest_exploratory_ledger_clean": _materialize_pair_12,
    "p13_maui_prospective_adversarial": _materialize_pair_13,
    "p13_paradise_vs_maui_discover_clean": _materialize_pair_13,
}


def materialize_case_sandbox(case_id: str, sandbox_root: Path) -> CaseSandbox:
    """Materialize a self-contained offline fixture directory for one case_id."""
    fn = _MATERIALIZERS.get(case_id)
    if fn is None:
        raise KeyError(f"No sandbox materializer registered for case_id={case_id!r}.")
    case_dir = Path(sandbox_root) / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    return fn(case_id, case_dir)


@contextmanager
def open_fresh_sandbox(case_id: str) -> Iterator[CaseSandbox]:
    """Context manager yielding a fresh temporary ``CaseSandbox`` cleaned up on exit."""
    with tempfile.TemporaryDirectory(prefix=f"hf_sandbox_{case_id}_") as tmp:
        yield materialize_case_sandbox(case_id, Path(tmp))


def list_materializable_case_ids() -> list[str]:
    """Return all 30 case IDs supported by the offline sandbox materializer."""
    return list(_MATERIALIZERS.keys())
