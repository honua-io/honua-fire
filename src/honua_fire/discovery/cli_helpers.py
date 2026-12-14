"""Thin CLI helper functions for P0 discovery commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from honua_fire.discovery.delayed_report import (
    InteractionDecisionRule,
    build_delayed_report_demo_inputs,
    package_delayed_report_bundle,
    verify_delayed_report_bundle,
)
from honua_fire.discovery.exposure import (
    CandidateIncidentSpec,
    DatasetExposureLedger,
    ExposureRecord,
)
from honua_fire.discovery.failure_analysis import run_automated_failure_analysis
from honua_fire.discovery.feasibility import (
    aggregate_topk_table_from_rows,
    evaluate_oracle_ceiling,
)
from honua_fire.discovery.info_value import evaluate_dynamic_vs_frozen_weather_control
from honua_fire.discovery.leak_audit import run_mosquito_fallback_leak_regression
from honua_fire.discovery.regime import (
    assess_regime_shift,
    characterize_cohort_regimes,
    summarize_regime_distribution,
)
from honua_fire.discovery.within_fire_adaptive import run_within_fire_discovery_dossier


def run_feasibility_cli(
    *,
    scores_csv: Path,
    arms: tuple[str, ...],
    horizon: str,
    required_lower_bound: float,
    incident_col: str,
    outcome_col: str | None,
    budget_k: int,
    exact_bootstrap: bool,
) -> dict[str, Any]:
    """Run pre-experiment hindsight oracle ceiling diagnostic from CSV."""
    df = pd.read_csv(scores_csv)
    if outcome_col is not None:
        table = aggregate_topk_table_from_rows(
            df,
            incident_col=incident_col,
            outcome_col=outcome_col,
            arm_cols=arms,
            budget_k=budget_k,
        )
    else:
        table = df.set_index(incident_col)
    res = evaluate_oracle_ceiling(
        table,
        horizon=horizon,
        menu_arms=arms,
        required_lower_bound=required_lower_bound,
        compute_exact_bootstrap=exact_bootstrap,
    )
    return res.model_dump(mode="json")


def run_leak_check_cli(*, include_leaky_feature: bool) -> dict[str, Any]:
    """Run offline pre-preprocessing Mosquito fallback leakage regression canary."""
    report = run_mosquito_fallback_leak_regression(
        include_cross_year_prefire_lofo=include_leaky_feature
    )
    return report.model_dump(mode="json")


def run_exposure_cli(
    *,
    ledger_path: Path,
    candidates_json: Path,
    proposed_study_id: str,
    proximity_buffer_m: float,
    record_json: Path | None = None,
) -> dict[str, Any]:
    """Optionally append exposure records, then audit a candidate cohort across contracts."""
    ledger = DatasetExposureLedger(ledger_path)
    if record_json is not None:
        raw_records = json.loads(record_json.read_text(encoding="utf-8"))
        ledger.record_many([ExposureRecord.model_validate(item) for item in raw_records])
    raw_cands = json.loads(candidates_json.read_text(encoding="utf-8"))
    candidates = [CandidateIncidentSpec.model_validate(item) for item in raw_cands]
    report = ledger.audit_candidate_cohort(
        candidates,
        proposed_study_id=proposed_study_id,
        proximity_buffer_m=proximity_buffer_m,
    )
    return report.model_dump(mode="json")


def run_discovery_study_cli(
    *,
    out_bundle: Path,
    fresh_process: bool,
    n_blocks: int,
) -> dict[str, Any]:
    """Run, package, and replay-verify the delayed-report heat-decay discovery study."""
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=n_blocks)
    rule = InteractionDecisionRule(
        study_id="discovery.delayed_report_heat_decay.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
    )
    bundle_path, verdict = package_delayed_report_bundle(inputs, rule, out_bundle)
    verification = verify_delayed_report_bundle(bundle_path, fresh_process=fresh_process)
    return {
        "bundle_path": str(bundle_path),
        "verdict": verdict.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
    }


def run_regime_cli(
    *,
    cohort_csv: Path,
    target_incident: str | None,
    incident_col: str,
    landscape_col: str,
) -> dict[str, Any]:
    """Characterize fire regimes and optionally evaluate OOD shift for one target fire."""
    df = pd.read_csv(cohort_csv)
    profiles = characterize_cohort_regimes(
        df, incident_col=incident_col, landscape_col=landscape_col
    )
    payload: dict[str, Any] = {
        "cohort_summary": dict(summarize_regime_distribution(profiles)),
        "profiles": [p.model_dump(mode="json") for p in profiles],
    }
    if target_incident is not None:
        by_id = {p.incident_id: p for p in profiles}
        if target_incident not in by_id:
            raise ValueError(f"Target incident {target_incident!r} not found in {cohort_csv}.")
        train_profs = [p for p in profiles if p.incident_id != target_incident]
        shift = assess_regime_shift(by_id[target_incident], train_profs)
        payload["shift_report"] = shift.model_dump(mode="json")
    return payload


def run_info_value_weather_cli(
    *,
    station_csv: Path,
    model_name: str,
    min_stations: int,
) -> dict[str, Any]:
    """Run dynamic-vs-frozen pre-issue weather downscaling control from station CSV."""
    df = pd.read_csv(station_csv)
    res = evaluate_dynamic_vs_frozen_weather_control(
        df, model_name=model_name, min_stations=min_stations
    )
    return res.model_dump(mode="json")


def run_failure_audit_cli(
    *,
    incidents_csv: Path,
    comparison_name: str,
    incident_col: str,
    candidate_col: str,
    baseline_col: str,
    higher_is_better: bool,
) -> dict[str, Any]:
    """Run automated stratified failure and outlier-influence audit on incident CSV."""
    df = pd.read_csv(incidents_csv)
    report = run_automated_failure_analysis(
        df,
        comparison_name=comparison_name,
        incident_col=incident_col,
        candidate_col=candidate_col,
        baseline_col=baseline_col,
        higher_is_better=higher_is_better,
    )
    return report.model_dump(mode="json")


def run_adaptive_study_cli(
    *,
    out_bundle: Path,
    fresh_process: bool,
    n_blocks: int,
) -> dict[str, Any]:
    """Run the within-fire neighborhood adaptive triage study + full Stage 3 dossier."""
    return run_within_fire_discovery_dossier(
        out_bundle,
        n_blocks_per_panel=n_blocks,
        fresh_process=fresh_process,
    )
