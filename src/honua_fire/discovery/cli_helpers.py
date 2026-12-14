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
from honua_fire.discovery.feasibility import (
    aggregate_topk_table_from_rows,
    evaluate_oracle_ceiling,
)
from honua_fire.discovery.leak_audit import run_mosquito_fallback_leak_regression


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
