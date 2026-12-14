"""Thin CLI helper functions for workflow, suite, and discovery commands."""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    read_firebundle_metadata,
    verify_firebundle,
)
from honua_fire.contracts import (
    ClaimState,
    ContractMismatchError,
    EvaluationContract,
    EvidenceLevel,
)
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
    record_bundle_exposure_if_configured,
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
from honua_fire.ledger import EvaluationLedger, LedgerEntry
from honua_fire.reports import compute_inventory_digest
from honua_fire.security.netguard import assert_offline_mode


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
    exposure_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run, package, and replay-verify the delayed-report heat-decay discovery study."""
    if exposure_ledger_path is not None:
        DatasetExposureLedger(exposure_ledger_path)
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=n_blocks)
    rule = InteractionDecisionRule(
        study_id="discovery.delayed_report_heat_decay.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
    )
    bundle_path, verdict = package_delayed_report_bundle(inputs, rule, out_bundle)
    verification = verify_delayed_report_bundle(bundle_path, fresh_process=fresh_process)
    exposure_records = record_bundle_exposure_if_configured(
        bundle_path,
        role="evaluate_dev",
        exposure_ledger_path=exposure_ledger_path,
    )
    return {
        "bundle_path": str(bundle_path),
        "verdict": verdict.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "exposure_records_written": len(exposure_records),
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
    exposure_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run the within-fire neighborhood adaptive triage study + full Stage 3 dossier."""
    if exposure_ledger_path is not None:
        DatasetExposureLedger(exposure_ledger_path)
    payload = run_within_fire_discovery_dossier(
        out_bundle,
        n_blocks_per_panel=n_blocks,
        fresh_process=fresh_process,
    )
    exposure_records = record_bundle_exposure_if_configured(
        payload["bundle_path"],
        role="evaluate_dev",
        exposure_ledger_path=exposure_ledger_path,
    )
    payload["exposure_records_written"] = len(exposure_records)
    return payload


def _run_e5_leakage_challenge(out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    clean_bundle = build_triage_mini_demo_bundle(
        out_dir / "e5_clean_control.firebundle", faulty=False
    )
    faulty_bundle = build_triage_mini_demo_bundle(
        out_dir / "e5_faulty_challenge.firebundle", faulty=True
    )
    clean_ver = verify_firebundle(clean_bundle)
    faulty_ver = verify_firebundle(faulty_bundle)
    clean_meta = read_firebundle_metadata(clean_bundle)
    faulty_meta = read_firebundle_metadata(faulty_bundle)

    clean_canary = clean_meta["metrics"]["leakage_canary"]
    faulty_canary = faulty_meta["metrics"]["leakage_canary"]
    passed = bool(
        clean_ver.ok
        and faulty_ver.ok
        and clean_canary["passed"] is True
        and clean_canary["n_decision_changes"] == 0
        and faulty_canary["passed"] is False
        and faulty_canary["failure_code"] == "LABEL_LEAKAGE_DETECTED"
        and faulty_canary["n_decision_changes"] > 0
        and faulty_canary["max_score_abs_diff"] == 0.0
        and list(faulty_ver.claim_states.values()) == [ClaimState.INVALID_EVALUATION.value]
    )
    record = {
        "challenge_id": "E5.mosquito_leakage_canary_pair",
        "passed": passed,
        "clean_decision_changes": clean_canary["n_decision_changes"],
        "faulty_failure_code": faulty_canary["failure_code"],
        "faulty_decision_changes": faulty_canary["n_decision_changes"],
        "faulty_max_score_diff": faulty_canary["max_score_abs_diff"],
        "clean_bundle": clean_bundle.name,
        "faulty_bundle": faulty_bundle.name,
    }
    return record, clean_meta


def _run_contract_refusal_challenge(
    clean_meta: dict[str, Any],
) -> tuple[dict[str, Any], EvaluationContract]:
    left_contract = EvaluationContract.model_validate(clean_meta["contract"])
    mutated = clean_meta["contract"].copy()
    mutated["decision"] = dict(mutated["decision"], comparator_id="swapped_comparator")
    right_contract = EvaluationContract.model_validate(mutated)
    passed = False
    try:
        left_contract.assert_comparable(right_contract)
    except ContractMismatchError as mismatch:
        passed = "decision.comparator_id" in mismatch.differences
    return {
        "challenge_id": "G5.contract_comparator_substitution_refusal",
        "passed": passed,
    }, left_contract


def _run_optional_physics_challenge() -> dict[str, Any] | None:
    try:
        physics_mod = importlib.import_module("honua_fire.checks.physics_golden")
    except ModuleNotFoundError:
        return None
    if not hasattr(physics_mod, "run_physics_challenge_suite"):
        return None
    phys_res = physics_mod.run_physics_challenge_suite()
    return {
        "challenge_id": "E6.physics_golden_and_rotation_pair",
        "passed": bool(getattr(phys_res, "suite_passed", False)),
    }


def run_challenge_suite_cli(
    *,
    suite: str,
    offline: bool,
    out_dir: Path,
    ledger_path: Path | None,
) -> dict[str, Any]:
    """Run paired clean + faulty offline challenge controls and persist summary + ledger."""
    assert_offline_mode(offline=not offline, operation="online challenge execution")
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = EvaluationLedger(ledger_path) if ledger_path else EvaluationLedger()

    e5_record, clean_meta = _run_e5_leakage_challenge(out_dir)
    g5_record, left_contract = _run_contract_refusal_challenge(clean_meta)
    challenges: list[dict[str, Any]] = [e5_record, g5_record]
    physics_record = _run_optional_physics_challenge()
    if physics_record is not None:
        challenges.append(physics_record)

    all_passed = all(c["passed"] for c in challenges)
    ledger.append(
        LedgerEntry(
            run_id="challenge-california",
            study_id="E5",
            contract_digest=left_contract.sha256(),
            candidate_id="paired_challenges",
            comparator_id="clean_controls",
            status="challenge_pass" if all_passed else "challenge_fail",
            claim_state=ClaimState.INVALID_EVALUATION if not all_passed else None,
            evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
            notes=f"suite={suite}; passed={sum(c['passed'] for c in challenges)}/{len(challenges)}",
        )
    )
    summary_payload = {
        "status": "ok" if all_passed else "blocked",
        "exit_code": 0 if all_passed else 2,
        "suite": suite.lower(),
        "offline": offline,
        "all_passed": all_passed,
        "challenges": challenges,
    }
    (out_dir / "challenge_summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary_payload


@dataclass(frozen=True)
class _StudySpec:
    study_id: str
    module_name: str
    runner_name: str
    packager_name: str
    report_kwarg: str
    requires_archive: bool


_STUDY_SPECS: tuple[_StudySpec, ...] = (
    _StudySpec("E1", "honua_fire.studies.e1_triage", "run_e1_triage", "package_e1_bundles", "e1_report", True),
    _StudySpec("E2", "honua_fire.studies.e2_dfmc", "run_e2_dfmc", "package_e2_bundles", "e2_report", True),
    _StudySpec("E3", "honua_fire.studies.e3_eaton_palisades", "run_e3_study", "package_e3_bundles", "e3_report", True),
    _StudySpec("E4", "honua_fire.studies.e4_prefire_gap", "run_e4_study", "package_e4_bundles", "e4_report", True),
    _StudySpec("E5", "honua_fire.studies.e5_mosquito", "run_e5_historical_mosquito", "package_e5_historical_bundle", "e5_result", True),
    _StudySpec("E6", "honua_fire.studies.e6_physics_and_spread", "run_e6_study", "package_e6_bundles", "e6_report", False),
)


def _resolve_optional_archive(root_dir: Path | None) -> tuple[Path | None, bool]:
    archive_env = os.environ.get("FIRE_ARCHIVE", "").strip()
    archive_root: Path | None = (
        root_dir.resolve()
        if root_dir is not None
        else (Path(archive_env).expanduser().resolve() if archive_env else None)
    )
    return archive_root, archive_root is not None and archive_root.is_dir()


def _record_bundles_to_ledger(
    ledger: EvaluationLedger,
    bundle_records: list[dict[str, Any]],
    executed: list[dict[str, Any]],
    *,
    exposure_ledger_path: Path | None = None,
) -> int:
    exposure_written = 0
    for rec in bundle_records:
        bundle_path = Path(rec["bundle_path"])
        meta = read_firebundle_metadata(bundle_path)
        manifest_m = meta["manifest"]
        contract_m = meta["contract"]
        claims_list = meta["claims"].get("claims", [])
        primary_claim = claims_list[0] if claims_list else {}
        look = ledger.look_summary(manifest_m["contract_digest"])
        entry = LedgerEntry(
            run_id=manifest_m["run_id"],
            study_id=manifest_m["study_id"],
            contract_digest=manifest_m["contract_digest"],
            candidate_id=str(primary_claim.get("candidate_name") or manifest_m["comparison_id"]),
            comparator_id=str(contract_m["decision"]["comparator_id"]),
            status="success",
            claim_state=ClaimState(primary_claim["state"]) if primary_claim.get("state") else None,
            evidence_level=EvidenceLevel(manifest_m["evidence_level"]),
            notes=f"comparison_id={manifest_m['comparison_id']}; prior_looks={look.known_prior_looks}",
        )
        _, exp_records = ledger.record_evaluation_and_exposure(
            entry,
            bundle_path=bundle_path,
            exposure_role="evaluate_dev",
            exposure_ledger_path=exposure_ledger_path,
        )
        exposure_written += len(exp_records)
        executed.append(
            {
                "study_id": rec["study_id"],
                "comparison_id": rec["comparison_id"],
                "bundle": rec["bundle"],
                "contract_digest": rec["contract_digest"],
                "evidence_level": rec["evidence_level"],
                "claim_state": rec["claim_state"],
            }
        )
    return exposure_written


def _blocked_entries_for_study(study_id: str, *, has_archive: bool) -> list[dict[str, Any]]:
    if study_id == "E1":
        return [
            {
                "study_id": "E1",
                "comparison_id": f"E1.causal.day{day}.cnn_and_hgbc7",
                "status": "blocked_missing_inputs",
            }
            for day in (3, 7, 14, 30)
        ]
    if study_id == "E4":
        return [
            {
                "study_id": "E4",
                "comparison_id": "E4.prefire.arm6_naip_clay",
                "status": "blocked_missing_inputs",
            }
        ]
    if study_id == "E6" and not has_archive:
        return [
            {
                "study_id": "E6",
                "comparison_id": "E6.spread.historical_8fire_hh",
                "status": "missing_archive_root",
            }
        ]
    return []


def _load_study_runner(spec: _StudySpec) -> Any:
    try:
        mod = importlib.import_module(spec.module_name)
    except ModuleNotFoundError:
        return None
    return getattr(mod, spec.runner_name, None)


def _execute_study(
    spec: _StudySpec,
    *,
    archive_root: Path | None,
    has_archive: bool,
    out_dir: Path,
    inv: dict[str, Any],
    inv_digest: str,
    ledger: EvaluationLedger,
    executed: list[dict[str, Any]],
    skipped_or_blocked: list[dict[str, Any]],
    exposure_ledger_path: Path | None = None,
) -> int:
    runner_fn = _load_study_runner(spec)
    if runner_fn is None:
        skipped_or_blocked.append({"study_id": spec.study_id, "status": "runner_not_yet_installed"})
        return 0
    if spec.requires_archive and not has_archive:
        skipped_or_blocked.append({"study_id": spec.study_id, "status": "missing_archive_root"})
        return 0

    resolved_root = archive_root if has_archive else None
    study_report = runner_fn(resolved_root)
    report_payload = (
        study_report.model_dump(mode="json")
        if hasattr(study_report, "model_dump")
        else dict(study_report)
    )
    (out_dir / f"{spec.study_id.lower()}_study_report.json").write_text(
        json.dumps(report_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if spec.study_id == "E5" and not getattr(study_report, "historical_replay_resolved", False):
        skipped_or_blocked.append(
            {
                "study_id": "E5",
                "comparison_id": "E5.mosquito.conformal_leakage_canary",
                "status": "unresolved_missing_archive",
            }
        )
        return 0

    ca_manifest = importlib.import_module("honua_fire.ca_manifest")
    packager_fn = getattr(ca_manifest, spec.packager_name)
    bundles = packager_fn(
        resolved_root,
        out_dir,
        inventory=inv,
        inventory_digest=inv_digest,
        **{spec.report_kwarg: study_report},
    )
    written = _record_bundles_to_ledger(
        ledger, bundles, executed, exposure_ledger_path=exposure_ledger_path
    )
    skipped_or_blocked.extend(_blocked_entries_for_study(spec.study_id, has_archive=has_archive))
    return written


def run_california_suite_cli(
    *,
    suite: str,
    inventory_path: Path,
    root_dir: Path | None,
    offline: bool,
    out_dir: Path,
    study: str,
    ledger_path: Path | None,
    exposure_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run eligible offline studies against a frozen inventory and emit .firebundle outputs."""
    assert_offline_mode(offline=not offline, operation="online study execution")
    if exposure_ledger_path is not None:
        DatasetExposureLedger(exposure_ledger_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = EvaluationLedger(ledger_path) if ledger_path else EvaluationLedger()
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    inv_digest = compute_inventory_digest(inv)
    archive_root, has_archive = _resolve_optional_archive(root_dir)
    selected = {"E1", "E2", "E3", "E4", "E5", "E6"} if study.lower() == "all" else {study.upper()}

    executed: list[dict[str, Any]] = []
    skipped_or_blocked: list[dict[str, Any]] = []
    exposure_records_written = 0
    for spec in _STUDY_SPECS:
        if spec.study_id in selected:
            exposure_records_written += _execute_study(
                spec,
                archive_root=archive_root,
                has_archive=has_archive,
                out_dir=out_dir,
                inv=inv,
                inv_digest=inv_digest,
                ledger=ledger,
                executed=executed,
                skipped_or_blocked=skipped_or_blocked,
                exposure_ledger_path=exposure_ledger_path,
            )

    from honua_fire.ca_manifest import (
        build_california_reconciliation_manifest,
        write_california_reconciliation_manifest,
    )

    ca_manifest = build_california_reconciliation_manifest(inv, runs_dir=out_dir)
    manifest_json, manifest_md = write_california_reconciliation_manifest(ca_manifest, out_dir)
    return {
        "status": "ok",
        "exit_code": 0,
        "suite": suite.lower(),
        "offline": offline,
        "inventory_studies": sorted(inv.get("studies", {}).keys()),
        "executed": executed,
        "skipped_or_blocked": skipped_or_blocked,
        "exposure_records_written": exposure_records_written,
        "manifest_json": manifest_json.name,
        "manifest_md": manifest_md.name,
        "planned_arm_count": ca_manifest.planned_arm_count,
        "evaluated_historical_count": ca_manifest.evaluated_historical_count,
        "blocked_missing_inputs_count": ca_manifest.blocked_missing_inputs_count,
        "unresolved_gap_count": ca_manifest.unresolved_gap_count,
    }
