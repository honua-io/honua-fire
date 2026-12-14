"""End-to-end tests for the delayed-report replayable discovery study and P0 CLI."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from honua_fire.cli import main
from honua_fire.contracts import canonical_json_dumps
from honua_fire.discovery.delayed_report import (
    InteractionDecisionRule,
    build_delayed_report_demo_inputs,
    evaluate_delayed_report_actions,
    package_delayed_report_bundle,
    simulate_delayed_report_actions,
    verify_delayed_report_bundle,
)
from honua_fire.discovery.exposure import CandidateIncidentSpec, DatasetExposureLedger


def _tamper_bundle_actions(
    src_bundle: Path,
    dst_bundle: Path,
    mutate_fn,
    *,
    rehash_manifest: bool = True,
) -> None:
    """Copy a discovery bundle while mutating actions.csv (optionally rehashing manifest)."""
    with zipfile.ZipFile(src_bundle, "r") as zin:
        members = {name: zin.read(name) for name in zin.namelist()}
        actions = pd.read_csv(zin.open("actions.csv"), keep_default_na=False)
    mutated = mutate_fn(actions.copy())
    members["actions.csv"] = mutated.to_csv(index=False).encode("utf-8")
    if rehash_manifest:
        manifest = json.loads(members["manifest.json"].decode("utf-8"))
        manifest["files"]["actions.csv"] = hashlib.sha256(members["actions.csv"]).hexdigest()
        members["manifest.json"] = canonical_json_dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(dst_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in sorted(members.items()):
            zout.writestr(name, data)


def test_delayed_report_study_packages_and_replays_in_fresh_process(tmp_path: Path) -> None:
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=10, n_sites_per_event=100)
    rule = InteractionDecisionRule(
        study_id="discovery.delayed_report_heat_decay.v1",
        expected_sign="negative",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        standalone_sensor_min_lower_bound=2.0,
        n_bootstrap=1000,
    )
    bundle_path, verdict = package_delayed_report_bundle(
        inputs, rule, tmp_path / "delayed_report_demo.zip"
    )

    assert verdict.feedback_provenance == "simulated_delayed_reports"
    assert verdict.verdict == "INTERACTION_SUPPORTED"
    by_panel = {p.panel_id: p for p in verdict.panel_results}
    for pid in ("california_sim", "west_2020_22_sim"):
        p = by_panel[pid]
        assert p.no_report_ci_low_pp > 2.0
        assert p.interaction_pp < 0.0
        assert p.interaction_ci_high_pp < 0.0
        assert p.all_block_deletions_same_sign is True
        assert p.panel_passed is True

    # In-process AND fresh-process subprocess replay both verify bit-exact.
    res_in = verify_delayed_report_bundle(bundle_path, fresh_process=False)
    assert res_in.ok is True
    assert res_in.manifest_intact is True
    assert res_in.actions_exact_match is True
    assert res_in.fresh_process_replayed is False
    assert res_in.verdict == "INTERACTION_SUPPORTED"

    res_fresh = verify_delayed_report_bundle(bundle_path, fresh_process=True)
    assert res_fresh.ok is True
    assert res_fresh.manifest_intact is True
    assert res_fresh.actions_exact_match is True
    assert res_fresh.fresh_process_replayed is True
    assert res_fresh.verdict == "INTERACTION_SUPPORTED"
    assert res_fresh.n_actions_verified == res_in.n_actions_verified


def test_delayed_report_rejects_early_feedback_missing_batch_duplicates_and_spoof(
    tmp_path: Path,
) -> None:
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6, n_sites_per_event=60)
    rule = InteractionDecisionRule(
        study_id="discovery.delayed_report_negatives.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=500,
        budget_slots=40,
    )
    actions = simulate_delayed_report_actions(inputs, rule)

    # 1. Early feedback consumed in batch 0 -> INVALID_EVALUATION
    early = actions.copy()
    mask = (early["arm"] == "both_delayed") & (early["batch_idx"] == 0)
    early.loc[mask, "reports_consumed_count"] = 3
    v_early = evaluate_delayed_report_actions(early, rule)
    assert v_early.verdict == "INVALID_EVALUATION"
    assert any("early_feedback_consumed" in item for item in v_early.violations)

    # 2. Early report timestamp (<= decision_utc) -> INVALID_EVALUATION
    early_ts = actions.copy()
    early_ts.loc[mask, "report_available_utc"] = early_ts.loc[mask, "decision_utc"]
    v_ts = evaluate_delayed_report_actions(early_ts, rule)
    assert v_ts.verdict == "INVALID_EVALUATION"
    assert any("early_feedback_timestamp" in item for item in v_ts.violations)

    # 3. Missing batch -> INVALID_EVALUATION
    missing_batch = actions[~((actions["arm"] == "both_delayed") & (actions["batch_idx"] == 9))]
    v_mb = evaluate_delayed_report_actions(missing_batch, rule)
    assert v_mb.verdict == "INVALID_EVALUATION"
    assert any("missing_batches" in item for item in v_mb.violations)

    # 4. Duplicate site inspection within an event arm -> INVALID_EVALUATION
    dup = actions.copy()
    first_idx = dup.index[0]
    dup.loc[first_idx + 1, "site_id"] = dup.loc[first_idx, "site_id"]
    v_dup = evaluate_delayed_report_actions(dup, rule)
    assert v_dup.verdict == "INVALID_EVALUATION"
    assert "duplicate_site_inspection_detected" in v_dup.violations

    # 5. Reversed interaction expectation -> INTERACTION_NOT_SUPPORTED (never generic pass)
    reversed_rule = rule.model_copy(update={"expected_sign": "positive"})
    v_rev = evaluate_delayed_report_actions(actions, reversed_rule)
    assert v_rev.verdict == "INTERACTION_NOT_SUPPORTED"

    # 6. Provenance spoof: claiming observed_field_reports with simulated noise params -> INVALID
    spoof_rule = rule.model_copy(update={"feedback_provenance": "observed_field_reports"})
    v_spoof = evaluate_delayed_report_actions(actions, spoof_rule)
    assert v_spoof.verdict == "INVALID_EVALUATION"
    assert any("provenance_spoof" in item for item in v_spoof.violations)

    # 7. Bundle SHA-256 tamper & replay mismatch caught by verify_delayed_report_bundle
    clean_bundle, _ = package_delayed_report_bundle(inputs, rule, tmp_path / "clean.zip")
    tampered_bundle = tmp_path / "tampered.zip"
    _tamper_bundle_actions(
        clean_bundle,
        tampered_bundle,
        lambda df: df.assign(sealed_outcome=1 - df["sealed_outcome"]),
        rehash_manifest=True,
    )
    res_tamp = verify_delayed_report_bundle(tampered_bundle, fresh_process=False)
    assert res_tamp.ok is False
    assert res_tamp.actions_exact_match is False
    assert res_tamp.verdict == "INVALID_EVALUATION"


def test_discovery_cli_commands_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. feasibility CLI (blocked exit code 2 when oracle ceiling is below required threshold)
    scores_csv = tmp_path / "scores.csv"
    pd.DataFrame(
        {
            "incident": [f"F{i:02d}" for i in range(10)],
            "tree": [30.0] * 10,
            "clay": [30.0] * 8 + [31.0, 31.0],
        }
    ).to_csv(scores_csv, index=False)
    r_feas = runner.invoke(
        main,
        [
            "feasibility",
            str(scores_csv),
            "--arm",
            "tree",
            "--arm",
            "clay",
            "--required-lower-bound",
            "1.0",
            "--exact-bootstrap",
            "--json",
        ],
    )
    assert r_feas.exit_code == 2
    feas_payload = json.loads(r_feas.output)
    assert feas_payload["verdict"] == "CEILING_BELOW_THRESHOLD"

    # 2. leak-check CLI: --clean exits 0, --leaky exits 4 (INTEGRITY_FAILURE)
    r_clean = runner.invoke(main, ["leak-check", "--clean", "--json"])
    assert r_clean.exit_code == 0
    assert json.loads(r_clean.output)["isolated"] is True

    r_leaky = runner.invoke(main, ["leak-check", "--leaky", "--json"])
    assert r_leaky.exit_code == 4
    leaky_payload = json.loads(r_leaky.output)
    assert leaky_payload["isolated"] is False
    assert leaky_payload["first_leaking_stage"] == "training_features"

    # 3. exposure CLI: records prior touch under contract A, blocks candidate under contract B
    rec_json = tmp_path / "records.json"
    rec_json.write_text(
        json.dumps(
            [
                {
                    "study_id": "prior_dev",
                    "contract_digest": "digest_old",
                    "run_id": "run_1",
                    "incident_id": "MOSQUITO_2022",
                    "role": "evaluate_dev",
                    "labels_accessed": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    cand_json = tmp_path / "cands.json"
    cand_json.write_text(
        json.dumps([{"incident_id": "MOSQUITO_2022"}]),
        encoding="utf-8",
    )
    r_exp = runner.invoke(
        main,
        [
            "exposure",
            "--ledger",
            str(tmp_path / "exposure.jsonl"),
            "--record",
            str(rec_json),
            "--candidates",
            str(cand_json),
            "--json",
        ],
    )
    assert r_exp.exit_code == 2
    exp_payload = json.loads(r_exp.output)
    assert exp_payload["confirmatory_eligible"] is False
    assert exp_payload["n_exposed_labels"] == 1

    # 4. discovery-study CLI: runs, packages, and fresh-process replays cleanly (exit 0)
    r_disc = runner.invoke(
        main,
        [
            "discovery-study",
            "--out",
            str(tmp_path / "cli_delayed.zip"),
            "--n-blocks",
            "8",
            "--fresh-process",
            "--json",
        ],
    )
    assert r_disc.exit_code == 0, r_disc.output
    disc_payload = json.loads(r_disc.output)
    assert disc_payload["verdict"]["verdict"] == "INTERACTION_SUPPORTED"
    assert disc_payload["verification"]["ok"] is True
    assert disc_payload["verification"]["fresh_process_replayed"] is True


def test_delayed_report_wgs84_projected_meters_and_exposure_record_from_bundle(
    tmp_path: Path,
) -> None:
    import math

    base_inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=10, n_sites_per_event=100)
    rule = InteractionDecisionRule(
        study_id="discovery.delayed_report_wgs84.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=500,
    )

    # 1. WGS84 real building coordinates (Eaton-scale ~1.5 km footprint, no synthetic x/y).
    center_lat, center_lon = 34.1800, -118.1200
    wgs84_inputs = []
    meter_inputs = []
    for row in base_inputs:
        x_m = (float(row["x"]) - 0.5) * 1_500.0
        y_m = (float(row["y"]) - 0.5) * 1_500.0
        stripped = {k: v for k, v in row.items() if k not in {"x", "y"}}
        wgs84_inputs.append(
            {
                **stripped,
                "lat": round(center_lat + math.degrees(y_m / 6_371_008.8), 7),
                "lon": round(
                    center_lon
                    + math.degrees(x_m / (6_371_008.8 * math.cos(math.radians(center_lat)))),
                    7,
                ),
            }
        )
        meter_inputs.append({**stripped, "x_m": round(x_m, 3), "y_m": round(y_m, 3)})

    bundle_path, verdict = package_delayed_report_bundle(
        wgs84_inputs, rule, tmp_path / "delayed_wgs84.zip"
    )
    assert verdict.verdict == "INTERACTION_SUPPORTED"
    verify = verify_delayed_report_bundle(bundle_path, fresh_process=False)
    assert verify.ok is True
    assert verify.manifest_intact is True
    assert verify.actions_exact_match is True

    # 2. Projected meter (x_m, y_m) inputs produce a valid action ledger and verdict.
    meter_actions = simulate_delayed_report_actions(meter_inputs, rule)
    meter_verdict = evaluate_delayed_report_actions(meter_actions, rule)
    assert meter_verdict.verdict == "INTERACTION_SUPPORTED"

    # 3. DatasetExposureLedger.record_from_bundle works seamlessly on delayed-report bundles.
    ledger = DatasetExposureLedger(tmp_path / "delayed_exposure.jsonl")
    records = ledger.record_from_bundle(
        bundle_path, role="diagnose", labels_accessed=True, notes="delayed wgs84"
    )
    expected_events = {str(r["event_id"]) for r in wgs84_inputs}
    assert {rec.incident_id for rec in records} == expected_events
    assert all(rec.contract_digest == rule.sha256() for rec in records)
    assert all(rec.study_id == rule.study_id for rec in records)
    assert all(rec.role == "diagnose" for rec in records)
    assert all(rec.centroid_lat is not None and rec.centroid_lon is not None for rec in records)

    cands = [CandidateIncidentSpec(incident_id=eid) for eid in sorted(expected_events)[:3]]
    audit = ledger.audit_candidate_cohort(cands, proposed_study_id="confirm_next")
    assert audit.confirmatory_eligible is False
    assert audit.n_exposed_labels == 3
