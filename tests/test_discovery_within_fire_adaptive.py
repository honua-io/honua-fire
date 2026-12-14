"""End-to-end tests for native replay, within-fire adaptive triage, and Stage 3 CLI."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from honua_fire.cli import main
from honua_fire.contracts import canonical_json_dumps
from honua_fire.discovery.exposure import (
    DatasetExposureLedger,
    ExposureContaminationError,
    ExposureRecord,
)
from honua_fire.discovery.native_replay import (
    NativeExperimentSpec,
    evaluate_native_actions,
    run_and_package_native_experiment,
    verify_and_replay_native_bundle,
)
from honua_fire.discovery.within_fire_adaptive import (
    build_within_fire_mixed_regime_inputs,
    default_within_fire_adaptive_spec,
    run_within_fire_discovery_dossier,
)


def test_within_fire_adaptive_study_packages_and_fresh_process_replays(tmp_path: Path) -> None:
    dossier = run_within_fire_discovery_dossier(
        tmp_path / "within_fire_adaptive.zip",
        n_blocks_per_panel=10,
        fresh_process=True,
        n_bootstrap=800,
    )
    assert dossier["verification"]["ok"] is True
    assert dossier["verification"]["manifest_intact"] is True
    assert dossier["verification"]["source_pin_matched"] is True
    assert dossier["verification"]["actions_exact_match"] is True
    assert dossier["verification"]["fresh_process_replayed"] is True

    # Candidate beats static prior and nearest-neighbor on both panels, yet does NOT
    # clear pooled_global_feedback on both primary panels -> framework honestly holds INCONCLUSIVE.
    contrasts = dossier["summary"]["contrasts"]
    assert len(contrasts) == 6  # 2 primary panels x 3 comparators
    by_key = {(c["panel_id"], c["comparator_arm"]): c for c in contrasts}
    for panel_id in ("california_mixed_sim", "west_mixed_sim"):
        assert by_key[(panel_id, "static_prior_only")]["clears_margin"] is True
        assert by_key[(panel_id, "nearest_neighbor_local")]["clears_margin"] is True
    assert dossier["summary"]["verdict"] == "INCONCLUSIVE"

    # Integrated P1 diagnostics populated cleanly.
    assert dossier["regime_summary"]["n_incidents"] == 20
    assert dossier["bottleneck_diagnosis"]["primary_bottleneck"] == "feedback_quality"
    assert dossier["failure_analysis"]["n_incidents"] == 20

    # Verify CANDIDATE_SUPPORTED triggers when all required comparators clear margin.
    strong_rows = []
    for panel_id in ("california_mixed_sim", "west_mixed_sim"):
        for blk in range(6):
            for arm, outcome in (
                ("adaptive_neighborhood_partial_pool", 1),
                ("static_prior_only", 0),
                ("pooled_global_feedback", 0),
                ("nearest_neighbor_local", 0),
            ):
                for batch in range(10):
                    strong_rows.append(
                        {
                            "panel_id": panel_id,
                            "block_id": f"{panel_id}_b{blk}",
                            "event_id": f"{panel_id}_e{blk}",
                            "arm": arm,
                            "batch_idx": batch,
                            "slot_idx": batch,
                            "site_id": f"{panel_id}_e{blk}_s{batch}",
                            "reports_consumed_count": 0 if batch <= 1 else 2,
                            "sealed_outcome": outcome,
                        }
                    )
    strong_summary = evaluate_native_actions(
        pd.DataFrame(strong_rows), default_within_fire_adaptive_spec(n_bootstrap=400)
    )
    assert strong_summary.verdict == "CANDIDATE_SUPPORTED"


def test_native_replay_security_allowlist_tamper_and_exposure_gate(tmp_path: Path) -> None:
    inputs = build_within_fire_mixed_regime_inputs(n_blocks_per_panel=6)
    spec = default_within_fire_adaptive_spec(n_bootstrap=400)

    # 1. Refuses runner outside honua_fire.discovery.* allowlist
    bad_spec = spec.model_copy(update={"runner_module": "os", "runner_callable": "system"})
    with pytest.raises(ValueError, match="Refusing runner outside"):
        run_and_package_native_experiment(bad_spec, inputs, tmp_path / "bad.zip")

    # 2. Enforces cross-contract DatasetExposureLedger gate when require_untouched=True
    ledger = DatasetExposureLedger(tmp_path / "exp.jsonl")
    ledger.record(
        ExposureRecord(
            study_id="prior_dev",
            contract_digest="old_digest",
            run_id="r0",
            incident_id="california_mixed_sim_evt_00",
            role="evaluate_dev",
            labels_accessed=True,
        )
    )
    with pytest.raises(ExposureContaminationError, match="already label-exposed"):
        run_and_package_native_experiment(
            spec,
            inputs,
            tmp_path / "blocked.zip",
            exposure_ledger=ledger,
            require_untouched=True,
        )

    # 3. Tampered actions.csv fails replay even when manifest SHA-256 is rewritten
    bundle_path, _, _ = run_and_package_native_experiment(spec, inputs, tmp_path / "clean.zip")
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bundle_path, "r") as zin:
        members = {n: zin.read(n) for n in zin.namelist()}
        df = pd.read_csv(zin.open("actions.csv"), keep_default_na=False)
    df.loc[0, "sealed_outcome"] = 1 - int(df.loc[0, "sealed_outcome"])
    members["actions.csv"] = df.to_csv(index=False).encode("utf-8")
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    manifest["files"]["actions.csv"] = hashlib.sha256(members["actions.csv"]).hexdigest()
    members["manifest.json"] = canonical_json_dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in sorted(members.items()):
            zout.writestr(name, data)

    res = verify_and_replay_native_bundle(tampered, fresh_process=False)
    assert res.ok is False
    assert res.actions_exact_match is False
    assert res.verdict == "INVALID_EVALUATION"

    # 4. Tampered source_module_sha256 fails source pin check
    bad_pin = tmp_path / "bad_pin.zip"
    with zipfile.ZipFile(bundle_path, "r") as zin:
        m2 = {n: zin.read(n) for n in zin.namelist()}
    man2 = json.loads(m2["manifest.json"].decode("utf-8"))
    man2["source_module_sha256"] = "0" * 64
    m2["manifest.json"] = canonical_json_dumps(man2).encode("utf-8")
    with zipfile.ZipFile(bad_pin, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in sorted(m2.items()):
            zout.writestr(name, data)
    res_pin = verify_and_replay_native_bundle(bad_pin, fresh_process=False)
    assert res_pin.ok is False
    assert res_pin.source_pin_matched is False
    assert "source_module_sha256_mismatch" in res_pin.violations
    assert isinstance(spec, NativeExperimentSpec)


def test_stage3_cli_commands_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. regime CLI: flags OOD target with exit code 2 (BLOCKED_EVALUATION)
    cohort_csv = tmp_path / "cohort.csv"
    rows = [
        {
            "incident_id": f"F{i:02d}",
            "landscape_class": "forest",
            "building_density_per_km2": 30.0 + i,
            "edge_gap_m": 45.0,
            "canopy_cover_pct": 65.0,
            "slope_deg": 18.0,
            "vpd_kpa": 2.5,
            "has_usable_optical": True,
            "has_viirs_thermal": True,
        }
        for i in range(8)
    ]
    rows.append(
        {
            "incident_id": "TARGET_OOD",
            "landscape_class": "urban",
            "building_density_per_km2": 1500.0,
            "edge_gap_m": 3.0,
            "canopy_cover_pct": 5.0,
            "slope_deg": 1.0,
            "vpd_kpa": 5.5,
            "has_usable_optical": False,
            "has_viirs_thermal": True,
        }
    )
    pd.DataFrame(rows).to_csv(cohort_csv, index=False)
    r_reg = runner.invoke(
        main, ["regime", str(cohort_csv), "--target", "TARGET_OOD", "--json"]
    )
    assert r_reg.exit_code == 2
    assert json.loads(r_reg.output)["shift_report"]["verdict"] == "OUT_OF_DISTRIBUTION"

    # 2. info-value CLI: frozen-field control catches non-dynamic gain (exit 2)
    st_csv = tmp_path / "stations.csv"
    st_rows = [
        {
            "station_id": f"S{s:02d}",
            "calibrated_baseline_err": 3.0 if h % 2 == 0 else -3.0,
            "dynamic_model_err": 2.0 if h % 2 == 0 else -2.0,
            "frozen_preissue_err": 1.98 if h % 2 == 0 else -1.98,
        }
        for s in range(6)
        for h in range(6)
    ]
    pd.DataFrame(st_rows).to_csv(st_csv, index=False)
    r_iv = runner.invoke(main, ["info-value", str(st_csv), "--json"])
    assert r_iv.exit_code == 2
    assert json.loads(r_iv.output)["verdict"] == "FROZEN_FIELD_EXPLAINS_GAIN"

    # 3. failure-audit CLI (exit 0 with structured findings)
    inc_csv = tmp_path / "incidents.csv"
    pd.DataFrame(
        [
            {
                "incident_id": f"I{i}",
                "candidate_score": 45.0 if i < 2 else 29.0,
                "baseline_score": 30.0,
                "landscape_class": "forest" if i < 2 else "urban",
                "optical_usable_share": 0.9 if i < 2 else 0.0,
                "era": "2024",
            }
            for i in range(8)
        ]
    ).to_csv(inc_csv, index=False)
    r_fa = runner.invoke(main, ["failure-audit", str(inc_csv), "--json"])
    assert r_fa.exit_code == 0
    assert len(json.loads(r_fa.output)["findings"]) >= 2

    # 4. adaptive-study CLI (exit 0 + fresh-process replay verified)
    r_ad = runner.invoke(
        main,
        [
            "adaptive-study",
            "--out",
            str(tmp_path / "cli_adaptive.zip"),
            "--n-blocks",
            "8",
            "--fresh-process",
            "--json",
        ],
    )
    assert r_ad.exit_code == 0, r_ad.output
    ad_payload = json.loads(r_ad.output)
    assert ad_payload["verification"]["ok"] is True
    assert ad_payload["verification"]["fresh_process_replayed"] is True
    assert ad_payload["summary"]["verdict"] in {"CANDIDATE_SUPPORTED", "INCONCLUSIVE"}
