"""W0 California evidence reconciliation & fail-closed negative-control tests.

Covers all five W0 negative controls:
  (a) duplicate comparison IDs,
  (b) stale bundles (mismatched inventory_digest, drifted archive input SHA-256, or expected contract digest),
  (c) changed comparators,
  (d) missing artifacts (blocked missing-input arms, missing archive file refs, missing bundle member, evidence-level inflation),
  (e) synthetic demo substitution into a historical California arm (both explicit is_synthetic_demo=True and legacy demos/triage_mini.firebundle).

Also verifies the 23-row California manifest and full archive-backed 18/23 + 5 blocked
reconciliation when FIRE_ARCHIVE is configured.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from click.testing import CliRunner

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    create_firebundle,
    read_firebundle_metadata,
    replay_firebundle,
    verify_firebundle,
)
from honua_fire.ca_manifest import (
    _extract_matched_arm_interval,
    _historical_parity_discrepancy,
    build_california_reconciliation_manifest,
    package_e1_bundles,
    package_e2_bundles,
    package_e3_bundles,
    package_e4_bundles,
    package_e5_historical_bundle,
    package_e6_bundles,
    write_california_reconciliation_manifest,
)
from honua_fire.claims import (
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
)
from honua_fire.cli import ExitCode
from honua_fire.cli import main as cli_main
from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    ClaimState,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
)
from honua_fire.inventory import assert_no_workstation_paths
from honua_fire.metrics.typed_metrics import paired_cluster_bootstrap_equal
from honua_fire.reports import compute_inventory_digest, summarize_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_INVENTORY = REPO_ROOT / "runs" / "inventory.json"
DEMO_BUNDLE = REPO_ROOT / "demos" / "triage_mini.firebundle"


@pytest.fixture(autouse=True)
def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce zero network calls across all W0 reconciliation tests."""

    def _no_net(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected network call during offline W0 test!")

    monkeypatch.setattr(socket, "create_connection", _no_net)


def _load_repo_inventory() -> dict[str, Any]:
    return json.loads(REPO_INVENTORY.read_text(encoding="utf-8"))


def _write_unpinned_stub_inventory(tmp_path: Path) -> tuple[Path, dict[str, Any], str]:
    """Copy REPO_INVENTORY without expected_contract_digest so stub tests isolate downstream controls."""
    inv = _load_repo_inventory()
    for study in inv.get("studies", {}).values():
        for comp in study.get("protocols_and_comparisons", []):
            comp.pop("expected_contract_digest", None)
    out = tmp_path / "stub_inventory_unpinned.json"
    out.write_text(json.dumps(inv, indent=2, sort_keys=True), encoding="utf-8")
    return out, inv, compute_inventory_digest(inv)


def _assert_all_markdown_tables_valid(md_text: str) -> int:
    """Assert every GFM table in md_text has exact column parity after respecting escaped pipes."""
    lines = md_text.splitlines()
    idx = 0
    tables = 0
    while idx < len(lines):
        if lines[idx].startswith("| "):
            tables += 1
            expected_cols = len(re.split(r"(?<!\\)\|", lines[idx].strip().strip("|")))
            idx += 1
            while idx < len(lines) and lines[idx].startswith("|"):
                actual_cols = len(re.split(r"(?<!\\)\|", lines[idx].strip().strip("|")))
                assert actual_cols == expected_cols, (
                    f"Markdown table row split into {actual_cols} cells (expected {expected_cols}): {lines[idx]}"
                )
                idx += 1
        else:
            idx += 1
    return tables


def _make_historical_stub_bundle(
    out_path: Path,
    *,
    study_id: str = "E1",
    comparison_id: str = "E1.retro.n38.clay4x_vs_hgbc7",
    comparator_id: str = "hgbc_boa_7band",
    evidence_level: EvidenceLevel = EvidenceLevel.L2_METRIC_REPLAY,
    inventory_digest: str | None = None,
    input_digests: dict[str, str] | None = None,
    run_id: str = "w0-test-run-1",
    is_synthetic_demo: bool = False,
) -> Path:
    contract = EvaluationContract(
        contract_id=f"test.{comparison_id}.{comparator_id}",
        study_id=study_id,
        population=PopulationContract(
            task="damage_triage",
            endpoint="dins_destroyed_gt50pct",
            label_version="calfire_dins_39fires_v5",
            ordered_unit_ids=("f1", "f2", "f3", "f4", "f5"),
            truth_hash="abc123",
            eligible_roster=("f1", "f2", "f3", "f4", "f5"),
            exclusions={},
            missing_data_rules="complete_case",
            coverage_policy="all_eligible",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario="historical_ca_audit",
            prediction_origin_per_unit="incident_anchor_date_utc",
            cutoff="retrospective_clear_scene",
            horizon="retrospective_clear_scene",
            product_vintage="sentinel2_l2a_boa",
            availability_mode=AvailabilityMode.UNKNOWN,
            folds="forward_in_time_prior_years_n38",
            incident_groups=("f1", "f2", "f3", "f4", "f5"),
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version="v1",
            candidate_id="clay_4x_plus_spectral",
            operating_budget="top_20pct",
        ),
        inference=InferenceContract(
            metric_version="mean_incident_auroc",
            units="auroc",
            direction=MetricDirection.HIGHER_IS_BETTER,
            aggregation="equal_incident_mean",
            resampling_unit="fire_key",
            alpha=0.05,
            n_bootstrap=400,
            seed=20261213,
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=("g1_inputs_rights_and_schema",),
            required_evidence_level=evidence_level,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features={"candidate": "clay_4x_plus_spectral"},
    )
    checks = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason="Verified historical test inputs.",
        )
    ]
    clusters = ["f1", "f2", "f3", "f4", "f5"]
    cand_vals = [0.86, 0.85, 0.87, 0.84, 0.88]
    base_vals = [0.85, 0.845, 0.86, 0.835, 0.87]
    pb = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand_vals,
        baseline_values=base_vals,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        alpha=0.05,
        n_bootstrap=400,
        seed=20261213,
    )
    aligned = (
        pd.DataFrame(
            {
                "unit_id": clusters,
                "cluster_id": clusters,
                "candidate_value": cand_vals,
                "baseline_value": base_vals,
            }
        )
        if evidence_level.rank >= EvidenceLevel.L2_METRIC_REPLAY.rank
        else None
    )
    metrics_payload: dict[str, Any] = {"coverage_summary": "n=5"}
    if aligned is not None:
        metrics_payload["paired_bootstrap"] = pb.model_dump(mode="json")

    claim = build_claim_record(
        claim_id=f"claim.{comparison_id}",
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract.sha256(),
        evidence_level=evidence_level,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="clay_4x_plus_spectral",
        baseline_name=comparator_id,
        metric_name="mean_incident_auroc",
        metric_units="auroc",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks={"g1_inputs_rights_and_schema": CheckStatus.PASS},
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=pb.n_valid_clusters,
        **decision_kwargs_from_contract(contract),
    )
    claims_doc = build_claims_document(
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract.sha256(),
        evidence_level=evidence_level,
        claims=[claim],
    )
    return create_firebundle(
        out_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comparison_id,
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=evidence_level,
        folds={"n_fires": 5},
        metrics=metrics_payload,
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        input_digests=(
            {"historical_test_input.parquet": "a" * 64}
            if input_digests is None
            else input_digests
        ),
        is_synthetic_demo=is_synthetic_demo,
        inventory_digest=inventory_digest,
        replay_scope="archived_predictions_l2_metric_replay",
        created_utc="2026-12-13T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Negative Control (a): Duplicate comparison IDs fail closed & order-invariant
# ---------------------------------------------------------------------------


def test_w0_negative_control_duplicate_comparison_ids_fail_closed(tmp_path: Path) -> None:
    inv_path, inv, inv_digest = _write_unpinned_stub_inventory(tmp_path)
    runs_dir = tmp_path / "dup_runs"
    runs_dir.mkdir()

    _make_historical_stub_bundle(
        runs_dir / "a_first.firebundle",
        inventory_digest=inv_digest,
        run_id="dup-run-a",
    )
    _make_historical_stub_bundle(
        runs_dir / "b_second.firebundle",
        inventory_digest=inv_digest,
        run_id="dup-run-b",
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "summarize-suite",
            str(runs_dir),
            "--inventory",
            str(inv_path),
            "--out",
            str(tmp_path / "out_dup"),
            "--json",
        ],
    )
    assert res.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    data = json.loads(res.output)
    assert data["has_corrupt_or_inconsistent_bundles"] is True
    assert data["evaluated_arm_count"] == 0  # Both colliding bundles excluded!
    assert len(data["error_rows"]) == 2
    assert all(e["error_type"] == "DUPLICATE_COMPARISON_ARM" for e in data["error_rows"])
    arm_row = next(r for r in data["scientific_rows"] if r["comparison_id"] == "E1.retro.n38.clay4x_vs_hgbc7")
    assert arm_row["outcome_status"] == "CORRUPT_BUNDLE"

    # 23-row manifest MUST also exclude colliding duplicates order-invariantly!
    manifest_dup = build_california_reconciliation_manifest(inv, runs_dir=runs_dir)
    assert manifest_dup.evaluated_historical_count == 0
    m_row = next(r for r in manifest_dup.rows if r.comparison_id == "E1.retro.n38.clay4x_vs_hgbc7")
    assert m_row.status == "UNRESOLVED_GAP"
    assert "DUPLICATE_COMPARISON_ARM" in m_row.blocking_reason


# ---------------------------------------------------------------------------
# Negative Control (b): Stale bundles (inventory_digest, input SHA-256, contract digest)
# ---------------------------------------------------------------------------


def test_w0_negative_control_stale_bundles_fail_closed(tmp_path: Path) -> None:
    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)

    # (b1) Mismatched inventory_digest
    runs_b1 = tmp_path / "stale_inv_digest"
    runs_b1.mkdir()
    _make_historical_stub_bundle(
        runs_b1 / "stale_inv.firebundle",
        inventory_digest="0" * 64,
    )
    rep_b1 = summarize_suite(runs_b1, REPO_INVENTORY, tmp_path / "out_b1")
    assert rep_b1.has_corrupt_or_inconsistent_bundles is True
    assert rep_b1.evaluated_arm_count == 0
    assert rep_b1.error_rows[0].error_type == "STALE_BUNDLE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_b1).evaluated_historical_count == 0

    # (b2) Archive file SHA-256 drift vs frozen inventory.json
    runs_b2 = tmp_path / "stale_input_sha"
    runs_b2.mkdir()
    _make_historical_stub_bundle(
        runs_b2 / "stale_input.firebundle",
        inventory_digest=inv_digest,
        input_digests={"w5_decisive_tests/damage_39fire_forward/results.json": "f" * 64},
    )
    rep_b2 = summarize_suite(runs_b2, REPO_INVENTORY, tmp_path / "out_b2")
    assert rep_b2.has_corrupt_or_inconsistent_bundles is True
    assert rep_b2.evaluated_arm_count == 0
    assert rep_b2.error_rows[0].error_type == "STALE_BUNDLE"
    assert "input SHA-256 differs" in rep_b2.error_rows[0].reason
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_b2).evaluated_historical_count == 0

    # (b3) Expected contract digest mismatch in frozen inventory
    inv_mod = json.loads(REPO_INVENTORY.read_text(encoding="utf-8"))
    for comp in inv_mod["studies"]["E1"]["protocols_and_comparisons"]:
        if comp["comparison_id"] == "E1.retro.n38.clay4x_vs_hgbc7":
            comp["expected_contract_digest"] = "1" * 64
    mod_inv_path = tmp_path / "inv_expected_contract.json"
    mod_inv_path.write_text(json.dumps(inv_mod, indent=2, sort_keys=True), encoding="utf-8")
    mod_inv_digest = compute_inventory_digest(inv_mod)

    runs_b3 = tmp_path / "stale_contract_digest"
    runs_b3.mkdir()
    _make_historical_stub_bundle(
        runs_b3 / "stale_contract.firebundle",
        inventory_digest=mod_inv_digest,
    )
    rep_b3 = summarize_suite(runs_b3, mod_inv_path, tmp_path / "out_b3")
    assert rep_b3.has_corrupt_or_inconsistent_bundles is True
    assert rep_b3.evaluated_arm_count == 0
    assert rep_b3.error_rows[0].error_type == "STALE_BUNDLE"
    assert "contract_digest" in rep_b3.error_rows[0].reason
    assert build_california_reconciliation_manifest(inv_mod, runs_dir=runs_b3).evaluated_historical_count == 0


# ---------------------------------------------------------------------------
# Negative Control (c): Changed comparator rejected fail-closed
# ---------------------------------------------------------------------------


def test_w0_negative_control_changed_comparator_rejected(tmp_path: Path) -> None:
    inv_path, inv, inv_digest = _write_unpinned_stub_inventory(tmp_path)
    runs_dir = tmp_path / "swapped_comp"
    runs_dir.mkdir()

    # Planned comparator for E1.retro.n38.clay4x_vs_hgbc7 is 'hgbc_boa_7band'; swap to 'dnbr_boa'!
    _make_historical_stub_bundle(
        runs_dir / "swapped.firebundle",
        comparison_id="E1.retro.n38.clay4x_vs_hgbc7",
        comparator_id="dnbr_boa",
        inventory_digest=inv_digest,
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "summarize-suite",
            str(runs_dir),
            "--inventory",
            str(inv_path),
            "--out",
            str(tmp_path / "out_comp"),
            "--json",
        ],
    )
    assert res.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    data = json.loads(res.output)
    assert data["has_corrupt_or_inconsistent_bundles"] is True
    assert data["evaluated_arm_count"] == 0
    assert data["error_rows"][0]["error_type"] == "COMPARATOR_MISMATCH"
    assert "dnbr_boa" in data["error_rows"][0]["reason"]
    assert "hgbc_boa_7band" in data["error_rows"][0]["reason"]


# ---------------------------------------------------------------------------
# Negative Control (d): Missing artifacts (blocked arm, missing file ref, stripped member, level inflation)
# ---------------------------------------------------------------------------


def test_w0_negative_control_missing_artifacts_and_level_inflation(tmp_path: Path) -> None:
    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)

    # (d1) Attempting to emit a bundle for a blocked_missing_inputs arm (E1 causal_chips / E4 arm6)
    runs_d1 = tmp_path / "blocked_arm"
    runs_d1.mkdir()
    _make_historical_stub_bundle(
        runs_d1 / "fake_causal_chip.firebundle",
        study_id="E1",
        comparison_id="E1.causal.day3.cnn_and_hgbc7",
        comparator_id="hgbc_boa_7band_py",
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        inventory_digest=inv_digest,
    )
    rep_d1 = summarize_suite(runs_d1, REPO_INVENTORY, tmp_path / "out_d1")
    assert rep_d1.has_corrupt_or_inconsistent_bundles is True
    assert rep_d1.evaluated_arm_count == 0
    assert rep_d1.error_rows[0].error_type == "BLOCKED_ARM_MISSING_INPUTS"

    # (d2) Referencing an archive artifact marked missing in frozen inventory
    runs_d2 = tmp_path / "missing_ref"
    runs_d2.mkdir()
    _make_historical_stub_bundle(
        runs_d2 / "missing_ref.firebundle",
        inventory_digest=inv_digest,
        input_digests={"w5_decisive_tests/damage_39fire_forward/data/causal_chips/": "a" * 64},
    )
    rep_d2 = summarize_suite(runs_d2, REPO_INVENTORY, tmp_path / "out_d2")
    assert rep_d2.has_corrupt_or_inconsistent_bundles is True
    assert rep_d2.evaluated_arm_count == 0
    assert rep_d2.error_rows[0].error_type == "MISSING_ARCHIVE_ARTIFACT"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_d2).evaluated_historical_count == 0

    # (d3) Stripped required member from .firebundle archive -> INTEGRITY_FAILURE
    runs_d3 = tmp_path / "stripped_member"
    runs_d3.mkdir()
    full_bundle = _make_historical_stub_bundle(
        tmp_path / "valid_src.firebundle",
        inventory_digest=inv_digest,
    )
    stripped_path = runs_d3 / "missing_claims.firebundle"
    with zipfile.ZipFile(full_bundle, "r") as zin, zipfile.ZipFile(stripped_path, "w") as zout:
        for name in zin.namelist():
            if name != "claims.json":
                zout.writestr(name, zin.read(name))
    ver_d3 = verify_firebundle(stripped_path)
    assert ver_d3.ok is False
    assert ver_d3.integrity_status == "TAMPERED"
    rep_d3 = summarize_suite(runs_d3, REPO_INVENTORY, tmp_path / "out_d3")
    assert rep_d3.has_corrupt_or_inconsistent_bundles is True
    assert rep_d3.evaluated_arm_count == 0
    assert rep_d3.error_rows[0].error_type == "INTEGRITY_FAILURE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_d3).evaluated_historical_count == 0

    # (d4) Evidence level inflation above inventory ceiling (L3 on L2-capped legacy320m arm)
    unpin_path, unpin_inv, unpin_digest = _write_unpinned_stub_inventory(tmp_path)
    runs_d4 = tmp_path / "inflated_level"
    runs_d4.mkdir()
    _make_historical_stub_bundle(
        runs_d4 / "inflated.firebundle",
        study_id="E1",
        comparison_id="E1.retro.n38.clay4x_vs_legacy320m",
        comparator_id="legacy_320m_clay",
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        inventory_digest=unpin_digest,
    )
    rep_d4 = summarize_suite(runs_d4, unpin_path, tmp_path / "out_d4")
    assert rep_d4.has_corrupt_or_inconsistent_bundles is True
    assert rep_d4.evaluated_arm_count == 0
    assert rep_d4.error_rows[0].error_type == "EVIDENCE_LEVEL_INFLATION"
    assert build_california_reconciliation_manifest(unpin_inv, runs_dir=runs_d4).evaluated_historical_count == 0

    # (d5) Study ID mismatch (E2 claiming an E1 arm) -> rejected by both summarize_suite and manifest
    runs_d5 = tmp_path / "study_mismatch"
    runs_d5.mkdir()
    _make_historical_stub_bundle(
        runs_d5 / "wrong_study.firebundle",
        study_id="E2",
        comparison_id="E1.retro.n38.clay4x_vs_hgbc7",
        comparator_id="hgbc_boa_7band",
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        inventory_digest=inv_digest,
    )
    rep_d5 = summarize_suite(runs_d5, REPO_INVENTORY, tmp_path / "out_d5")
    assert rep_d5.has_corrupt_or_inconsistent_bundles is True
    assert rep_d5.evaluated_arm_count == 0
    assert rep_d5.error_rows[0].error_type == "STUDY_ID_MISMATCH"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_d5).evaluated_historical_count == 0


# ---------------------------------------------------------------------------
# Negative Control (e): Synthetic demo substitution into historical arm refused
# ---------------------------------------------------------------------------


def test_w0_negative_control_synthetic_demo_substitution_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (e1) Fresh build_triage_mini_demo_bundle(faulty=False) carries is_synthetic_demo=True and is refused!
    runs_fresh = tmp_path / "fresh_demo"
    runs_fresh.mkdir()
    demo_bundle = build_triage_mini_demo_bundle(
        runs_fresh / "e5_mosquito_clean.firebundle", faulty=False
    )
    meta = read_firebundle_metadata(demo_bundle)
    assert meta["manifest"]["is_synthetic_demo"] is True

    runner = CliRunner()
    res_fresh = runner.invoke(
        cli_main,
        [
            "summarize-suite",
            str(runs_fresh),
            "--inventory",
            str(REPO_INVENTORY),
            "--out",
            str(tmp_path / "out_fresh_demo"),
            "--json",
        ],
    )
    assert res_fresh.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    data_fresh = json.loads(res_fresh.output)
    assert data_fresh["has_corrupt_or_inconsistent_bundles"] is True
    assert data_fresh["evaluated_arm_count"] == 0
    assert data_fresh["error_rows"][0]["error_type"] == "SYNTHETIC_DEMO_SUBSTITUTION"

    # (e2) Pre-existing demos/triage_mini.firebundle stays intact AND is ALSO refused if dropped into runs_dir!
    ver_demo = verify_firebundle(DEMO_BUNDLE)
    assert ver_demo.ok is True
    assert ver_demo.integrity_status == "INTACT"
    assert ver_demo.recomputation_status == "MATCHED"

    runs_legacy = tmp_path / "legacy_demo"
    runs_legacy.mkdir()
    shutil.copy2(DEMO_BUNDLE, runs_legacy / "triage_mini.firebundle")
    rep_legacy = summarize_suite(runs_legacy, REPO_INVENTORY, tmp_path / "out_legacy_demo")
    assert rep_legacy.has_corrupt_or_inconsistent_bundles is True
    assert rep_legacy.evaluated_arm_count == 0
    assert rep_legacy.error_rows[0].error_type == "SYNTHETIC_DEMO_SUBSTITUTION"

    # (e3) `honua-fire run --study E5` without archive MUST NOT emit synthetic demo!
    monkeypatch.delenv("FIRE_ARCHIVE", raising=False)
    e5_out = tmp_path / "e5_no_archive"
    res_e5 = runner.invoke(
        cli_main,
        [
            "run",
            "--suite",
            "california",
            "--inventory",
            str(REPO_INVENTORY),
            "--offline",
            "--study",
            "E5",
            "--out",
            str(e5_out),
            "--ledger",
            str(tmp_path / "ledger.jsonl"),
            "--json",
        ],
    )
    assert res_e5.exit_code == int(ExitCode.OK), res_e5.output
    assert list(e5_out.glob("*.firebundle")) == []
    payload_e5 = json.loads(res_e5.output)
    assert payload_e5["evaluated_historical_count"] == 0
    assert any(s["study_id"] == "E5" for s in payload_e5["skipped_or_blocked"])


# ---------------------------------------------------------------------------
# 23-Row Manifest Structure & Report Column Separation (Offline, Zero Archive)
# ---------------------------------------------------------------------------


def test_w0_23_row_manifest_and_separate_report_columns_offline(tmp_path: Path) -> None:
    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)
    runs_dir = tmp_path / "offline_runs"
    runs_dir.mkdir()

    # Add 1 genuine non-synthetic E6 reference bundle + 1 synthetic demo (excluded from manifest numerator).
    package_e6_bundles(
        None,
        runs_dir,
        inventory=inv,
        inventory_digest=inv_digest,
        created_utc="2026-12-13T00:00:00+00:00",
    )
    build_triage_mini_demo_bundle(runs_dir / "ignored_demo.firebundle", faulty=False)

    manifest = build_california_reconciliation_manifest(inv, runs_dir=runs_dir)
    assert manifest.planned_arm_count == 23
    assert len(manifest.rows) == 23
    assert manifest.evaluated_historical_count == 1
    assert manifest.blocked_missing_inputs_count == 5
    assert manifest.unresolved_gap_count == 17
    assert manifest.synthetic_demo_excluded_count == 1

    # Exactly 5 blocked arms: 4x E1 causal_chips + E4 arm6_naip_clay.
    blocked_ids = sorted(
        r.comparison_id for r in manifest.rows if r.status == "BLOCKED_MISSING_INPUTS"
    )
    assert blocked_ids == [
        "E1.causal.day14.cnn_and_hgbc7",
        "E1.causal.day3.cnn_and_hgbc7",
        "E1.causal.day30.cnn_and_hgbc7",
        "E1.causal.day7.cnn_and_hgbc7",
        "E4.prefire.arm6_naip_clay",
    ]
    assert all(r.is_synthetic_demo is False for r in manifest.rows)

    json_p, md_p = write_california_reconciliation_manifest(manifest, tmp_path / "manifest_out")
    assert_no_workstation_paths(json_p.read_text(encoding="utf-8"))
    assert_no_workstation_paths(md_p.read_text(encoding="utf-8"))

    # Also verify SuiteSummaryReport separates Integrity, Replay Depth (L1-L5), and Scientific Verdict + Exception Table
    # and includes the explicit replay-depth breakdown header.
    clean_runs = tmp_path / "clean_runs"
    clean_runs.mkdir()
    package_e6_bundles(
        None,
        clean_runs,
        inventory=inv,
        inventory_digest=inv_digest,
        created_utc="2026-12-13T00:00:00+00:00",
    )
    rep = summarize_suite(clean_runs, REPO_INVENTORY, tmp_path / "report_out")
    md = rep.to_markdown()
    assert "| Integrity | Replay Depth (L1-L5) | Scientific Verdict |" in md
    assert "Producer-executed depth (declared by bundle producer):" in md
    assert "Verifier-reproduced depth in this summary" in md
    assert "results-JSON historical summaries only — not reruns" in md
    assert "## Exception Table (Unresolved, Blocked, L1-Only, and Partial Arms)" in md
    assert len(rep.exception_rows) == 22  # 5 blocked + 17 missing


# ---------------------------------------------------------------------------
# Supervisor Adversarial Regressions: Claim-vs-Metrics Spoofing, Empty Provenance,
# Missing-Directory Subpath, Omitted Required Check, & Colliding Valid+Rejected Arm
# ---------------------------------------------------------------------------


def test_w0_claim_vs_metrics_spoofing_and_omitted_required_check_fail_verify(
    tmp_path: Path,
) -> None:
    """verify_firebundle MUST fail with DIVERGED when claims.json contradicts paired_bootstrap or omits a required check."""
    clusters = ["f1", "f2", "f3", "f4", "f5", "f6"]
    # Candidate is strictly INFERIOR (-0.1000) to baseline in aligned_rows & paired_bootstrap!
    cand = [0.80, 0.81, 0.79, 0.82, 0.80, 0.81]
    base = [0.90, 0.91, 0.89, 0.92, 0.90, 0.91]
    pb = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand,
        baseline_values=base,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        n_bootstrap=500,
        seed=42,
    )
    assert pb.oriented_effect is not None and pb.oriented_effect < -0.09

    contract = EvaluationContract(
        contract_id="e1.spoof.test.v1",
        study_id="E1",
        population=PopulationContract(
            task="damage_triage",
            endpoint="dins_destroyed_gt50pct",
            label_version="calfire_dins_39fires_v5",
            ordered_unit_ids=tuple(clusters),
            truth_hash="abc",
            eligible_roster=tuple(clusters),
            exclusions={},
            missing_data_rules="complete_case",
            coverage_policy="all",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario="spoof_test",
            prediction_origin_per_unit="anchor",
            cutoff="retrospective",
            horizon="retrospective",
            product_vintage="s2",
            availability_mode=AvailabilityMode.UNKNOWN,
            folds="n6",
            incident_groups=tuple(clusters),
        ),
        decision=DecisionContract(
            comparator_id="hgbc_boa_7band",
            comparator_version="v1",
            operating_budget="top_20pct",
        ),
        inference=InferenceContract(
            metric_version="mean_incident_auroc",
            units="auroc",
            direction=MetricDirection.HIGHER_IS_BETTER,
            aggregation="equal_incident_mean",
            resampling_unit="fire_key",
            seed=42,
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=("g1_inputs_rights_and_schema", "g4_leakage_label_canary"),
            required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
    )
    checks_all = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
        ),
        CheckResult(
            check_id="g4_leakage_label_canary",
            family=CheckFamily.G4_LEAKAGE,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
        ),
    ]
    aligned = pd.DataFrame(
        {
            "unit_id": clusters,
            "cluster_id": clusters,
            "candidate_value": cand,
            "baseline_value": base,
        }
    )

    # 1. Spoofed claim: asserts SUPERIOR (+0.1000, [+0.08, +0.12]) despite aligned_rows/pb being -0.1000!
    spoof_claim = build_claim_record(
        claim_id="e1.spoof.claim",
        run_id="run-spoof",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="cand",
        baseline_name="hgbc_boa_7band",
        metric_name="mean_incident_auroc",
        metric_units="auroc",
        required_checks={
            "g1_inputs_rights_and_schema": CheckStatus.PASS,
            "g4_leakage_label_canary": CheckStatus.PASS,
        },
        oriented_effect=0.1000,
        ci_low=0.0800,
        ci_high=0.1200,
        n_independent_units=6,
        min_independent_units=5,
    )
    assert spoof_claim.state == ClaimState.SUPERIOR
    spoof_doc = build_claims_document(
        run_id="run-spoof",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[spoof_claim],
    )
    spoof_bundle = create_firebundle(
        tmp_path / "spoofed_claim.firebundle",
        contract=contract,
        run_id="run-spoof",
        comparison_id="E1.retro.n38.clay4x_vs_hgbc7",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 6},
        metrics={"paired_bootstrap": pb.model_dump(mode="json")},
        checks=checks_all,
        claims_doc=spoof_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": 42},
        input_digests={"src.csv": "a" * 64},
    )
    ver_spoof = verify_firebundle(spoof_bundle)
    assert ver_spoof.ok is False
    assert ver_spoof.integrity_status == "INTACT"
    assert ver_spoof.recomputation_status == "DIVERGED"
    assert any("paired_bootstrap" in err for err in ver_spoof.errors)

    # 2. Omitted declared required check (`g4_leakage_label_canary` missing from checks.json):
    # verify_firebundle MUST treat it as NOT_RUN and detect DIVERGED when claim asserts INFERIOR!
    honest_claim = build_claim_record(
        claim_id="e1.omitted_check.claim",
        run_id="run-omit",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="cand",
        baseline_name="hgbc_boa_7band",
        metric_name="mean_incident_auroc",
        metric_units="auroc",
        required_checks={"g1_inputs_rights_and_schema": CheckStatus.PASS},
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=6,
        min_independent_units=5,
    )
    assert honest_claim.state == ClaimState.INFERIOR
    omit_doc = build_claims_document(
        run_id="run-omit",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[honest_claim],
    )
    omit_bundle = create_firebundle(
        tmp_path / "omitted_check.firebundle",
        contract=contract,
        run_id="run-omit",
        comparison_id="E1.retro.n38.clay4x_vs_hgbc7",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 6},
        metrics={"paired_bootstrap": pb.model_dump(mode="json")},
        checks=[checks_all[0]],  # Omit g4_leakage_label_canary!
        claims_doc=omit_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": 42},
        input_digests={"src.csv": "a" * 64},
    )
    ver_omit = verify_firebundle(omit_bundle)
    assert ver_omit.ok is False
    assert ver_omit.integrity_status == "INTACT"
    assert ver_omit.recomputation_status == "DIVERGED"
    assert any("state diverged" in err for err in ver_omit.errors)


def test_w0_empty_provenance_missing_subpath_and_colliding_rejected_fail_closed(
    tmp_path: Path,
) -> None:
    """Confirm empty provenance, missing-dir subpath, and valid+rejected collision ALL fail closed."""
    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)

    # (a) Empty provenance bypass: inventory_digest=None and input_digests={} MUST be refused!
    runs_empty = tmp_path / "empty_prov"
    runs_empty.mkdir()
    _make_historical_stub_bundle(
        runs_empty / "unprovenanced.firebundle",
        inventory_digest=None,
        input_digests={},
    )
    rep_empty = summarize_suite(runs_empty, REPO_INVENTORY, tmp_path / "out_empty")
    assert rep_empty.has_corrupt_or_inconsistent_bundles is True
    assert rep_empty.evaluated_arm_count == 0
    assert rep_empty.error_rows[0].error_type == "MISSING_PROVENANCE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_empty).evaluated_historical_count == 0

    # Also test non-empty input_digests with inventory_digest=None -> STALE_BUNDLE!
    runs_no_inv = tmp_path / "no_inv_digest"
    runs_no_inv.mkdir()
    _make_historical_stub_bundle(
        runs_no_inv / "no_inv.firebundle",
        inventory_digest=None,
        input_digests={"some_archive_file.csv": "a" * 64},
    )
    rep_no_inv = summarize_suite(runs_no_inv, REPO_INVENTORY, tmp_path / "out_no_inv")
    assert rep_no_inv.has_corrupt_or_inconsistent_bundles is True
    assert rep_no_inv.evaluated_arm_count == 0
    assert rep_no_inv.error_rows[0].error_type == "STALE_BUNDLE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_no_inv).evaluated_historical_count == 0

    # (b) Missing-directory subpath bypass: citing causal_chips/fire_01.npz MUST be refused!
    runs_subpath = tmp_path / "missing_subpath"
    runs_subpath.mkdir()
    _make_historical_stub_bundle(
        runs_subpath / "subpath_ref.firebundle",
        inventory_digest=inv_digest,
        input_digests={"w5_decisive_tests/damage_39fire_forward/data/causal_chips/fire_01.npz": "b" * 64},
    )
    rep_sub = summarize_suite(runs_subpath, REPO_INVENTORY, tmp_path / "out_sub")
    assert rep_sub.has_corrupt_or_inconsistent_bundles is True
    assert rep_sub.evaluated_arm_count == 0
    assert rep_sub.error_rows[0].error_type == "MISSING_ARCHIVE_ARTIFACT"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_subpath).evaluated_historical_count == 0

    # (c1) Valid + tampered bundle on the SAME comparison_id -> arm excluded fail-closed!
    runs_col_tamper = tmp_path / "collide_tamper"
    runs_col_tamper.mkdir()
    valid_b = _make_historical_stub_bundle(
        runs_col_tamper / "a_valid.firebundle",
        inventory_digest=inv_digest,
        run_id="valid-run",
    )
    tampered_b = runs_col_tamper / "b_tampered.firebundle"
    with zipfile.ZipFile(valid_b, "r") as zin, zipfile.ZipFile(tampered_b, "w") as zout:
        for name in zin.namelist():
            raw = zin.read(name)
            if name == "metrics.json":
                raw = raw + b" "
            zout.writestr(name, raw)
    rep_ct = summarize_suite(runs_col_tamper, REPO_INVENTORY, tmp_path / "out_ct")
    assert rep_ct.has_corrupt_or_inconsistent_bundles is True
    assert rep_ct.evaluated_arm_count == 0
    arm_ct = next(r for r in rep_ct.scientific_rows if r.comparison_id == "E1.retro.n38.clay4x_vs_hgbc7")
    assert arm_ct.outcome_status == "CORRUPT_BUNDLE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_col_tamper).evaluated_historical_count == 0

    # (c2) Valid + synthetic-demo bundle on the SAME comparison_id -> arm excluded fail-closed!
    runs_col_synth = tmp_path / "collide_synth"
    runs_col_synth.mkdir()
    _make_historical_stub_bundle(
        runs_col_synth / "a_valid_e5.firebundle",
        study_id="E5",
        comparison_id="E5.mosquito.conformal_leakage_canary",
        comparator_id="clean_outer_incident_excluded_control",
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        inventory_digest=inv_digest,
        run_id="valid-e5-run",
    )
    build_triage_mini_demo_bundle(runs_col_synth / "b_synth_e5.firebundle", faulty=False)
    rep_cs = summarize_suite(runs_col_synth, REPO_INVENTORY, tmp_path / "out_cs")
    assert rep_cs.has_corrupt_or_inconsistent_bundles is True
    assert rep_cs.evaluated_arm_count == 0
    arm_cs = next(r for r in rep_cs.scientific_rows if r.comparison_id == "E5.mosquito.conformal_leakage_canary")
    assert arm_cs.outcome_status == "CORRUPT_BUNDLE"
    assert build_california_reconciliation_manifest(inv, runs_dir=runs_col_synth).evaluated_historical_count == 0


# ---------------------------------------------------------------------------
# Archive-Backed Full 18/23 Reconciliation + E5 Historical + E6 Replay Parity
# ---------------------------------------------------------------------------


def _resolve_archive() -> Path | None:
    raw = os.environ.get("FIRE_ARCHIVE", "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    return p if p.is_dir() else None


@pytest.mark.skipif(_resolve_archive() is None, reason="FIRE_ARCHIVE not set")
def test_w0_full_california_archive_reconciliation_18_of_23(tmp_path: Path) -> None:
    archive_root = _resolve_archive()
    assert archive_root is not None
    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)
    runs_dir = tmp_path / "ca_full"
    runs_dir.mkdir()

    e1_b = package_e1_bundles(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)
    e2_b = package_e2_bundles(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)
    e3_b = package_e3_bundles(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)
    e4_b = package_e4_bundles(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)
    e5_b = package_e5_historical_bundle(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)
    e6_b = package_e6_bundles(archive_root, runs_dir, inventory=inv, inventory_digest=inv_digest)

    all_emitted = e1_b + e2_b + e3_b + e4_b + e5_b + e6_b
    assert len(all_emitted) == 18

    # Verify every single bundle offline (INTACT + level-accurate recomputation + zero workstation paths).
    for item in all_emitted:
        bp = Path(item["bundle_path"])
        ver = verify_firebundle(bp)
        assert ver.ok is True, f"{bp.name} failed verify: {ver.errors}"
        assert ver.integrity_status == "INTACT"
        if item["evidence_level"] == EvidenceLevel.L1_INTEGRITY.value:
            assert ver.recomputation_status == "SUMMARY_DIGEST_ONLY"
        else:
            assert ver.recomputation_status == "MATCHED"
        meta = read_firebundle_metadata(bp)
        assert meta["manifest"]["is_synthetic_demo"] is False
        assert_no_workstation_paths(meta)

    # Confirm E5 historical bundle uses CATNF 001371 with partial_fixed_upstream_scores (667 rows).
    e5_meta = read_firebundle_metadata(runs_dir / "e5_mosquito_historical.firebundle")
    assert e5_meta["manifest"]["replay_scope"] == "partial_fixed_upstream_scores"
    assert e5_meta["metrics"]["held_out_incident"] == "CATNF 001371"
    assert e5_meta["metrics"]["n_held_out_units"] == 667
    assert e5_meta["metrics"]["leakage_canary"]["clean"]["n_decision_changes"] == 0
    assert e5_meta["metrics"]["leakage_canary"]["faulty"]["n_decision_changes"] == 8
    assert e5_meta["metrics"]["leakage_canary"]["faulty"]["max_score_abs_diff"] == 0.0

    # Confirm E6 Behave reference bundle replays cleanly in cached-inputs mode.
    e6_receipt = replay_firebundle(
        runs_dir / "e6_reference_behave_and_rotation.firebundle",
        mode="cached-inputs",
        offline=True,
        receipt_out=tmp_path / "e6_ref_receipt.json",
    )
    assert e6_receipt.matched is True
    assert e6_receipt.achieved_evidence_level == EvidenceLevel.L3_MODEL_REPLAY

    # Summarize full suite: 18/23 evaluated, 5 blocked, 0 corrupt/errors!
    rep = summarize_suite(runs_dir, REPO_INVENTORY, tmp_path / "report")
    assert rep.planned_arm_count == 23
    assert rep.evaluated_arm_count == 18
    assert rep.missing_arm_count == 5
    assert rep.corrupt_or_inconsistent_count == 0
    assert rep.has_corrupt_or_inconsistent_bundles is False

    # Verify strict evidence-level discipline: L1 summary arms MUST emit INSUFFICIENT_EVIDENCE.
    by_id = {r.comparison_id: r for r in rep.scientific_rows}
    for l1_id in (
        "E2.protoB.fwd8.hrrr_vs_gridmet",
        "E2.protoB.fwd8.hrrr_goes_vs_hrrr",
        "E3.eaton_to_palisades.prithvi_vs_clay_and_baselines",
        "E3.palisades_to_eaton.prithvi_vs_clay_and_baselines",
        "E6.spread.historical_8fire_hh",
    ):
        assert by_id[l1_id].achieved_evidence_level == EvidenceLevel.L1_INTEGRITY.value
        assert by_id[l1_id].claim_state == ClaimState.INSUFFICIENT_EVIDENCE.value

    # Finding 2: summarize_suite calls verify_firebundle (not model replay), so it MUST separate
    # producer_executed_level (L3) from verifier_reproduced_level (L2 aligned check) — NEVER overstating L3!
    e5_row = by_id["E5.mosquito.conformal_leakage_canary"]
    e6_row = by_id["E6.reference.behave_and_rotation"]
    assert e5_row.producer_executed_level == EvidenceLevel.L3_MODEL_REPLAY.value
    assert e5_row.verifier_reproduced_level == EvidenceLevel.L2_METRIC_REPLAY.value
    assert e5_row.achieved_evidence_level == EvidenceLevel.L2_METRIC_REPLAY.value
    assert "triage_rates_recompute" in e5_row.verified_stages
    assert e6_row.producer_executed_level == EvidenceLevel.L3_MODEL_REPLAY.value
    assert e6_row.verifier_reproduced_level == EvidenceLevel.L2_METRIC_REPLAY.value
    assert e6_row.achieved_evidence_level == EvidenceLevel.L2_METRIC_REPLAY.value
    assert "paired_bootstrap_recompute" in e6_row.verified_stages
    # E1 retrospective uses retrospective sensitivity 0.01 AUROC MME -> +0.0068 [+0.0007, +0.0129] is INCONCLUSIVE.
    assert by_id["E1.retro.n38.clay4x_vs_hgbc7"].claim_state == ClaimState.INCONCLUSIVE.value
    e1_hgbc_meta = read_firebundle_metadata(runs_dir / "e1_retro_n38_clay4x_vs_hgbc7.firebundle")
    assert e1_hgbc_meta["metrics"]["minimum_meaningful_effect"] == pytest.approx(0.01)
    assert "retrospective sensitivity choice" in e1_hgbc_meta["metrics"]["minimum_meaningful_effect_basis"]
    assert e1_hgbc_meta["metrics"]["directional_ci_low_gt_zero"] is True
    assert any("Directional positivity" in lim for lim in e1_hgbc_meta["claims"]["what_this_does_not_show"])

    # Finding 8: E6 historical spread claim preserves None for absent full_perimeter vs control comparison!
    e6_sp_meta = read_firebundle_metadata(runs_dir / "e6_spread_historical_8fire_hh.firebundle")
    e6_sp_claim = e6_sp_meta["claims"]["claims"][0]
    assert e6_sp_claim["candidate_name"] == "hh_full_perimeter_baseline"
    assert e6_sp_claim["oriented_effect"] is None
    assert e6_sp_claim["ci_low"] is None
    assert e6_sp_claim["ci_high"] is None
    assert e6_sp_meta["metrics"]["arm_summaries"]["full_perimeter"]["vs_rot180"] is None
    assert e6_sp_meta["metrics"]["arm_summaries"]["goes_plus_viirs_soft"]["vs_rot180"] is not None

    # Historical Wave-5 parity discrepancies (>1e-4 point or 95% CI shift) MUST appear in Discrepancy Table,
    # record actual n_bootstrap (1000 for E2 protoA, 2000 for E1), and keep unexplained CI shifts status="open"!
    disc_by_id = {d.discrepancy_id: d for d in rep.discrepancies}
    assert "e1-retro-n38-clay4x_vs_hgbc7-hist-parity" in disc_by_id
    e1_disc = disc_by_id["e1-retro-n38-clay4x_vs_hgbc7-hist-parity"]
    assert "+0.0004" in e1_disc.historical_reference
    assert "+0.0007" in e1_disc.recomputed_value
    assert e1_disc.status == "open"
    assert "n_bootstrap=2000" in e1_disc.notes
    assert "unexplained" in e1_disc.notes

    assert "e2-protoa-loeo15-hrrr_vs_gridmet-hist-parity" in disc_by_id
    e2_disc = disc_by_id["e2-protoa-loeo15-hrrr_vs_gridmet-hist-parity"]
    assert e2_disc.status == "open"
    assert "n_bootstrap=1000" in e2_disc.notes
    assert "n_bootstrap=2000" not in e2_disc.notes
    assert "e2-protob-f00-hgbr-pooled-rmse" in disc_by_id
    pooled_claims = {d.claim_id for d in rep.discrepancies if d.discrepancy_id.startswith("e2-protob-")}
    assert len(pooled_claims) == 16
    _assert_protocol_b_pooled_bindings(runs_dir, pooled_claims)
    assert "e4-prefire-canopy-3dep-vs-geometry-hist-parity" in disc_by_id
    assert "e5-historical-mosquito-peer-leakage" in disc_by_id

    # Verify 23-row manifest matches exact counts, replay-depth breakdown, inline partial tag,
    # and E1 causal availability_mode parity.
    manifest = build_california_reconciliation_manifest(inv, runs_dir=runs_dir)
    assert manifest.planned_arm_count == 23
    assert manifest.evaluated_historical_count == 18
    assert manifest.blocked_missing_inputs_count == 5
    assert manifest.unresolved_gap_count == 0
    assert manifest.synthetic_demo_excluded_count == 0
    for day in (3, 7, 14, 30):
        row = next(r for r in manifest.rows if r.comparison_id == f"E1.causal.day{day}.clay4x_vs_spectral_linear")
        assert row.availability_mode == AvailabilityMode.MODELLED_LATENCY.value
    rep_md = rep.to_markdown()
    assert "INTACT / VERIFIER L1 DIGEST & CLAIM-RULE ONLY (no aligned rows)" in rep_md
    assert "INTACT / VERIFIER L2 ALIGNED METRIC/CI MATCHED" in rep_md
    assert "INTACT / VERIFIER L2 ALIGNED CHECK MATCHED" in rep_md
    assert "INTACT / L3 MODEL/CALIBRATION REPLAY MATCHED" not in rep_md
    assert "Producer-executed depth (declared by bundle producer): **L3_MODEL_REPLAY: 2** (1 deterministic/full, 1 partial over fixed upstream scores)" in rep_md
    assert "Verifier-reproduced depth in this summary (`verify_firebundle` only; model replay not executed here): **L3_MODEL_REPLAY: 0**" in rep_md
    assert "producer `L3_MODEL_REPLAY` (partial: `fixed_upstream_scores`) / verifier `L2_METRIC_REPLAY`" in rep_md
    assert _assert_all_markdown_tables_valid(rep_md) >= 3
    manifest_md = manifest.to_markdown()
    assert "producer `L3_MODEL_REPLAY` (partial: `fixed_upstream_scores`) / verifier `L2_METRIC_REPLAY`" in manifest_md
    assert _assert_all_markdown_tables_valid(manifest_md) >= 1


def test_frozen_inventory_digests_and_honest_discrepancy_and_e6_interval_identity() -> None:
    """Offline checks for Finding 1 (frozen inventory digests), Finding 4 (actual draws/open), Finding 8 (identity)."""
    inv = _load_repo_inventory()
    frozen_count = 0
    for study in inv["studies"].values():
        for comp in study["protocols_and_comparisons"]:
            if comp.get("status") != "blocked_missing_inputs":
                digest = comp.get("expected_contract_digest")
                assert isinstance(digest, str) and len(digest) == 64, (
                    f"Missing frozen expected_contract_digest for {comp['comparison_id']}"
                )
                frozen_count += 1
    assert frozen_count == 18

    # Finding 4: actual n_bootstrap & seed rendered (never hardcoded 2000); CI-only shift stays open!
    d_1000 = _historical_parity_discrepancy(
        discrepancy_id="d-1000",
        claim_id="c-1",
        historical_source="hist.json",
        metric_label="delta RMSE",
        hist_mean=-0.5000,
        hist_ci_low=-0.8000,
        hist_ci_high=-0.2000,
        recomp_mean=-0.5000,
        recomp_ci_low=-0.8100,
        recomp_ci_high=-0.1900,
        n_bootstrap=1000,
        seed=20261213,
    )
    assert d_1000 is not None
    assert d_1000.status == "open"
    assert "n_bootstrap=1000" in d_1000.notes
    assert "n_bootstrap=2000" not in d_1000.notes
    assert "unexplained" in d_1000.notes

    d_unk = _historical_parity_discrepancy(
        discrepancy_id="d-unk",
        claim_id="c-2",
        historical_source="hist.json",
        metric_label="delta AUROC",
        hist_mean=0.0068,
        hist_ci_low=0.0004,
        hist_ci_high=0.0132,
        recomp_mean=0.0068,
        recomp_ci_low=0.0007,
        recomp_ci_high=0.0129,
    )
    assert d_unk is not None
    assert d_unk.status == "open"
    assert "n_bootstrap=unknown" in d_unk.notes

    # Finding 8: _extract_matched_arm_interval enforces arm/comparator identity and preserves None.
    class _DummyArm:
        arm_id = "full_perimeter"
        vs_rot180 = None

    assert _extract_matched_arm_interval(
        {"full_perimeter": _DummyArm()},
        arm_id="full_perimeter",
        expected_arm_id="full_perimeter",
        comparator_attr="vs_rot180",
        expected_comparator="vs_rot180",
    ) == (None, None, None)

    with pytest.raises(ValueError, match="Candidate arm mismatch"):
        _extract_matched_arm_interval(
            {"full_perimeter": _DummyArm()},
            arm_id="goes_plus_viirs_soft",
            expected_arm_id="full_perimeter",
            comparator_attr="vs_rot180",
            expected_comparator="vs_rot180",
        )
    with pytest.raises(ValueError, match="Comparator mismatch"):
        _extract_matched_arm_interval(
            {"full_perimeter": _DummyArm()},
            arm_id="full_perimeter",
            expected_arm_id="full_perimeter",
            comparator_attr="vs_uniform_collar",
            expected_comparator="vs_rot180",
        )

    # Finding 11: Grouped comparator ('rotated_and_uniform_collar_controls') MUST omit single-control interval
    # even when both opposite-sign controls (vs_rot180 positive, vs_uniform_collar negative) exist!
    class _TwoControlInterval:
        def __init__(self, eff: float, lo: float, hi: float) -> None:
            self.oriented_effect = eff
            self.oriented_ci_low = lo
            self.oriented_ci_high = hi

    class _TwoControlArm:
        arm_id = "full_perimeter"
        vs_rot180 = _TwoControlInterval(0.205, 0.113, 0.304)
        vs_uniform_collar = _TwoControlInterval(-0.195, -0.287, -0.096)

    assert _extract_matched_arm_interval(
        {"full_perimeter": _TwoControlArm()},
        arm_id="full_perimeter",
        expected_arm_id="full_perimeter",
        expected_comparator="rotated_and_uniform_collar_controls",
    ) == (None, None, None)
    assert _extract_matched_arm_interval(
        {"full_perimeter": _TwoControlArm()},
        arm_id="full_perimeter",
        expected_arm_id="full_perimeter",
        expected_comparator="vs_rot180",
    ) == (0.205, 0.113, 0.304)


def test_e6_finding_2_rotation_failure_and_finding_10_synthetic_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regress Finding 2 (E6 replay fails when rotation raises) and Finding 10 (synthetic E6 rejected)."""
    from honua_fire.checks import physics_golden
    from honua_fire.studies.e6_physics_and_spread import run_e6_synthetic_spread_audit

    inv = _load_repo_inventory()
    inv_digest = compute_inventory_digest(inv)

    # Finding 10: Synthetic E6 spread report MUST be rejected BEFORE packaging (even with a dir passed)!
    syn_report = run_e6_synthetic_spread_audit()
    with pytest.raises(ValueError, match="synthetic"):
        package_e6_bundles(
            tmp_path,
            tmp_path / "syn_out",
            inventory=inv,
            inventory_digest=inv_digest,
            e6_report=syn_report,
        )

    # Finding 2: E6 cached-inputs replay MUST execute rotation and FAIL when rotation raises!
    e6_ref_dir = tmp_path / "e6_ref"
    package_e6_bundles(None, e6_ref_dir, inventory=inv, inventory_digest=inv_digest)
    e6_ref_bundle = e6_ref_dir / "e6_reference_behave_and_rotation.firebundle"
    assert verify_firebundle(e6_ref_bundle).ok is True

    def _boom_rotation(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("rotation check should be performed")

    monkeypatch.setattr(physics_golden, "check_cardinal_wind_rotation_symmetry", _boom_rotation)
    failed_receipt = replay_firebundle(
        e6_ref_bundle,
        mode="cached-inputs",
        offline=True,
        receipt_out=tmp_path / "e6_rot_fail.json",
    )
    assert failed_receipt.matched is False
    assert failed_receipt.recomputation_status == "DIVERGED"
    assert failed_receipt.achieved_evidence_level == EvidenceLevel.L1_INTEGRITY
    assert "rotation_symmetry_2d" not in failed_receipt.adapter_stages_executed
    assert any("rotation check should be performed" in d for d in failed_receipt.divergences)



def _assert_protocol_b_pooled_bindings(runs_dir: Path, pooled_claims: set[str]) -> None:
    for suffix, kind in (
        ("hrrr_vs_gridmet", "hourly_hrrr_vs_daily_gridmet"),
        ("hrrr_goes_vs_hrrr", "hrrr_plus_goes_vs_hrrr_base"),
    ):
        meta = read_firebundle_metadata(runs_dir / f"e2_protob_fwd8_{suffix}.firebundle")
        assert "w5_decisive_tests/dfmc_hourly_weather/dfmc_hourly_weather_report.md" in meta["manifest"]["input_digests"]
        by_claim = {d["claim_id"]: d for d in meta["claims"]["discrepancies"]}
        assert len(by_claim) == 8
        assert set(by_claim) <= pooled_claims
        for axis, row in meta["metrics"]["sub_variants"].items():
            claim_id = f"e2.protocol_b_forward_25km_n8.{axis}.{kind}"
            assert row["claim_id"] == claim_id
            assert (claim_id in by_claim) == axis.endswith(".pooled")
            if claim_id in by_claim:
                assert by_claim[claim_id]["status"] == "open"
                assert by_claim[claim_id]["recomputed_value"].startswith(f"{row['candidate_rmse']:.4f} pp")
