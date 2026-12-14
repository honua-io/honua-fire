"""Tests for M2 portable .firebundle archives, replay receipts, claims, ledger, reports, and CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    compare_firebundles,
    create_firebundle,
    read_firebundle_metadata,
    replay_firebundle,
    verify_firebundle,
)
from honua_fire.ca_manifest import package_e6_bundles
from honua_fire.claims import (
    DiscrepancyRecord,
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
    CheckStatus,
    ClaimState,
    ContractMismatchError,
    EvaluationContract,
    EvidenceLevel,
    MetricDirection,
    StudyStatus,
)
from honua_fire.inventory import sha256_file
from honua_fire.ledger import EvaluationLedger, LedgerEntry
from honua_fire.metrics.typed_metrics import paired_cluster_bootstrap_equal
from honua_fire.reports import compute_inventory_digest, render_checkcard_html, summarize_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_BUNDLE = REPO_ROOT / "demos" / "triage_mini.firebundle"
REPO_INVENTORY = REPO_ROOT / "runs" / "inventory.json"


@pytest.fixture(autouse=True)
def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce zero network calls across all M2 offline tests."""

    def _no_net(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected network call during offline M2 test!")

    monkeypatch.setattr(socket, "create_connection", _no_net)


def _rewrite_zip_member(
    src_zip: Path,
    dst_zip: Path,
    member_name: str,
    new_bytes: bytes,
    *,
    update_manifest: bool = False,
) -> Path:
    with zipfile.ZipFile(src_zip, "r") as zin:
        contents = {name: zin.read(name) for name in zin.namelist()}
    contents[member_name] = new_bytes
    if update_manifest and "manifest.json" in contents:
        manifest = json.loads(contents["manifest.json"].decode("utf-8"))
        for entry in manifest["files"]:
            if entry["path"] == member_name:
                entry["size_bytes"] = len(new_bytes)
                entry["sha256"] = hashlib.sha256(new_bytes).hexdigest()
        contents["manifest.json"] = (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(contents.keys()):
            zout.writestr(name, contents[name])
    return dst_zip


# ---------------------------------------------------------------------------
# 1. Demo bundle offline verification (< 2 s) & tamper detection
# ---------------------------------------------------------------------------


def test_demo_triage_mini_bundle_verifies_offline_fast_and_clean() -> None:
    assert DEMO_BUNDLE.is_file(), "demos/triage_mini.firebundle must exist"
    assert DEMO_BUNDLE.stat().st_size < 200 * 1024

    ver = verify_firebundle(DEMO_BUNDLE)
    assert ver.ok is True
    assert ver.integrity_status == "INTACT"
    assert ver.recomputation_status == "MATCHED"
    assert ver.provenance_trust == "UNAUTHENTICATED_LOCAL_DIGEST"
    assert "does not authenticate" in ver.provenance_note.lower()
    assert ver.elapsed_seconds < 2.0

    # Zero workstation paths inside any JSON/HTML file of the public demo bundle.
    with zipfile.ZipFile(DEMO_BUNDLE, "r") as zf:
        for name in zf.namelist():
            if name.endswith((".json", ".html")):
                text = zf.read(name).decode("utf-8")
                assert "/home/" not in text
                assert "/Users/" not in text
                if name == "checkcard.html":
                    assert "<script src=" not in text
                    assert "What This Does Not Show" in text
                    assert "Discrepancy Table" in text


def test_one_byte_tamper_fails_integrity_and_manifest_rehashed_metric_fails_recomputation(
    tmp_path: Path,
) -> None:
    # 1. Flip 1 byte in metrics.json WITHOUT updating manifest.json -> TAMPERED (exit 4).
    with zipfile.ZipFile(DEMO_BUNDLE, "r") as zf:
        orig_metrics = zf.read("metrics.json")
    tampered_bytes = bytearray(orig_metrics)
    tampered_bytes[-2] = ord(" ") if tampered_bytes[-2] != ord(" ") else ord("\t")
    tampered_bundle = _rewrite_zip_member(
        DEMO_BUNDLE, tmp_path / "tampered_1byte.firebundle", "metrics.json", bytes(tampered_bytes)
    )

    ver_tampered = verify_firebundle(tampered_bundle)
    assert ver_tampered.ok is False
    assert ver_tampered.integrity_status == "TAMPERED"
    assert ver_tampered.recomputation_status == "NOT_RUN_INTEGRITY_FAILED"

    runner = CliRunner()
    res_cli = runner.invoke(cli_main, ["verify", str(tampered_bundle), "--json"])
    assert res_cli.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    assert json.loads(res_cli.output)["integrity_status"] == "TAMPERED"

    # 2. Alter triage_metrics in metrics.json AND update manifest.json SHA-256:
    # integrity is INTACT, but independent recomputation MUST detect DIVERGED (exit 5)!
    m_obj = json.loads(orig_metrics.decode("utf-8"))
    m_obj["triage_metrics"]["n_total"] = int(m_obj["triage_metrics"]["n_total"]) + 99
    forged_metrics = (json.dumps(m_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    forged_bundle = _rewrite_zip_member(
        DEMO_BUNDLE,
        tmp_path / "forged_metric.firebundle",
        "metrics.json",
        forged_metrics,
        update_manifest=True,
    )

    ver_forged = verify_firebundle(forged_bundle)
    assert ver_forged.ok is False
    assert ver_forged.integrity_status == "INTACT"
    assert ver_forged.recomputation_status == "DIVERGED"

    res_forged = runner.invoke(cli_main, ["verify", str(forged_bundle), "--json"])
    assert res_forged.exit_code == int(ExitCode.REPLAY_DIVERGENCE)


# ---------------------------------------------------------------------------
# 2. Immutable replay receipt & never self-certifying L5
# ---------------------------------------------------------------------------


def test_replay_leaves_bundle_unmutated_and_emits_separate_immutable_receipt(
    tmp_path: Path,
) -> None:
    bundle_copy = tmp_path / "triage_mini.firebundle"
    shutil.copy2(DEMO_BUNDLE, bundle_copy)
    sha_before = sha256_file(bundle_copy)
    receipt_path = tmp_path / "replay_receipt.json"

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "replay",
            str(bundle_copy),
            "--mode",
            "cached-inputs",
            "--offline",
            "--receipt-out",
            str(receipt_path),
            "--actor",
            "external_reviewer_bob",
            "--external",
            "--json",
        ],
    )
    assert res.exit_code == int(ExitCode.OK), res.output
    sha_after = sha256_file(bundle_copy)
    assert sha_before == sha_after

    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt_data["original_bundle_sha256"] == sha_before
    assert receipt_data["bundle_unmutated"] is True
    assert receipt_data["matched"] is True
    assert receipt_data["max_score_abs_diff"] == 0.0
    assert receipt_data["decision_mismatch_count"] == 0
    assert receipt_data["is_author_self_replay"] is False
    # External replay of an existing bundle stays at L3, NEVER self-certifies L5!
    assert receipt_data["achieved_evidence_level"] == EvidenceLevel.L3_MODEL_REPLAY.value
    assert receipt_data["l5_independent_replication_claimed"] is False

    # Unregistered adapter must be refused (never executes bundle-embedded code).
    meta = read_firebundle_metadata(bundle_copy)
    bad_manifest = dict(meta["manifest"], adapter_id="untrusted_embedded_plugin")
    bad_adapter_bundle = _rewrite_zip_member(
        bundle_copy,
        tmp_path / "bad_adapter.firebundle",
        "manifest.json",
        (json.dumps(bad_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    with pytest.raises(KeyError, match="not registered locally"):
        replay_firebundle(bad_adapter_bundle, receipt_out=tmp_path / "unused.json")


# ---------------------------------------------------------------------------
# 3. Compare refusal with field-level differences
# ---------------------------------------------------------------------------


def test_compare_accepts_identical_contracts_and_refuses_mismatch_with_diffs(
    tmp_path: Path,
) -> None:
    clean_bundle = build_triage_mini_demo_bundle(tmp_path / "clean.firebundle", faulty=False)
    faulty_bundle = build_triage_mini_demo_bundle(tmp_path / "faulty.firebundle", faulty=True)

    # Same shared EvaluationContract (differs only in candidate_features) -> comparable!
    cmp_ok = compare_firebundles(clean_bundle, faulty_bundle)
    assert cmp_ok.comparable is True
    assert cmp_ok.unit_ids_aligned is True
    assert cmp_ok.left_candidate_digest != cmp_ok.right_candidate_digest

    # Build a bundle with a mutated comparator_id in contract.json -> refusal (exit 3) with field diff!
    meta = read_firebundle_metadata(clean_bundle)
    mut_contract_dict = dict(meta["contract"])
    mut_contract_dict["decision"] = dict(
        mut_contract_dict["decision"], comparator_id="different_baseline_v2"
    )
    mut_contract_dict["validity"] = dict(
        mut_contract_dict["validity"], required_checks=["g1_inputs_rights_and_schema"]
    )
    mut_contract = EvaluationContract.model_validate(mut_contract_dict)
    mut_claim = build_claim_record(
        claim_id="e5.triage_mini.leakage_invariance",
        run_id="mut-run",
        study_id="E5",
        contract_digest=mut_contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        candidate_name="clean_nested_lofo",
        baseline_name="different_baseline_v2",
        metric_name="auto_clear_for_and_decision_invariance",
        metric_units="proportion",
        required_checks={"g1_inputs_rights_and_schema": CheckStatus.PASS},
        oriented_effect=0.0,
        ci_low=0.0,
        ci_high=0.0,
        n_independent_units=5,
        min_independent_units=1,
    )
    mut_claims_doc = build_claims_document(
        run_id="mut-run",
        study_id="E5",
        contract_digest=mut_contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        claims=[mut_claim],
    )
    mut_bundle = create_firebundle(
        tmp_path / "mutated_contract.firebundle",
        contract=mut_contract,
        run_id="mut-run",
        comparison_id="E5.mosquito.conformal_leakage_canary",
        adapter_id="historical_results_json_l1",
        adapter_stages=("integrity_verify", "historical_summary_audit"),
        omitted_stages=("fit", "calibrate", "predict", "score", "decide"),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        folds={"protocol": "outer"},
        metrics={"coverage_summary": "n=10"},
        checks=[
            CheckResult(
                check_id="g1_inputs_rights_and_schema",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
            )
        ],
        claims_doc=mut_claims_doc,
    )

    with pytest.raises(ContractMismatchError) as exc_info:
        compare_firebundles(clean_bundle, mut_bundle)
    assert "decision.comparator_id" in exc_info.value.differences

    runner = CliRunner()
    res = runner.invoke(cli_main, ["compare", str(clean_bundle), str(mut_bundle), "--json"])
    assert res.exit_code == int(ExitCode.COMPARISON_MISMATCH)
    payload = json.loads(res.output)
    assert payload["comparable"] is False
    assert "decision.comparator_id" in payload["differences"]


# ---------------------------------------------------------------------------
# 4. External EvaluationLedger outside Git
# ---------------------------------------------------------------------------


def test_external_ledger_rejects_git_worktree_and_tracks_looks(tmp_path: Path) -> None:
    # Refuses storing inside a Git worktree (tested against a temp fake repo so non-Git snapshots pass too).
    fake_git_dir = tmp_path / "repo" / ".git"
    fake_git_dir.mkdir(parents=True)
    (fake_git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside Git"):
        EvaluationLedger(tmp_path / "repo" / "runs" / "illegal_ledger.jsonl")

    ledger = EvaluationLedger(tmp_path / "eval_ledger.jsonl")
    ledger.append(
        LedgerEntry(
            run_id="run-1",
            study_id="E1",
            contract_digest="deadbeef" * 8,
            candidate_id="clay_4x",
            comparator_id="hgbc_7band",
            status="success",
            claim_state=ClaimState.INCONCLUSIVE,
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        )
    )
    ledger.append(
        LedgerEntry(
            run_id="run-2",
            study_id="E1",
            contract_digest="deadbeef" * 8,
            candidate_id="clay_4x",
            comparator_id="hgbc_7band",
            status="blocked",
            claim_state=ClaimState.INVALID_EVALUATION,
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        )
    )
    summary = ledger.look_summary("deadbeef" * 8)
    assert summary.known_prior_looks == 2
    assert summary.successful_looks == 1
    assert summary.failed_or_blocked_looks == 1
    assert summary.unknown_external_history is True
    assert "cannot be certified absent" in summary.history_disclaimer


# ---------------------------------------------------------------------------
# 5. Claims wording, FORECAST_NO_TRUTH, and HTML CheckCard
# ---------------------------------------------------------------------------


def test_claims_wording_preserves_exploratory_and_forecast_no_truth_rules(tmp_path: Path) -> None:
    # Favorable historical result still preserves exploratory wording.
    sup = build_claim_record(
        claim_id="e1.retro.clay_vs_hgbc7",
        run_id="run-e1",
        study_id="E1",
        contract_digest="a" * 64,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="clay_4x_plus_spectral",
        baseline_name="hgbc_boa_7band",
        metric_name="per_fire_auroc",
        metric_units="auroc",
        required_checks={"g1": CheckStatus.PASS},
        oriented_effect=0.0068,
        ci_low=0.0004,
        ci_high=0.0130,
        n_independent_units=38,
        min_independent_units=5,
    )
    assert sup.state == ClaimState.SUPERIOR
    assert "Exploratory historical audit" in sup.allowed_wording
    assert "claim_id=e1.retro.clay_vs_hgbc7" in sup.allowed_wording

    # Zero-crossing CI emits INCONCLUSIVE and explicitly rejects equivalence/tie.
    inc = build_claim_record(
        claim_id="e1.retro.clay_vs_legacy",
        run_id="run-e1",
        study_id="E1",
        contract_digest="a" * 64,
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="clay_4x_plus_spectral",
        baseline_name="legacy_320m_clay",
        metric_name="per_fire_auroc",
        metric_units="auroc",
        required_checks={"g1": CheckStatus.PASS},
        oriented_effect=0.0033,
        ci_low=-0.0027,
        ci_high=0.0092,
        n_independent_units=38,
        min_independent_units=5,
    )
    assert inc.state == ClaimState.INCONCLUSIVE
    assert "does not establish practical equivalence" in inc.allowed_wording

    # Prospective scenario without observed truth emits FORECAST_NO_TRUTH banner.
    no_truth = build_claim_record(
        claim_id="maui.prospective.spread",
        run_id="run-maui",
        study_id="M5",
        contract_digest="b" * 64,
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.MODELLED_LATENCY,
        candidate_name="gfs_rothermel",
        baseline_name="uniform_collar",
        metric_name="growth_dice",
        metric_units="dice",
        required_checks={"g1": CheckStatus.PASS},
        has_observed_truth=False,
    )
    assert no_truth.state == ClaimState.FORECAST_NO_TRUTH
    assert "Experimental scenario — no observed outcome" in no_truth.allowed_wording

    # CheckCard HTML renders cleanly and escapes content with zero external assets.
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    contract = EvaluationContract.model_validate(meta["contract"])
    doc = build_claims_document(
        run_id="run-e1",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[
            build_claim_record(
                claim_id="c1",
                run_id="run-e1",
                study_id="E1",
                contract_digest=contract.sha256(),
                evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
                study_status=StudyStatus.EXPLORATORY,
                availability_mode=AvailabilityMode.UNKNOWN,
                candidate_name="cand",
                baseline_name="base",
                metric_name="rmse",
                metric_units="pp",
                required_checks={"g1": CheckStatus.PASS},
                oriented_effect=0.1,
                ci_low=-0.2,
                ci_high=0.4,
            )
        ],
        discrepancies=[
            DiscrepancyRecord(
                discrepancy_id="d1",
                claim_id="c1",
                historical_reference="2.521",
                recomputed_value="2.5039",
                first_divergent_stage="archived_results_json",
                status="open",
            )
        ],
    )
    html_text = render_checkcard_html(
        contract=contract,
        claims_doc=doc,
        metrics={"coverage_summary": "100%"},
        checks=[
            CheckResult(
                check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS
            )
        ],
        eval_set_look_count=3,
    )
    assert "3 known local look(s)" in html_text
    assert "2.5039" in html_text
    assert "What This Does Not Show" in html_text
    assert "http://" not in html_text and "https://" not in html_text


# ---------------------------------------------------------------------------
# 6. summarize-suite order invariance, challenge separation, & corrupt bundle rejection
# ---------------------------------------------------------------------------


def test_summarize_suite_order_invariance_and_corrupt_bundle_rejection(tmp_path: Path) -> None:
    runs_a = tmp_path / "runs_a"
    runs_b = tmp_path / "runs_b"
    runs_a.mkdir()
    runs_b.mkdir()

    inv = json.loads(REPO_INVENTORY.read_text(encoding="utf-8"))
    inv_digest = compute_inventory_digest(inv)

    # Order A: genuine non-synthetic E6 reference bundle first, faulty challenge second.
    package_e6_bundles(
        None,
        runs_a,
        inventory=inv,
        inventory_digest=inv_digest,
        created_utc="2026-12-13T00:00:00+00:00",
    )
    build_triage_mini_demo_bundle(runs_a / "e5_faulty.firebundle", faulty=True)

    # Order B: faulty challenge first, E6 reference bundle second (same filenames).
    build_triage_mini_demo_bundle(runs_b / "e5_faulty.firebundle", faulty=True)
    package_e6_bundles(
        None,
        runs_b,
        inventory=inv,
        inventory_digest=inv_digest,
        created_utc="2026-12-13T00:00:00+00:00",
    )

    rep_a = summarize_suite(runs_a, REPO_INVENTORY, tmp_path / "out_a", generated_utc="2026-12-13T00:00:00Z")
    rep_b = summarize_suite(runs_b, REPO_INVENTORY, tmp_path / "out_b", generated_utc="2026-12-13T00:00:00Z")

    assert rep_a.canonical_content_dict() == rep_b.canonical_content_dict()
    assert rep_a.to_markdown() == rep_b.to_markdown()
    assert rep_a.has_corrupt_or_inconsistent_bundles is False
    assert rep_a.evaluated_arm_count == 1
    assert len(rep_a.challenge_rows) == 1
    assert rep_a.challenge_rows[0].observed_state == ClaimState.INVALID_EVALUATION.value
    # Every planned arm in inventory.json appears exactly once.
    comp_ids = [r.comparison_id for r in rep_a.scientific_rows]
    assert len(comp_ids) == len(set(comp_ids)) == rep_a.planned_arm_count

    # Inject a tampered bundle -> excluded from scientific totals, visible error row, CLI returns exit 4!
    e6_ref = runs_a / "e6_reference_behave_and_rotation.firebundle"
    with zipfile.ZipFile(e6_ref, "r") as zf:
        raw_m = zf.read("metrics.json")
    _rewrite_zip_member(
        e6_ref,
        runs_a / "corrupt_bundle.firebundle",
        "metrics.json",
        raw_m + b" ",
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "summarize-suite",
            str(runs_a),
            "--inventory",
            str(REPO_INVENTORY),
            "--out",
            str(tmp_path / "out_corrupt"),
            "--json",
        ],
    )
    assert res.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    data = json.loads(res.output)
    assert data["has_corrupt_or_inconsistent_bundles"] is True
    assert data["corrupt_or_inconsistent_count"] == 2
    assert data["evaluated_arm_count"] == 0  # Fail-closed: colliding arm excluded from totals!
    assert any(
        e["bundle_name"] == "corrupt_bundle.firebundle" and e["error_type"] == "INTEGRITY_FAILURE"
        for e in data["error_rows"]
    )


# ---------------------------------------------------------------------------
# 7. End-to-end CLI challenge, run, and eval-skills hooks
# ---------------------------------------------------------------------------


def test_cli_challenge_run_and_eval_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FIRE_ARCHIVE", raising=False)
    runner = CliRunner()
    ledger_file = tmp_path / "external_ledger.jsonl"

    res_ch = runner.invoke(
        cli_main,
        [
            "challenge",
            "--suite",
            "california",
            "--offline",
            "--out",
            str(tmp_path / "challenges"),
            "--ledger",
            str(ledger_file),
            "--json",
        ],
    )
    assert res_ch.exit_code == int(ExitCode.OK), res_ch.output
    ch_payload = json.loads(res_ch.output)
    assert ch_payload["all_passed"] is True
    ch_ids = {c["challenge_id"] for c in ch_payload["challenges"]}
    assert "E5.mosquito_leakage_canary_pair" in ch_ids
    assert "G5.contract_comparator_substitution_refusal" in ch_ids
    assert "E6.physics_golden_and_rotation_pair" in ch_ids

    # Confirm `run --study all` without archive resolves all E1-E6 runners cleanly,
    # NEVER substitutes the synthetic E5 demo fixture, and runs E6 Behave reference offline.
    res_run_all = runner.invoke(
        cli_main,
        [
            "run",
            "--suite",
            "california",
            "--inventory",
            str(REPO_INVENTORY),
            "--offline",
            "--study",
            "all",
            "--out",
            str(tmp_path / "ca_runs"),
            "--ledger",
            str(ledger_file),
            "--json",
        ],
    )
    assert res_run_all.exit_code == int(ExitCode.OK), res_run_all.output
    run_payload = json.loads(res_run_all.output)
    assert not any(item["study_id"] == "E5" for item in run_payload["executed"])
    assert any(
        item["comparison_id"] == "E6.reference.behave_and_rotation"
        for item in run_payload["executed"]
    )
    assert any(
        item["study_id"] == "E5" and item["status"] == "missing_archive_root"
        for item in run_payload["skipped_or_blocked"]
    )
    assert not (tmp_path / "ca_runs" / "e5_mosquito_clean.firebundle").exists()
    for skipped in run_payload["skipped_or_blocked"]:
        assert skipped["status"] != "runner_not_yet_installed"
    assert run_payload["planned_arm_count"] == 23
    assert run_payload["evaluated_historical_count"] == 1

    # External ledger recorded both challenge and E6 reference run without touching Git!
    entries = EvaluationLedger(ledger_file).read_entries()
    assert len(entries) == 2

    res_skills = runner.invoke(cli_main, ["eval-skills", "--json"])
    assert res_skills.exit_code == int(ExitCode.OK), res_skills.output
    sk_payload = json.loads(res_skills.output)
    assert sk_payload["overall_pass_rate"] == 1.0


def test_forecast_no_truth_bundle_and_replay_divergence_exit_codes(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. FORECAST_NO_TRUTH bundle: intact & valid (exit 0), recomputation is NOT_APPLICABLE_NO_TRUTH.
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    nt_contract_dict = dict(meta["contract"])
    nt_contract_dict["study_id"] = "M5"
    nt_contract_dict["decision"] = dict(
        nt_contract_dict["decision"],
        comparator_id="uniform_collar",
        candidate_id="gfs_rothermel",
    )
    nt_contract_dict["time_and_geography"] = dict(
        nt_contract_dict["time_and_geography"],
        availability_mode=AvailabilityMode.MODELLED_LATENCY.value,
    )
    nt_contract_dict["validity"] = dict(
        nt_contract_dict["validity"],
        required_checks=["g1"],
    )
    nt_contract_dict["candidate_features"] = {"candidate_id": "gfs_rothermel"}
    contract = EvaluationContract.model_validate(nt_contract_dict)
    no_truth_claim = build_claim_record(
        claim_id="maui.prospective.spread",
        run_id="run-maui-prospective",
        study_id="M5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.MODELLED_LATENCY,
        candidate_name="gfs_rothermel",
        baseline_name="uniform_collar",
        metric_name="growth_dice",
        metric_units="dice",
        required_checks={"g1": CheckStatus.PASS},
        has_observed_truth=False,
        **decision_kwargs_from_contract(contract),
    )
    no_truth_doc = build_claims_document(
        run_id="run-maui-prospective",
        study_id="M5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        claims=[no_truth_claim],
    )
    nt_bundle = create_firebundle(
        tmp_path / "maui_no_truth.firebundle",
        contract=contract,
        run_id="run-maui-prospective",
        comparison_id="M5.maui.prospective",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        folds={"scenario": "prospective_no_truth"},
        metrics={"coverage_summary": "no observed truth"},
        checks=[
            CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)
        ],
        claims_doc=no_truth_doc,
    )
    res_nt = runner.invoke(cli_main, ["verify", str(nt_bundle), "--json"])
    assert res_nt.exit_code == int(ExitCode.OK), res_nt.output
    nt_payload = json.loads(res_nt.output)
    assert nt_payload["integrity_status"] == "INTACT"
    assert nt_payload["recomputation_status"] == "NOT_APPLICABLE_NO_TRUTH"

    # 2. Replay divergence: alter decision in aligned_rows.csv (and update manifest) -> replay exit 5!
    with zipfile.ZipFile(DEMO_BUNDLE, "r") as zf:
        orig_csv = zf.read("aligned_rows.csv").decode("utf-8")
    diverged_csv = orig_csv.replace(",review\n", ",auto_clear\n", 1).encode("utf-8")
    div_bundle = _rewrite_zip_member(
        DEMO_BUNDLE,
        tmp_path / "diverged_replay.firebundle",
        "aligned_rows.csv",
        diverged_csv,
        update_manifest=True,
    )
    res_div = runner.invoke(
        cli_main,
        [
            "replay",
            str(div_bundle),
            "--mode",
            "cached-inputs",
            "--offline",
            "--receipt-out",
            str(tmp_path / "div_receipt.json"),
            "--json",
        ],
    )
    assert res_div.exit_code == int(ExitCode.REPLAY_DIVERGENCE), res_div.output
    div_payload = json.loads(res_div.output)
    assert div_payload["matched"] is False
    assert div_payload["decision_mismatch_count"] >= 1
    assert div_payload["bundle_unmutated"] is True


def test_paired_bootstrap_bundle_verification_and_cached_inputs_path_guard(tmp_path: Path) -> None:
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    clusters = ["fire_1", "fire_2", "fire_3", "fire_4", "fire_5", "fire_6"]
    contract_dict = dict(meta["contract"])
    contract_dict["study_id"] = "E1"
    contract_dict["population"] = dict(
        contract_dict["population"],
        ordered_unit_ids=clusters,
        unit_id_digest=None,
    )
    contract_dict["decision"] = dict(
        contract_dict["decision"],
        comparator_id="hgbc_7band",
        candidate_id="clay_4x",
    )
    contract_dict["inference"] = dict(
        contract_dict["inference"],
        metric_version="per_fire_auroc",
        units="auroc",
        direction="higher_is_better",
        alpha=0.05,
        n_bootstrap=500,
        seed=42,
        minimum_independent_units=5,
    )
    contract_dict["validity"] = dict(
        contract_dict["validity"],
        required_checks=["g1"],
    )
    contract_dict["candidate_features"] = {"candidate_id": "clay_4x"}
    contract = EvaluationContract.model_validate(contract_dict)

    cand = [0.95, 0.92, 0.96, 0.91, 0.94, 0.93]
    base = [0.93, 0.91, 0.94, 0.90, 0.92, 0.91]
    pb = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand,
        baseline_values=base,
        metric_name="per_fire_auroc",
        units="auroc",
        higher_is_better=True,
        n_bootstrap=500,
        seed=42,
    )
    aligned = pd.DataFrame(
        {
            "unit_id": clusters,
            "cluster_id": clusters,
            "candidate_value": cand,
            "baseline_value": base,
        }
    )
    claim = build_claim_record(
        claim_id="e1.pb.test",
        run_id="run-pb",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name="clay_4x",
        baseline_name="hgbc_7band",
        metric_name="per_fire_auroc",
        metric_units="auroc",
        required_checks={"g1": CheckStatus.PASS},
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=len(clusters),
        **decision_kwargs_from_contract(contract),
    )
    claims_doc = build_claims_document(
        run_id="run-pb",
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[claim],
    )

    # 1. Unsafe cached_inputs key must be rejected with ValueError.
    with pytest.raises(ValueError, match="Unsafe cached_inputs key"):
        create_firebundle(
            tmp_path / "bad_key.firebundle",
            contract=contract,
            run_id="run-pb",
            comparison_id="E1.pb",
            adapter_id="tabular_archived_predictions_l2",
            adapter_stages=("score", "decide"),
            omitted_stages=("fit", "calibrate", "predict"),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            folds={"n": 6},
            metrics={"paired_bootstrap": pb.model_dump(mode="json")},
            checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
            claims_doc=claims_doc,
            aligned_rows=aligned,
            cached_inputs={"../escape.csv": b"a,b\n1,2\n"},
        )

    # 2. Valid paired-bootstrap bundle verifies cleanly (INTACT + MATCHED).
    pb_bundle = create_firebundle(
        tmp_path / "pb_ok.firebundle",
        contract=contract,
        run_id="run-pb",
        comparison_id="E1.pb",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 6},
        metrics={"paired_bootstrap": pb.model_dump(mode="json")},
        checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
        claims_doc=claims_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": 42},
    )
    ver_ok = verify_firebundle(pb_bundle)
    assert ver_ok.ok is True
    assert ver_ok.integrity_status == "INTACT"
    assert ver_ok.recomputation_status == "MATCHED"

    # 3. Tamper paired_bootstrap CI AND update manifest -> INTACT but DIVERGED!
    with zipfile.ZipFile(pb_bundle, "r") as zf:
        pb_metrics = json.loads(zf.read("metrics.json").decode("utf-8"))
    pb_metrics["paired_bootstrap"]["oriented_ci_low"] = -0.999
    pb_forged = _rewrite_zip_member(
        pb_bundle,
        tmp_path / "pb_forged_ci.firebundle",
        "metrics.json",
        (json.dumps(pb_metrics, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        update_manifest=True,
    )
    ver_div = verify_firebundle(pb_forged)
    assert ver_div.ok is False
    assert ver_div.integrity_status == "INTACT"
    assert ver_div.recomputation_status == "DIVERGED"
    assert any("oriented_ci_low" in err for err in ver_div.errors)


def test_decision_kwargs_from_contract_and_producer_threshold_mismatch_fails_closed(
    tmp_path: Path,
) -> None:
    """Finding 1: decision_kwargs_from_contract derives rules strictly; claim vs contract mismatch fails closed."""
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    base_contract = EvaluationContract.model_validate(meta["contract"])

    # 1. Independent expected-value checks for directional 0.0, directional 0.01, and equivalence 0.15.
    dir_zero = base_contract.model_copy(
        update={
            "decision": base_contract.decision.model_copy(update={"minimum_meaningful_effect": 0.0}),
            "inference": base_contract.inference.model_copy(
                update={"test_family": "directional", "equivalence_margin": None, "minimum_independent_units": 5}
            ),
        }
    )
    assert decision_kwargs_from_contract(dir_zero) == {
        "primary_rule": "directional",
        "decision_threshold": 0.0,
        "equivalence_margin": None,
        "min_independent_units": 5,
    }

    dir_mme = dir_zero.model_copy(
        update={
            "decision": dir_zero.decision.model_copy(update={"minimum_meaningful_effect": 0.01}),
            "validity": dir_zero.validity.model_copy(update={"required_checks": ("g1",)}),
        }
    )
    assert decision_kwargs_from_contract(dir_mme) == {
        "primary_rule": "directional",
        "decision_threshold": 0.01,
        "equivalence_margin": None,
        "min_independent_units": 5,
    }

    equiv = dir_zero.model_copy(
        update={
            "inference": dir_zero.inference.model_copy(
                update={"test_family": "equivalence", "equivalence_margin": 0.15, "minimum_independent_units": 6}
            )
        }
    )
    assert decision_kwargs_from_contract(equiv) == {
        "primary_rule": "equivalence",
        "decision_threshold": 0.0,
        "equivalence_margin": 0.15,
        "min_independent_units": 6,
    }

    # 2. Simulated producer error (mme.py): contract declares 0.01, but claim uses threshold 0.0 -> SUPERIOR!
    bad_claim = build_claim_record(
        claim_id="e1.producer_mismatch",
        run_id="run-mme-bug",
        study_id="E1",
        contract_digest=dir_mme.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.UNKNOWN,
        candidate_name="clay_4x",
        baseline_name="hgbc_7",
        metric_name="mean_incident_auroc",
        metric_units="auroc",
        required_checks={"g1": CheckStatus.PASS},
        oriented_effect=0.0068,
        ci_low=0.0007,
        ci_high=0.0129,
        primary_rule="directional",
        decision_threshold=0.0,  # producer bug! contract requires 0.01
        n_independent_units=38,
        min_independent_units=5,
    )
    assert bad_claim.state == ClaimState.SUPERIOR
    bad_bundle = create_firebundle(
        tmp_path / "mme_mismatch.firebundle",
        contract=dir_mme,
        run_id="run-mme-bug",
        comparison_id="E1.retro.n38.clay4x_vs_hgbc7",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 38},
        metrics={"minimum_meaningful_effect": 0.01},
        checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
        claims_doc=build_claims_document(
            run_id="run-mme-bug",
            study_id="E1",
            contract_digest=dir_mme.sha256(),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            claims=[bad_claim],
        ),
    )
    ver_bad = verify_firebundle(bad_bundle)
    assert ver_bad.ok is False
    assert ver_bad.integrity_status == "INTACT"
    assert ver_bad.recomputation_status == "DIVERGED"
    assert any("decision_threshold" in err for err in ver_bad.errors)
    assert any("state diverged" in err for err in ver_bad.errors)


def test_l2_replay_requires_metric_inputs_and_catches_rank_perturbation(tmp_path: Path) -> None:
    """Finding 7: archived-predictions replay must recompute AUROC from truth+candidate+comparator, not self-compare."""
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    base_contract = EvaluationContract.model_validate(meta["contract"])
    l2_contract = base_contract.model_copy(
        update={
            "study_id": "E1",
            "population": base_contract.population.model_copy(
                update={
                    "ordered_unit_ids": ("u1", "u2", "u3", "u4"),
                    "unit_id_digest": None,
                }
            ),
            "decision": base_contract.decision.model_copy(
                update={
                    "comparator_id": "base",
                    "candidate_id": "cand",
                }
            ),
            "inference": base_contract.inference.model_copy(
                update={
                    "metric_version": "binary_auroc",
                    "units": "auroc",
                    "direction": MetricDirection.HIGHER_IS_BETTER,
                    "test_family": "directional",
                    "minimum_independent_units": 5,
                }
            ),
            "validity": base_contract.validity.model_copy(
                update={
                    "required_checks": ("g1",),
                    "required_evidence_level": EvidenceLevel.L2_METRIC_REPLAY,
                }
            ),
            "candidate_features": {"candidate_id": "cand"},
        }
    )
    l2_contract = EvaluationContract.model_validate(l2_contract.model_dump())

    # 1. Incomplete aligned_rows.csv (unit_id, score, decision only) -> MUST withhold L2!
    weak_rows = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "score": [0.15, 0.42, 0.78, 0.91],
            "decision": ["auto_clear", "review", "auto_flag", "auto_flag"],
        }
    )
    weak_claim = build_claim_record(
        claim_id="e1.weak_l2",
        run_id="run-weak-l2",
        study_id="E1",
        contract_digest=l2_contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=l2_contract.time_and_geography.availability_mode,
        candidate_name="cand",
        baseline_name="base",
        metric_name="paired_auroc",
        metric_units="auroc",
        required_checks={"g1": CheckStatus.PASS},
        oriented_effect=0.25,
        ci_low=0.05,
        ci_high=0.45,
        n_independent_units=10,
        **decision_kwargs_from_contract(l2_contract),
    )
    weak_bundle = create_firebundle(
        tmp_path / "weak_l2.firebundle",
        contract=l2_contract,
        run_id="run-weak-l2",
        comparison_id="E1.weak",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 4},
        metrics={"auroc_diff": 0.25},
        checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
        claims_doc=build_claims_document(
            run_id="run-weak-l2",
            study_id="E1",
            contract_digest=l2_contract.sha256(),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            claims=[weak_claim],
        ),
        aligned_rows=weak_rows,
    )
    weak_receipt = replay_firebundle(
        weak_bundle,
        mode="archived-predictions",
        offline=True,
        receipt_out=tmp_path / "weak_receipt.json",
    )
    assert weak_receipt.matched is False
    assert weak_receipt.achieved_evidence_level == EvidenceLevel.L1_INTEGRITY
    assert any("withholding L2_METRIC_REPLAY" in d for d in weak_receipt.divergences)

    # 2. Genuine row-level AUROC inputs: candidate AUROC = 1.0, baseline AUROC = 0.75 -> diff = +0.25!
    good_rows = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "y_true": [0, 0, 1, 1],
            "candidate_score": [0.10, 0.20, 0.80, 0.90],
            "baseline_score": [0.10, 0.60, 0.50, 0.90],
        }
    )
    good_bundle = create_firebundle(
        tmp_path / "good_l2.firebundle",
        contract=l2_contract,
        run_id="run-weak-l2",
        comparison_id="E1.good",
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={"n": 4},
        metrics={"candidate_auroc": 1.0, "baseline_auroc": 0.75, "auroc_diff": 0.25},
        checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
        claims_doc=build_claims_document(
            run_id="run-weak-l2",
            study_id="E1",
            contract_digest=l2_contract.sha256(),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            claims=[weak_claim],
        ),
        aligned_rows=good_rows,
    )
    good_receipt = replay_firebundle(
        good_bundle,
        mode="archived-predictions",
        offline=True,
        receipt_out=tmp_path / "good_receipt.json",
    )
    assert good_receipt.matched is True
    assert good_receipt.achieved_evidence_level == EvidenceLevel.L2_METRIC_REPLAY

    # 3. Rank-changing perturbation on candidate_score (CSV stays valid & manifest updated!) -> MUST FAIL parity!
    perturbed_rows = good_rows.copy()
    perturbed_rows["candidate_score"] = [0.95, 0.85, 0.20, 0.10]  # inverted ranking -> AUROC=0.0!
    perturbed_bundle = _rewrite_zip_member(
        good_bundle,
        tmp_path / "perturbed_l2.firebundle",
        "aligned_rows.csv",
        perturbed_rows.to_csv(index=False).encode("utf-8"),
        update_manifest=True,
    )
    ver_pert = verify_firebundle(perturbed_bundle)
    assert ver_pert.integrity_status == "INTACT"
    assert ver_pert.ok is False
    assert ver_pert.recomputation_status == "DIVERGED"

    pert_receipt = replay_firebundle(
        perturbed_bundle,
        mode="archived-predictions",
        offline=True,
        receipt_out=tmp_path / "pert_receipt.json",
    )
    assert pert_receipt.matched is False
    assert pert_receipt.achieved_evidence_level == EvidenceLevel.L1_INTEGRITY
    assert any("AUROC" in d for d in pert_receipt.divergences)


def test_markdown_tables_escape_pipes_and_preserve_exact_column_counts() -> None:
    """Finding 4: literal '|' in Markdown cells must be escaped so every table row preserves column count."""
    import re

    from honua_fire.reports import SuiteArmRow, SuiteErrorRow, SuiteExceptionRow, SuiteSummaryReport

    rep = SuiteSummaryReport(
        suite="california",
        generated_utc="2026-12-14T00:00:00+00:00",
        inventory_digest="a" * 64,
        inventory_study_count=1,
        planned_arm_count=2,
        evaluated_arm_count=2,
        missing_arm_count=0,
        corrupt_or_inconsistent_count=1,
        has_corrupt_or_inconsistent_bundles=True,
        scientific_rows=(
            SuiteArmRow(
                study_id="E1",
                comparison_id="E1.l2",
                protocol="proto",
                cutoff="retro",
                model_variant="cand",
                comparator="base",
                inventory_ceiling="L2_METRIC_REPLAY",
                outcome_status="EVALUATED",
                integrity_status="INTACT",
                recomputation_status="MATCHED",
                claim_id="c1",
                claim_state="INCONCLUSIVE",
                contract_digest="b" * 64,
                achieved_evidence_level="L2_METRIC_REPLAY",
                run_id="r1",
                bundle_name="e1.firebundle",
            ),
            SuiteArmRow(
                study_id="E2",
                comparison_id="E2.l1",
                protocol="proto",
                cutoff="fwd",
                model_variant="cand",
                comparator="base",
                inventory_ceiling="L1_INTEGRITY",
                outcome_status="EVALUATED",
                integrity_status="INTACT",
                recomputation_status="SUMMARY_DIGEST_ONLY",
                claim_id="c2",
                claim_state="INSUFFICIENT_EVIDENCE",
                contract_digest="c" * 64,
                achieved_evidence_level="L1_INTEGRITY",
                run_id="r2",
                bundle_name="e2.firebundle",
            ),
        ),
        exception_rows=(
            SuiteExceptionRow(
                study_id="E2",
                comparison_id="E2.l1",
                exception_kind="L1_SUMMARY_ONLY",
                achieved_evidence_level="L1_INTEGRITY",
                inventory_ceiling="L1_INTEGRITY",
                claim_state="INSUFFICIENT_EVIDENCE",
                reason="L1 summary | no aligned rows",
            ),
        ),
        challenge_rows=(),
        error_rows=(
            SuiteErrorRow(
                bundle_name="bad.firebundle",
                error_type="STALE_BUNDLE",
                reason="digest mismatch | expected vs actual",
            ),
        ),
        discrepancies=(
            DiscrepancyRecord(
                discrepancy_id="e1-hist-parity",
                claim_id="c1",
                historical_reference="diff +0.0068 [+0.0004, +0.0132]",
                recomputed_value="diff +0.0068 [+0.0007, +0.0129] (|d_mean|=0.0000, |d_ci_lo|=0.0003, |d_ci_hi|=0.0003)",
                first_divergent_stage="paired_cluster_bootstrap_ci",
                status="open",
                notes="unexplained",
            ),
        ),
        what_this_does_not_show=("Exploratory only.",),
    )
    md = rep.to_markdown()
    assert "INTACT / VERIFIER L1 DIGEST & CLAIM-RULE ONLY (no aligned rows)" in md
    assert "INTACT / VERIFIER L2 ALIGNED METRIC/CI MATCHED" in md

    # Verify EVERY rendered Markdown table has exact consistent column count across header, separator & data rows.
    lines = md.splitlines()
    idx = 0
    table_count = 0
    while idx < len(lines):
        if lines[idx].startswith("| "):
            table_count += 1
            header_cols = len(re.split(r"(?<!\\)\|", lines[idx].strip().strip("|")))
            idx += 1
            while idx < len(lines) and lines[idx].startswith("|"):
                row_cols = len(re.split(r"(?<!\\)\|", lines[idx].strip().strip("|")))
                assert row_cols == header_cols, f"Table row column mismatch ({row_cols} != {header_cols}): {lines[idx]}"
                idx += 1
        else:
            idx += 1
    assert table_count == 4


def test_astra_recheck_findings_1_3_4_6_12_unified_verification(tmp_path: Path) -> None:
    """Regress Astra Re-Check Findings 1, 3, 4, 6 (bundles), and 12 across verify/replay/compare/honua_gp."""
    from honua_fire.claims import format_ci_label
    from honua_fire.interfaces.honua_gp import run_core_compare, run_core_replay, run_core_verify

    # Finding 3: Dynamic CI label derives percentage from alpha (never hardcoding 95% CI).
    assert format_ci_label(0.05) == "95% CI"
    assert format_ci_label(0.20) == "80% CI"
    assert format_ci_label(0.10) == "90% CI"

    # Build a clean paired-cluster bundle for regression probes.
    meta = read_firebundle_metadata(DEMO_BUNDLE)
    base_contract = EvaluationContract.model_validate(meta["contract"])
    clusters = [f"fire_{i}" for i in range(6)]
    cand = [0.85, 0.84, 0.86, 0.83, 0.87, 0.85]
    base = [0.845, 0.835, 0.855, 0.825, 0.865, 0.845]
    contract = EvaluationContract.model_validate(
        {
            **base_contract.model_dump(mode="json"),
            "study_id": "E1",
            "population": {
                **base_contract.population.model_dump(mode="json"),
                "ordered_unit_ids": clusters,
                "unit_id_digest": None,
            },
            "decision": {
                **base_contract.decision.model_dump(mode="json"),
                "comparator_id": "hgbc_boa_7band",
                "candidate_id": "clay_4x_plus_spectral",
                "comparator_aliases": ["hgbc_alias"],
                "minimum_meaningful_effect": 0.01,
            },
            "inference": {
                **base_contract.inference.model_dump(mode="json"),
                "metric_version": "mean_incident_auroc",
                "units": "auroc",
                "direction": "higher_is_better",
                "aggregation": "equal_incident_mean",
                "alpha": 0.05,
                "n_bootstrap": 400,
                "seed": 42,
                "minimum_independent_units": 5,
            },
            "validity": {
                **base_contract.validity.model_dump(mode="json"),
                "required_checks": ["g1"],
                "required_evidence_level": "L2_METRIC_REPLAY",
            },
            "candidate_features": {"candidate_id": "clay_4x_plus_spectral"},
        }
    )
    # Alpha, n_bootstrap, seed, and candidate_id MUST affect contract.sha256().
    c_alpha20 = contract.model_copy(update={"inference": contract.inference.model_copy(update={"alpha": 0.20})})
    c_nboot = contract.model_copy(update={"inference": contract.inference.model_copy(update={"n_bootstrap": 2000})})
    c_seed = contract.model_copy(update={"inference": contract.inference.model_copy(update={"seed": 123})})
    assert len({contract.sha256(), c_alpha20.sha256(), c_nboot.sha256(), c_seed.sha256()}) == 4

    pb = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand,
        baseline_values=base,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        alpha=0.05,
        n_bootstrap=400,
        seed=42,
    )
    aligned = pd.DataFrame(
        {"unit_id": clusters, "cluster_id": clusters, "candidate_value": cand, "baseline_value": base}
    )

    def _emit(
        name: str,
        *,
        claim_kw: dict[str, object] | None = None,
        metrics_override: dict[str, object] | None = None,
        rows: pd.DataFrame | None = aligned,
        evidence_level: EvidenceLevel = EvidenceLevel.L2_METRIC_REPLAY,
        use_contract: EvaluationContract = contract,
    ) -> Path:
        ckw: dict[str, object] = {
            "claim_id": "e1.recheck",
            "run_id": name,
            "study_id": "E1",
            "contract_digest": use_contract.sha256(),
            "evidence_level": evidence_level,
            "study_status": StudyStatus.EXPLORATORY,
            "availability_mode": use_contract.time_and_geography.availability_mode,
            "candidate_name": "clay_4x_plus_spectral",
            "baseline_name": "hgbc_boa_7band",
            "metric_name": "mean_incident_auroc",
            "metric_units": "auroc",
            "metric_direction": use_contract.inference.direction,
            "alpha": use_contract.inference.alpha,
            "required_checks": {"g1": CheckStatus.PASS},
            "oriented_effect": pb.oriented_effect,
            "ci_low": pb.oriented_ci_low,
            "ci_high": pb.oriented_ci_high,
            "n_independent_units": len(clusters),
            **decision_kwargs_from_contract(use_contract),
        }
        if claim_kw:
            ckw.update(claim_kw)
        cl = build_claim_record(**ckw)  # type: ignore[arg-type]
        return create_firebundle(
            tmp_path / f"{name}.firebundle",
            contract=use_contract,
            run_id=name,
            comparison_id="E1.recheck",
            adapter_id="tabular_archived_predictions_l2",
            adapter_stages=("score", "decide"),
            omitted_stages=("fit", "calibrate", "predict"),
            evidence_level=evidence_level,
            folds={"n": len(clusters)},
            metrics=(
                {"paired_bootstrap": pb.model_dump(mode="json")}
                if metrics_override is None
                else metrics_override
            ),
            checks=[CheckResult(check_id="g1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)],
            claims_doc=build_claims_document(
                run_id=name,
                study_id="E1",
                contract_digest=use_contract.sha256(),
                evidence_level=evidence_level,
                claims=[cl],
            ),
            aligned_rows=rows,
            seeds={"bootstrap": use_contract.inference.seed},
        )

    # Finding 1a: Threshold regression (0.0 vs 0.01) -> verify, replay, honua_gp ALL reject!
    mme_bad = _emit("mme_bad", claim_kw={"decision_threshold": 0.0})
    ver_mme = verify_firebundle(mme_bad)
    rep_mme = replay_firebundle(mme_bad, mode="archived-predictions", receipt_out=tmp_path / "mme_rec.json")
    gp_ver = run_core_verify(bundle_path=mme_bad)
    gp_rep = run_core_replay(bundle_path=mme_bad, mode="archived-predictions", receipt_out=tmp_path / "gp_rec.json")
    assert ver_mme.ok is False and ver_mme.recomputation_status == "DIVERGED"
    assert rep_mme.matched is False and rep_mme.verification_ok is False and rep_mme.recomputation_status == "DIVERGED"
    assert rep_mme.achieved_evidence_level == EvidenceLevel.L1_INTEGRITY
    assert gp_ver["ok"] is False and gp_ver["claim_state"] == "INVALID_EVALUATION"
    assert gp_rep["ok"] is False and gp_rep["claim_state"] == "INVALID_EVALUATION" and gp_rep["status"] == "diverged"
    assert gp_rep["claim_text"].startswith("INVALID_EVALUATION:")
    assert "lies wholly above" not in gp_rep["claim_text"]

    # Finding 1b: Missing rows, renamed column, or omitted paired_bootstrap on L2 -> FAIL!
    for bad_path in (
        _emit("no_rows", rows=None),
        _emit("renamed_col", rows=aligned.rename(columns={"candidate_value": "candidate_auc"})),
        _emit("no_pb", metrics_override={}),
    ):
        v = verify_firebundle(bad_path)
        assert v.ok is False and v.recomputation_status == "DIVERGED", f"{bad_path.name} should fail"

    # Finding 3: Producer alpha=0.20 or seed=123 under 0.05/42 contract -> FAIL!
    pb_80 = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand,
        baseline_values=base,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        alpha=0.20,
        n_bootstrap=400,
        seed=42,
    )
    b_alpha = _emit(
        "alpha80",
        claim_kw={"ci_low": pb_80.oriented_ci_low, "ci_high": pb_80.oriented_ci_high, "alpha": 0.20},
        metrics_override={"paired_bootstrap": pb_80.model_dump(mode="json")},
    )
    assert "80% CI" in read_firebundle_metadata(b_alpha)["claims"]["claims"][0]["allowed_wording"]
    v_alpha = verify_firebundle(b_alpha)
    assert v_alpha.ok is False and any("alpha" in e for e in v_alpha.errors)

    pb_seed = paired_cluster_bootstrap_equal(
        cluster_ids=clusters,
        candidate_values=cand,
        baseline_values=base,
        metric_name="mean_incident_auroc",
        units="auroc",
        higher_is_better=True,
        alpha=0.05,
        n_bootstrap=400,
        seed=123,
    )
    b_seed = _emit(
        "seed123",
        claim_kw={"ci_low": pb_seed.oriented_ci_low, "ci_high": pb_seed.oriented_ci_high},
        metrics_override={"paired_bootstrap": pb_seed.model_dump(mode="json")},
    )
    v_seed = verify_firebundle(b_seed)
    assert v_seed.ok is False and any("seed" in e for e in v_seed.errors)

    # Finding 4: Swapped candidate/comparator labels & replaced unit_ids -> FAIL; alias -> PASS!
    b_swap = _emit(
        "label_swap",
        claim_kw={"candidate_name": "hgbc_boa_7band", "baseline_name": "clay_4x_plus_spectral"},
    )
    assert verify_firebundle(b_swap).ok is False
    b_units = _emit("other_units", rows=aligned.assign(unit_id=[f"other_{i}" for i in range(6)]))
    assert verify_firebundle(b_units).ok is False
    b_alias = _emit("alias_ok", claim_kw={"baseline_name": "hgbc_alias"})
    assert verify_firebundle(b_alias).ok is True

    # Finding 6 (bundles side): Clustered row-level AUROC requires cluster_id and catches 999 units & tampered CI!
    rows_list = []
    for ci in range(6):
        cid = f"ev_{ci}"
        for j in range(10):
            y = 1 if j >= 5 else 0
            c_score = 0.85 + 0.01 * j if y == 1 else 0.15 + 0.01 * j
            b_score = 0.70 + 0.01 * j if y == 1 else (0.75 if j == 4 and ci % 2 == 0 else 0.25 + 0.01 * j)
            rows_list.append(
                {
                    "unit_id": f"{cid}_r{j}",
                    "cluster_id": cid,
                    "y_true": y,
                    "candidate_score": c_score,
                    "baseline_score": b_score,
                }
            )
    ev_df = pd.DataFrame(rows_list)
    from honua_fire.checks.placebos import _binary_auroc

    c_aucs, b_aucs, ev_ids = [], [], sorted(ev_df["cluster_id"].unique().tolist())
    for cid in ev_ids:
        sub = ev_df[ev_df["cluster_id"] == cid]
        c_aucs.append(float(_binary_auroc(sub["y_true"].to_numpy(), sub["candidate_score"].to_numpy()) or 0.0))
        b_aucs.append(float(_binary_auroc(sub["y_true"].to_numpy(), sub["baseline_score"].to_numpy()) or 0.0))
    ev_pb = paired_cluster_bootstrap_equal(
        cluster_ids=ev_ids,
        candidate_values=c_aucs,
        baseline_values=b_aucs,
        metric_name="paired_auroc",
        units="auroc",
        higher_is_better=True,
        alpha=0.05,
        n_bootstrap=400,
        seed=42,
    )
    ev_contract = EvaluationContract.model_validate(
        {
            **contract.model_dump(mode="json"),
            "population": {
                **contract.population.model_dump(mode="json"),
                "ordered_unit_ids": ev_df["unit_id"].tolist(),
                "unit_id_digest": None,
            },
            "decision": {**contract.decision.model_dump(mode="json"), "minimum_meaningful_effect": 0.0},
            "inference": {
                **contract.inference.model_dump(mode="json"),
                "aggregation": "paired_fire_mean",
                "interval_method": "paired_cluster_bootstrap",
            },
        }
    )
    ev_ok = _emit(
        "ev_ok",
        use_contract=ev_contract,
        rows=ev_df,
        metrics_override={"paired_bootstrap": ev_pb.model_dump(mode="json"), "auroc_diff": ev_pb.native_diff},
        claim_kw={
            "oriented_effect": ev_pb.oriented_effect,
            "ci_low": ev_pb.oriented_ci_low,
            "ci_high": ev_pb.oriented_ci_high,
            "n_independent_units": 6,
        },
    )
    assert verify_firebundle(ev_ok).ok is True
    # Missing cluster_id, fake 999 units, or tampered CI MUST all FAIL!
    ev_no_cid = _emit(
        "ev_no_cid",
        use_contract=ev_contract,
        rows=ev_df.drop(columns=["cluster_id"]),
        metrics_override={"auroc_diff": ev_pb.native_diff},
        claim_kw={
            "oriented_effect": ev_pb.oriented_effect,
            "ci_low": ev_pb.oriented_ci_low,
            "ci_high": ev_pb.oriented_ci_high,
            "n_independent_units": 6,
        },
    )
    assert verify_firebundle(ev_no_cid).ok is False
    ev_999 = _emit(
        "ev_999",
        use_contract=ev_contract,
        rows=ev_df,
        metrics_override={"paired_bootstrap": ev_pb.model_dump(mode="json"), "auroc_diff": ev_pb.native_diff},
        claim_kw={
            "oriented_effect": ev_pb.oriented_effect,
            "ci_low": ev_pb.oriented_ci_low,
            "ci_high": ev_pb.oriented_ci_high,
            "n_independent_units": 999,
        },
    )
    assert verify_firebundle(ev_999).ok is False
    ev_tamper_ci = _emit(
        "ev_tamper_ci",
        use_contract=ev_contract,
        rows=ev_df,
        metrics_override={"auroc_diff": ev_pb.native_diff},
        claim_kw={
            "oriented_effect": ev_pb.oriented_effect,
            "ci_low": 0.99,
            "ci_high": 0.999,
            "n_independent_units": 6,
        },
    )
    assert verify_firebundle(ev_tamper_ci).ok is False

    # Finding 12: compare_firebundles NEVER defaults unit_ids_aligned=True when rows are missing!
    l1_contract = contract.model_copy(
        update={"validity": contract.validity.model_copy(update={"required_evidence_level": EvidenceLevel.L1_INTEGRITY})}
    )
    l1_a = _emit("l1_a", use_contract=l1_contract, rows=None, metrics_override={}, evidence_level=EvidenceLevel.L1_INTEGRITY)
    l1_b = _emit("l1_b", use_contract=l1_contract, rows=None, metrics_override={}, evidence_level=EvidenceLevel.L1_INTEGRITY)
    cmp_no_rows = compare_firebundles(l1_a, l1_b)
    assert cmp_no_rows.protocol_compatible is True
    assert cmp_no_rows.unit_ids_aligned is False
    assert cmp_no_rows.verified_paired_comparison is False
    assert cmp_no_rows.comparable is False
    gp_cmp = run_core_compare(left_bundle_path=l1_a, right_bundle_path=l1_b)
    assert gp_cmp["ok"] is False
    assert gp_cmp["protocol_compatible"] is True
    assert gp_cmp["verified_paired_comparison"] is False
    assert gp_cmp["comparable"] is False
    assert gp_cmp["claim_state"] == "INSUFFICIENT_EVIDENCE"


