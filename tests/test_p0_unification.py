"""Phase 0 Wave 1 unification tests: exact bootstrap, unified verify, auto-exposure, NIM governance."""

from __future__ import annotations

import hashlib
import json
import socket
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from honua_fire.bundles import (
    BundleVerificationResult,
    build_triage_mini_demo_bundle,
    verify_any_bundle,
)
from honua_fire.cli import ExitCode
from honua_fire.cli import main as cli_main
from honua_fire.contracts import ClaimState, EvidenceLevel
from honua_fire.discovery.delayed_report import (
    DelayedReportVerificationResult,
    InteractionDecisionRule,
    build_delayed_report_demo_inputs,
    package_delayed_report_bundle,
)
from honua_fire.discovery.exposure import (
    DatasetExposureLedger,
    ExposureRecord,
    record_bundle_exposure_if_configured,
)
from honua_fire.discovery.feasibility import (
    evaluate_oracle_ceiling,
    exact_multinomial_bootstrap_bounds,
)
from honua_fire.discovery.native_replay import (
    NativeReplayVerification,
    run_and_package_native_experiment,
)
from honua_fire.discovery.within_fire_adaptive import (
    build_within_fire_mixed_regime_inputs,
    default_within_fire_adaptive_spec,
)
from honua_fire.governance import (
    LicenseViolationError,
    ModelWeightLicenseRecord,
    audit_model_weight_licenses,
)
from honua_fire.ledger import EvaluationLedger, LedgerEntry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_BUNDLE = REPO_ROOT / "demos" / "triage_mini.firebundle"
REPO_INVENTORY = REPO_ROOT / "runs" / "inventory.json"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_net(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected network call during offline Phase 0 test!")

    monkeypatch.setattr(socket, "create_connection", _no_net)


def _tamper_discovery_zip(
    src_zip: Path,
    dst_zip: Path,
    member_name: str,
    new_bytes: bytes,
    *,
    rehash_manifest: bool = False,
) -> Path:
    with zipfile.ZipFile(src_zip, "r") as zin:
        members = {name: zin.read(name) for name in zin.namelist()}
    members[member_name] = new_bytes
    if rehash_manifest and "manifest.json" in members:
        manifest = json.loads(members["manifest.json"].decode("utf-8"))
        if isinstance(manifest.get("files"), dict):
            manifest["files"][member_name] = hashlib.sha256(new_bytes).hexdigest()
            members["manifest.json"] = json.dumps(manifest, sort_keys=True).encode("utf-8")
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(members):
            zout.writestr(name, members[name])
    return dst_zip


# ---------------------------------------------------------------------------
# 1. Exact multinomial bootstrap auto-scale & precision edge cases
# ---------------------------------------------------------------------------


def test_exact_bootstrap_auto_scale_and_error_guards() -> None:
    # Exact tie-split diffs [0, 1/3, 1/2, 2/3] = [0, 2, 3, 4] / 6 (n=4, 256 resamples):
    # P(sum<=2)=5/256 < 0.025 <= P(sum<=3)=9/256 -> lo = 3/24 = 0.125;
    # P(sum<=13)=241/256 < 0.975 <= P(sum<=14)=251/256 -> hi = 14/24 = 7/12.
    lo, hi = exact_multinomial_bootstrap_bounds([0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0], alpha=0.05, scale=None)
    assert lo == pytest.approx(3.0 / 24.0, abs=1e-12)
    assert hi == pytest.approx(14.0 / 24.0, abs=1e-12)

    # Explicit scale=1 still raises on fractional values.
    with pytest.raises(ValueError, match="representable at 1/1"):
        exact_multinomial_bootstrap_bounds([0.0, 1.0 / 3.0, 0.5], scale=1)

    # Non-representable irrational value fails closed when scale=None.
    with pytest.raises(ValueError, match="exact rational scale"):
        exact_multinomial_bootstrap_bounds([0.0, 3.141592653589793], scale=None)

    # evaluate_oracle_ceiling with exact_scale=None succeeds on fractional tie-split menus.
    table = pd.DataFrame(
        {
            "arm_a": [1.0, 2.0 / 3.0, 1.0 / 6.0, 0.5, 1.0],
            "arm_b": [1.5, 1.0, 0.5, 0.5, 2.0],
        },
        index=[f"INC_{i}" for i in range(5)],
    )
    res = evaluate_oracle_ceiling(
        table,
        horizon="day+3",
        menu_arms=("arm_a", "arm_b"),
        fixed_baseline_arm="arm_a",
        required_lower_bound=0.05,
        compute_exact_bootstrap=True,
        exact_scale=None,
    )
    assert res.exact_bootstrap_ci_low is not None
    assert res.exact_bootstrap_ci_high is not None
    assert res.exact_bootstrap_ci_low <= res.exact_bootstrap_ci_high


# ---------------------------------------------------------------------------
# 2. Unified bundle verification dispatch (bundles.py + cli.py)
# ---------------------------------------------------------------------------


def test_verify_any_bundle_dispatches_firebundle_delayed_and_native(tmp_path: Path) -> None:
    # 1. Standard .firebundle v1
    fb_res = verify_any_bundle(DEMO_BUNDLE)
    assert isinstance(fb_res, BundleVerificationResult)
    assert fb_res.ok is True
    assert fb_res.integrity_status == "INTACT"

    # 2. Delayed-report discovery bundle
    delayed_inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6)
    delayed_rule = InteractionDecisionRule(
        study_id="discovery.delayed_verify_test.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=300,
    )
    delayed_zip, _ = package_delayed_report_bundle(
        delayed_inputs, delayed_rule, tmp_path / "delayed.zip"
    )
    d_res = verify_any_bundle(delayed_zip, fresh_process=False)
    assert isinstance(d_res, DelayedReportVerificationResult)
    assert d_res.ok is True
    assert d_res.manifest_intact is True
    assert d_res.fresh_process_replayed is False

    # 3. Native discovery bundle (also verify fresh_process=True via CLI)
    native_inputs = build_within_fire_mixed_regime_inputs(n_blocks_per_panel=6)
    native_spec = default_within_fire_adaptive_spec(n_bootstrap=300)
    native_zip, _, _ = run_and_package_native_experiment(
        native_spec, native_inputs, tmp_path / "native.zip"
    )
    n_res = verify_any_bundle(native_zip, fresh_process=False)
    assert isinstance(n_res, NativeReplayVerification)
    assert n_res.ok is True
    assert n_res.manifest_intact is True
    assert n_res.source_pin_matched is True

    # CLI `honua-fire verify` works across all three bundle types + --fresh-process.
    runner = CliRunner()
    r_fb = runner.invoke(cli_main, ["verify", str(DEMO_BUNDLE), "--json"])
    assert r_fb.exit_code == int(ExitCode.OK), r_fb.output
    assert json.loads(r_fb.output)["integrity_status"] == "INTACT"

    r_del = runner.invoke(cli_main, ["verify", str(delayed_zip), "--fresh-process", "--json"])
    assert r_del.exit_code == int(ExitCode.OK), r_del.output
    del_payload = json.loads(r_del.output)
    assert del_payload["ok"] is True
    assert del_payload["fresh_process_replayed"] is True

    r_nat = runner.invoke(cli_main, ["verify", str(native_zip), "--fresh-process", "--json"])
    assert r_nat.exit_code == int(ExitCode.OK), r_nat.output
    nat_payload = json.loads(r_nat.output)
    assert nat_payload["ok"] is True
    assert nat_payload["fresh_process_replayed"] is True


def test_verify_cli_exit_codes_for_tampered_and_forged_discovery_bundles(tmp_path: Path) -> None:
    delayed_inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6)
    delayed_rule = InteractionDecisionRule(
        study_id="discovery.tamper_test.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=300,
    )
    delayed_zip, _ = package_delayed_report_bundle(
        delayed_inputs, delayed_rule, tmp_path / "delayed.zip"
    )
    with zipfile.ZipFile(delayed_zip, "r") as zf:
        actions_text = zf.read("actions.csv").decode("utf-8")
    mutated_actions = (actions_text + "\n").encode("utf-8")

    # 1. Tamper without updating manifest -> INTEGRITY_FAILURE (exit 4)
    tampered = _tamper_discovery_zip(
        delayed_zip, tmp_path / "delayed_tampered.zip", "actions.csv", mutated_actions, rehash_manifest=False
    )
    runner = CliRunner()
    r_tamp = runner.invoke(cli_main, ["verify", str(tampered), "--json"])
    assert r_tamp.exit_code == int(ExitCode.INTEGRITY_FAILURE), r_tamp.output
    assert json.loads(r_tamp.output)["manifest_intact"] is False

    # 2. Rehash manifest after modifying actions -> REPLAY_DIVERGENCE (exit 5)
    lines = actions_text.splitlines()
    forged_lines = [lines[0], *lines[2:]]
    forged_bytes = ("\n".join(forged_lines) + "\n").encode("utf-8")
    forged = _tamper_discovery_zip(
        delayed_zip, tmp_path / "delayed_forged.zip", "actions.csv", forged_bytes, rehash_manifest=True
    )
    r_forg = runner.invoke(cli_main, ["verify", str(forged), "--json"])
    assert r_forg.exit_code == int(ExitCode.REPLAY_DIVERGENCE), r_forg.output
    forged_payload = json.loads(r_forg.output)
    assert forged_payload["manifest_intact"] is True
    assert forged_payload["ok"] is False


# ---------------------------------------------------------------------------
# 3. Auto-exposure logging bridge (exposure.py + ledger.py + CLI)
# ---------------------------------------------------------------------------


def test_record_bundle_exposure_if_configured_and_git_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HONUA_FIRE_EXPOSURE_LEDGER_PATH", raising=False)

    # Unconfigured -> does nothing and creates no files.
    out_none = record_bundle_exposure_if_configured(DEMO_BUNDLE)
    assert out_none == []

    # Rejects paths inside a Git worktree.
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / ".git").mkdir(parents=True)
    (fake_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside Git"):
        record_bundle_exposure_if_configured(
            DEMO_BUNDLE, exposure_ledger_path=fake_repo / "exposure.jsonl"
        )

    # Explicit path records .firebundle incidents into hash-chained ledger.
    exp_path = tmp_path / "exposure_explicit.jsonl"
    recs = record_bundle_exposure_if_configured(
        DEMO_BUNDLE, role="evaluate_dev", exposure_ledger_path=exp_path
    )
    assert len(recs) >= 1
    assert all(r.record_sha256 is not None for r in recs)
    assert len(DatasetExposureLedger(exp_path).read_records()) == len(recs)

    # Environment variable HONUA_FIRE_EXPOSURE_LEDGER_PATH also triggers logging.
    env_exp_path = tmp_path / "exposure_env.jsonl"
    monkeypatch.setenv("HONUA_FIRE_EXPOSURE_LEDGER_PATH", str(env_exp_path))
    env_recs = record_bundle_exposure_if_configured(DEMO_BUNDLE, role="diagnose")
    assert len(env_recs) == len(recs)
    assert all(r.role == "diagnose" for r in env_recs)
    assert env_exp_path.is_file()


def test_evaluation_ledger_record_evaluation_and_exposure_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HONUA_FIRE_EXPOSURE_LEDGER_PATH", raising=False)
    eval_ledger = EvaluationLedger(tmp_path / "eval.jsonl")
    exp_path = tmp_path / "exp.jsonl"
    demo_copy = build_triage_mini_demo_bundle(tmp_path / "mini.firebundle", faulty=False)

    entry = LedgerEntry(
        run_id="run-linked-1",
        study_id="E5",
        contract_digest="a" * 64,
        candidate_id="clean_nested_lofo",
        comparator_id="clean_nested_lofo_control",
        status="success",
        claim_state=ClaimState.INCONCLUSIVE,
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        notes="linked test",
    )

    # Git worktree exposure ledger fails closed BEFORE writing to evaluation ledger.
    fake_repo = tmp_path / "repo_guard"
    (fake_repo / ".git").mkdir(parents=True)
    (fake_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside Git"):
        eval_ledger.record_evaluation_and_exposure(
            entry, bundle_path=demo_copy, exposure_ledger_path=fake_repo / "bad.jsonl"
        )
    assert eval_ledger.read_entries() == []

    # Valid external exposure ledger writes both evaluation entry and hash-chained exposures.
    extra_rec = ExposureRecord(
        study_id="E5",
        contract_digest="a" * 64,
        run_id="run-linked-1",
        incident_id="EXTRA_MANUAL_INCIDENT",
        role="evaluate_dev",
    )
    recorded_entry, recorded_exposures = eval_ledger.record_evaluation_and_exposure(
        entry,
        bundle_path=demo_copy,
        exposure_records=[extra_rec],
        exposure_ledger_path=exp_path,
    )
    assert recorded_entry.run_id == "run-linked-1"
    assert len(eval_ledger.read_entries()) == 1
    assert len(recorded_exposures) >= 2
    ids = {r.incident_id for r in DatasetExposureLedger(exp_path).read_records()}
    assert "EXTRA_MANUAL_INCIDENT" in ids
    assert "SYN_MOSQUITO" in ids


def test_cli_exposure_ledger_option_on_discovery_adaptive_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HONUA_FIRE_EXPOSURE_LEDGER_PATH", raising=False)
    monkeypatch.delenv("FIRE_ARCHIVE", raising=False)
    runner = CliRunner()

    # 1. discovery-study --exposure-ledger
    exp_disc = tmp_path / "exp_disc.jsonl"
    r_disc = runner.invoke(
        cli_main,
        [
            "discovery-study",
            "--out",
            str(tmp_path / "disc.zip"),
            "--n-blocks",
            "6",
            "--in-process",
            "--exposure-ledger",
            str(exp_disc),
            "--json",
        ],
    )
    assert r_disc.exit_code == int(ExitCode.OK), r_disc.output
    disc_payload = json.loads(r_disc.output)
    assert disc_payload["exposure_records_written"] > 0
    assert len(DatasetExposureLedger(exp_disc).read_records()) == disc_payload["exposure_records_written"]

    # 2. adaptive-study --exposure-ledger
    exp_ad = tmp_path / "exp_ad.jsonl"
    r_ad = runner.invoke(
        cli_main,
        [
            "adaptive-study",
            "--out",
            str(tmp_path / "ad.zip"),
            "--n-blocks",
            "6",
            "--in-process",
            "--exposure-ledger",
            str(exp_ad),
            "--json",
        ],
    )
    assert r_ad.exit_code == int(ExitCode.OK), r_ad.output
    ad_payload = json.loads(r_ad.output)
    assert ad_payload["exposure_records_written"] > 0
    assert len(DatasetExposureLedger(exp_ad).read_records()) == ad_payload["exposure_records_written"]

    # 3. honua-fire run --study E6 --exposure-ledger (runs fully offline without FIRE_ARCHIVE)
    exp_run = tmp_path / "exp_run.jsonl"
    eval_run = tmp_path / "eval_run.jsonl"
    r_run = runner.invoke(
        cli_main,
        [
            "run",
            "--inventory",
            str(REPO_INVENTORY),
            "--study",
            "E6",
            "--out",
            str(tmp_path / "run_e6"),
            "--ledger",
            str(eval_run),
            "--exposure-ledger",
            str(exp_run),
            "--json",
        ],
    )
    assert r_run.exit_code == int(ExitCode.OK), r_run.output
    run_payload = json.loads(r_run.output)
    assert run_payload["exposure_records_written"] > 0
    assert len(DatasetExposureLedger(exp_run).read_records()) == run_payload["exposure_records_written"]


# ---------------------------------------------------------------------------
# 4. NVIDIA model-weight & NIM container license governance (governance.py)
# ---------------------------------------------------------------------------


def test_model_weight_license_record_and_audit_separates_nvidia_and_nim() -> None:
    clay = ModelWeightLicenseRecord(
        model_id="clay-v1.5",
        provider="MadeWithClay",
        license_name="Apache-2.0",
        license_scope="permissive_open",
        weights_distributed_in_package=False,
        notes="Open EO foundation model weights downloaded externally.",
    )
    corrdiff = ModelWeightLicenseRecord(
        model_id="earth2-corrdiff",
        provider="NVIDIA",
        license_name="NVIDIA Community Model License",
        license_scope="nvidia_community_license",
        weights_distributed_in_package=False,
        notes="External weather downscaling weights; not bundled in honua-fire wheel.",
    )
    nim_container = ModelWeightLicenseRecord(
        model_id="nvidia-earth2-nim",
        provider="NVIDIA",
        license_name="NVIDIA AI Product Agreement",
        license_scope="nvidia_ai_product_agreement",
        weights_distributed_in_package=False,
        notes="External NIM container runtime.",
    )

    # Frozen immutability & strict schema.
    with pytest.raises(ValidationError):
        clay.license_name = "MIT"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ModelWeightLicenseRecord(
            model_id="bad",
            provider="NVIDIA",
            license_name="Unknown",
            license_scope="proprietary_unknown",  # type: ignore[arg-type]
        )

    # Mixed permissive + external NVIDIA/NIM catalog passes package boundary check.
    report = audit_model_weight_licenses([clay, corrdiff, nim_container], strict=True)
    assert report["separate_from_apache2_code"] is True
    assert report["ok"] is True
    assert report["package_redistribution_ok"] is True
    assert report["all_permissive_open"] is False
    assert report["permissive_open_models"] == ["clay-v1.5"]
    assert report["nvidia_licensed_external_models"] == ["earth2-corrdiff", "nvidia-earth2-nim"]
    assert report["restricted_noncommercial_models"] == []
    assert report["counts_by_scope"] == {
        "permissive_open": 1,
        "nvidia_community_license": 1,
        "nvidia_ai_product_agreement": 1,
        "restricted_noncommercial": 0,
    }

    # Bundling NVIDIA weights inside Apache-2.0 package fails package redistribution & strict mode.
    bundled_nim = nim_container.model_copy(update={"weights_distributed_in_package": True})
    bad_pkg = audit_model_weight_licenses([clay, bundled_nim])
    assert bad_pkg["ok"] is False
    assert bad_pkg["package_redistribution_ok"] is False
    assert len(bad_pkg["package_distribution_violations"]) == 1
    with pytest.raises(LicenseViolationError, match="cannot be distributed inside"):
        audit_model_weight_licenses([clay, bundled_nim], strict=True)

    # Restricted noncommercial weights and mislabeled permissive_open records are flagged.
    nc_model = ModelWeightLicenseRecord(
        model_id="research-nc-net",
        provider="ExternalLab",
        license_name="CC-BY-NC-4.0",
        license_scope="restricted_noncommercial",
    )
    mislabeled = ModelWeightLicenseRecord(
        model_id="fake-open-gpl",
        provider="ExternalLab",
        license_name="GPL-3.0",
        license_scope="permissive_open",
    )
    bad_pol = audit_model_weight_licenses([nc_model, mislabeled])
    assert bad_pol["ok"] is False
    assert bad_pol["restricted_noncommercial_models"] == ["research-nc-net"]
    assert len(bad_pol["violations"]) == 2
    with pytest.raises(LicenseViolationError):
        audit_model_weight_licenses([nc_model, mislabeled], strict=True)
