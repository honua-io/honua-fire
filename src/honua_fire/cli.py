"""Plan v4 Section 5 CLI for honua-fire with distinct machine-readable exit codes."""

from __future__ import annotations

import importlib
import json
import os
import sys
from enum import IntEnum
from pathlib import Path
from typing import Any

import click

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    compare_firebundles,
    read_firebundle_metadata,
    replay_firebundle,
    verify_firebundle,
)
from honua_fire.ca_manifest import (
    build_california_reconciliation_manifest,
    package_e1_bundles,
    package_e2_bundles,
    package_e3_bundles,
    package_e4_bundles,
    package_e5_historical_bundle,
    package_e6_bundles,
    write_california_reconciliation_manifest,
)
from honua_fire.contracts import (
    ClaimState,
    ContractMismatchError,
    EvaluationContract,
    EvidenceLevel,
)
from honua_fire.inventory import build_california_inventory, resolve_archive_root, write_inventory
from honua_fire.ledger import EvaluationLedger, LedgerEntry
from honua_fire.reports import compute_inventory_digest, summarize_suite
from honua_fire.security.netguard import NetworkPolicyError, SecurityError, assert_offline_mode


class ExitCode(IntEnum):
    """Machine-readable CLI exit codes (Plan v4 Section 5)."""

    OK = 0
    RUNTIME_ERROR = 1
    BLOCKED_EVALUATION = 2
    COMPARISON_MISMATCH = 3
    INTEGRITY_FAILURE = 4
    REPLAY_DIVERGENCE = 5


def _emit(payload: dict[str, Any], *, as_json: bool, human_text: str) -> None:
    if as_json:
        click.echo(json.dumps(payload, sort_keys=True))
    else:
        click.echo(human_text)


def _exit_with(code: ExitCode) -> None:
    sys.exit(int(code))


@click.group(name="honua-fire")
@click.version_option(package_name="honua-fire")
def main() -> None:
    """Honua Fire: auditable wildfire modeling evaluation CLI."""


@main.command("inventory")
@click.option(
    "--root",
    "root_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Path to the local research_v2 archive root (defaults to $FIRE_ARCHIVE).",
)
@click.option(
    "--suite",
    type=click.Choice(["california"], case_sensitive=False),
    default="california",
    show_default=True,
    help="Study suite to inventory offline.",
)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("runs/inventory.json"),
    show_default=True,
    help="Output JSON manifest path.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def inventory_cmd(root_dir: Path | None, suite: str, out_path: Path, as_json: bool) -> None:
    """Scan local archive offline, compute digests/ceilings/gaps, and write inventory JSON."""
    try:
        resolved_root = resolve_archive_root(root_dir)
        manifest = build_california_inventory(resolved_root, suite=suite.lower())
        written = write_inventory(manifest, out_path)
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)

    payload = {
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "suite": manifest["suite"],
        "out": str(written),
        "study_count": len(manifest["studies"]),
        "total_files_scanned": manifest["summary"]["total_files_scanned"],
        "total_missing_inputs": manifest["summary"]["total_missing_inputs"],
        "evidence_ceilings": manifest["summary"]["evidence_ceilings"],
    }
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Wrote {written} ({payload['study_count']} studies, "
            f"{payload['total_files_scanned']} files, "
            f"{payload['total_missing_inputs']} missing inputs)"
        ),
    )


@main.command("challenge")
@click.option(
    "--suite",
    type=click.Choice(["california"], case_sensitive=False),
    default="california",
    show_default=True,
)
@click.option("--offline/--online", default=True, show_default=True)
@click.option(
    "--out",
    "out_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("runs/challenges"),
    show_default=True,
)
@click.option(
    "--ledger",
    "ledger_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional external evaluation ledger path (must lie outside Git).",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def challenge_cmd(
    suite: str,
    offline: bool,
    out_dir: Path,
    ledger_path: Path | None,
    as_json: bool,
) -> None:
    """Run paired clean + faulty challenge controls offline; pass only if faults fail and controls pass."""
    try:
        assert_offline_mode(offline=not offline, operation="online challenge execution")
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger = EvaluationLedger(ledger_path) if ledger_path else EvaluationLedger()

        # Challenge 1: E5 Mosquito synthetic paired clean vs faulty leakage canary.
        clean_bundle = build_triage_mini_demo_bundle(out_dir / "e5_clean_control.firebundle", faulty=False)
        faulty_bundle = build_triage_mini_demo_bundle(out_dir / "e5_faulty_challenge.firebundle", faulty=True)

        clean_ver = verify_firebundle(clean_bundle)
        faulty_ver = verify_firebundle(faulty_bundle)
        clean_meta = read_firebundle_metadata(clean_bundle)
        faulty_meta = read_firebundle_metadata(faulty_bundle)

        clean_canary = clean_meta["metrics"]["leakage_canary"]
        faulty_canary = faulty_meta["metrics"]["leakage_canary"]

        e5_challenge_passed = bool(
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

        # Challenge 2: Contract mismatch refusal (mutated comparator/cutoff must be refused).
        left_contract = EvaluationContract.model_validate(clean_meta["contract"])
        mutated_dict = clean_meta["contract"].copy()
        mutated_dict["decision"] = dict(mutated_dict["decision"], comparator_id="swapped_comparator")
        right_contract = EvaluationContract.model_validate(mutated_dict)
        contract_refusal_passed = False
        try:
            left_contract.assert_comparable(right_contract)
        except ContractMismatchError as mismatch:
            contract_refusal_passed = "decision.comparator_id" in mismatch.differences

        challenges: list[dict[str, Any]] = [
            {
                "challenge_id": "E5.mosquito_leakage_canary_pair",
                "passed": e5_challenge_passed,
                "clean_decision_changes": clean_canary["n_decision_changes"],
                "faulty_failure_code": faulty_canary["failure_code"],
                "faulty_decision_changes": faulty_canary["n_decision_changes"],
                "faulty_max_score_diff": faulty_canary["max_score_abs_diff"],
                "clean_bundle": clean_bundle.name,
                "faulty_bundle": faulty_bundle.name,
            },
            {
                "challenge_id": "G5.contract_comparator_substitution_refusal",
                "passed": contract_refusal_passed,
            },
        ]

        # Run M3 physics golden & 4-cardinal wind-rotation challenges when installed.
        try:
            physics_mod = importlib.import_module("honua_fire.checks.physics_golden")
            if hasattr(physics_mod, "run_physics_challenge_suite"):
                phys_res = physics_mod.run_physics_challenge_suite()
                challenges.append(
                    {
                        "challenge_id": "E6.physics_golden_and_rotation_pair",
                        "passed": bool(getattr(phys_res, "suite_passed", False)),
                    }
                )
        except ModuleNotFoundError:
            pass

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

        summary_path = out_dir / "challenge_summary.json"
        summary_payload = {
            "status": "ok" if all_passed else "blocked",
            "exit_code": int(ExitCode.OK if all_passed else ExitCode.BLOCKED_EVALUATION),
            "suite": suite.lower(),
            "offline": offline,
            "all_passed": all_passed,
            "challenges": challenges,
        }
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (SecurityError, ValueError) as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)

    _emit(
        summary_payload,
        as_json=as_json,
        human_text=(
            f"Challenge suite ({suite}): {'PASS' if all_passed else 'FAIL'} "
            f"({sum(c['passed'] for c in challenges)}/{len(challenges)} passed) -> {out_dir}"
        ),
    )
    if not all_passed:
        _exit_with(ExitCode.BLOCKED_EVALUATION)


@main.command("run")
@click.option(
    "--suite",
    type=click.Choice(["california"], case_sensitive=False),
    default="california",
    show_default=True,
)
@click.option(
    "--inventory",
    "inventory_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--root",
    "root_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Optional local research_v2 archive root (defaults to $FIRE_ARCHIVE if set).",
)
@click.option("--offline/--online", default=True, show_default=True)
@click.option(
    "--out",
    "out_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("runs/ca"),
    show_default=True,
)
@click.option(
    "--study",
    type=click.Choice(["all", "E1", "E2", "E3", "E4", "E5", "E6"], case_sensitive=False),
    default="all",
    show_default=True,
)
@click.option(
    "--ledger",
    "ledger_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional external evaluation ledger path (must lie outside Git).",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def run_cmd(
    suite: str,
    inventory_path: Path,
    root_dir: Path | None,
    offline: bool,
    out_dir: Path,
    study: str,
    ledger_path: Path | None,
    as_json: bool,
) -> None:
    """Run eligible offline studies against a frozen inventory and emit portable .firebundle outputs."""
    try:
        assert_offline_mode(offline=not offline, operation="online study execution")
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger = EvaluationLedger(ledger_path) if ledger_path else EvaluationLedger()
        inv = json.loads(inventory_path.read_text(encoding="utf-8"))
        inv_digest = compute_inventory_digest(inv)

        archive_env = os.environ.get("FIRE_ARCHIVE", "").strip()
        archive_root: Path | None = (
            root_dir.resolve()
            if root_dir is not None
            else (Path(archive_env).expanduser().resolve() if archive_env else None)
        )
        has_archive = archive_root is not None and archive_root.is_dir()
        selected = {"E1", "E2", "E3", "E4", "E5", "E6"} if study.lower() == "all" else {study.upper()}

        executed: list[dict[str, Any]] = []
        skipped_or_blocked: list[dict[str, Any]] = []

        def _record_bundles_to_ledger(bundle_records: list[dict[str, Any]]) -> None:
            for rec in bundle_records:
                bp = Path(rec["bundle_path"])
                meta = read_firebundle_metadata(bp)
                manifest_m = meta["manifest"]
                contract_m = meta["contract"]
                claims_list = meta["claims"].get("claims", [])
                primary_claim = claims_list[0] if claims_list else {}
                look = ledger.look_summary(manifest_m["contract_digest"])
                ledger.append(
                    LedgerEntry(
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
                )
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

        # E1-E6: execute strictly archive-backed historical studies (NEVER substitute synthetic demos!).
        study_specs: tuple[tuple[str, str, str, Any, bool], ...] = (
            ("E1", "honua_fire.studies.e1_triage", "run_e1_triage", package_e1_bundles, True),
            ("E2", "honua_fire.studies.e2_dfmc", "run_e2_dfmc", package_e2_bundles, True),
            ("E3", "honua_fire.studies.e3_eaton_palisades", "run_e3_study", package_e3_bundles, True),
            ("E4", "honua_fire.studies.e4_prefire_gap", "run_e4_study", package_e4_bundles, True),
            ("E5", "honua_fire.studies.e5_mosquito", "run_e5_historical_mosquito", package_e5_historical_bundle, True),
            ("E6", "honua_fire.studies.e6_physics_and_spread", "run_e6_study", package_e6_bundles, False),
        )

        for sid, mod_name, fn_name, packager_fn, requires_archive in study_specs:
            if sid not in selected:
                continue
            try:
                mod = importlib.import_module(mod_name)
                runner_fn = getattr(mod, fn_name, None)
            except ModuleNotFoundError:
                runner_fn = None

            if runner_fn is None:
                skipped_or_blocked.append(
                    {"study_id": sid, "status": "runner_not_yet_installed"}
                )
                continue
            if requires_archive and not has_archive:
                skipped_or_blocked.append(
                    {"study_id": sid, "status": "missing_archive_root"}
                )
                continue

            study_report = runner_fn(archive_root if has_archive else None)
            report_file = out_dir / f"{sid.lower()}_study_report.json"
            if hasattr(study_report, "model_dump"):
                report_payload = study_report.model_dump(mode="json")
            else:
                report_payload = dict(study_report)
            report_file.write_text(
                json.dumps(report_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            if sid == "E1":
                bundles = packager_fn(
                    archive_root,
                    out_dir,
                    inventory=inv,
                    inventory_digest=inv_digest,
                    e1_report=study_report,
                )
                _record_bundles_to_ledger(bundles)
                for day in (3, 7, 14, 30):
                    skipped_or_blocked.append(
                        {
                            "study_id": "E1",
                            "comparison_id": f"E1.causal.day{day}.cnn_and_hgbc7",
                            "status": "blocked_missing_inputs",
                        }
                    )
            elif sid == "E2":
                bundles = packager_fn(
                    archive_root,
                    out_dir,
                    inventory=inv,
                    inventory_digest=inv_digest,
                    e2_report=study_report,
                )
                _record_bundles_to_ledger(bundles)
            elif sid == "E3":
                bundles = packager_fn(
                    archive_root,
                    out_dir,
                    inventory=inv,
                    inventory_digest=inv_digest,
                    e3_report=study_report,
                )
                _record_bundles_to_ledger(bundles)
            elif sid == "E4":
                bundles = packager_fn(
                    archive_root,
                    out_dir,
                    inventory=inv,
                    inventory_digest=inv_digest,
                    e4_report=study_report,
                )
                _record_bundles_to_ledger(bundles)
                skipped_or_blocked.append(
                    {
                        "study_id": "E4",
                        "comparison_id": "E4.prefire.arm6_naip_clay",
                        "status": "blocked_missing_inputs",
                    }
                )
            elif sid == "E5":
                if not getattr(study_report, "historical_replay_resolved", False):
                    skipped_or_blocked.append(
                        {
                            "study_id": "E5",
                            "comparison_id": "E5.mosquito.conformal_leakage_canary",
                            "status": "unresolved_missing_archive",
                        }
                    )
                else:
                    bundles = packager_fn(
                        archive_root,
                        out_dir,
                        inventory=inv,
                        inventory_digest=inv_digest,
                        e5_result=study_report,
                    )
                    _record_bundles_to_ledger(bundles)
            elif sid == "E6":
                bundles = packager_fn(
                    archive_root if has_archive else None,
                    out_dir,
                    inventory=inv,
                    inventory_digest=inv_digest,
                    e6_report=study_report,
                )
                _record_bundles_to_ledger(bundles)
                if not has_archive:
                    skipped_or_blocked.append(
                        {
                            "study_id": "E6",
                            "comparison_id": "E6.spread.historical_8fire_hh",
                            "status": "missing_archive_root",
                        }
                    )

        ca_manifest = build_california_reconciliation_manifest(inv, runs_dir=out_dir)
        manifest_json, manifest_md = write_california_reconciliation_manifest(ca_manifest, out_dir)

        payload = {
            "status": "ok",
            "exit_code": int(ExitCode.OK),
            "suite": suite.lower(),
            "offline": offline,
            "inventory_studies": sorted(inv.get("studies", {}).keys()),
            "executed": executed,
            "skipped_or_blocked": skipped_or_blocked,
            "manifest_json": manifest_json.name,
            "manifest_md": manifest_md.name,
            "planned_arm_count": ca_manifest.planned_arm_count,
            "evaluated_historical_count": ca_manifest.evaluated_historical_count,
            "blocked_missing_inputs_count": ca_manifest.blocked_missing_inputs_count,
            "unresolved_gap_count": ca_manifest.unresolved_gap_count,
        }
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)

    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Run ({suite}, offline={offline}): executed={len(executed)}, "
            f"skipped_or_blocked={len(skipped_or_blocked)} -> {out_dir}"
        ),
    )


@main.command("verify")
@click.argument("bundle_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def verify_cmd(bundle_path: Path, as_json: bool) -> None:
    """Verify .firebundle SHA-256 integrity and independently recompute metrics & claims offline."""
    result = verify_firebundle(bundle_path)
    if result.ok:
        code = ExitCode.OK
    elif result.integrity_status != "INTACT":
        code = ExitCode.INTEGRITY_FAILURE
    else:
        code = ExitCode.REPLAY_DIVERGENCE

    payload = result.model_dump(mode="json")
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Verify {result.bundle_path_name}: integrity={result.integrity_status}, "
            f"recomputation={result.recomputation_status}, trust={result.provenance_trust} "
            f"({result.elapsed_seconds:.3f}s)"
        ),
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("replay")
@click.argument("bundle_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--mode",
    type=click.Choice(["cached-inputs", "archived-predictions"], case_sensitive=False),
    default="cached-inputs",
    show_default=True,
)
@click.option("--offline/--online", default=True, show_default=True)
@click.option(
    "--receipt-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output path for the separate immutable replay receipt JSON.",
)
@click.option("--actor", type=str, default="author_self_replay", show_default=True)
@click.option("--external", "is_external", is_flag=True, default=False)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def replay_cmd(
    bundle_path: Path,
    mode: str,
    offline: bool,
    receipt_out: Path | None,
    actor: str,
    is_external: bool,
    as_json: bool,
) -> None:
    """Replay a .firebundle via a locally registered adapter without mutating the submitted bundle."""
    try:
        receipt = replay_firebundle(
            bundle_path,
            mode=mode.lower(),  # type: ignore[arg-type]
            offline=offline,
            receipt_out=receipt_out,
            actor=actor,
            is_external_actor=is_external,
        )
    except ValueError as exc:
        msg = str(exc)
        code = ExitCode.INTEGRITY_FAILURE if "tampered" in msg.lower() else ExitCode.RUNTIME_ERROR
        _emit({"status": "error", "exit_code": int(code), "error": msg}, as_json=as_json, human_text=f"Error: {msg}")
        _exit_with(code)
    except (SecurityError, KeyError, FileNotFoundError) as exc:
        _emit(
            {"status": "error", "exit_code": int(ExitCode.RUNTIME_ERROR), "error": str(exc)},
            as_json=as_json,
            human_text=f"Error: {exc}",
        )
        _exit_with(ExitCode.RUNTIME_ERROR)

    code = ExitCode.OK if receipt.matched else ExitCode.REPLAY_DIVERGENCE
    payload = receipt.model_dump(mode="json")
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Replay {receipt.original_bundle_name} ({receipt.replay_mode}): "
            f"matched={receipt.matched}, level={receipt.achieved_evidence_level.value}, "
            f"bundle_unmutated={receipt.bundle_unmutated}"
        ),
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("compare")
@click.argument("left_bundle", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("right_bundle", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def compare_cmd(left_bundle: Path, right_bundle: Path, as_json: bool) -> None:
    """Compare two intact .firebundle archives; refuses with field-level diff if contracts differ."""
    try:
        cmp_res = compare_firebundles(left_bundle, right_bundle)
    except ContractMismatchError as exc:
        payload = {
            "comparable": False,
            "exit_code": int(ExitCode.COMPARISON_MISMATCH),
            "left_digest": exc.left_digest,
            "right_digest": exc.right_digest,
            "differences": {k: [v[0], v[1]] for k, v in sorted(exc.differences.items())},
            "error": str(exc),
        }
        _emit(payload, as_json=as_json, human_text=f"Comparison refused: {exc}")
        _exit_with(ExitCode.COMPARISON_MISMATCH)
    except ValueError as exc:
        payload = {"comparable": False, "exit_code": int(ExitCode.INTEGRITY_FAILURE), "error": str(exc)}
        _emit(payload, as_json=as_json, human_text=f"Integrity failure: {exc}")
        _exit_with(ExitCode.INTEGRITY_FAILURE)

    payload = cmp_res.model_dump(mode="json")
    payload["exit_code"] = int(ExitCode.OK)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Comparable (contract={cmp_res.contract_digest[:12]}, "
            f"aligned={cmp_res.unit_ids_aligned}): "
            f"{cmp_res.left_run_id} vs {cmp_res.right_run_id}"
        ),
    )


@main.command("summarize-suite")
@click.argument("runs_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--inventory",
    "inventory_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--out",
    "out_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("runs/report"),
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def summarize_suite_cmd(
    runs_dir: Path,
    inventory_path: Path,
    out_dir: Path,
    as_json: bool,
) -> None:
    """Join frozen inventory.json with run bundles; reject corrupt bundles from totals and fail."""
    try:
        report = summarize_suite(runs_dir, inventory_path, out_dir)
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)

    code = (
        ExitCode.INTEGRITY_FAILURE
        if report.has_corrupt_or_inconsistent_bundles
        else ExitCode.OK
    )
    payload = report.model_dump(mode="json")
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Suite summary ({report.suite}): evaluated={report.evaluated_arm_count}/"
            f"{report.planned_arm_count}, missing={report.missing_arm_count}, "
            f"corrupt={report.corrupt_or_inconsistent_count} -> {out_dir}"
        ),
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("discover")
@click.option("--bbox", type=str, required=True, help="WGS84 bbox 'minx,miny,maxx,maxy'.")
@click.option("--date", "as_of_time", type=str, required=True, help="UTC ISO-8601 date/time.")
@click.option("--task", type=str, required=True, help="Wildfire evaluation task.")
@click.option(
    "--overlay",
    "overlays",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional local GeoJSON or GeoParquet analyst overlay(s).",
)
@click.option("--probe-live", is_flag=True, default=False, help="Allow approved HTTPS live probes.")
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def discover_cmd(
    bbox: str,
    as_of_time: str,
    task: str,
    overlays: tuple[Path, ...],
    probe_live: bool,
    as_json: bool,
) -> None:
    """Regional data availability discovery hook (wired to M5 honua_fire.catalog.resolver)."""
    try:
        parts = [float(x.strip()) for x in bbox.split(",")]
        if len(parts) != 4:
            raise ValueError("--bbox must have exactly 4 comma-separated WGS84 floats.")
        resolver = importlib.import_module("honua_fire.catalog.resolver")
        report = resolver.discover_aoi(
            tuple(parts),
            as_of_time=as_of_time,
            task=task,
            local_layers=list(overlays) if overlays else None,
            probe_live=probe_live,
        )
    except ModuleNotFoundError:
        payload = {
            "status": "unavailable",
            "exit_code": int(ExitCode.BLOCKED_EVALUATION),
            "error": "M5 catalog discovery module (honua_fire.catalog.resolver) is not installed yet.",
        }
        _emit(payload, as_json=as_json, human_text=payload["error"])
        _exit_with(ExitCode.BLOCKED_EVALUATION)
    except (NetworkPolicyError, SecurityError, ValueError) as exc:
        _emit(
            {"status": "error", "exit_code": int(ExitCode.RUNTIME_ERROR), "error": str(exc)},
            as_json=as_json,
            human_text=f"Error: {exc}",
        )
        _exit_with(ExitCode.RUNTIME_ERROR)

    payload = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    payload["exit_code"] = int(ExitCode.OK)
    _emit(payload, as_json=as_json, human_text=f"Discovery completed for task={task} at {as_of_time}.")


@main.command("eval-skills")
@click.option(
    "--cases",
    "cases_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
@click.option(
    "--traces",
    "traces_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def eval_skills_cmd(
    cases_path: Path | None,
    traces_path: Path | None,
    as_json: bool,
) -> None:
    """Run offline agent skill evaluation benchmark via honua_fire.evals.skill_eval."""
    try:
        skill_eval = importlib.import_module("honua_fire.evals.skill_eval")
        cases = skill_eval.load_eval_cases(cases_path)
        t_path = traces_path or skill_eval.default_golden_traces_path()
        traces = skill_eval.load_traces_jsonl(t_path)
        runner = skill_eval.StaticTraceRunner(traces)
        report = skill_eval.evaluate_suite(cases, runner)
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)

    payload = json.loads(report.to_json())
    pass_rate = payload.get("overall_pass_rate")
    ok = pass_rate is not None and float(pass_rate) >= 1.0
    code = ExitCode.OK if ok else ExitCode.BLOCKED_EVALUATION
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=report.to_markdown(),
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("feasibility")
@click.argument("scores_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--arm", "arms", multiple=True, required=True, help="Candidate arm column names.")
@click.option("--horizon", default="day+3", show_default=True)
@click.option("--required-lower-bound", type=float, default=1.0, show_default=True)
@click.option("--incident-col", default="incident", show_default=True)
@click.option("--outcome-col", default=None, help="Optional binary outcome column for row-level CSV.")
@click.option("--budget-k", type=int, default=100, show_default=True)
@click.option("--exact-bootstrap", is_flag=True, default=False)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def feasibility_cmd(
    scores_csv: Path,
    arms: tuple[str, ...],
    horizon: str,
    required_lower_bound: float,
    incident_col: str,
    outcome_col: str | None,
    budget_k: int,
    exact_bootstrap: bool,
    as_json: bool,
) -> None:
    """Compute pre-experiment hindsight oracle ceiling over a finite model menu."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_feasibility_cli(
            scores_csv=scores_csv,
            arms=arms,
            horizon=horizon,
            required_lower_bound=required_lower_bound,
            incident_col=incident_col,
            outcome_col=outcome_col,
            budget_k=budget_k,
            exact_bootstrap=exact_bootstrap,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    code = (
        ExitCode.OK
        if payload["verdict"] == "FEASIBLE_TO_TEST"
        else ExitCode.BLOCKED_EVALUATION
    )
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=f"{payload['verdict']} ({payload['horizon']}): {payload['rationale']}",
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("leak-check")
@click.option("--leaky/--clean", "include_leaky", default=False, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def leak_check_cmd(include_leaky: bool, as_json: bool) -> None:
    """Run automated pre-preprocessing label-perturbation leakage audit."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_leak_check_cli(include_leaky_feature=include_leaky)
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    code = ExitCode.OK if payload["isolated"] else ExitCode.INTEGRITY_FAILURE
    payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=payload["summary"])
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("exposure")
@click.option(
    "--ledger",
    "ledger_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="External dataset exposure ledger JSONL path (must lie outside Git).",
)
@click.option(
    "--candidates",
    "candidates_json",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON list of candidate incidents to audit.",
)
@click.option(
    "--record",
    "record_json",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON list of exposure records to append before auditing.",
)
@click.option("--study-id", default="proposed_confirmation_study", show_default=True)
@click.option("--buffer-m", type=float, default=100.0, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def exposure_cmd(
    ledger_path: Path,
    candidates_json: Path,
    record_json: Path | None,
    study_id: str,
    buffer_m: float,
    as_json: bool,
) -> None:
    """Audit proposed incidents against prior exposure across all contracts."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_exposure_cli(
            ledger_path=ledger_path,
            candidates_json=candidates_json,
            proposed_study_id=study_id,
            proximity_buffer_m=buffer_m,
            record_json=record_json,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    code = ExitCode.OK if payload["confirmatory_eligible"] else ExitCode.BLOCKED_EVALUATION
    payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=payload["history_disclaimer"])
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("discovery-study")
@click.option(
    "--out",
    "out_bundle",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output path for the replayable delayed-report discovery bundle (.zip).",
)
@click.option("--fresh-process/--in-process", default=True, show_default=True)
@click.option("--n-blocks", type=int, default=12, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def discovery_study_cmd(
    out_bundle: Path,
    fresh_process: bool,
    n_blocks: int,
    as_json: bool,
) -> None:
    """Run, package, and replay-verify the delayed-report heat-decay discovery study."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_discovery_study_cli(
            out_bundle=out_bundle,
            fresh_process=fresh_process,
            n_blocks=n_blocks,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    ok = bool(payload["verification"]["ok"])
    code = ExitCode.OK if ok else ExitCode.REPLAY_DIVERGENCE
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Bundle {payload['bundle_path']}: verdict={payload['verdict']['verdict']} "
            f"verified={ok} (fresh_process={fresh_process})"
        ),
    )
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("regime")
@click.argument("cohort_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--target", "target_incident", default=None, help="Target incident for OOD shift.")
@click.option("--incident-col", default="incident_id", show_default=True)
@click.option("--landscape-col", default="landscape_class", show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def regime_cmd(
    cohort_csv: Path,
    target_incident: str | None,
    incident_col: str,
    landscape_col: str,
    as_json: bool,
) -> None:
    """Characterize fire regimes and assess out-of-distribution shift."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_regime_cli(
            cohort_csv=cohort_csv,
            target_incident=target_incident,
            incident_col=incident_col,
            landscape_col=landscape_col,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    shift = payload.get("shift_report")
    verdict = shift["verdict"] if shift else "COHORT_SUMMARIZED"
    code = ExitCode.BLOCKED_EVALUATION if verdict == "OUT_OF_DISTRIBUTION" else ExitCode.OK
    payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=f"Regime check: {verdict}")
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("info-value")
@click.argument("station_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model-name", default="earth2_corrdiff", show_default=True)
@click.option("--min-stations", type=int, default=5, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def info_value_cmd(
    station_csv: Path,
    model_name: str,
    min_stations: int,
    as_json: bool,
) -> None:
    """Test whether dynamic weather downscaling beats calibrated baseline and a frozen field."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_info_value_weather_cli(
            station_csv=station_csv,
            model_name=model_name,
            min_stations=min_stations,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    code = (
        ExitCode.OK
        if payload["verdict"] == "DYNAMIC_SKILL_SUPPORTED"
        else ExitCode.BLOCKED_EVALUATION
    )
    payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=f"{payload['verdict']}: {payload['rationale']}")
    if code != ExitCode.OK:
        _exit_with(code)


@main.command("failure-audit")
@click.argument("incidents_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--comparison", "comparison_name", default="candidate_vs_baseline", show_default=True)
@click.option("--incident-col", default="incident_id", show_default=True)
@click.option("--candidate-col", default="candidate_score", show_default=True)
@click.option("--baseline-col", default="baseline_score", show_default=True)
@click.option("--higher-is-better/--lower-is-better", default=True, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def failure_audit_cmd(
    incidents_csv: Path,
    comparison_name: str,
    incident_col: str,
    candidate_col: str,
    baseline_col: str,
    higher_is_better: bool,
    as_json: bool,
) -> None:
    """Run automated stratified failure and outlier-dominance audit."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_failure_audit_cli(
            incidents_csv=incidents_csv,
            comparison_name=comparison_name,
            incident_col=incident_col,
            candidate_col=candidate_col,
            baseline_col=baseline_col,
            higher_is_better=higher_is_better,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    payload["exit_code"] = int(ExitCode.OK)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Failure audit ({comparison_name}): {len(payload['findings'])} finding(s), "
            f"mean_gain={payload['overall_mean_gain']:+.4f}"
        ),
    )


@main.command("adaptive-study")
@click.option(
    "--out",
    "out_bundle",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output path for the native replayable within-fire adaptive study bundle (.zip).",
)
@click.option("--fresh-process/--in-process", default=True, show_default=True)
@click.option("--n-blocks", type=int, default=12, show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
def adaptive_study_cmd(
    out_bundle: Path,
    fresh_process: bool,
    n_blocks: int,
    as_json: bool,
) -> None:
    """Run, package, and replay the within-fire neighborhood adaptive triage dossier."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = helpers.run_adaptive_study_cli(
            out_bundle=out_bundle,
            fresh_process=fresh_process,
            n_blocks=n_blocks,
        )
    except Exception as exc:
        _emit({"status": "error", "error": str(exc)}, as_json=as_json, human_text=f"Error: {exc}")
        _exit_with(ExitCode.RUNTIME_ERROR)
    ok = bool(payload["verification"]["ok"])
    code = ExitCode.OK if ok else ExitCode.REPLAY_DIVERGENCE
    payload["exit_code"] = int(code)
    _emit(
        payload,
        as_json=as_json,
        human_text=(
            f"Adaptive study {payload['bundle_path']}: verdict={payload['summary']['verdict']} "
            f"verified={ok} (fresh_process={fresh_process})"
        ),
    )
    if code != ExitCode.OK:
        _exit_with(code)


if __name__ == "__main__":
    main()
