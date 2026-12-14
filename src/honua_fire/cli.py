"""Plan v4 Section 5 & scientist-workflow CLI for honua-fire with machine-readable exit codes."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path
from typing import Any

import click

from honua_fire.bundles import (
    BundleVerificationResult,
    compare_firebundles,
    replay_firebundle,
    verify_any_bundle,
)
from honua_fire.contracts import ContractMismatchError
from honua_fire.reports import summarize_suite
from honua_fire.security.netguard import NetworkPolicyError, SecurityError

_FILE_IN = click.Path(exists=True, dir_okay=False, path_type=Path)
_DIR_IN = click.Path(exists=True, file_okay=False, path_type=Path)
_FILE_OUT = click.Path(dir_okay=False, path_type=Path)
_DIR_OUT = click.Path(file_okay=False, path_type=Path)

_JSON_OPT = click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
_OFFLINE_OPT = click.option("--offline/--online", default=True, show_default=True)
_CA_SUITE_OPT = click.option(
    "--suite",
    type=click.Choice(["california"], case_sensitive=False),
    default="california",
    show_default=True,
)
_LEDGER_OPT = click.option(
    "--ledger",
    "ledger_path",
    type=_FILE_OUT,
    default=None,
    help="Optional external evaluation ledger path (must lie outside Git).",
)
_EXPOSURE_LEDGER_OPT = click.option(
    "--exposure-ledger",
    "exposure_ledger_path",
    type=_FILE_OUT,
    default=None,
    help="Optional external cross-contract exposure ledger JSONL path (must lie outside Git).",
)


class ExitCode(IntEnum):
    """Machine-readable CLI exit codes (Plan v4 Section 5)."""

    OK = 0
    RUNTIME_ERROR = 1
    BLOCKED_EVALUATION = 2
    COMPARISON_MISMATCH = 3
    INTEGRITY_FAILURE = 4
    REPLAY_DIVERGENCE = 5


def _emit(payload: dict[str, Any], *, as_json: bool, human_text: str) -> None:
    click.echo(json.dumps(payload, sort_keys=True) if as_json else human_text)


def _exit_with(code: ExitCode) -> None:
    sys.exit(int(code))


def _emit_and_exit(
    payload: dict[str, Any], *, code: ExitCode, as_json: bool, human_text: str
) -> None:
    payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=human_text)
    if code != ExitCode.OK:
        _exit_with(code)


def _fail(
    exc: BaseException | str,
    *,
    as_json: bool,
    code: ExitCode = ExitCode.RUNTIME_ERROR,
    include_exit_code: bool = False,
) -> None:
    payload: dict[str, Any] = {"status": "error", "error": str(exc)}
    if include_exit_code:
        payload["exit_code"] = int(code)
    _emit(payload, as_json=as_json, human_text=f"Error: {exc}")
    _exit_with(code)


def _run_json_helper(
    helper_name: str,
    *,
    as_json: bool,
    exit_code_fn: Callable[[dict[str, Any]], ExitCode],
    human_text_fn: Callable[[dict[str, Any]], str],
    catch: tuple[type[BaseException], ...] = (Exception,),
    **helper_kwargs: Any,
) -> None:
    """Invoke a lazy helper in honua_fire.discovery.cli_helpers, emit result, and exit."""
    try:
        helpers = importlib.import_module("honua_fire.discovery.cli_helpers")
        payload = getattr(helpers, helper_name)(**helper_kwargs)
    except catch as exc:
        _fail(exc, as_json=as_json)
    _emit_and_exit(
        payload,
        code=exit_code_fn(payload),
        as_json=as_json,
        human_text=human_text_fn(payload),
    )


def _register_hidden_alias(group: click.Group, name: str, target: click.Command) -> None:
    """Register a hidden backward-compatible top-level alias pointing to a group subcommand."""
    alias = copy.copy(target)
    alias.name = name
    alias.hidden = True
    group.add_command(alias, name=name)


@click.group(name="honua-fire")
@click.version_option(package_name="honua-fire")
def main() -> None:
    """Honua Fire: auditable wildfire modeling CLI (preflight -> discover -> run -> verify -> diagnose)."""


# ---------------------------------------------------------------------------
# Scientist Workflow Group 1: preflight
# ---------------------------------------------------------------------------


@main.group("preflight")
def preflight_group() -> None:
    """Pre-experiment checks: oracle feasibility, regime shift, leakage, and dataset exposure."""


@preflight_group.command("feasibility")
@click.argument("scores_csv", type=_FILE_IN)
@click.option("--arm", "arms", multiple=True, required=True, help="Candidate arm column names.")
@click.option("--horizon", default="day+3", show_default=True)
@click.option("--required-lower-bound", type=float, default=1.0, show_default=True)
@click.option("--incident-col", default="incident", show_default=True)
@click.option("--outcome-col", default=None, help="Optional binary outcome column for row-level CSV.")
@click.option("--budget-k", type=int, default=100, show_default=True)
@click.option("--exact-bootstrap", is_flag=True, default=False)
@_JSON_OPT
def preflight_feasibility_cmd(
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
    _run_json_helper(
        "run_feasibility_cli",
        as_json=as_json,
        exit_code_fn=lambda p: (
            ExitCode.OK if p["verdict"] == "FEASIBLE_TO_TEST" else ExitCode.BLOCKED_EVALUATION
        ),
        human_text_fn=lambda p: f"{p['verdict']} ({p['horizon']}): {p['rationale']}",
        scores_csv=scores_csv,
        arms=arms,
        horizon=horizon,
        required_lower_bound=required_lower_bound,
        incident_col=incident_col,
        outcome_col=outcome_col,
        budget_k=budget_k,
        exact_bootstrap=exact_bootstrap,
    )


@preflight_group.command("regime")
@click.argument("cohort_csv", type=_FILE_IN)
@click.option("--target", "target_incident", default=None, help="Target incident for OOD shift.")
@click.option("--incident-col", default="incident_id", show_default=True)
@click.option("--landscape-col", default="landscape_class", show_default=True)
@_JSON_OPT
def preflight_regime_cmd(
    cohort_csv: Path,
    target_incident: str | None,
    incident_col: str,
    landscape_col: str,
    as_json: bool,
) -> None:
    """Characterize fire regimes and assess out-of-distribution shift."""
    def _verdict(payload: dict[str, Any]) -> str:
        shift = payload.get("shift_report")
        return str(shift["verdict"]) if shift else "COHORT_SUMMARIZED"

    _run_json_helper(
        "run_regime_cli",
        as_json=as_json,
        exit_code_fn=lambda p: (
            ExitCode.BLOCKED_EVALUATION if _verdict(p) == "OUT_OF_DISTRIBUTION" else ExitCode.OK
        ),
        human_text_fn=lambda p: f"Regime check: {_verdict(p)}",
        cohort_csv=cohort_csv,
        target_incident=target_incident,
        incident_col=incident_col,
        landscape_col=landscape_col,
    )


@preflight_group.command("leak")
@click.option("--leaky/--clean", "include_leaky", default=False, show_default=True)
@_JSON_OPT
def preflight_leak_cmd(include_leaky: bool, as_json: bool) -> None:
    """Run automated pre-preprocessing label-perturbation leakage audit."""
    _run_json_helper(
        "run_leak_check_cli",
        as_json=as_json,
        exit_code_fn=lambda p: ExitCode.OK if p["isolated"] else ExitCode.INTEGRITY_FAILURE,
        human_text_fn=lambda p: str(p["summary"]),
        include_leaky_feature=include_leaky,
    )


@preflight_group.command("exposure")
@click.option(
    "--ledger",
    "ledger_path",
    type=_FILE_OUT,
    required=True,
    help="External dataset exposure ledger JSONL path (must lie outside Git).",
)
@click.option(
    "--candidates", "candidates_json", type=_FILE_IN, required=True, help="Candidate incidents JSON."
)
@click.option(
    "--record", "record_json", type=_FILE_IN, default=None, help="Optional exposure records JSON."
)
@click.option("--study-id", default="proposed_confirmation_study", show_default=True)
@click.option("--buffer-m", type=float, default=100.0, show_default=True)
@_JSON_OPT
def preflight_exposure_cmd(
    ledger_path: Path,
    candidates_json: Path,
    record_json: Path | None,
    study_id: str,
    buffer_m: float,
    as_json: bool,
) -> None:
    """Audit proposed incidents against prior exposure across all contracts."""
    _run_json_helper(
        "run_exposure_cli",
        as_json=as_json,
        exit_code_fn=lambda p: (
            ExitCode.OK if p["confirmatory_eligible"] else ExitCode.BLOCKED_EVALUATION
        ),
        human_text_fn=lambda p: str(p["history_disclaimer"]),
        ledger_path=ledger_path,
        candidates_json=candidates_json,
        proposed_study_id=study_id,
        proximity_buffer_m=buffer_m,
        record_json=record_json,
    )


# ---------------------------------------------------------------------------
# Scientist Workflow Group 2: diagnose
# ---------------------------------------------------------------------------


@main.group("diagnose")
def diagnose_group() -> None:
    """Post-run diagnostics: information value, stratified failure audit, and suite summary."""


@diagnose_group.command("info-value")
@click.argument("station_csv", type=_FILE_IN)
@click.option("--model-name", default="earth2_corrdiff", show_default=True)
@click.option("--min-stations", type=int, default=5, show_default=True)
@_JSON_OPT
def diagnose_info_value_cmd(
    station_csv: Path, model_name: str, min_stations: int, as_json: bool
) -> None:
    """Test whether dynamic weather downscaling beats calibrated baseline and a frozen field."""
    _run_json_helper(
        "run_info_value_weather_cli",
        as_json=as_json,
        exit_code_fn=lambda p: (
            ExitCode.OK
            if p["verdict"] == "DYNAMIC_SKILL_SUPPORTED"
            else ExitCode.BLOCKED_EVALUATION
        ),
        human_text_fn=lambda p: f"{p['verdict']}: {p['rationale']}",
        station_csv=station_csv,
        model_name=model_name,
        min_stations=min_stations,
    )


@diagnose_group.command("failure-audit")
@click.argument("incidents_csv", type=_FILE_IN)
@click.option("--comparison", "comparison_name", default="candidate_vs_baseline", show_default=True)
@click.option("--incident-col", default="incident_id", show_default=True)
@click.option("--candidate-col", default="candidate_score", show_default=True)
@click.option("--baseline-col", default="baseline_score", show_default=True)
@click.option("--higher-is-better/--lower-is-better", default=True, show_default=True)
@_JSON_OPT
def diagnose_failure_audit_cmd(
    incidents_csv: Path,
    comparison_name: str,
    incident_col: str,
    candidate_col: str,
    baseline_col: str,
    higher_is_better: bool,
    as_json: bool,
) -> None:
    """Run automated stratified failure and outlier-dominance audit."""
    _run_json_helper(
        "run_failure_audit_cli",
        as_json=as_json,
        exit_code_fn=lambda _p: ExitCode.OK,
        human_text_fn=lambda p: (
            f"Failure audit ({comparison_name}): {len(p['findings'])} finding(s), "
            f"mean_gain={p['overall_mean_gain']:+.4f}"
        ),
        incidents_csv=incidents_csv,
        comparison_name=comparison_name,
        incident_col=incident_col,
        candidate_col=candidate_col,
        baseline_col=baseline_col,
        higher_is_better=higher_is_better,
    )


@diagnose_group.command("summarize")
@click.argument("runs_dir", type=_DIR_IN)
@click.option("--inventory", "inventory_path", type=_FILE_IN, required=True)
@click.option("--out", "out_dir", type=_DIR_OUT, default=Path("runs/report"), show_default=True)
@_JSON_OPT
def diagnose_summarize_cmd(
    runs_dir: Path, inventory_path: Path, out_dir: Path, as_json: bool
) -> None:
    """Join frozen inventory.json with run bundles; reject corrupt bundles from totals and fail."""
    try:
        report = summarize_suite(runs_dir, inventory_path, out_dir)
    except Exception as exc:
        _fail(exc, as_json=as_json)

    code = (
        ExitCode.INTEGRITY_FAILURE if report.has_corrupt_or_inconsistent_bundles else ExitCode.OK
    )
    _emit_and_exit(
        report.model_dump(mode="json"),
        code=code,
        as_json=as_json,
        human_text=(
            f"Suite summary ({report.suite}): evaluated={report.evaluated_arm_count}/"
            f"{report.planned_arm_count}, missing={report.missing_arm_count}, "
            f"corrupt={report.corrupt_or_inconsistent_count} -> {out_dir}"
        ),
    )


# ---------------------------------------------------------------------------
# Core Workflow & Audit Commands
# ---------------------------------------------------------------------------


@main.command("discover")
@click.option("--bbox", type=str, required=True, help="WGS84 bbox 'minx,miny,maxx,maxy'.")
@click.option("--date", "as_of_time", type=str, required=True, help="UTC ISO-8601 date/time.")
@click.option("--task", type=str, required=True, help="Wildfire evaluation task.")
@click.option("--overlay", "overlays", multiple=True, type=_FILE_IN, help="Local GeoJSON/Parquet.")
@click.option("--probe-live", is_flag=True, default=False, help="Allow approved HTTPS live probes.")
@_JSON_OPT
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
        msg = "M5 catalog discovery module (honua_fire.catalog.resolver) is not installed yet."
        _emit_and_exit(
            {"status": "unavailable", "error": msg},
            code=ExitCode.BLOCKED_EVALUATION,
            as_json=as_json,
            human_text=msg,
        )
    except (NetworkPolicyError, SecurityError, ValueError) as exc:
        _fail(exc, as_json=as_json, include_exit_code=True)

    payload = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    _emit_and_exit(
        payload,
        code=ExitCode.OK,
        as_json=as_json,
        human_text=f"Discovery completed for task={task} at {as_of_time}.",
    )


@main.command("run")
@_CA_SUITE_OPT
@click.option("--inventory", "inventory_path", type=_FILE_IN, required=True)
@click.option("--root", "root_dir", type=_DIR_IN, default=None, help="Local archive root.")
@_OFFLINE_OPT
@click.option("--out", "out_dir", type=_DIR_OUT, default=Path("runs/ca"), show_default=True)
@click.option(
    "--study",
    type=click.Choice(["all", "E1", "E2", "E3", "E4", "E5", "E6"], case_sensitive=False),
    default="all",
    show_default=True,
)
@_LEDGER_OPT
@_EXPOSURE_LEDGER_OPT
@_JSON_OPT
def run_cmd(
    suite: str,
    inventory_path: Path,
    root_dir: Path | None,
    offline: bool,
    out_dir: Path,
    study: str,
    ledger_path: Path | None,
    exposure_ledger_path: Path | None,
    as_json: bool,
) -> None:
    """Run eligible offline studies against a frozen inventory and emit portable .firebundle outputs."""
    _run_json_helper(
        "run_california_suite_cli",
        as_json=as_json,
        exit_code_fn=lambda _p: ExitCode.OK,
        human_text_fn=lambda p: (
            f"Run ({suite}, offline={offline}): executed={len(p['executed'])}, "
            f"skipped_or_blocked={len(p['skipped_or_blocked'])} -> {out_dir}"
        ),
        suite=suite,
        inventory_path=inventory_path,
        root_dir=root_dir,
        offline=offline,
        out_dir=out_dir,
        study=study,
        ledger_path=ledger_path,
        exposure_ledger_path=exposure_ledger_path,
    )


def _verify_exit_code_and_text(result: Any) -> tuple[ExitCode, str]:
    if isinstance(result, BundleVerificationResult):
        if result.ok:
            code = ExitCode.OK
        elif result.integrity_status != "INTACT":
            code = ExitCode.INTEGRITY_FAILURE
        else:
            code = ExitCode.REPLAY_DIVERGENCE
        text = (
            f"Verify {result.bundle_path_name}: integrity={result.integrity_status}, "
            f"recomputation={result.recomputation_status}, trust={result.provenance_trust} "
            f"({result.elapsed_seconds:.3f}s)"
        )
        return code, text
    if result.ok:
        code = ExitCode.OK
    elif not result.manifest_intact:
        code = ExitCode.INTEGRITY_FAILURE
    else:
        code = ExitCode.REPLAY_DIVERGENCE
    text = (
        f"Verify {Path(result.bundle_path).name}: manifest_intact={result.manifest_intact}, "
        f"actions_exact_match={result.actions_exact_match}, verdict={result.verdict}, "
        f"fresh_process={result.fresh_process_replayed}"
    )
    return code, text


@main.command("verify")
@click.argument("bundle_path", type=_FILE_OUT)
@click.option(
    "--fresh-process/--in-process",
    default=False,
    show_default=True,
    help="Replay discovery/native bundles in an isolated subprocess.",
)
@_JSON_OPT
def verify_cmd(bundle_path: Path, fresh_process: bool, as_json: bool) -> None:
    """Verify any .firebundle, delayed-report, or native discovery bundle offline."""
    result = verify_any_bundle(bundle_path, fresh_process=fresh_process)
    code, human_text = _verify_exit_code_and_text(result)
    _emit_and_exit(
        result.model_dump(mode="json"),
        code=code,
        as_json=as_json,
        human_text=human_text,
    )


@main.command("replay")
@click.argument("bundle_path", type=_FILE_IN)
@click.option(
    "--mode",
    type=click.Choice(["cached-inputs", "archived-predictions"], case_sensitive=False),
    default="cached-inputs",
    show_default=True,
)
@_OFFLINE_OPT
@click.option("--receipt-out", type=_FILE_OUT, default=None, help="Output replay receipt JSON.")
@click.option("--actor", type=str, default="author_self_replay", show_default=True)
@click.option("--external", "is_external", is_flag=True, default=False)
@_JSON_OPT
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
        code = (
            ExitCode.INTEGRITY_FAILURE
            if "tampered" in str(exc).lower()
            else ExitCode.RUNTIME_ERROR
        )
        _fail(exc, as_json=as_json, code=code, include_exit_code=True)
    except (SecurityError, KeyError, FileNotFoundError) as exc:
        _fail(exc, as_json=as_json, include_exit_code=True)

    _emit_and_exit(
        receipt.model_dump(mode="json"),
        code=ExitCode.OK if receipt.matched else ExitCode.REPLAY_DIVERGENCE,
        as_json=as_json,
        human_text=(
            f"Replay {receipt.original_bundle_name} ({receipt.replay_mode}): "
            f"matched={receipt.matched}, level={receipt.achieved_evidence_level.value}, "
            f"bundle_unmutated={receipt.bundle_unmutated}"
        ),
    )


@main.command("compare")
@click.argument("left_bundle", type=_FILE_IN)
@click.argument("right_bundle", type=_FILE_IN)
@_JSON_OPT
def compare_cmd(left_bundle: Path, right_bundle: Path, as_json: bool) -> None:
    """Compare two intact .firebundle archives; refuses with field-level diff if contracts differ."""
    try:
        cmp_res = compare_firebundles(left_bundle, right_bundle)
    except ContractMismatchError as exc:
        _emit_and_exit(
            {
                "comparable": False,
                "left_digest": exc.left_digest,
                "right_digest": exc.right_digest,
                "differences": {k: [v[0], v[1]] for k, v in sorted(exc.differences.items())},
                "error": str(exc),
            },
            code=ExitCode.COMPARISON_MISMATCH,
            as_json=as_json,
            human_text=f"Comparison refused: {exc}",
        )
    except ValueError as exc:
        _emit_and_exit(
            {"comparable": False, "error": str(exc)},
            code=ExitCode.INTEGRITY_FAILURE,
            as_json=as_json,
            human_text=f"Integrity failure: {exc}",
        )

    _emit_and_exit(
        cmp_res.model_dump(mode="json"),
        code=ExitCode.OK,
        as_json=as_json,
        human_text=(
            f"Comparable (contract={cmp_res.contract_digest[:12]}, "
            f"aligned={cmp_res.unit_ids_aligned}): "
            f"{cmp_res.left_run_id} vs {cmp_res.right_run_id}"
        ),
    )


@main.command("challenge")
@_CA_SUITE_OPT
@_OFFLINE_OPT
@click.option("--out", "out_dir", type=_DIR_OUT, default=Path("runs/challenges"), show_default=True)
@_LEDGER_OPT
@_JSON_OPT
def challenge_cmd(
    suite: str, offline: bool, out_dir: Path, ledger_path: Path | None, as_json: bool
) -> None:
    """Run paired clean + faulty challenge controls offline; pass only if faults fail and controls pass."""
    _run_json_helper(
        "run_challenge_suite_cli",
        as_json=as_json,
        exit_code_fn=lambda p: ExitCode.OK if p["all_passed"] else ExitCode.BLOCKED_EVALUATION,
        human_text_fn=lambda p: (
            f"Challenge suite ({suite}): {'PASS' if p['all_passed'] else 'FAIL'} "
            f"({sum(c['passed'] for c in p['challenges'])}/{len(p['challenges'])} passed) -> {out_dir}"
        ),
        catch=(SecurityError, ValueError),
        suite=suite,
        offline=offline,
        out_dir=out_dir,
        ledger_path=ledger_path,
    )


@main.command("inventory")
@click.option("--root", "root_dir", type=_DIR_IN, default=None, help="Local archive root.")
@_CA_SUITE_OPT
@click.option("--out", "out_path", type=_FILE_OUT, default=Path("runs/inventory.json"), show_default=True)
@_JSON_OPT
def inventory_cmd(root_dir: Path | None, suite: str, out_path: Path, as_json: bool) -> None:
    """Scan local archive offline, compute digests/ceilings/gaps, and write inventory JSON."""
    try:
        from honua_fire.inventory import (
            build_california_inventory,
            resolve_archive_root,
            write_inventory,
        )

        manifest = build_california_inventory(resolve_archive_root(root_dir), suite=suite.lower())
        written = write_inventory(manifest, out_path)
    except Exception as exc:
        _fail(exc, as_json=as_json)

    payload = {
        "status": "ok",
        "suite": manifest["suite"],
        "out": str(written),
        "study_count": len(manifest["studies"]),
        "total_files_scanned": manifest["summary"]["total_files_scanned"],
        "total_missing_inputs": manifest["summary"]["total_missing_inputs"],
        "evidence_ceilings": manifest["summary"]["evidence_ceilings"],
    }
    _emit_and_exit(
        payload,
        code=ExitCode.OK,
        as_json=as_json,
        human_text=(
            f"Wrote {written} ({payload['study_count']} studies, "
            f"{payload['total_files_scanned']} files, "
            f"{payload['total_missing_inputs']} missing inputs)"
        ),
    )


@main.command("eval-skills")
@click.option("--cases", "cases_path", type=_FILE_IN, default=None)
@click.option("--traces", "traces_path", type=_FILE_IN, default=None)
@_JSON_OPT
def eval_skills_cmd(cases_path: Path | None, traces_path: Path | None, as_json: bool) -> None:
    """Run offline agent skill evaluation benchmark via honua_fire.evals.skill_eval."""
    try:
        skill_eval = importlib.import_module("honua_fire.evals.skill_eval")
        cases = skill_eval.load_eval_cases(cases_path)
        traces = skill_eval.load_traces_jsonl(traces_path or skill_eval.default_golden_traces_path())
        report = skill_eval.evaluate_suite(cases, skill_eval.StaticTraceRunner(traces))
    except Exception as exc:
        _fail(exc, as_json=as_json)

    payload = json.loads(report.to_json())
    pass_rate = payload.get("overall_pass_rate")
    ok = pass_rate is not None and float(pass_rate) >= 1.0
    _emit_and_exit(
        payload,
        code=ExitCode.OK if ok else ExitCode.BLOCKED_EVALUATION,
        as_json=as_json,
        human_text=report.to_markdown(),
    )


# ---------------------------------------------------------------------------
# Hidden Backward-Compatible Aliases (Stage 2/3 & Legacy Top-Level Commands)
# ---------------------------------------------------------------------------

_register_hidden_alias(main, "feasibility", preflight_feasibility_cmd)
_register_hidden_alias(main, "regime", preflight_regime_cmd)
_register_hidden_alias(main, "leak-check", preflight_leak_cmd)
_register_hidden_alias(main, "exposure", preflight_exposure_cmd)
_register_hidden_alias(main, "info-value", diagnose_info_value_cmd)
_register_hidden_alias(main, "failure-audit", diagnose_failure_audit_cmd)
_register_hidden_alias(main, "summarize-suite", diagnose_summarize_cmd)


def _register_study_bundle_cmd(
    name: str, *, helper_name: str, label: str, verdict_key: str, help_text: str
) -> None:
    @main.command(name, hidden=True, help=help_text)
    @click.option("--out", "out_bundle", type=_FILE_OUT, required=True, help="Output bundle (.zip).")
    @click.option("--fresh-process/--in-process", default=True, show_default=True)
    @click.option("--n-blocks", type=int, default=12, show_default=True)
    @_EXPOSURE_LEDGER_OPT
    @_JSON_OPT
    def _cmd(
        out_bundle: Path,
        fresh_process: bool,
        n_blocks: int,
        exposure_ledger_path: Path | None,
        as_json: bool,
    ) -> None:
        _run_json_helper(
            helper_name,
            as_json=as_json,
            exit_code_fn=lambda p: (
                ExitCode.OK if p["verification"]["ok"] else ExitCode.REPLAY_DIVERGENCE
            ),
            human_text_fn=lambda p: (
                f"{label} {p['bundle_path']}: verdict={p[verdict_key]['verdict']} "
                f"verified={bool(p['verification']['ok'])} (fresh_process={fresh_process})"
            ),
            out_bundle=out_bundle,
            fresh_process=fresh_process,
            n_blocks=n_blocks,
            exposure_ledger_path=exposure_ledger_path,
        )


_register_study_bundle_cmd(
    "discovery-study",
    helper_name="run_discovery_study_cli",
    label="Bundle",
    verdict_key="verdict",
    help_text="Run, package, and replay-verify the delayed-report heat-decay discovery study.",
)
_register_study_bundle_cmd(
    "adaptive-study",
    helper_name="run_adaptive_study_cli",
    label="Adaptive study",
    verdict_key="summary",
    help_text="Run, package, and replay the within-fire neighborhood adaptive triage dossier.",
)


if __name__ == "__main__":
    main()
