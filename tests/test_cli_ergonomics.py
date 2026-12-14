"""End-to-end ergonomics and backward-compatibility tests for the scientist-workflow CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from honua_fire.bundles import build_triage_mini_demo_bundle
from honua_fire.cli import ExitCode, main

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_INVENTORY = REPO_ROOT / "runs" / "inventory.json"


def _listed_commands(help_output: str) -> set[str]:
    """Extract command names from the Click `Commands:` section."""
    commands: set[str] = set()
    in_commands = False
    for line in help_output.splitlines():
        if line.strip() == "Commands:":
            in_commands = True
            continue
        if in_commands:
            stripped = line.strip()
            if not stripped:
                continue
            commands.add(stripped.split()[0])
    return commands


def test_top_level_help_exposes_workflow_groups_and_hides_redundant_aliases() -> None:
    runner = CliRunner()
    res = runner.invoke(main, ["--help"])
    assert res.exit_code == int(ExitCode.OK), res.output

    top_cmds = _listed_commands(res.output)
    for core_verb in ("preflight", "diagnose", "run", "verify", "discover"):
        assert core_verb in top_cmds

    redundant_aliases = {
        "feasibility",
        "regime",
        "leak-check",
        "exposure",
        "info-value",
        "failure-audit",
        "summarize-suite",
        "discovery-study",
        "adaptive-study",
    }
    assert top_cmds.isdisjoint(redundant_aliases)

    res_pre = runner.invoke(main, ["preflight", "--help"])
    assert res_pre.exit_code == int(ExitCode.OK), res_pre.output
    assert _listed_commands(res_pre.output) == {"feasibility", "regime", "leak", "exposure"}

    res_diag = runner.invoke(main, ["diagnose", "--help"])
    assert res_diag.exit_code == int(ExitCode.OK), res_diag.output
    assert _listed_commands(res_diag.output) == {"info-value", "failure-audit", "summarize"}


def test_preflight_feasibility_and_alias_parity(tmp_path: Path) -> None:
    runner = CliRunner()
    scores_csv = tmp_path / "scores.csv"
    pd.DataFrame(
        {
            "incident": [f"F{i:02d}" for i in range(10)],
            "tree": [30.0] * 10,
            "clay": [30.0] * 8 + [31.0, 31.0],
        }
    ).to_csv(scores_csv, index=False)

    blocked_args = [
        str(scores_csv),
        "--arm",
        "tree",
        "--arm",
        "clay",
        "--required-lower-bound",
        "1.0",
        "--exact-bootstrap",
        "--json",
    ]
    r_group = runner.invoke(main, ["preflight", "feasibility", *blocked_args])
    r_alias = runner.invoke(main, ["feasibility", *blocked_args])
    assert r_group.exit_code == int(ExitCode.BLOCKED_EVALUATION)
    assert r_alias.exit_code == r_group.exit_code
    p_group = json.loads(r_group.output)
    assert p_group == json.loads(r_alias.output)
    assert p_group["verdict"] == "CEILING_BELOW_THRESHOLD"
    assert p_group["exit_code"] == int(ExitCode.BLOCKED_EVALUATION)

    feasible_csv = tmp_path / "feasible_scores.csv"
    pd.DataFrame(
        {
            "incident": [f"F{i:02d}" for i in range(10)],
            "tree": [35.0] * 5 + [20.0] * 5,
            "clay": [20.0] * 5 + [35.0] * 5,
        }
    ).to_csv(feasible_csv, index=False)
    r_ok = runner.invoke(
        main,
        [
            "preflight",
            "feasibility",
            str(feasible_csv),
            "--arm",
            "tree",
            "--arm",
            "clay",
            "--required-lower-bound",
            "1.0",
            "--json",
        ],
    )
    assert r_ok.exit_code == int(ExitCode.OK), r_ok.output
    p_ok = json.loads(r_ok.output)
    assert p_ok["verdict"] == "FEASIBLE_TO_TEST"
    assert p_ok["exit_code"] == int(ExitCode.OK)


def test_preflight_regime_and_alias_parity(tmp_path: Path) -> None:
    runner = CliRunner()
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

    r_summary = runner.invoke(main, ["preflight", "regime", str(cohort_csv), "--json"])
    assert r_summary.exit_code == int(ExitCode.OK), r_summary.output
    p_summary = json.loads(r_summary.output)
    assert p_summary["exit_code"] == int(ExitCode.OK)
    assert "cohort_summary" in p_summary

    ood_args = [str(cohort_csv), "--target", "TARGET_OOD", "--json"]
    r_group = runner.invoke(main, ["preflight", "regime", *ood_args])
    r_alias = runner.invoke(main, ["regime", *ood_args])
    assert r_group.exit_code == int(ExitCode.BLOCKED_EVALUATION)
    assert r_alias.exit_code == r_group.exit_code
    p_ood = json.loads(r_group.output)
    assert p_ood == json.loads(r_alias.output)
    assert p_ood["shift_report"]["verdict"] == "OUT_OF_DISTRIBUTION"


def test_preflight_leak_and_exposure_with_alias_parity(tmp_path: Path) -> None:
    runner = CliRunner()

    # preflight leak (--clean -> 0, --leaky -> 4)
    r_clean = runner.invoke(main, ["preflight", "leak", "--clean", "--json"])
    r_clean_alias = runner.invoke(main, ["leak-check", "--clean", "--json"])
    assert r_clean.exit_code == int(ExitCode.OK), r_clean.output
    assert r_clean_alias.exit_code == r_clean.exit_code
    assert json.loads(r_clean.output)["isolated"] is True

    r_leaky = runner.invoke(main, ["preflight", "leak", "--leaky", "--json"])
    r_leaky_alias = runner.invoke(main, ["leak-check", "--leaky", "--json"])
    assert r_leaky.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    assert r_leaky_alias.exit_code == r_leaky.exit_code
    p_leaky = json.loads(r_leaky.output)
    assert p_leaky["isolated"] is False
    assert p_leaky["exit_code"] == int(ExitCode.INTEGRITY_FAILURE)

    # preflight exposure (unexposed -> 0, exposed -> 2)
    cand_json = tmp_path / "candidates.json"
    cand_json.write_text(json.dumps([{"incident_id": "MOSQUITO_2022"}]), encoding="utf-8")
    clean_ledger = tmp_path / "clean_exposure.jsonl"
    r_unexposed = runner.invoke(
        main,
        [
            "preflight",
            "exposure",
            "--ledger",
            str(clean_ledger),
            "--candidates",
            str(cand_json),
            "--json",
        ],
    )
    assert r_unexposed.exit_code == int(ExitCode.OK), r_unexposed.output
    assert json.loads(r_unexposed.output)["confirmatory_eligible"] is True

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
    exp_args = [
        "--ledger",
        str(tmp_path / "exposed.jsonl"),
        "--record",
        str(rec_json),
        "--candidates",
        str(cand_json),
        "--json",
    ]
    r_exp = runner.invoke(main, ["preflight", "exposure", *exp_args])
    assert r_exp.exit_code == int(ExitCode.BLOCKED_EVALUATION)
    p_exp = json.loads(r_exp.output)
    assert p_exp["confirmatory_eligible"] is False
    assert p_exp["n_exposed_labels"] == 1

    r_exp_alias = runner.invoke(
        main,
        [
            "exposure",
            "--ledger",
            str(tmp_path / "exposed_alias.jsonl"),
            "--record",
            str(rec_json),
            "--candidates",
            str(cand_json),
            "--json",
        ],
    )
    assert r_exp_alias.exit_code == int(ExitCode.BLOCKED_EVALUATION)
    assert json.loads(r_exp_alias.output)["confirmatory_eligible"] is False


def test_diagnose_info_value_and_failure_audit_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. diagnose info-value: frozen-field control catches non-dynamic gain (exit 2)
    st_blocked_csv = tmp_path / "stations_frozen.csv"
    pd.DataFrame(
        [
            {
                "station_id": f"S{s:02d}",
                "calibrated_baseline_err": 3.0 if h % 2 == 0 else -3.0,
                "dynamic_model_err": 2.0 if h % 2 == 0 else -2.0,
                "frozen_preissue_err": 1.98 if h % 2 == 0 else -1.98,
            }
            for s in range(6)
            for h in range(6)
        ]
    ).to_csv(st_blocked_csv, index=False)

    r_iv = runner.invoke(main, ["diagnose", "info-value", str(st_blocked_csv), "--json"])
    r_iv_alias = runner.invoke(main, ["info-value", str(st_blocked_csv), "--json"])
    assert r_iv.exit_code == int(ExitCode.BLOCKED_EVALUATION)
    assert r_iv_alias.exit_code == r_iv.exit_code
    p_iv = json.loads(r_iv.output)
    assert p_iv == json.loads(r_iv_alias.output)
    assert p_iv["verdict"] == "FROZEN_FIELD_EXPLAINS_GAIN"

    # 2. diagnose info-value: clear dynamic skill gain beats both baseline & frozen field (exit 0)
    st_ok_csv = tmp_path / "stations_dynamic.csv"
    pd.DataFrame(
        [
            {
                "station_id": f"S{s:02d}",
                "calibrated_baseline_err": 4.0 + 0.1 * s,
                "dynamic_model_err": 0.5 + 0.05 * s,
                "frozen_preissue_err": 3.8 + 0.1 * s,
            }
            for s in range(8)
            for _h in range(6)
        ]
    ).to_csv(st_ok_csv, index=False)
    r_iv_ok = runner.invoke(main, ["diagnose", "info-value", str(st_ok_csv), "--json"])
    assert r_iv_ok.exit_code == int(ExitCode.OK), r_iv_ok.output
    assert json.loads(r_iv_ok.output)["verdict"] == "DYNAMIC_SKILL_SUPPORTED"

    # 3. diagnose failure-audit (exit 0 + alias parity)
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
    r_fa = runner.invoke(main, ["diagnose", "failure-audit", str(inc_csv), "--json"])
    r_fa_alias = runner.invoke(main, ["failure-audit", str(inc_csv), "--json"])
    assert r_fa.exit_code == int(ExitCode.OK), r_fa.output
    assert r_fa_alias.exit_code == r_fa.exit_code
    p_fa = json.loads(r_fa.output)
    assert p_fa == json.loads(r_fa_alias.output)
    assert len(p_fa["findings"]) >= 2


def test_diagnose_summarize_end_to_end_and_alias_parity(tmp_path: Path) -> None:
    runner = CliRunner()

    # Clean empty runs directory -> exit 0 with planned arms accounted for as missing
    clean_runs = tmp_path / "clean_runs"
    clean_runs.mkdir()
    r_ok = runner.invoke(
        main,
        [
            "diagnose",
            "summarize",
            str(clean_runs),
            "--inventory",
            str(REPO_INVENTORY),
            "--out",
            str(tmp_path / "report_ok"),
            "--json",
        ],
    )
    assert r_ok.exit_code == int(ExitCode.OK), r_ok.output
    p_ok = json.loads(r_ok.output)
    assert p_ok["exit_code"] == int(ExitCode.OK)
    assert p_ok["has_corrupt_or_inconsistent_bundles"] is False
    assert p_ok["planned_arm_count"] == 23

    # Synthetic demo dropped into runs dir -> fail-closed exit 4 (INTEGRITY_FAILURE)
    bad_runs = tmp_path / "bad_runs"
    bad_runs.mkdir()
    build_triage_mini_demo_bundle(bad_runs / "e5_demo.firebundle", faulty=False)

    r_diag = runner.invoke(
        main,
        [
            "diagnose",
            "summarize",
            str(bad_runs),
            "--inventory",
            str(REPO_INVENTORY),
            "--out",
            str(tmp_path / "report_bad_diag"),
            "--json",
        ],
    )
    r_alias = runner.invoke(
        main,
        [
            "summarize-suite",
            str(bad_runs),
            "--inventory",
            str(REPO_INVENTORY),
            "--out",
            str(tmp_path / "report_bad_alias"),
            "--json",
        ],
    )
    assert r_diag.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    assert r_alias.exit_code == int(ExitCode.INTEGRITY_FAILURE)
    p_diag = json.loads(r_diag.output)
    p_alias = json.loads(r_alias.output)
    assert p_diag["has_corrupt_or_inconsistent_bundles"] is True
    assert p_diag["evaluated_arm_count"] == 0
    assert p_diag["error_rows"][0]["error_type"] == "SYNTHETIC_DEMO_SUBSTITUTION"
    assert p_alias["error_rows"][0]["error_type"] == "SYNTHETIC_DEMO_SUBSTITUTION"
