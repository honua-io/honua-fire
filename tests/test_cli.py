"""Tests for the honua-fire command-line shell over steps.py (rule R12)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from prior_helper import example_policy, example_prior_work, write_example_policy

from honua_fire import steps
from honua_fire.cli import build_parser, main, open_session
from honua_fire.contract import (
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
    canonical_json,
    cluster_digest,
)
from honua_fire.enrolment import make_enrolment, write_enrolment
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import default_policy
from honua_fire.predictions import (
    make_predictions,
    make_truth,
    read_truth,
    write_predictions,
    write_truth,
)
from honua_fire.run import Area, Fold, InputUse, RunPlan, RunRecord
from honua_fire.workspace import LEDGER_NAME, open_workspace

_AT_DECLARE = datetime(2026, 7, 1, 10, 0, 1, 123456, tzinfo=UTC)
_AT_EVAL = datetime(2026, 7, 1, 12, 30, 5, 654321, tzinfo=UTC)
_VALID = datetime(2026, 7, 1, 18, 0, tzinfo=UTC)
_ISSUED = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_DATA_FROM = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
_DATA_TO = datetime(2026, 7, 1, 6, 0, tzinfo=UTC)
_LABELS_UNTIL = datetime(2026, 6, 30, 0, 0, tzinfo=UTC)
_HEX_A = "a" * 64
_HEX_B = "b" * 64


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(canonical_json(doc) + "\n", encoding="utf-8")


def _snapshot_tree(root: Path) -> dict[str, bytes | str]:
    snap: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            snap[rel] = f"symlink:{path.readlink()}"
        elif path.is_dir():
            snap[rel] = "dir"
        else:
            snap[rel] = path.read_bytes()
    return snap


def _build_study(
    ws_dir: Path,
    *,
    fitted: bool = False,
    cand_offset: float = 0.1,
    base_offsets: list[float] | None = None,
    bar: float = 0.2,
    null_shape: Shape = Shape.NORMAL,
    plan_model_card: str | None = None,
) -> dict[str, Any]:
    """Write a complete, valid study into ws_dir for CLI and steps.py comparisons."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    clusters = [f"fire:c{i:02d}" for i in range(6)]
    if base_offsets is None:
        base_offsets = [1.0 + 0.05 * i for i in range(6)]
    unit_ids: list[str] = []
    cluster_ids: list[str] = []
    truth_vals: list[float] = []
    cand_preds: list[float] = []
    base_preds: list[float] = []
    for i, cid in enumerate(clusters):
        for j in range(2):
            unit_ids.append(f"u:{i}_{j}")
            cluster_ids.append(cid)
            t_val = float(10 + i + j)
            truth_vals.append(t_val)
            cand_preds.append(t_val + cand_offset)
            base_preds.append(t_val + base_offsets[i])

    enrolment = make_enrolment(
        {
            "unit_id": unit_ids,
            "cluster_id": cluster_ids,
            "valid_at": [_VALID] * len(unit_ids),
            "decide_by": [_ISSUED] * len(unit_ids),
        }
    )
    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id="c_cli",
        study_id="study_cli",
        question="Does cand reduce MAE compared with base on fuel moisture?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=null_shape),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
    )
    if plan_model_card is None:
        plan = RunPlan(
            model_card=None,
            model_inputs=(),
            input_sources=("gfs",),
            variables=(),
            area=None,
            lead_hours=(),
            valid_from=_VALID,
            valid_to=_VALID,
        )
        weights_sha = None
        weights_lic = None
    else:
        card = load_model_cards()[plan_model_card]
        plan = RunPlan(
            model_card=plan_model_card,
            model_inputs=tuple(inp.source for inp in card.inputs),
            input_sources=tuple(inp.source for inp in card.inputs),
            variables=(card.outputs.variables[0],),
            area=Area(west=-120.0, south=35.0, east=-115.0, north=40.0),
            lead_hours=(6,) if card.lead is not None else (),
            valid_from=_VALID,
            valid_to=_VALID,
        )
        weights_sha = card.weights.sha256 or _HEX_A
        weights_lic = card.licence

    folds = (
        Fold(
            scored=tuple(clusters),
            fitted_on=("fire:train0",) if fitted else (),
            labels_until=_LABELS_UNTIL if fitted else None,
        ),
    )
    inputs = tuple(
        InputUse(
            source=src,
            data_from=_DATA_FROM,
            data_to=_DATA_TO,
            latest_offset_hours=-6.0,
            digest=_HEX_B,
        )
        for src in plan.input_sources
    )
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id="run_cli",
        plan=plan,
        started_at=_DATA_TO,
        finished_at=_ISSUED,
        code_version="0.1.0",
        code_digest=_HEX_A,
        weights_sha256=weights_sha,
        weights_licence=weights_lic,
        fitted=fitted,
        label_version="lbl_v1" if fitted else None,
        folds=folds,
        inputs=inputs,
        seed=7,
        device="cpu",
        synthetic=False,
        cost=None,
    )
    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID] * (2 * len(unit_ids)),
            "issued_at": [_ISSUED] * (2 * len(unit_ids)),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=False,
        run_id="run_cli",
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    _write_json(ws_dir / "contract.json", contract.model_dump(mode="json"))
    _write_json(ws_dir / "plan.json", plan.model_dump(mode="json"))
    _write_json(ws_dir / "record.json", record.model_dump(mode="json"))
    write_enrolment(enrolment, ws_dir / "enrolment.parquet")
    write_predictions(preds, ws_dir / "preds.parquet")
    write_truth(truth, ws_dir / "truth.parquet")
    return {"contract": contract, "plan": plan, "record": record, "preds": preds, "truth": truth}


def _add_clean_reruns(ws_dir: Path, study: dict[str, Any], canary_dir: Path) -> list[list[str]]:
    """Create a control rerun and answer reruns matching every canary truth file."""
    record: RunRecord = study["record"]
    preds = study["preds"]
    pairs: list[list[str]] = []

    def _write_rerun(rid: str, label_ver: str) -> list[str]:
        r_rec = record.model_copy(update={"run_id": rid, "label_version": label_ver})
        cols = {name: preds.table[name].to_pylist() for name in preds.table.column_names}
        r_preds = make_predictions(cols, units=preds.units, synthetic=False, run_id=rid)
        rec_name = f"{rid}.json"
        pred_name = f"{rid}.parquet"
        _write_json(ws_dir / rec_name, r_rec.model_dump(mode="json"))
        write_predictions(r_preds, ws_dir / pred_name)
        return [rec_name, pred_name]

    pairs.append(_write_rerun("rerun_control", study["truth"].label_version))
    for idx, truth_file in enumerate(sorted(canary_dir.glob("*.parquet"))):
        t_obj = read_truth(truth_file)
        pairs.append(_write_rerun(f"rerun_ans_{idx}", t_obj.label_version))
    return pairs


def _run_cli(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    *,
    clock: Any = None,
) -> tuple[int, str, str]:
    code = main(argv, clock=clock)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_parser_exposes_exact_commands_and_options() -> None:
    """R12: build_parser exposes exactly the nine commands and options of docs/API.md."""
    parser = build_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    top_opts = {opt for action in parser._actions for opt in action.option_strings}
    assert top_opts == {"-h", "--help", "--workspace", "--policy"}
    assert parser.get_default("workspace") == "."
    assert parser.get_default("policy") is None

    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    choices = sub_actions[0].choices
    expected_options = {
        "declare": {"-h", "--help"},
        "check-fit": {"-h", "--help"},
        "check-run": {"-h", "--help", "--enrolment"},
        "canary": {"-h", "--help"},
        "evaluate": {"-h", "--help", "--enrolment", "--truth", "--rerun"},
        "bundle": {
            "-h",
            "--help",
            "--enrolment",
            "--truth",
            "--rerun",
            "--out",
            "--without-truth",
        },
        "replay": {"-h", "--help"},
        "report": {"-h", "--help"},
        "check-report": {"-h", "--help"},
        "demo": {"-h", "--help"},
        "questions": {"-h", "--help"},
        "anchor": {"-h", "--help"},
        "check-anchor": {"-h", "--help"},
        "telemetry": {"-h", "--help"},
        "propose": {"-h", "--help"},
        "sources": {"-h", "--help"},
        "studies": {"-h", "--help"},
    }
    expected_positionals = {
        "declare": ["contract"],
        "check-fit": ["contract", "plan"],
        "check-run": ["contract", "record", "predictions"],
        "canary": ["record", "truth", "out"],
        "evaluate": ["contract", "record", "predictions"],
        "bundle": ["contract", "record", "predictions"],
        "replay": ["bundle"],
        "report": ["bundle", "out"],
        "check-report": ["text", "bundles"],
        "demo": ["case"],
        "questions": ["out"],
        "anchor": ["out"],
        "check-anchor": ["statement"],
        "telemetry": [],
        "propose": ["candidates"],
        "sources": [],
        "studies": [],
    }
    assert set(choices) == set(expected_options)
    for name, sub in choices.items():
        opts = {opt for action in sub._actions for opt in action.option_strings}
        pos = [action.dest for action in sub._actions if not action.option_strings]
        assert opts == expected_options[name], f"{name}: options {opts}"
        assert pos == expected_positionals[name], f"{name}: positionals {pos}"


def test_all_nine_commands_match_steps_py_and_clock_timestamps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: every CLI command matches steps.py JSON and writes the clock time to the ledger."""
    ws_cli = tmp_path / "ws_cli"
    ws_direct = tmp_path / "ws_direct"
    study_cli = _build_study(ws_cli, fitted=True)
    study_direct = _build_study(ws_direct, fitted=True)
    pol = write_example_policy(tmp_path / "policy.json")
    sess = steps.Session(workspace=open_workspace(ws_direct), policy=example_policy())
    w_flag = ["--workspace", str(ws_cli), "--policy", str(pol)]

    # 1. declare
    code, out, err = _run_cli(
        capsys, [*w_flag, "declare", "contract.json"], clock=lambda: _AT_DECLARE
    )
    direct = steps.declare(sess, "contract.json", at=_AT_DECLARE)
    assert code == 0 and err == ""
    assert out == canonical_json(direct.model_dump(mode="json")) + "\n"
    assert json.loads(out) == direct.model_dump(mode="json")

    # 2. check-fit
    code, out, err = _run_cli(capsys, [*w_flag, "check-fit", "contract.json", "plan.json"])
    direct = steps.check_fit(sess, "contract.json", "plan.json")
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    # 3. check-run
    code, out, err = _run_cli(
        capsys,
        [
            *w_flag,
            "check-run",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
        ],
    )
    direct = steps.check_run(
        sess, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
    )
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    # 4. canary
    code, out, err = _run_cli(
        capsys, [*w_flag, "canary", "record.json", "truth.parquet", "canaries"]
    )
    direct = steps.canary(sess, "record.json", "truth.parquet", "canaries")
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    reruns_cli = _add_clean_reruns(ws_cli, study_cli, ws_cli / "canaries")
    reruns_direct = _add_clean_reruns(ws_direct, study_direct, ws_direct / "canaries")
    rerun_flags = [arg for pair in reruns_cli for arg in ("--rerun", pair[0], pair[1])]
    rerun_tuples = tuple((r, p) for r, p in reruns_direct)

    # 5. evaluate
    code, out, err = _run_cli(
        capsys,
        [
            *w_flag,
            "evaluate",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
            *rerun_flags,
        ],
        clock=lambda: _AT_EVAL,
    )
    direct = steps.evaluate(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=rerun_tuples,
        at=_AT_EVAL,
    )
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    # Ledger timestamps come from the supplied clock
    ledger_lines = [
        json.loads(line) for line in (ws_cli / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
    ]
    assert [entry["kind"] for entry in ledger_lines] == ["declare", "look", "result"]
    assert ledger_lines[0]["ts"] == "2026-07-01T10:00:01.123456Z"
    assert ledger_lines[1]["ts"] == "2026-07-01T12:30:05.654321Z"
    assert ledger_lines[2]["ts"] == "2026-07-01T12:30:05.654321Z"

    # 6. bundle
    code, out, err = _run_cli(
        capsys,
        [
            *w_flag,
            "bundle",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
            *rerun_flags,
            "--out",
            "study.firebundle",
        ],
    )
    direct = steps.bundle(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=rerun_tuples,
        out="study.firebundle",
    )
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    # 7. replay
    code, out, err = _run_cli(capsys, [*w_flag, "replay", "study.firebundle"])
    direct = steps.replay(sess, "study.firebundle")
    assert code == 0 and err == ""
    # Bundle bytes may differ in zip timestamps, so compare structural fields and ledger head
    cli_replay = json.loads(out)
    direct_replay = direct.model_dump(mode="json")
    assert cli_replay["receipt"]["bundle_sha256"] == direct_replay["receipt"]["bundle_sha256"]
    assert cli_replay == direct_replay

    # 8. report
    code, out, err = _run_cli(capsys, [*w_flag, "report", "study.firebundle", "report.md"])
    direct = steps.report(sess, "study.firebundle", "report.md")
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")

    # 9. check-report
    code, out, err = _run_cli(capsys, [*w_flag, "check-report", "report.md", "study.firebundle"])
    direct = steps.check_report(sess, "report.md", ("study.firebundle",))
    assert code == 0 and err == ""
    assert json.loads(out) == direct.model_dump(mode="json")


def test_full_cli_only_chain_without_direct_steps_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: full study chain declare through check-report runs via CLI with default workspace."""
    ws = tmp_path / "chain_ws"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "chain_policy.json")
    monkeypatch.chdir(ws)

    assert (
        _run_cli(
            capsys, ["--policy", str(pol), "declare", "contract.json"], clock=lambda: _AT_DECLARE
        )[0]
        == 0
    )
    assert _run_cli(capsys, ["check-fit", "contract.json", "plan.json"])[0] == 0
    assert (
        _run_cli(
            capsys,
            [
                "check-run",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
            ],
        )[0]
        == 0
    )
    code, out, err = _run_cli(
        capsys,
        [
            "evaluate",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
        ],
        clock=lambda: _AT_EVAL,
    )
    assert code == 0 and err == ""
    assert json.loads(out)["claim"]["verdict"] == "SUPERIOR"
    assert (
        _run_cli(
            capsys,
            [
                "bundle",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
                "--truth",
                "truth.parquet",
                "--out",
                "out.firebundle",
            ],
        )[0]
        == 0
    )
    code, out, _ = _run_cli(capsys, ["replay", "out.firebundle"])
    assert code == 0
    assert json.loads(out)["receipt"]["level"] == "L2_RECOMPUTED"
    assert _run_cli(capsys, ["report", "out.firebundle", "summary.md"])[0] == 0
    code, out, _ = _run_cli(capsys, ["check-report", "summary.md", "out.firebundle"])
    assert code == 0
    assert json.loads(out)["findings"] == []


def test_exit_code_3_for_failed_check_bad_bundle_and_unbacked_report_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: exit code 3 on failed check, bundle with problem, or report with unbacked number."""
    ws = tmp_path / "ws_exit3"
    _build_study(ws, fitted=False, plan_model_card="corrdiff_us_gefs_hrrr")
    pol = write_example_policy(tmp_path / "fail_policy.json")
    w = ["--workspace", str(ws), "--policy", str(pol)]

    # Failed check in check-fit (nvidia-ai-foundation-models-community not in DEFAULT_LICENCES)
    code, out, err = _run_cli(capsys, [*w, "check-fit", "contract.json", "plan.json"])
    assert code == 3 and err == ""
    parsed = json.loads(out)
    assert any(c["check"] == "fit.licence" and c["status"] == "FAIL" for c in parsed["checks"])

    # Failed check in evaluate (INVALID_EVALUATION because fit.licence fails)
    assert _run_cli(capsys, [*w, "declare", "contract.json"], clock=lambda: _AT_DECLARE)[0] == 0
    code, out, err = _run_cli(
        capsys,
        [
            *w,
            "evaluate",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
        ],
        clock=lambda: _AT_EVAL,
    )
    assert code == 3 and err == ""
    assert json.loads(out)["claim"]["verdict"] == "INVALID_EVALUATION"

    # Bundle with a problem in replay
    (ws / "corrupt.firebundle").write_bytes(b"not a zip")
    code, out, err = _run_cli(capsys, [*w, "replay", "corrupt.firebundle"])
    assert code == 3 and err == ""
    assert json.loads(out)["receipt"]["problems"]

    # Report with a number the bundle does not hold
    assert (
        _run_cli(
            capsys,
            [
                *w,
                "bundle",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
                "--truth",
                "truth.parquet",
                "--out",
                "valid.firebundle",
            ],
        )[0]
        == 0
    )
    (ws / "bad_prose.md").write_text("The model improved accuracy by 42.5%.\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, [*w, "check-report", "bad_prose.md", "valid.firebundle"])
    assert code == 3 and err == ""
    assert any(f["text"] == "42.5%" for f in json.loads(out)["findings"])


def test_inconclusive_inferior_and_insufficient_evidence_return_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: INCONCLUSIVE, INFERIOR, and INSUFFICIENT_EVIDENCE without FAIL checks return 0."""
    cases = (
        ("inc", 0.1, [0.1, 0.2, 0.3, 0.05, 0.25, 0.15], 0.5, False, "INCONCLUSIVE"),
        ("inf", 1.5, [0.1, 0.2, 0.15, 0.3, 0.25, 0.05], 0.2, False, "INFERIOR"),
        ("insuff", 0.1, [1.0, 1.05, 1.1, 1.15, 1.2, 1.25], 0.2, True, "INSUFFICIENT_EVIDENCE"),
    )
    for tag, cand_off, offsets, bar, fitted, expected_verdict in cases:
        ws = tmp_path / f"ws_{tag}"
        _build_study(ws, fitted=fitted, cand_offset=cand_off, base_offsets=offsets, bar=bar)
        pol = write_example_policy(tmp_path / f"pol_{tag}.json")
        w = ["--workspace", str(ws), "--policy", str(pol)]
        assert _run_cli(capsys, [*w, "declare", "contract.json"], clock=lambda: _AT_DECLARE)[0] == 0
        # For fitted=True with no reruns, split.label_canary is NOT_RUN -> INSUFFICIENT_EVIDENCE
        code, out, err = _run_cli(
            capsys,
            [
                *w,
                "evaluate",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
                "--truth",
                "truth.parquet",
            ],
            clock=lambda: _AT_EVAL,
        )
        assert code == 0 and err == ""
        assert json.loads(out)["claim"]["verdict"] == expected_verdict


def test_refusals_return_1_write_stderr_json_and_leave_workspace_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: refusals return 1 with stderr JSON, empty stdout, and unchanged workspace and ledger."""
    ws = tmp_path / "ws_refuse"
    _build_study(ws, fitted=False)
    outside = tmp_path / "outside_contract.json"
    outside.write_text((ws / "contract.json").read_text(encoding="utf-8"), encoding="utf-8")
    (ws / "bad_contract.json").write_text('{"schema_version":"bad"}\n', encoding="utf-8")
    w = ["--workspace", str(ws)]

    refusal_cases = (
        ("missing_file", [*w, "declare", "does_not_exist.json"], "FileNotFoundError"),
        ("outside_place", [*w, "declare", "../outside_contract.json"], "StepError"),
        ("bad_contract", [*w, "declare", "bad_contract.json"], "ValidationError"),
        (
            "eval_before_declare",
            [
                *w,
                "evaluate",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
                "--truth",
                "truth.parquet",
            ],
            "LedgerError",
        ),
        (
            "missing_workspace",
            ["--workspace", str(tmp_path / "no_such_dir"), "declare", "contract.json"],
            "ValueError",
        ),
    )
    for label, argv, expected_error in refusal_cases:
        before = _snapshot_tree(ws)
        code, out, err = _run_cli(capsys, argv, clock=lambda: _AT_EVAL)
        assert code == 1, label
        assert out == "", label
        doc = json.loads(err)
        assert err == canonical_json(doc) + "\n", label
        assert set(doc) == {"error", "message"}, label
        assert doc["error"] == expected_error, (label, doc)
        assert doc["message"], label
        after = {k: v for k, v in _snapshot_tree(ws).items() if k != "attempts.jsonl"}
        assert after == {k: v for k, v in before.items() if k != "attempts.jsonl"}, label


@pytest.mark.parametrize(
    "bad_argv",
    [
        [],
        ["unknown-command"],
        ["declare", "contract.json", "--unknown-option"],
        ["check-run", "contract.json", "record.json", "preds.parquet"],
        ["evaluate", "contract.json", "record.json", "preds.parquet"],
        ["bundle", "contract.json", "record.json", "preds.parquet", "--out", "b.firebundle"],
        ["bundle", "contract.json", "record.json", "preds.parquet", "--enrolment", "e.parquet"],
        ["declare", "contract.json", "--workspace", "."],
        ["--work", ".", "declare", "contract.json"],
    ],
)
def test_bad_command_line_raises_system_exit_2(
    bad_argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: unknown command, unknown option, or missing required flag raises SystemExit(2)."""
    with pytest.raises(SystemExit) as exc_info:
        main(bad_argv)
    assert exc_info.value.code == 2
    capsys.readouterr()


def test_rerun_order_and_without_truth_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: repeated --rerun preserves argument order and --without-truth omits truth.parquet."""
    parsed = build_parser().parse_args(
        [
            "evaluate",
            "c.json",
            "r.json",
            "p.parquet",
            "--enrolment",
            "e.parquet",
            "--rerun",
            "r1.json",
            "p1.parquet",
            "--rerun",
            "r2.json",
            "p2.parquet",
        ]
    )
    assert parsed.rerun == [["r1.json", "p1.parquet"], ["r2.json", "p2.parquet"]]

    ws = tmp_path / "ws_no_truth"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "no_truth_policy.json")
    w = ["--workspace", str(ws), "--policy", str(pol)]
    assert _run_cli(capsys, [*w, "declare", "contract.json"], clock=lambda: _AT_DECLARE)[0] == 0
    assert (
        _run_cli(
            capsys,
            [
                *w,
                "evaluate",
                "contract.json",
                "record.json",
                "preds.parquet",
                "--enrolment",
                "enrolment.parquet",
                "--truth",
                "truth.parquet",
            ],
            clock=lambda: _AT_EVAL,
        )[0]
        == 0
    )
    code, out, err = _run_cli(
        capsys,
        [
            *w,
            "bundle",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
            "--out",
            "redacted.firebundle",
            "--without-truth",
        ],
    )
    assert code == 0 and err == ""
    assert json.loads(out)["written"] == ["redacted.firebundle"]
    with zipfile.ZipFile(ws / "redacted.firebundle", "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert "truth.parquet" not in names
    assert manifest["truth_included"] is False
    assert manifest["truth_digest"] is not None

    code, out, err = _run_cli(capsys, [*w, "replay", "redacted.firebundle"])
    assert code == 0 and err == ""
    replay_doc = json.loads(out)
    assert replay_doc["receipt"]["level"] == "L1_INTACT"
    assert replay_doc["receipt"]["problems"] == []
    assert replay_doc["receipt"]["notes"]


def test_policy_outside_workspace_allowed_and_inside_or_linked_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: --policy outside workspace turns fit.licence to PASS; inside or symlink is refused."""
    ws = tmp_path / "ws_policy"
    _build_study(ws, fitted=False, plan_model_card="corrdiff_us_gefs_hrrr")
    policy_doc = {
        "licences_allowed": ["noaa-nodd", "nvidia-ai-foundation-models-community"],
        "network_hosts": [],
        "spend_cap_usd": 0.0,
    }
    out_dir = tmp_path / "outside_pol"
    out_dir.mkdir()
    outside_policy = out_dir / "policy.json"
    _write_json(outside_policy, policy_doc)

    # Under default policy, corrdiff_us_gefs_hrrr fails fit.licence (exit 3)
    code, out, err = _run_cli(
        capsys, ["--workspace", str(ws), "check-fit", "contract.json", "plan.json"]
    )
    assert code == 3 and err == ""
    assert any(
        c["check"] == "fit.licence" and c["status"] == "FAIL" for c in json.loads(out)["checks"]
    )

    # Under --policy outside workspace, fit.licence turns to PASS (exit 0)
    code, out, err = _run_cli(
        capsys,
        [
            "--workspace",
            str(ws),
            "--policy",
            str(outside_policy),
            "check-fit",
            "contract.json",
            "plan.json",
        ],
    )
    assert code == 0 and err == ""
    assert all(c["status"] == "PASS" for c in json.loads(out)["checks"])

    # Same policy file inside the workspace -> refused with exit 1
    inside_policy = ws / "policy.json"
    _write_json(inside_policy, policy_doc)
    # Symlink inside workspace pointing to outside policy -> refused with exit 1
    link_inside_to_outside = ws / "link_out_policy.json"
    link_inside_to_outside.symlink_to(outside_policy)
    # Symlink outside workspace pointing to inside policy -> refused with exit 1
    link_outside_to_inside = out_dir / "link_in_policy.json"
    link_outside_to_inside.symlink_to(inside_policy)
    # Directory symlink inside workspace pointing to outside dir -> refused with exit 1
    dir_link_inside = ws / "pol_dir_link"
    dir_link_inside.symlink_to(out_dir)

    for bad_policy in (
        inside_policy,
        link_inside_to_outside,
        link_outside_to_inside,
        dir_link_inside / "policy.json",
    ):
        before = _snapshot_tree(ws)
        code, out, err = _run_cli(
            capsys,
            [
                "--workspace",
                str(ws),
                "--policy",
                str(bad_policy),
                "check-fit",
                "contract.json",
                "plan.json",
            ],
        )
        assert code == 1, bad_policy
        assert out == "", bad_policy
        doc = json.loads(err)
        assert doc["error"] == "ValueError", doc
        assert _snapshot_tree(ws) == before


def test_installed_console_script_entry_point_help_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: installed honua-fire console_scripts entry point exits 0 on --help."""
    matches = [
        ep
        for ep in importlib.metadata.entry_points(group="console_scripts")
        if ep.name == "honua-fire"
    ]
    assert len(matches) == 1
    assert matches[0].value == "honua_fire.cli:main"
    entry_fn = matches[0].load()
    monkeypatch.setattr(sys, "argv", ["honua-fire", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        entry_fn()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "honua-fire" in captured.out
    assert captured.err == ""


def test_unexpected_non_value_or_os_error_is_not_caught(tmp_path: Path) -> None:
    """R12: unexpected exceptions that are neither ValueError nor OSError propagate uncaught."""
    ws = tmp_path / "ws_fault"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "fault_policy.json")

    def _bad_clock() -> datetime:
        raise RuntimeError("clock fault")

    with pytest.raises(RuntimeError, match="clock fault"):
        main(
            ["--workspace", str(ws), "--policy", str(pol), "declare", "contract.json"],
            clock=_bad_clock,
        )


def test_open_session_accepts_outside_policy_and_outside_symlink_and_refuses_bad_args(
    tmp_path: Path,
) -> None:
    """R12: open_session accepts default, outside file, and outside link; refuses bad inputs."""
    ws = tmp_path / "ws_open"
    ws.mkdir()
    out_dir = tmp_path / "out_pol"
    out_dir.mkdir()
    policy_doc = {
        "licences_allowed": ["apache-2.0", "noaa-nodd"],
        "network_hosts": [],
        "spend_cap_usd": 0.0,
    }
    outside_policy = out_dir / "policy.json"
    _write_json(outside_policy, policy_doc)
    outside_link = out_dir / "policy_link.json"
    outside_link.symlink_to(outside_policy)
    outside_dir_link = tmp_path / "out_dir_link"
    outside_dir_link.symlink_to(out_dir)

    # Default policy
    sess_default = open_session(str(ws), None)
    assert sess_default.workspace.root == ws.resolve()
    assert sess_default.policy == default_policy()

    # Plain outside policy file
    sess_out = open_session(str(ws), str(outside_policy))
    assert sess_out.policy.licences_allowed == ("apache-2.0", "noaa-nodd")

    # Outside symlink pointing to outside policy file (owed from stage 5b)
    sess_link = open_session(str(ws), str(outside_link))
    assert sess_link.policy == sess_out.policy

    # Outside policy reached through outside directory symlink
    sess_dir_link = open_session(str(ws), str(outside_dir_link / "policy.json"))
    assert sess_dir_link.policy == sess_out.policy

    # Inside file, link inside->outside, link outside->inside, and dir link inside->outside
    inside_policy = ws / "policy.json"
    _write_json(inside_policy, policy_doc)
    link_in_to_out = ws / "link_out.json"
    link_in_to_out.symlink_to(outside_policy)
    link_out_to_in = out_dir / "link_in.json"
    link_out_to_in.symlink_to(inside_policy)
    dir_link_in = ws / "dir_link"
    dir_link_in.symlink_to(out_dir)
    for bad_policy in (
        str(inside_policy),
        str(link_in_to_out),
        str(link_out_to_in),
        str(dir_link_in / "policy.json"),
    ):
        with pytest.raises(ValueError, match="outside workspace"):
            open_session(str(ws), bad_policy)

    # Missing policy file outside workspace raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        open_session(str(ws), str(out_dir / "missing.json"))

    # Missing workspace folder or empty path raises ValueError
    with pytest.raises(ValueError):
        open_session(str(tmp_path / "missing_ws"), None)
    with pytest.raises(ValueError):
        open_session("   ", None)
    with pytest.raises(ValueError):
        open_session(str(ws), "   ")

    # Arguments of the wrong kind raise ValueError
    for bad_ws in (ws, 123, None, True, b"."):
        with pytest.raises(ValueError):
            open_session(bad_ws, None)  # type: ignore[arg-type]
    for bad_pol in (outside_policy, 123, False, ["policy.json"]):
        with pytest.raises(ValueError):
            open_session(str(ws), bad_pol)  # type: ignore[arg-type]


def test_cli_questions_anchor_and_check_anchor_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1, R7: CLI questions, anchor, and check-anchor read ledger and return exact exit codes."""
    from honua_fire.audit import AnchorCheck, anchor_statement, render_register
    from honua_fire.contract import sha256_hex
    from honua_fire.ledger import read_ledger

    ws = tmp_path / "ws_audit_cli"
    _build_study(ws, fitted=False)
    w_flag = ["--workspace", str(ws)]

    # Empty ledger: questions without OUT returns empty list and does not create ledger
    code, out, err = _run_cli(capsys, [*w_flag, "questions"])
    assert code == 0 and err == ""
    assert json.loads(out) == {"step": "questions", "questions": []}
    assert not (ws / LEDGER_NAME).exists()

    # Empty ledger: anchor writes empty statement and check-anchor passes with exit 0
    code, out, err = _run_cli(capsys, [*w_flag, "anchor", "anchor_empty.json"])
    assert code == 0 and err == ""
    empty_bytes = (ws / "anchor_empty.json").read_bytes()
    assert empty_bytes == anchor_statement(())
    assert json.loads(out) == {
        "step": "anchor",
        "written": ["anchor_empty.json"],
        "sha256": sha256_hex(empty_bytes),
    }

    # Declare, anchor, then evaluate so ledger grows after the anchor
    pol = write_example_policy(tmp_path / "audit_policy.json")
    code, _, err = _run_cli(
        capsys,
        [*w_flag, "--policy", str(pol), "declare", "contract.json"],
        clock=lambda: _AT_DECLARE,
    )
    assert code == 0 and err == ""
    ledger_before_anchor = (ws / LEDGER_NAME).read_bytes()

    code, out, err = _run_cli(capsys, [*w_flag, "anchor", "anchor_declared.json"])
    assert code == 0 and err == ""
    decl_stmt = (ws / "anchor_declared.json").read_bytes()
    assert json.loads(out) == {
        "step": "anchor",
        "written": ["anchor_declared.json"],
        "sha256": sha256_hex(decl_stmt),
    }
    assert (ws / LEDGER_NAME).read_bytes() == ledger_before_anchor

    code, _, err = _run_cli(
        capsys,
        [
            *w_flag,
            "evaluate",
            "contract.json",
            "record.json",
            "preds.parquet",
            "--enrolment",
            "enrolment.parquet",
            "--truth",
            "truth.parquet",
        ],
        clock=lambda: _AT_EVAL,
    )
    assert code == 0 and err == ""
    ledger_after_eval = (ws / LEDGER_NAME).read_bytes()

    # questions with OUT prints JSON (no written key) and writes Markdown register
    code, out, err = _run_cli(capsys, [*w_flag, "questions", "register.md"])
    assert code == 0 and err == ""
    q_doc = json.loads(out)
    assert set(q_doc) == {"step", "questions"}
    assert q_doc["step"] == "questions"
    assert len(q_doc["questions"]) == 1
    assert q_doc["questions"][0]["contract_id"] == "c_cli"
    assert q_doc["questions"][0]["looks_with_truth"] == 1
    assert q_doc["questions"][0]["reported"] is True
    assert (ws / "register.md").read_text(encoding="utf-8") == render_register(
        read_ledger(ws / LEDGER_NAME)
    )
    assert (ws / LEDGER_NAME).read_bytes() == ledger_after_eval

    # check-anchor passes (exit 0) for earlier anchor after lines were added
    code, out, err = _run_cli(capsys, [*w_flag, "check-anchor", "anchor_declared.json"])
    assert code == 0 and err == ""
    chk_pass = json.loads(out)
    assert chk_pass["step"] == "check-anchor"
    assert set(chk_pass["check"]) == {"check", "status", "reason"}
    parsed_pass = AnchorCheck.model_validate_json(canonical_json(chk_pass["check"]))
    assert parsed_pass.check == "ledger.anchor"
    assert parsed_pass.status.value == "PASS"
    assert (ws / LEDGER_NAME).read_bytes() == ledger_after_eval

    # check-anchor fails (exit 3) for a statement with an extra key
    bad_doc = {**json.loads(decl_stmt.decode("utf-8")), "extra": 1}
    (ws / "bad_anchor.json").write_bytes((canonical_json(bad_doc) + "\n").encode("utf-8"))
    code, out, err = _run_cli(capsys, [*w_flag, "check-anchor", "bad_anchor.json"])
    assert code == 3 and err == ""
    chk_fail = json.loads(out)
    assert chk_fail["step"] == "check-anchor"
    assert set(chk_fail["check"]) == {"check", "status", "reason"}
    parsed_fail = AnchorCheck.model_validate_json(canonical_json(chk_fail["check"]))
    assert parsed_fail.check == "ledger.anchor"
    assert parsed_fail.status.value == "FAIL"
    assert parsed_fail.reason


def test_cli_questions_and_anchor_replace_existing_and_refuse_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1, R7: questions refuses existing OUT; anchor replaces only valid anchor statements."""
    from honua_fire.audit import anchor_statement, render_register
    from honua_fire.contract import sha256_hex
    from honua_fire.ledger import read_ledger

    ws = tmp_path / "ws_audit_out"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "audit_out_policy.json")
    w_flag = ["--workspace", str(ws)]
    assert (
        _run_cli(
            capsys,
            [*w_flag, "--policy", str(pol), "declare", "contract.json"],
            clock=lambda: _AT_DECLARE,
        )[0]
        == 0
    )
    ledger_bytes = (ws / LEDGER_NAME).read_bytes()
    entries = read_ledger(ws / LEDGER_NAME)

    # OUT of questions creates new file, then refuses an existing file
    code, out, err = _run_cli(capsys, [*w_flag, "questions", "register.md"])
    assert code == 0 and err == ""
    assert set(json.loads(out)) == {"step", "questions"}
    assert (ws / "register.md").read_text(encoding="utf-8") == render_register(entries)
    (ws / "register.md").write_text("stale register\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, [*w_flag, "questions", "register.md"])
    assert code == 1 and out == ""
    assert json.loads(err)["error"] == "ValueError"
    assert (ws / "register.md").read_text(encoding="utf-8") == "stale register\n"

    # OUT of anchor refuses a non-anchor file, creates a new one, and replaces a valid anchor
    (ws / "not_anchor.json").write_bytes(b"stale anchor\n")
    code, out, err = _run_cli(capsys, [*w_flag, "anchor", "not_anchor.json"])
    assert code == 1 and out == ""
    assert json.loads(err)["error"] == "ValueError"
    assert (ws / "not_anchor.json").read_bytes() == b"stale anchor\n"

    (ws / "anchor_latest.json").write_bytes(anchor_statement(()))
    code, out, err = _run_cli(capsys, [*w_flag, "anchor", "anchor_latest.json"])
    assert code == 0 and err == ""
    latest_stmt = (ws / "anchor_latest.json").read_bytes()
    assert latest_stmt == anchor_statement(entries)
    assert json.loads(out) == {
        "step": "anchor",
        "written": ["anchor_latest.json"],
        "sha256": sha256_hex(latest_stmt),
    }

    # Refusals (missing file, outside workspace, overwriting ledger) return exit 1 to stderr
    for argv, expected_err in (
        ([*w_flag, "check-anchor", "missing.json"], "FileNotFoundError"),
        ([*w_flag, "check-anchor", "../outside.json"], "ValueError"),
        ([*w_flag, "anchor", "../escape.json"], "ValueError"),
        ([*w_flag, "questions", "../escape.md"], "ValueError"),
        ([*w_flag, "anchor", LEDGER_NAME], "ValueError"),
        ([*w_flag, "anchor", f"./{LEDGER_NAME}"], "ValueError"),
        ([*w_flag, "questions", LEDGER_NAME], "ValueError"),
        ([*w_flag, "questions", f"./{LEDGER_NAME}"], "ValueError"),
    ):
        code, out, err = _run_cli(capsys, argv)
        assert code == 1 and out == "", argv
        err_doc = json.loads(err)
        assert err_doc["error"] == expected_err, (argv, err_doc)
    assert (ws / LEDGER_NAME).read_bytes() == ledger_bytes


def test_cli_bundle_out_help_text() -> None:
    """R12: bundle --out help text states FILE ending in .firebundle."""
    parser = build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    bundle_parser = sub_action.choices["bundle"]
    out_action = next(a for a in bundle_parser._actions if "--out" in a.option_strings)
    assert out_action.help == "FILE ending in .firebundle"


def test_open_session_refuses_register_dir_and_studies_file_inside_workspace(
    tmp_path: Path,
) -> None:
    """R11: open_session raises PolicyError for register_dir or studies_file inside workspace."""
    from honua_fire.policy import PolicyError

    ws = tmp_path / "ws_pol_paths"
    ws.mkdir()
    reg_in = ws / "register"
    reg_in.mkdir()
    studies_in = ws / "studies.json"
    studies_in.write_text("{}", encoding="utf-8")

    for label, field_val in (
        ("reg_root", {"register_dir": str(ws.resolve())}),
        ("reg_in", {"register_dir": str(reg_in.resolve())}),
        ("studies_in", {"studies_file": str(studies_in.resolve())}),
    ):
        pol_file = tmp_path / f"{label}.json"
        _write_json(
            pol_file,
            {"licences_allowed": [], "network_hosts": [], "spend_cap_usd": 0.0, **field_val},
        )
        with pytest.raises(PolicyError):
            open_session(str(ws), str(pol_file))


def test_cli_deeply_nested_json_returns_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1: CLI declare handles 100,000 opening brackets without a traceback."""
    ws = tmp_path / "ws_deep"
    ws.mkdir()
    deep = "[" * 100_000 + "]" * 100_000
    (ws / "contract.json").write_text(deep, encoding="utf-8")
    code, out, err = _run_cli(capsys, ["--workspace", str(ws), "declare", "contract.json"])
    assert code == 1 and out == ""
    assert json.loads(err)["error"] == "ValueError"
    assert "Traceback" not in err


def _build_hindcast_pair(ws_dir: Path) -> tuple[Contract, Contract]:
    """Write a two-contract hindcast study (same study_id, family_size=2) into ws_dir."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    clusters = [f"fire:c{i:02d}" for i in range(7)]
    unit_ids: list[str] = []
    cluster_ids: list[str] = []
    truth_vals: list[float] = []
    cand_preds: list[float] = []
    base_preds: list[float] = []
    for i, cid in enumerate(clusters):
        for j in range(2):
            unit_ids.append(f"u:{i}_{j}")
            cluster_ids.append(cid)
            t_val = float(10 + i + j)
            truth_vals.append(t_val)
            cand_preds.append(t_val + 0.1)
            base_preds.append(t_val + 1.0 + 0.05 * i)

    enrolment = make_enrolment(
        {
            "unit_id": unit_ids,
            "cluster_id": cluster_ids,
            "valid_at": [_VALID] * len(unit_ids),
            "decide_by": [_ISSUED] * len(unit_ids),
        }
    )

    def _contract(cid: str, decision: Decision) -> Contract:
        return Contract(
            schema_version="honua.fire.contract.v5",
            prior_work=example_prior_work(),
            contract_id=cid,
            study_id="study_hindcast_pair",
            question=f"Hindcast question for {cid} on fuel moisture?",
            unit=Entity(namespace="u", description="station hour"),
            cluster=Entity(namespace="fire", description="wildfire episode"),
            arms=Arms(candidate="cand", baseline="base"),
            metric=MetricSpec(name=Metric.MAE, units="pct"),
            decision=decision,
            inference=Inference(alpha=0.05, family_size=2, min_clusters=7, null_shape=Shape.NORMAL),
            timing=Timing(mode=TimingMode.HINDCAST),
            split=Split(
                kind=SplitKind.HOLDOUT,
                scored_clusters_digest=cluster_digest(clusters),
                enrolment_digest=enrolment.digest(),
            ),
            status=Status.CONFIRMATORY,
        )

    c_dir = _contract("c_dir", Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2))
    c_eq = _contract("c_eq", Decision(rule=Rule.EQUIVALENCE, equivalence_margin=1.5))
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id="run_hc",
        plan=RunPlan(
            model_card=None,
            model_inputs=(),
            input_sources=("gfs",),
            variables=(),
            area=None,
            lead_hours=(),
            valid_from=_VALID,
            valid_to=_VALID,
        ),
        started_at=_DATA_TO,
        finished_at=_ISSUED,
        code_version="0.1.0",
        code_digest=_HEX_A,
        weights_sha256=None,
        weights_licence=None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=tuple(clusters), fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="gfs",
                data_from=_DATA_FROM,
                data_to=_DATA_TO,
                latest_offset_hours=-6.0,
                digest=_HEX_B,
            ),
        ),
        seed=7,
        device="cpu",
        synthetic=False,
        cost=None,
    )
    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID] * (2 * len(unit_ids)),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=False,
        run_id="run_hc",
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    _write_json(ws_dir / "c_dir.json", c_dir.model_dump(mode="json"))
    _write_json(ws_dir / "c_eq.json", c_eq.model_dump(mode="json"))
    _write_json(ws_dir / "record.json", record.model_dump(mode="json"))
    write_predictions(preds, ws_dir / "predictions.parquet")
    write_truth(truth, ws_dir / "truth.parquet")
    write_enrolment(enrolment, ws_dir / "enrolment.parquet")
    return c_dir, c_eq


def test_cli_hindcast_two_contracts_blind_then_truth_bundle_replay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1, R5, R7, R12: v39 hindcast blind looks before truth, then verdicts and L2 replay."""
    from honua_fire.ledger import read_ledger

    ws = tmp_path / "ws_hc"
    pol = write_example_policy(tmp_path / "policy.json")
    c_dir, c_eq = _build_hindcast_pair(ws)
    base = ["--workspace", str(ws), "--policy", str(pol)]

    for fname in ("c_dir.json", "c_eq.json"):
        code, _out, err = _run_cli(capsys, [*base, "declare", fname])
        assert code == 0 and err == ""

    for fname, contract in (("c_dir.json", c_dir), ("c_eq.json", c_eq)):
        code, out, err = _run_cli(
            capsys,
            [*base, "evaluate", fname, "record.json", "predictions.parquet",
             "--enrolment", "enrolment.parquet"],
        )
        assert code == 0 and err == ""
        body = json.loads(out)
        assert body["contract_digest"] == contract.digest()
        assert body["claim"] is None
        assert body["in_ledger"] is True
        assert all(chk["status"] != "FAIL" for chk in body["checks"])

    entries_after_blind = read_ledger(ws / LEDGER_NAME)
    blind_looks = [e for e in entries_after_blind if e.kind == "look"]
    assert len(blind_looks) == 2
    assert all(e.payload["truth_digest"] is None for e in blind_looks)
    assert [e for e in entries_after_blind if e.kind == "result"] == []

    for fname, expected_verdict in (
        ("c_dir.json", "SUPERIOR"),
        ("c_eq.json", "PRACTICALLY_EQUIVALENT"),
    ):
        code, out, err = _run_cli(
            capsys,
            [*base, "evaluate", fname, "record.json", "predictions.parquet",
             "--enrolment", "enrolment.parquet", "--truth", "truth.parquet"],
        )
        assert code == 0 and err == ""
        claim = json.loads(out)["claim"]
        assert claim["verdict"] == expected_verdict
        assert "CONFIRMATORY" in claim["stamps"]
        assert "EXPLORATORY" not in claim["stamps"]
        assert not any("seen before" in reason for reason in claim["reasons"])

    full_ledger_bytes = (ws / LEDGER_NAME).read_bytes()
    for fname, bname in (("c_dir.json", "c_dir.firebundle"), ("c_eq.json", "c_eq.firebundle")):
        code, _out, err = _run_cli(
            capsys,
            [*base, "bundle", fname, "record.json", "predictions.parquet",
             "--enrolment", "enrolment.parquet", "--truth", "truth.parquet", "--out", bname],
        )
        assert code == 0 and err == ""
        with zipfile.ZipFile(ws / bname, "r") as zf:
            assert zf.read("ledger_excerpt.jsonl") == full_ledger_bytes
        code, out, err = _run_cli(capsys, [*base, "replay", bname])
        assert code == 0 and err == ""
        rep = json.loads(out)
        assert rep["receipt"]["level"] == "L2_RECOMPUTED"
        assert rep["in_ledger"] is True


def test_cli_hindcast_blind_evaluate_exits_3_on_failed_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: hindcast evaluate with no truth records the look and exits 3 on a FAIL check."""
    from honua_fire.ledger import read_ledger

    ws = tmp_path / "ws_hc_fail"
    pol = tmp_path / "policy_fail.json"
    fail_policy = example_policy().model_copy(update={"licences_allowed": ()})
    _write_json(pol, fail_policy.model_dump(mode="json"))
    c_dir, _ = _build_hindcast_pair(ws)
    base = ["--workspace", str(ws), "--policy", str(pol)]

    code, _out, err = _run_cli(capsys, [*base, "declare", "c_dir.json"])
    assert code == 0 and err == ""
    code, out, err = _run_cli(
        capsys,
        [*base, "evaluate", "c_dir.json", "record.json", "predictions.parquet",
         "--enrolment", "enrolment.parquet"],
    )
    assert code == 3 and err == ""
    body = json.loads(out)
    assert body["contract_digest"] == c_dir.digest()
    assert body["claim"] is None
    assert body["in_ledger"] is True
    assert any(chk["check"] == "fit.licence" and chk["status"] == "FAIL" for chk in body["checks"])
    entries = read_ledger(ws / LEDGER_NAME)
    assert [e.kind for e in entries] == ["declare", "look"]
    assert entries[1].payload["truth_digest"] is None
