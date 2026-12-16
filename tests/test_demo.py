"""Tests for the synthetic demo study generator in demo.py (rule R9)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from honua_fire import steps
from honua_fire.claims import REQUIRED_CHECKS, CheckStatus, Stamp, Verdict
from honua_fire.contract import (
    Metric,
    Rule,
    Shape,
    SplitKind,
    Status,
    TimingMode,
    load_contract,
    sha256_hex,
)
from honua_fire.demo import DEMO_CASES, DEMO_FILES, write_demo
from honua_fire.enrolment import read_enrolment
from honua_fire.leakage import canary_tasks
from honua_fire.policy import default_policy
from honua_fire.predictions import read_predictions, read_truth
from honua_fire.run import load_run_plan, load_run_record
from honua_fire.workspace import open_workspace

_AT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
_RERUNS = (
    ("rerun_control.json", "rerun_control.parquet"),
    ("rerun_mirror.json", "rerun_mirror.parquet"),
    ("rerun_draw.json", "rerun_draw.parquet"),
)


def _file_digest(path: Path) -> str:
    if path.name == "contract.json":
        return load_contract(path).digest()
    if path.name == "plan.json":
        return sha256_hex(path.read_bytes())
    if path.suffix == ".json":
        return load_run_record(path).digest()
    if path.name == "truth.parquet":
        return read_truth(path).digest()
    if path.name == "enrolment.parquet":
        return read_enrolment(path).digest()
    return read_predictions(path).digest()


@pytest.mark.parametrize("case", DEMO_CASES)
def test_write_demo_writes_exact_twelve_synthetic_files(tmp_path: Path, case: str) -> None:
    """R9: write_demo creates exactly the twelve files and marks every document synthetic."""
    ws_dir = tmp_path / case
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)

    written = write_demo(ws, case)
    assert written == DEMO_FILES
    assert sorted(p.name for p in ws_dir.iterdir()) == sorted(DEMO_FILES)

    contract = load_contract(ws_dir / "contract.json")
    plan = load_run_plan(ws_dir / "plan.json")
    record = load_run_record(ws_dir / "record.json")
    preds = read_predictions(ws_dir / "predictions.parquet")
    truth = read_truth(ws_dir / "truth.parquet")
    enrolment = read_enrolment(ws_dir / "enrolment.parquet")

    assert contract.synthetic is True
    assert record.synthetic is True
    assert preds.synthetic is True
    assert truth.synthetic is True
    for r_json, r_pq in _RERUNS:
        assert load_run_record(ws_dir / r_json).synthetic is True
        assert read_predictions(ws_dir / r_pq).synthetic is True

    assert contract.status == Status.CONFIRMATORY
    assert contract.timing.mode == TimingMode.HINDCAST
    assert contract.split.kind == SplitKind.HOLDOUT
    assert contract.metric.name == Metric.MAE
    assert contract.decision.rule == Rule.DIRECTIONAL
    assert contract.decision.minimum_meaningful_effect == 0.0
    assert contract.inference.null_shape == Shape.NORMAL
    assert contract.inference.min_clusters == 6
    assert contract.exempt == ()
    assert contract.arms.candidate == "candidate"
    assert contract.arms.baseline == "baseline"

    assert plan.model_card is None
    assert plan.input_sources == ("hrrr",)
    assert record.fitted is True
    assert len(record.folds) == 1
    assert len(record.folds[0].scored) == 8
    assert len(record.folds[0].fitted_on) == 4
    assert len(record.inputs) == 1
    assert record.inputs[0].source == "hrrr"
    assert record.inputs[0].digest == sha256_hex("demo")
    assert enrolment.table.num_rows == 24

    tasks = canary_tasks(record, truth)
    assert [t.kind for t in tasks] == ["mirror", "draw"]
    assert load_run_record(ws_dir / "rerun_control.json").label_version == truth.label_version
    assert (
        load_run_record(ws_dir / "rerun_mirror.json").label_version == tasks[0].truth.label_version
    )
    assert load_run_record(ws_dir / "rerun_draw.json").label_version == tasks[1].truth.label_version


@pytest.mark.parametrize("case", DEMO_CASES)
def test_write_demo_is_deterministic_across_folders(tmp_path: Path, case: str) -> None:
    """R9: calling write_demo twice in two folders yields equal digests for every file."""
    d1, d2 = tmp_path / "one", tmp_path / "two"
    d1.mkdir()
    d2.mkdir()
    write_demo(open_workspace(d1), case)
    write_demo(open_workspace(d2), case)

    for name in DEMO_FILES:
        assert _file_digest(d1 / name) == _file_digest(d2 / name)
        assert (
            hashlib.sha256((d1 / name).read_bytes()).hexdigest()
            == hashlib.sha256((d2 / name).read_bytes()).hexdigest()
        )


def test_write_demo_clean_and_leak_differ_only_in_allowed_prediction_files(tmp_path: Path) -> None:
    """R9: clean and leak share every digest except predictions and the two answers' predictions."""
    d_clean, d_leak = tmp_path / "clean", tmp_path / "leak"
    d_clean.mkdir()
    d_leak.mkdir()
    write_demo(open_workspace(d_clean), "clean")
    write_demo(open_workspace(d_leak), "leak")

    allowed_diff = {"predictions.parquet", "rerun_mirror.parquet", "rerun_draw.parquet"}
    for name in DEMO_FILES:
        if name not in allowed_diff:
            assert _file_digest(d_clean / name) == _file_digest(d_leak / name), name
    assert _file_digest(d_clean / "rerun_mirror.parquet") != _file_digest(
        d_leak / "rerun_mirror.parquet"
    )
    assert _file_digest(d_clean / "rerun_draw.parquet") != _file_digest(
        d_leak / "rerun_draw.parquet"
    )


def test_write_demo_refusals_write_nothing(tmp_path: Path) -> None:
    """R9: bad arguments, second call, existing file, or symlink all refuse without writing."""
    with pytest.raises(ValueError):
        write_demo(tmp_path, "clean")  # type: ignore[arg-type]

    ws_bad = tmp_path / "bad_case"
    ws_bad.mkdir()
    with pytest.raises(ValueError):
        write_demo(open_workspace(ws_bad), "unknown")
    with pytest.raises(ValueError):
        write_demo(open_workspace(ws_bad), 123)  # type: ignore[arg-type]
    assert list(ws_bad.iterdir()) == []

    ws_twice = tmp_path / "twice"
    ws_twice.mkdir()
    write_demo(open_workspace(ws_twice), "clean")
    with pytest.raises(ValueError):
        write_demo(open_workspace(ws_twice), "clean")

    ws_existing = tmp_path / "existing"
    ws_existing.mkdir()
    (ws_existing / "plan.json").write_text("occupied", encoding="utf-8")
    with pytest.raises(ValueError):
        write_demo(open_workspace(ws_existing), "clean")
    assert [p.name for p in ws_existing.iterdir()] == ["plan.json"]
    assert (ws_existing / "plan.json").read_text(encoding="utf-8") == "occupied"

    ws_link = tmp_path / "symlink"
    ws_link.mkdir()
    (ws_link / "contract.json").symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(ValueError):
        write_demo(open_workspace(ws_link), "leak")
    assert [p.name for p in ws_link.iterdir()] == ["contract.json"]


def test_demo_clean_through_all_steps_gives_superior_with_expected_stamps(tmp_path: Path) -> None:
    """R9: clean demo passes every step, gives SUPERIOR with expected stamps and no NOT_RUN."""
    ws_dir = tmp_path / "clean_steps"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    write_demo(ws, "clean")
    sess = steps.Session(workspace=ws, policy=default_policy())

    steps.declare(sess, "contract.json", at=_AT)
    fit_out = steps.check_fit(sess, "contract.json", "plan.json")
    assert all(c.status != CheckStatus.FAIL for c in fit_out.checks)

    run_out = steps.check_run(
        sess, "contract.json", "record.json", "predictions.parquet", enrolment="enrolment.parquet"
    )
    assert all(c.status != CheckStatus.FAIL for c in run_out.checks)

    ev_out = steps.evaluate(
        sess,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=_RERUNS,
        at=_AT,
    )
    assert ev_out.claim is not None
    assert ev_out.claim.verdict == Verdict.SUPERIOR
    assert ev_out.claim.stamps == (Stamp.CONFIRMATORY, Stamp.SYNTHETIC, Stamp.HINDCAST)
    assert ev_out.claim.interval_low is not None and ev_out.claim.interval_high is not None
    assert ev_out.claim.interval_high > ev_out.claim.interval_low
    by_name = {c.check: c.status for c in ev_out.checks}
    assert set(by_name) == set(REQUIRED_CHECKS)
    assert all(status != CheckStatus.FAIL for status in by_name.values())
    assert all(status != CheckStatus.NOT_RUN for status in by_name.values())

    steps.bundle(
        sess,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=_RERUNS,
        out="study.firebundle",
    )
    rep_out = steps.replay(sess, "study.firebundle")
    assert rep_out.receipt is not None and not rep_out.receipt.problems
    assert rep_out.in_ledger is True

    rpt_out = steps.report(sess, "study.firebundle", "report.md")
    assert rpt_out.written == ("report.md",)
    chk_out = steps.check_report(sess, "report.md", ("study.firebundle",))
    assert chk_out.findings == ()


def test_demo_leak_gives_invalid_evaluation_with_only_label_canary_failed(tmp_path: Path) -> None:
    """R9: leak demo gives INVALID_EVALUATION with split.label_canary as the sole FAIL check."""
    ws_dir = tmp_path / "leak_steps"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    write_demo(ws, "leak")
    sess = steps.Session(workspace=ws, policy=default_policy())

    steps.declare(sess, "contract.json", at=_AT)
    ev_out = steps.evaluate(
        sess,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=_RERUNS,
        at=_AT,
    )
    assert ev_out.claim is not None
    assert ev_out.claim.verdict == Verdict.INVALID_EVALUATION
    failed = [c.check for c in ev_out.checks if c.status == CheckStatus.FAIL]
    assert failed == ["split.label_canary"]
