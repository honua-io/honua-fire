"""Tests for the nine agent-facing workflow steps (rule R12)."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from prior_helper import REGISTER_EXAMPLE, example_policy, example_prior_work

from honua_fire.asof import check_asof
from honua_fire.bundle import MEMBERS, BundleError, Level, build_evidence, replay_bundle
from honua_fire.claims import REQUIRED_CHECKS, CheckStatus, Stamp, Verdict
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
from honua_fire.design import check_design
from honua_fire.enrolment import (
    check_population,
    check_unit_times,
    make_enrolment,
    write_enrolment,
)
from honua_fire.fit import check_fit_record
from honua_fire.leakage import canary_tasks, check_clusters_disjoint, check_label_canary
from honua_fire.ledger import (
    LedgerError,
    evidence_of,
    read_ledger,
    record_look,
    record_result,
)
from honua_fire.ledger import declare as ledger_declare
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import Policy, default_policy
from honua_fire.predictions import (
    FormatError,
    PredictionSet,
    TruthSet,
    make_predictions,
    make_truth,
    read_truth,
    write_predictions,
    write_truth,
)
from honua_fire.report import Finding, render_report
from honua_fire.rocrate import CRATE_NAME, crate_metadata
from honua_fire.run import Area, Fold, InputUse, RunPlan, RunRecord
from honua_fire.sources import check_inputs_present, load_source_cards
from honua_fire.steps import (
    Outcome,
    Session,
    StepError,
    bundle,
    canary,
    check_fit,
    check_report,
    check_run,
    declare,
    evaluate,
    replay,
    report,
)
from honua_fire.workspace import open_workspace

_AT_DECLARE = datetime(2026, 7, 1, 10, 0, tzinfo=UTC)
_AT_EVAL = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_AT_EVAL_2 = datetime(2026, 7, 1, 13, 0, tzinfo=UTC)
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
    """Capture files and symlinks under root to verify nothing changed on refusal."""
    snap: dict[str, bytes | str] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            snap[rel] = f"symlink:{p.readlink()}"
        elif p.is_dir():
            snap[rel] = "dir"
        else:
            snap[rel] = p.read_bytes()
    return snap


def _build_study_files(
    ws_dir: Path,
    *,
    fitted: bool = True,
    run_id: str = "run_study",
    pred_run_id: str | None = None,
    truth_units: str = "pct",
    contract_id: str = "c_main",
    null_shape: Shape = Shape.NORMAL,
) -> dict[str, Any]:
    """Write a complete, consistent study into ws_dir and return its Python objects and paths."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    clusters = [f"fire:c{i:02d}" for i in range(6)]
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
    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id=contract_id,
        study_id="study_ca",
        question="Does cand reduce MAE compared with base on 10-hour fuel moisture?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=null_shape),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
    )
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
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id=run_id,
        plan=plan,
        started_at=_ISSUED,
        finished_at=_VALID,
        code_version="0.3.0",
        code_digest=_HEX_A,
        weights_sha256=None,
        weights_licence=None,
        fitted=fitted,
        label_version="lbl_v1" if fitted else None,
        folds=(
            Fold(
                scored=tuple(clusters),
                fitted_on=("fire:train_0",) if fitted else (),
                labels_until=_LABELS_UNTIL if fitted else None,
            ),
        ),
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
            "issued_at": [_ISSUED] * (2 * len(unit_ids)),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=False,
        run_id=pred_run_id if pred_run_id is not None else run_id,
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units=truth_units,
        synthetic=False,
        label_version="lbl_v1",
    )

    _write_json(ws_dir / "contract.json", contract.model_dump(mode="json"))
    _write_json(ws_dir / "plan.json", plan.model_dump(mode="json"))
    _write_json(ws_dir / "record.json", record.model_dump(mode="json"))
    write_enrolment(enrolment, ws_dir / "enrolment.parquet")
    write_predictions(preds, ws_dir / "preds.parquet")
    write_truth(truth, ws_dir / "truth.parquet")
    return {
        "contract": contract,
        "enrolment": enrolment,
        "plan": plan,
        "record": record,
        "preds": preds,
        "truth": truth,
        "unit_ids": unit_ids,
        "cluster_ids": cluster_ids,
        "cand_preds": cand_preds,
        "base_preds": base_preds,
    }


def _make_clean_reruns(
    ws_dir: Path, study: dict[str, Any], canary_files: tuple[str, ...]
) -> tuple[list[tuple[str, str]], list[tuple[RunRecord, PredictionSet]]]:
    """Write control + canary reruns that repeat baseline predictions identically."""
    record: RunRecord = study["record"]
    unit_ids: list[str] = study["unit_ids"]
    cluster_ids: list[str] = study["cluster_ids"]
    cand_preds: list[float] = study["cand_preds"]
    base_preds: list[float] = study["base_preds"]

    def _preds_for(rid: str, *, synthetic: bool, delta: float = 0.0) -> PredictionSet:
        return make_predictions(
            {
                "unit_id": unit_ids + unit_ids,
                "cluster_id": cluster_ids + cluster_ids,
                "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
                "valid_at": [_VALID] * (2 * len(unit_ids)),
                "issued_at": [_ISSUED] * (2 * len(unit_ids)),
                "prediction": [v + delta for v in cand_preds] + base_preds,
            },
            units="pct",
            synthetic=synthetic,
            run_id=rid,
        )

    rel_pairs: list[tuple[str, str]] = []
    obj_pairs: list[tuple[RunRecord, PredictionSet]] = []

    ctrl_rec = record.model_copy(update={"run_id": "run_ctrl"})
    ctrl_preds = _preds_for("run_ctrl", synthetic=False)
    _write_json(ws_dir / "ctrl_rec.json", ctrl_rec.model_dump(mode="json"))
    write_predictions(ctrl_preds, ws_dir / "ctrl_preds.parquet")
    rel_pairs.append(("ctrl_rec.json", "ctrl_preds.parquet"))
    obj_pairs.append((ctrl_rec, ctrl_preds))

    for idx, rel_truth in enumerate(canary_files):
        c_truth: TruthSet = read_truth(ws_dir / rel_truth)
        rid = f"run_canary_{idx}"
        c_rec = record.model_copy(update={"run_id": rid, "label_version": c_truth.label_version})
        c_preds = _preds_for(rid, synthetic=True)
        _write_json(ws_dir / f"{rid}_rec.json", c_rec.model_dump(mode="json"))
        write_predictions(c_preds, ws_dir / f"{rid}_preds.parquet")
        rel_pairs.append((f"{rid}_rec.json", f"{rid}_preds.parquet"))
        obj_pairs.append((c_rec, c_preds))

    return rel_pairs, obj_pairs


def _direct_compose_study(
    ref_dir: Path, study: dict[str, Any], reruns_obj: list[tuple[RunRecord, PredictionSet]]
) -> tuple[Any, bytes]:
    """Independently run lower modules and return (claim, ledger_bytes)."""
    ref_dir.mkdir()
    ref_ws = open_workspace(ref_dir)
    cards = load_model_cards()
    sources = load_source_cards()
    fm, fl = check_fit_record(
        study["contract"],
        study["record"],
        study["preds"],
        cards,
        sources,
        default_policy().licences_allowed,
    )
    direct_checks = (
        fm,
        fl,
        check_asof(study["contract"], study["preds"], study["record"], sources),
        check_unit_times(study["contract"], study["enrolment"], study["preds"]),
        check_clusters_disjoint(study["contract"], study["record"], study["preds"]),
        check_label_canary(study["record"], study["preds"], study["truth"], reruns_obj),
        check_inputs_present(study["record"], study["preds"]),
        check_population(study["contract"], study["enrolment"], study["preds"], study["truth"]),
        check_design(study["contract"]),
    )
    ledger_declare(ref_ws, study["contract"], at=_AT_DECLARE)
    ev = evidence_of(
        study["preds"],
        study["truth"],
        study["record"],
        reruns_obj,
        default_policy().licences_allowed,
    )
    look = record_look(ref_ws, study["contract"], ev, at=_AT_EVAL)
    _, direct_claim = build_evidence(
        study["contract"],
        study["preds"],
        study["truth"],
        direct_checks,
        read_ledger(ref_ws.ledger_path),
        look,
    )
    record_result(ref_ws, direct_claim, look, at=_AT_EVAL)
    return direct_claim, ref_ws.ledger_path.read_bytes()


def test_whole_study_end_to_end_and_byte_exact_ledger(tmp_path: Path) -> None:
    """R12: Whole study runs all nine steps with byte-exact ledger and matching claim."""
    ws_dir = tmp_path / "study_ws"
    study = _build_study_files(ws_dir)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    ledger_path = ws.ledger_path

    # Step 1: declare
    out_decl = declare(session, "contract.json", at=_AT_DECLARE)
    assert out_decl == Outcome(step="declare", contract_digest=study["contract"].digest())
    assert [e.kind for e in read_ledger(ledger_path)] == ["declare"]
    ledger_after_declare = ledger_path.read_bytes()

    # Step 2 & 3: check_fit, check_run, canary (none add a ledger line)
    out_fit = check_fit(session, "contract.json", "plan.json")
    assert [c.check for c in out_fit.checks] == ["fit.model", "fit.licence"]
    assert (out_fit.checks[0].status, out_fit.checks[1].status) == (
        CheckStatus.NOT_APPLICABLE,
        CheckStatus.PASS,
    )
    assert ledger_path.read_bytes() == ledger_after_declare

    out_run = check_run(
        session, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
    )
    assert [c.check for c in out_run.checks] == [
        "fit.model",
        "fit.licence",
        "time.asof",
        "time.per_unit",
        "split.clusters_disjoint",
        "inputs.present",
        "population.complete",
        "design.error_rate",
    ]
    assert ledger_path.read_bytes() == ledger_after_declare

    out_canary = canary(session, "record.json", "truth.parquet", "canaries")
    assert out_canary.written == (
        "canaries/fold000_mirror.parquet",
        "canaries/fold000_draw.parquet",
    )
    for rel_file, task in zip(
        out_canary.written, canary_tasks(study["record"], study["truth"]), strict=True
    ):
        assert read_truth(ws_dir / rel_file).digest() == task.truth.digest()
    assert ledger_path.read_bytes() == ledger_after_declare

    reruns_rel, reruns_obj = _make_clean_reruns(ws_dir, study, out_canary.written)

    # Step 4: evaluate (adds look then result; matches independent direct composition)
    out_eval = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns_rel,
        at=_AT_EVAL,
    )
    assert out_eval.claim is not None
    assert out_eval.claim.verdict == Verdict.SUPERIOR
    assert out_eval.checks == out_eval.claim.checks
    assert tuple(c.check for c in out_eval.checks) == REQUIRED_CHECKS
    assert [e.kind for e in read_ledger(ledger_path)] == ["declare", "look", "result"]
    ledger_after_eval = ledger_path.read_bytes()

    direct_claim, direct_ledger = _direct_compose_study(tmp_path / "ref_ws", study, reruns_obj)
    assert out_eval.claim == direct_claim
    assert ledger_after_eval == direct_ledger

    # Step 5: bundle and replay (L2 and L1; ledger untouched)
    out_bundle = bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns_rel,
        out="study.firebundle",
    )
    assert out_bundle == Outcome(
        step="bundle",
        contract_digest=study["contract"].digest(),
        written=("study.firebundle",),
    )
    out_bundle_l1 = bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns_rel,
        out="study_l1.firebundle",
        include_truth=False,
    )
    assert out_bundle_l1.written == ("study_l1.firebundle",)

    out_replay = replay(session, "study.firebundle")
    assert out_replay.in_ledger is True
    assert out_replay.receipt is not None and out_replay.receipt.level == Level.L2_RECOMPUTED
    out_replay_l1 = replay(session, "study_l1.firebundle")
    assert out_replay_l1.in_ledger is True
    assert out_replay_l1.receipt is not None and out_replay_l1.receipt.level == Level.L1_INTACT

    # Step 6: report and check_report (L2, L1, mutated, and no bundles; ledger untouched)
    out_report = report(session, "study.firebundle", "report.md")
    assert out_report.claim == direct_claim and out_report.receipt == out_replay.receipt
    assert out_report.written == ("report.md",)
    assert (ws_dir / "report.md").read_text(encoding="utf-8") == render_report(
        direct_claim, out_replay.receipt
    )
    report(session, "study_l1.firebundle", "report_l1.md")
    assert "The results in this bundle were not recomputed." in (ws_dir / "report_l1.md").read_text(
        encoding="utf-8"
    )
    assert check_report(session, "report.md", ["study.firebundle"]).findings == ()
    assert check_report(session, "report_l1.md", ["study_l1.firebundle"]).findings == ()

    bad_md = (ws_dir / "report.md").read_text(encoding="utf-8").replace("95%", "96%", 1)
    (ws_dir / "bad.md").write_text(bad_md, encoding="utf-8")
    assert check_report(session, "bad.md", ["study.firebundle"]).findings[0].text == "96%"
    (ws_dir / "prose.md").write_text("Gain 12.5 and 3 fires.\n", encoding="utf-8")
    assert check_report(session, "prose.md", ()).findings == (
        Finding(line=1, text="12.5"),
        Finding(line=1, text="3"),
    )
    assert ledger_path.read_bytes() == ledger_after_eval


def test_step_order_and_double_evaluate(tmp_path: Path) -> None:
    """R12: Step ordering errors refuse cleanly and double evaluate writes two look-result pairs."""
    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    out_canary = canary(session, "record.json", "truth.parquet", "canaries")
    reruns_rel, _ = _make_clean_reruns(ws_dir, study, out_canary.written)

    # evaluate before declare -> LedgerError, ledger not created
    with pytest.raises(LedgerError):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=reruns_rel,
            at=_AT_EVAL,
        )
    assert not ws.ledger_path.exists()

    # declare, then bundle before evaluate -> StepError, no bundle written
    declare(session, "contract.json", at=_AT_DECLARE)
    ledger_decl = ws.ledger_path.read_bytes()
    with pytest.raises(StepError):
        bundle(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=reruns_rel,
            out="early.firebundle",
        )
    assert not (ws_dir / "early.firebundle").exists()
    assert ws.ledger_path.read_bytes() == ledger_decl

    # evaluate once, then bundle with different reruns -> StepError (evidence mismatch)
    out_1 = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns_rel,
        at=_AT_EVAL,
    )
    ledger_after_1 = ws.ledger_path.read_bytes()
    with pytest.raises(StepError):
        bundle(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=(),
            out="wrong_reruns.firebundle",
        )
    assert not (ws_dir / "wrong_reruns.firebundle").exists()
    assert ws.ledger_path.read_bytes() == ledger_after_1

    # evaluate twice on the same files -> 2 looks, 2 results, equal claims
    out_2 = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns_rel,
        at=_AT_EVAL_2,
    )
    assert out_1.claim == out_2.claim
    assert [e.kind for e in read_ledger(ws.ledger_path)] == [
        "declare",
        "look",
        "result",
        "look",
        "result",
    ]


@pytest.mark.parametrize(
    "corrupt_target",
    [
        "contract.json",
        "record.json",
        "preds.parquet",
        "enrolment.parquet",
        "truth.parquet",
        "ctrl_rec.json",
        "ctrl_preds.parquet",
    ],
)
def test_unreadable_file_in_evaluate_leaves_ledger_unchanged(
    tmp_path: Path, corrupt_target: str
) -> None:
    """R12: Making any input file of evaluate unreadable refuses before touching the ledger."""
    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    out_canary = canary(session, "record.json", "truth.parquet", "canaries")
    reruns_rel, _ = _make_clean_reruns(ws_dir, study, out_canary.written)
    declare(session, "contract.json", at=_AT_DECLARE)
    before_ledger = ws.ledger_path.read_bytes()

    (ws_dir / corrupt_target).write_bytes(b"\x00\xffnot valid file content")
    with pytest.raises((ValueError, OSError)):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=reruns_rel,
            at=_AT_EVAL,
        )
    assert ws.ledger_path.read_bytes() == before_ledger


def test_run_id_mismatch_and_naive_at_leave_ledger_unchanged(tmp_path: Path) -> None:
    """R12: Mismatched run_id and naive timestamps refuse without touching the ledger."""
    ws_dir = tmp_path / "ws"
    _build_study_files(ws_dir, run_id="run_a", pred_run_id="run_b", fitted=False)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())

    # Naive at in declare
    naive = datetime(2026, 7, 1, 12, 0)
    with pytest.raises(ValueError, match="timezone"):
        declare(session, "contract.json", at=naive)
    assert not ws.ledger_path.exists()

    declare(session, "contract.json", at=_AT_DECLARE)
    before_ledger = ws.ledger_path.read_bytes()

    # Mismatched run_id in check_run, evaluate, and bundle
    with pytest.raises(StepError, match="run_id"):
        check_run(
            session, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
        )
    with pytest.raises(StepError, match="run_id"):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            at=_AT_EVAL,
        )
    with pytest.raises(StepError, match="run_id"):
        bundle(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            out="mismatch.firebundle",
        )
    assert ws.ledger_path.read_bytes() == before_ledger

    # Naive at in evaluate with matching run_id
    ws_dir2 = tmp_path / "ws2"
    _build_study_files(ws_dir2, fitted=False)
    ws2 = open_workspace(ws_dir2)
    sess2 = Session(workspace=ws2, policy=example_policy())
    declare(sess2, "contract.json", at=_AT_DECLARE)
    before_2 = ws2.ledger_path.read_bytes()
    with pytest.raises(ValueError, match="timezone"):
        evaluate(
            sess2,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            at=naive,
        )
    assert ws2.ledger_path.read_bytes() == before_2


def test_no_truth_label_canary_reasons_and_claim(tmp_path: Path) -> None:
    """R12: evaluate with truth=None gives exact label_canary reasons and FORECAST_NO_TRUTH."""
    # Case 1: unfitted run -> NOT_APPLICABLE "the run fitted nothing"
    ws_unfit = tmp_path / "unfit"
    _build_study_files(ws_unfit, fitted=False)
    sess_unfit = Session(workspace=open_workspace(ws_unfit), policy=example_policy())
    declare(sess_unfit, "contract.json", at=_AT_DECLARE)
    out_unfit = evaluate(
        sess_unfit,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        at=_AT_EVAL,
    )
    assert out_unfit.claim is not None
    assert out_unfit.claim.verdict == Verdict.FORECAST_NO_TRUTH
    canary_unfit = next(c for c in out_unfit.checks if c.check == "split.label_canary")
    assert canary_unfit.status == CheckStatus.NOT_APPLICABLE
    assert canary_unfit.reason == "the run fitted nothing"

    # Case 2: fitted run -> NOT_RUN "no truth was given", and reruns are still read!
    ws_fit = tmp_path / "fit"
    study_fit = _build_study_files(ws_fit, fitted=True)
    ws_fit_obj = open_workspace(ws_fit)
    sess_fit = Session(workspace=ws_fit_obj, policy=example_policy())
    out_can = canary(sess_fit, "record.json", "truth.parquet", "canaries")
    reruns_rel, _ = _make_clean_reruns(ws_fit, study_fit, out_can.written)
    declare(sess_fit, "contract.json", at=_AT_DECLARE)
    before_ledger = ws_fit_obj.ledger_path.read_bytes()

    # Unreadable rerun must still refuse before touching ledger when truth=None
    with pytest.raises(OSError):
        evaluate(
            sess_fit,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth=None,
            reruns=[("missing_rec.json", "ctrl_preds.parquet")],
            at=_AT_EVAL,
        )
    assert ws_fit_obj.ledger_path.read_bytes() == before_ledger

    # Valid reruns are read and not used; check is NOT_RUN "no truth was given"
    out_fit = evaluate(
        sess_fit,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        reruns=reruns_rel,
        at=_AT_EVAL,
    )
    assert out_fit.claim is not None
    assert out_fit.claim.verdict == Verdict.FORECAST_NO_TRUTH
    assert out_fit.claim.effect is None
    canary_fit = next(c for c in out_fit.checks if c.check == "split.label_canary")
    assert canary_fit.status == CheckStatus.NOT_RUN
    assert canary_fit.reason == "no truth was given"


def test_compare_refusal_inside_evaluate_keeps_look_without_result(tmp_path: Path) -> None:
    """R12: When compare refuses inside evaluate, the look stays in the ledger with no result."""
    ws_dir = tmp_path / "ws"
    # Truth has units="kelvin" while predictions and contract have units="pct" -> compare refuses
    _build_study_files(ws_dir, fitted=False, truth_units="kelvin")
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)

    with pytest.raises((FormatError, ValueError)):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            at=_AT_EVAL,
        )
    entries = read_ledger(ws.ledger_path)
    assert [e.kind for e in entries] == ["declare", "look"]


def test_places_outside_workspace_refused_for_every_argument_of_every_step(tmp_path: Path) -> None:
    """R12: Every path argument of every step refuses escapes, absolute paths, Paths, and links."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "secret.json"
    outside_file.write_text('{"x":1}\n', encoding="utf-8")
    outside_sub = outside / "folder"
    outside_sub.mkdir()
    (outside_sub / "inside.json").write_text('{"y":2}\n', encoding="utf-8")

    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir, fitted=False)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())

    # Prepare valid study state so only the targeted argument is invalid
    declare(session, "contract.json", at=_AT_DECLARE)
    evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="ok.firebundle",
    )
    (ws_dir / "note.md").write_text("Nothing here.\n", encoding="utf-8")
    # Valid rerun files for testing rerun slot confinement
    ctrl_rec = study["record"].model_copy(update={"run_id": "r_ctrl"})
    _write_json(ws_dir / "r_rec.json", ctrl_rec.model_dump(mode="json"))
    shutil.copyfile(ws_dir / "preds.parquet", ws_dir / "r_preds.parquet")

    # Symlinks inside workspace pointing outside
    (ws_dir / "link_file").symlink_to(outside_file)
    (ws_dir / "link_dir").symlink_to(outside_sub)

    bad_places: list[Any] = [
        "../outside/secret.json",
        str(outside_file),
        Path("contract.json"),
        "link_file",
        "link_dir/inside.json",
    ]

    # Map every path-taking argument of all 9 functions to a callable taking `bad`
    calls: list[tuple[str, Callable[[Any], Outcome]]] = [
        ("declare.contract", lambda b: declare(session, b, at=_AT_DECLARE)),
        ("check_fit.contract", lambda b: check_fit(session, b, "plan.json")),
        ("check_fit.plan", lambda b: check_fit(session, "contract.json", b)),
        (
            "check_run.contract",
            lambda b: check_run(
                session, b, "record.json", "preds.parquet", enrolment="enrolment.parquet"
            ),
        ),
        (
            "check_run.record",
            lambda b: check_run(
                session, "contract.json", b, "preds.parquet", enrolment="enrolment.parquet"
            ),
        ),
        (
            "check_run.predictions",
            lambda b: check_run(
                session, "contract.json", "record.json", b, enrolment="enrolment.parquet"
            ),
        ),
        (
            "check_run.enrolment",
            lambda b: check_run(
                session, "contract.json", "record.json", "preds.parquet", enrolment=b
            ),
        ),
        ("canary.record", lambda b: canary(session, b, "truth.parquet", "new_can")),
        ("canary.truth", lambda b: canary(session, "record.json", b, "new_can")),
        ("canary.out", lambda b: canary(session, "record.json", "truth.parquet", b)),
        (
            "evaluate.contract",
            lambda b: evaluate(
                session,
                b,
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.record",
            lambda b: evaluate(
                session,
                "contract.json",
                b,
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.predictions",
            lambda b: evaluate(
                session,
                "contract.json",
                "record.json",
                b,
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.enrolment",
            lambda b: evaluate(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment=b,
                truth="truth.parquet",
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.truth",
            lambda b: evaluate(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth=b,
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.rerun_rec",
            lambda b: evaluate(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=[(b, "r_preds.parquet")],
                at=_AT_EVAL,
            ),
        ),
        (
            "evaluate.rerun_preds",
            lambda b: evaluate(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=[("r_rec.json", b)],
                at=_AT_EVAL,
            ),
        ),
        (
            "bundle.contract",
            lambda b: bundle(
                session,
                b,
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out="new.firebundle",
            ),
        ),
        (
            "bundle.record",
            lambda b: bundle(
                session,
                "contract.json",
                b,
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out="new.firebundle",
            ),
        ),
        (
            "bundle.predictions",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                b,
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out="new.firebundle",
            ),
        ),
        (
            "bundle.enrolment",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment=b,
                truth="truth.parquet",
                out="new.firebundle",
            ),
        ),
        (
            "bundle.truth",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth=b,
                out="new.firebundle",
            ),
        ),
        (
            "bundle.rerun_rec",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=[(b, "r_preds.parquet")],
                out="new.firebundle",
            ),
        ),
        (
            "bundle.rerun_preds",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=[("r_rec.json", b)],
                out="new.firebundle",
            ),
        ),
        (
            "bundle.out",
            lambda b: bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out=b,
            ),
        ),
        ("replay.bundle", lambda b: replay(session, b)),
        ("report.bundle", lambda b: report(session, b, "new_rep.md")),
        ("report.out", lambda b: report(session, "ok.firebundle", b)),
        ("check_report.text", lambda b: check_report(session, b, ["ok.firebundle"])),
        ("check_report.bundles", lambda b: check_report(session, "note.md", [b])),
    ]

    before_ws = _snapshot_tree(ws_dir)
    before_out = _snapshot_tree(outside)
    for label, fn in calls:
        for bad in bad_places:
            with pytest.raises(StepError, match=r".+"):
                fn(bad)
            assert _snapshot_tree(ws_dir) == before_ws, f"{label} mutated ws on {bad!r}"
            assert _snapshot_tree(outside) == before_out, f"{label} mutated outside on {bad!r}"

    # Wrong container shapes for reruns and bundles
    with pytest.raises(StepError):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns="bad",  # type: ignore[arg-type]
            at=_AT_EVAL,
        )
    with pytest.raises(StepError):
        evaluate(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=[("only_one",)],  # type: ignore[list-item]
            at=_AT_EVAL,
        )
    with pytest.raises(StepError):
        check_report(session, "note.md", "ok.firebundle")  # type: ignore[arg-type]


def test_write_target_refusals_and_wrong_session_kinds(tmp_path: Path) -> None:
    """R12: Existing, misnamed, or parentless output paths and wrong session kinds are refused."""
    ws_dir = tmp_path / "ws"
    _build_study_files(ws_dir, fitted=True)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)
    evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="existing.firebundle",
    )
    report(session, "existing.firebundle", "existing.md")
    (ws_dir / "existing_dir").mkdir()
    (ws_dir / "dangling.firebundle").symlink_to(ws_dir / "ghost.firebundle")
    (ws_dir / "dangling.md").symlink_to(ws_dir / "ghost.md")
    (ws_dir / "dangling_dir").symlink_to(ws_dir / "ghost_dir")

    snap = _snapshot_tree(ws_dir)

    # canary.out: exists (dir, file, dangling link), missing parent
    for bad_can in ("existing_dir", "existing.md", "dangling_dir", "missing_parent/can"):
        with pytest.raises(StepError):
            canary(session, "record.json", "truth.parquet", bad_can)
    # bundle.out: exists (file, dangling link), wrong ending, missing parent
    for bad_bun in (
        "existing.firebundle",
        "dangling.firebundle",
        "wrong.zip",
        "missing_parent/out.firebundle",
    ):
        with pytest.raises(BundleError):
            bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out=bad_bun,
            )
    # report.out: exists (file, dangling link), wrong ending (.txt, .MD), missing parent
    for bad_rep in (
        "existing.md",
        "dangling.md",
        "wrong.txt",
        "wrong.MD",
        "missing_parent/out.md",
    ):
        with pytest.raises(StepError):
            report(session, "existing.firebundle", bad_rep)
    assert _snapshot_tree(ws_dir) == snap

    # Session constructor refusals
    with pytest.raises(StepError):
        Session(workspace=ws_dir, policy=default_policy())  # type: ignore[arg-type]
    with pytest.raises(StepError):
        Session(workspace=ws, policy="default")  # type: ignore[arg-type]

    # Wrong session kind for every function
    for bad_sess in (None, ws, "session", {}):
        with pytest.raises(StepError):
            declare(bad_sess, "contract.json", at=_AT_DECLARE)  # type: ignore[arg-type]
        with pytest.raises(StepError):
            check_fit(bad_sess, "contract.json", "plan.json")  # type: ignore[arg-type]
        with pytest.raises(StepError):
            check_run(
                bad_sess,  # type: ignore[arg-type]
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
            )
        with pytest.raises(StepError):
            canary(bad_sess, "record.json", "truth.parquet", "c_out")  # type: ignore[arg-type]
        with pytest.raises(StepError):
            evaluate(
                bad_sess,  # type: ignore[arg-type]
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                at=_AT_EVAL,
            )
        with pytest.raises(StepError):
            bundle(
                bad_sess,  # type: ignore[arg-type]
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out="b.firebundle",
            )
        with pytest.raises(StepError):
            replay(bad_sess, "existing.firebundle")  # type: ignore[arg-type]
        with pytest.raises(StepError):
            report(bad_sess, "existing.firebundle", "r.md")  # type: ignore[arg-type]
        with pytest.raises(StepError):
            check_report(bad_sess, "existing.md", ["existing.firebundle"])  # type: ignore[arg-type]


def test_no_knobs_policy_files_cards_and_env_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: Session policy alone governs licences; files, card folders, and env vars do nothing."""
    ws_dir = tmp_path / "ws"
    _build_study_files(ws_dir, fitted=False)
    # Place deceptive policy file and spoofed source_cards/gfs.yaml with licence: mit in workspace
    (ws_dir / "policy.yaml").write_text(
        'licences_allowed: ["noaa-nodd", "mit"]\nnetwork_hosts: []\nspend_cap_usd: 0.0\n',
        encoding="utf-8",
    )
    fake_cards = ws_dir / "source_cards"
    fake_cards.mkdir()
    (fake_cards / "gfs.yaml").write_text(
        "id: gfs\nname: Fake GFS\npublisher: Fake\nkind: forecast\nlicence: mit\n"
        "delay_hours: 1.0\ncitations:\n"
        '  - field: licence\n    url: "https://example.org"\n'
        '    read_on: "2026-01-01"\n    read_by: test\n    says: "mit"\n'
        '  - field: delay_hours\n    url: "https://example.org"\n'
        '    read_on: "2026-01-01"\n    read_by: test\n    says: "1h"\n'
        "notes: []\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HONUA_FIRE_POLICY", str(ws_dir / "policy.yaml"))
    monkeypatch.setenv("HONUA_FIRE_SOURCE_CARDS", str(fake_cards))
    monkeypatch.setenv("HONUA_FIRE_LICENCES", "noaa-nodd,mit")
    monkeypatch.setenv("HONUA_FIRE_TOLERANCE", "1.0")
    monkeypatch.chdir(ws_dir)

    strict_policy = Policy(
        licences_allowed=("mit",),
        network_hosts=(),
        spend_cap_usd=0.0,
        register_dir=str(REGISTER_EXAMPLE),
    )
    session = Session(workspace=open_workspace(ws_dir), policy=strict_policy)
    declare(session, "contract.json", at=_AT_DECLARE)

    fit_out = check_fit(session, "contract.json", "plan.json")
    assert fit_out.checks[1].check == "fit.licence"
    assert fit_out.checks[1].status == CheckStatus.FAIL

    eval_out = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    assert eval_out.claim is not None
    assert eval_out.claim.verdict == Verdict.INVALID_EVALUATION
    lic_chk = next(c for c in eval_out.checks if c.check == "fit.licence")
    assert lic_chk.status == CheckStatus.FAIL
    assert "noaa-nodd" in lic_chk.reason


def test_replay_report_check_report_foreign_damaged_and_non_zip_bundles(tmp_path: Path) -> None:
    """R12: Foreign bundle has in_ledger=False; damaged or non-zip bundles block report steps."""
    # Workspace A creates a valid bundle
    ws_a = tmp_path / "ws_a"
    _build_study_files(ws_a, fitted=False)
    sess_a = Session(workspace=open_workspace(ws_a), policy=example_policy())
    declare(sess_a, "contract.json", at=_AT_DECLARE)
    evaluate(
        sess_a,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    bundle(
        sess_a,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="valid.firebundle",
    )

    # Workspace B (separate workspace with empty ledger) receives a copy of the bundle
    ws_b = tmp_path / "ws_b"
    ws_b.mkdir()
    sess_b = Session(workspace=open_workspace(ws_b), policy=example_policy())
    shutil.copyfile(ws_a / "valid.firebundle", ws_b / "foreign.firebundle")

    out_foreign = replay(sess_b, "foreign.firebundle")
    assert out_foreign.receipt is not None
    assert out_foreign.receipt.level == Level.L2_RECOMPUTED
    assert out_foreign.receipt.problems == ()
    assert out_foreign.in_ledger is False
    assert out_foreign.contract_digest == out_foreign.receipt.contract_digest

    # Damaged bundle: tamper with claims.json bytes inside the zip (hash mismatch against manifest)
    damaged_path = ws_b / "damaged.firebundle"
    with (
        zipfile.ZipFile(ws_a / "valid.firebundle", "r") as zin,
        zipfile.ZipFile(damaged_path, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "claims.json":
                data = data + b" "
            zout.writestr(info.filename, data)

    out_damaged = replay(sess_b, "damaged.firebundle")
    assert out_damaged.receipt is not None
    assert out_damaged.receipt.problems
    assert out_damaged.receipt.level is None
    assert out_damaged.receipt == replay_bundle(damaged_path)

    # File that is not a zip at all
    not_zip = ws_b / "not_a_zip.firebundle"
    not_zip.write_text("definitely not a zip archive", encoding="utf-8")
    out_not_zip = replay(sess_b, "not_a_zip.firebundle")
    assert out_not_zip.receipt is not None
    assert out_not_zip.receipt.problems
    assert out_not_zip.receipt.level is None
    assert out_not_zip.receipt.ledger_head is None
    assert out_not_zip.contract_digest is None
    assert out_not_zip.in_ledger is None

    # report and check_report refuse both damaged and non-zip bundles and write nothing
    (ws_b / "draft.md").write_text("Result 0.5\n", encoding="utf-8")
    snap_b = _snapshot_tree(ws_b)
    for bad_bundle in ("damaged.firebundle", "not_a_zip.firebundle"):
        with pytest.raises(ValueError):
            report(sess_b, bad_bundle, "should_not_exist.md")
        with pytest.raises(ValueError):
            check_report(sess_b, "draft.md", [bad_bundle])
    assert _snapshot_tree(ws_b) == snap_b


def test_shipped_model_card_and_pre_creation_refusals(tmp_path: Path) -> None:
    """R12: Shipped model cards drive fit checks; canary and bundle create nothing on refusal."""
    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir, fitted=False)
    # Build a plan and record naming the shipped fourcastnet3 model card
    fcn_plan = RunPlan(
        model_card="fourcastnet3",
        model_inputs=("era5",),
        input_sources=("era5",),
        variables=("t2m",),
        area=Area(west=-125.0, south=32.0, east=-114.0, north=42.0),
        lead_hours=(6,),
        valid_from=_VALID,
        valid_to=_VALID,
    )
    fcn_rec = study["record"].model_copy(
        update={
            "plan": fcn_plan,
            "weights_sha256": _HEX_A,
            "weights_licence": "apache-2.0",
            "inputs": (
                InputUse(
                    source="era5",
                    data_from=datetime(2026, 6, 20, 0, 0, tzinfo=UTC),
                    data_to=datetime(2026, 6, 25, 0, 0, tzinfo=UTC),
                    latest_offset_hours=-144.0,
                    digest=_HEX_B,
                ),
            ),
        }
    )
    _write_json(ws_dir / "fcn_plan.json", fcn_plan.model_dump(mode="json"))
    _write_json(ws_dir / "fcn_rec.json", fcn_rec.model_dump(mode="json"))

    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    fit_out = check_fit(session, "contract.json", "fcn_plan.json")
    assert (fit_out.checks[0].status, fit_out.checks[1].status) == (
        CheckStatus.PASS,
        CheckStatus.PASS,
    )
    run_out = check_run(
        session, "contract.json", "fcn_rec.json", "preds.parquet", enrolment="enrolment.parquet"
    )
    # fourcastnet3 card has weights.sha256=None -> fit.model is NOT_RUN; fit.licence is PASS
    assert run_out.checks[0].status == CheckStatus.NOT_RUN
    assert run_out.checks[1].status == CheckStatus.PASS

    # canary with unfitted record refuses and must not create the output folder
    with pytest.raises(ValueError):
        canary(session, "record.json", "truth.parquet", "uncreated_canaries")
    assert not (ws_dir / "uncreated_canaries").exists()

    # bundle with non-boolean include_truth refuses and writes nothing
    declare(session, "contract.json", at=_AT_DECLARE)
    evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    with pytest.raises(ValueError, match="boolean"):
        bundle(
            session,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            out="bad_flag.firebundle",
            include_truth="yes",  # type: ignore[arg-type]
        )
    assert not (ws_dir / "bad_flag.firebundle").exists()


def test_stage5c_why_1_and_2_record_changed_after_scoring_and_hand_crafted_bundle(
    tmp_path: Path,
) -> None:
    """R8: Changing run_record after scoring blocks bundle and hand-built bundle stays L1_INTACT."""
    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir, fitted=False)
    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)
    evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="clean.firebundle",
    )

    # 1. Change seed, code_digest, or input digest after scoring -> bundle refuses with StepError
    mutations = (
        ("seed", {"seed": 9999}),
        ("code_digest", {"code_digest": "f" * 64}),
        (
            "input_digest",
            {"inputs": (study["record"].inputs[0].model_copy(update={"digest": "e" * 64}),)},
        ),
    )
    for label, update in mutations:
        altered = study["record"].model_copy(update=update)
        rec_name = f"record_{label}.json"
        _write_json(ws_dir / rec_name, altered.model_dump(mode="json"))
        with pytest.raises(StepError):
            bundle(
                session,
                "contract.json",
                rec_name,
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                out=f"refused_{label}.firebundle",
            )
        assert not (ws_dir / f"refused_{label}.firebundle").exists()

    # 2. Put together a bundle by hand with the altered record and recomputed manifest hashes ->
    #    steps.replay keeps it at L1_INTACT with a problem naming run_record.json
    with zipfile.ZipFile(ws_dir / "clean.firebundle", "r") as zin:
        members = {name: zin.read(name) for name in zin.namelist()}
    altered_rec = study["record"].model_copy(update={"seed": 9999})
    members["run_record.json"] = canonical_json(altered_rec.model_dump(mode="json")).encode("utf-8")
    members[CRATE_NAME] = crate_metadata({k: v for k, v in members.items() if k != CRATE_NAME})
    m_doc = json.loads(members["manifest.json"].decode("utf-8"))
    m_doc["members"] = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        for name, data in members.items()
        if name != "manifest.json"
    }
    members["manifest.json"] = canonical_json(m_doc).encode("utf-8")
    forged_path = ws_dir / "forged.firebundle"
    with zipfile.ZipFile(forged_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in MEMBERS:
            if name in members:
                zout.writestr(name, members[name])

    out_replay = replay(session, "forged.firebundle")
    assert out_replay.receipt is not None
    assert out_replay.receipt.level == Level.L1_INTACT
    assert any("run_record.json" in msg for msg in out_replay.receipt.problems)


def test_stage5c_why_3_failed_evaluation_put_right_is_exploratory(tmp_path: Path) -> None:
    """R8: A failed evaluation repeated after fixing a file is EXPLORATORY with both looks kept."""
    ws_dir = tmp_path / "ws"
    study = _build_study_files(ws_dir, fitted=False)
    ws = open_workspace(ws_dir)
    session = Session(workspace=ws, policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)

    # First try: broken record missing its declared input source -> INVALID_EVALUATION
    bad_rec = study["record"].model_copy(update={"inputs": ()})
    _write_json(ws_dir / "bad_record.json", bad_rec.model_dump(mode="json"))
    out_fail = evaluate(
        session,
        "contract.json",
        "bad_record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    assert out_fail.claim is not None
    assert out_fail.claim.verdict == Verdict.INVALID_EVALUATION

    # Second try: record put right -> valid verdict, but EXPLORATORY with both looks in ledger
    out_fixed = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL_2,
    )
    assert out_fixed.claim is not None
    assert out_fixed.claim.verdict == Verdict.SUPERIOR
    assert Stamp.EXPLORATORY in out_fixed.claim.stamps
    assert Stamp.CONFIRMATORY not in out_fixed.claim.stamps
    looks = [e for e in read_ledger(ws.ledger_path) if e.kind == "look"]
    assert len(looks) == 2


def test_stage5c_why_4_replaced_forecast_is_exploratory_and_unchanged_is_confirmatory(
    tmp_path: Path,
) -> None:
    """R8: A forecast replaced before scoring is EXPLORATORY; scored unchanged is CONFIRMATORY."""
    # Case A: replaced forecast -> EXPLORATORY
    ws_rep_dir = tmp_path / "ws_rep"
    study_rep = _build_study_files(ws_rep_dir, fitted=False)
    sess_rep = Session(workspace=open_workspace(ws_rep_dir), policy=example_policy())
    declare(sess_rep, "contract.json", at=_AT_DECLARE)
    out_nt = evaluate(
        sess_rep,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        at=_AT_EVAL,
    )
    assert out_nt.claim is not None and out_nt.claim.verdict == Verdict.FORECAST_NO_TRUTH

    # Replace predictions with different numbers under the same run_id before truth arrives
    alt_preds = make_predictions(
        {
            "unit_id": study_rep["preds"].table.column("unit_id").to_pylist(),
            "cluster_id": study_rep["preds"].table.column("cluster_id").to_pylist(),
            "arm": study_rep["preds"].table.column("arm").to_pylist(),
            "valid_at": study_rep["preds"].table.column("valid_at").to_pylist(),
            "issued_at": study_rep["preds"].table.column("issued_at").to_pylist(),
            "prediction": [
                v + 0.05 for v in study_rep["preds"].table.column("prediction").to_pylist()
            ],
        },
        units=study_rep["preds"].units,
        synthetic=False,
        run_id=study_rep["preds"].run_id,
    )
    write_predictions(alt_preds, ws_rep_dir / "preds.parquet")
    out_scored_rep = evaluate(
        sess_rep,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL_2,
    )
    assert out_scored_rep.claim is not None
    assert Stamp.EXPLORATORY in out_scored_rep.claim.stamps
    assert Stamp.CONFIRMATORY not in out_scored_rep.claim.stamps

    # Case B: unchanged forecast scored when truth arrives -> CONFIRMATORY
    ws_ok_dir = tmp_path / "ws_ok"
    _build_study_files(ws_ok_dir, fitted=False)
    sess_ok = Session(workspace=open_workspace(ws_ok_dir), policy=example_policy())
    declare(sess_ok, "contract.json", at=_AT_DECLARE)
    evaluate(
        sess_ok,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        at=_AT_EVAL,
    )
    out_scored_ok = evaluate(
        sess_ok,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL_2,
    )
    assert out_scored_ok.claim is not None
    assert out_scored_ok.claim.verdict == Verdict.SUPERIOR
    assert Stamp.CONFIRMATORY in out_scored_ok.claim.stamps


def test_stage5c_why_5_synthetic_forecast_without_truth_carries_synthetic_stamp(
    tmp_path: Path,
) -> None:
    """R8: A synthetic forecast without truth carries SYNTHETIC through evaluate and bundle."""
    ws_dir = tmp_path / "ws_syn"
    study = _build_study_files(ws_dir, fitted=False)
    # Keep contract.synthetic=False while marking predictions and run_record synthetic=True
    assert study["contract"].synthetic is False
    syn_preds = make_predictions(
        {
            "unit_id": study["preds"].table.column("unit_id").to_pylist(),
            "cluster_id": study["preds"].table.column("cluster_id").to_pylist(),
            "arm": study["preds"].table.column("arm").to_pylist(),
            "valid_at": study["preds"].table.column("valid_at").to_pylist(),
            "issued_at": study["preds"].table.column("issued_at").to_pylist(),
            "prediction": study["preds"].table.column("prediction").to_pylist(),
        },
        units=study["preds"].units,
        synthetic=True,
        run_id=study["preds"].run_id,
    )
    syn_rec = study["record"].model_copy(update={"synthetic": True})
    write_predictions(syn_preds, ws_dir / "preds.parquet")
    _write_json(ws_dir / "record.json", syn_rec.model_dump(mode="json"))

    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)
    out_eval = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        at=_AT_EVAL,
    )
    assert out_eval.claim is not None
    assert out_eval.claim.verdict == Verdict.FORECAST_NO_TRUTH
    assert Stamp.SYNTHETIC in out_eval.claim.stamps
    assert "demonstration on synthetic data" in out_eval.claim.wording

    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=None,
        out="syn_forecast.firebundle",
    )
    out_rep = replay(session, "syn_forecast.firebundle")
    assert out_rep.receipt is not None
    assert out_rep.receipt.level == Level.L2_RECOMPUTED
    assert out_rep.receipt.problems == ()


def test_owed_stage5a_reruns_and_bundles_refuse_single_text_or_mapping(tmp_path: Path) -> None:
    """R12: evaluate and bundle refuse text or mapping reruns; check_report refuses text bundles."""
    ws_dir = tmp_path / "ws"
    _build_study_files(ws_dir, fitted=False)
    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)
    evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="ok.firebundle",
    )
    (ws_dir / "note.md").write_text("No numbers.\n", encoding="utf-8")
    snap = _snapshot_tree(ws_dir)

    for bad_reruns in ("record.json", {"record.json": "preds.parquet"}):
        with pytest.raises(StepError):
            evaluate(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=bad_reruns,  # type: ignore[arg-type]
                at=_AT_EVAL_2,
            )
        with pytest.raises(StepError):
            bundle(
                session,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=bad_reruns,  # type: ignore[arg-type]
                out="should_not_exist.firebundle",
            )

    with pytest.raises(StepError):
        check_report(session, "note.md", "ok.firebundle")  # type: ignore[arg-type]
    assert _snapshot_tree(ws_dir) == snap


def test_stage5d_dropping_or_adding_unit_is_invalid_evaluation(tmp_path: Path) -> None:
    """R1: Dropping a hard unit or adding an unenrolled unit yields INVALID_EVALUATION via steps."""
    ws_dir = tmp_path / "ws_pop"
    study = _build_study_files(ws_dir, fitted=False)
    unit_ids: list[str] = study["unit_ids"]
    cluster_ids: list[str] = study["cluster_ids"]

    # Make every second unit (j=1) a hard unit where cand is terrible, so whole study is INFERIOR
    truth_vals = [10.0] * len(unit_ids)
    cand_vals = [10.1 if idx % 2 == 0 else 15.0 + 0.1 * idx for idx in range(len(unit_ids))]
    base_vals = [11.0 if idx % 2 == 0 else 10.5 for idx in range(len(unit_ids))]
    full_preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID] * (2 * len(unit_ids)),
            "issued_at": [_ISSUED] * (2 * len(unit_ids)),
            "prediction": cand_vals + base_vals,
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    full_truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    write_predictions(full_preds, ws_dir / "preds.parquet")
    write_truth(full_truth, ws_dir / "truth.parquet")

    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)
    out_whole = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    assert out_whole.claim is not None
    assert out_whole.claim.verdict == Verdict.INFERIOR

    # Drop one hard unit (u:0_1) from both predictions and truth -> INVALID_EVALUATION
    keep = [i for i, uid in enumerate(unit_ids) if uid != "u:0_1"]
    u_drop = [unit_ids[i] for i in keep]
    c_drop = [cluster_ids[i] for i in keep]
    preds_drop = make_predictions(
        {
            "unit_id": u_drop + u_drop,
            "cluster_id": c_drop + c_drop,
            "arm": ["cand"] * len(u_drop) + ["base"] * len(u_drop),
            "valid_at": [_VALID] * (2 * len(u_drop)),
            "issued_at": [_ISSUED] * (2 * len(u_drop)),
            "prediction": [cand_vals[i] for i in keep] + [base_vals[i] for i in keep],
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    truth_drop = make_truth(
        {"unit_id": u_drop, "cluster_id": c_drop, "truth": [truth_vals[i] for i in keep]},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    write_predictions(preds_drop, ws_dir / "preds_drop.parquet")
    write_truth(truth_drop, ws_dir / "truth_drop.parquet")
    out_drop = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds_drop.parquet",
        enrolment="enrolment.parquet",
        truth="truth_drop.parquet",
        at=_AT_EVAL_2,
    )
    assert out_drop.claim is not None
    assert out_drop.claim.verdict == Verdict.INVALID_EVALUATION
    assert out_drop.claim.effect is None
    pop_drop = next(c for c in out_drop.checks if c.check == "population.complete")
    assert pop_drop.status == CheckStatus.FAIL and "u:0_1" in pop_drop.reason

    # Drop all hard units (leaving only easy units where cand wins) -> still INVALID_EVALUATION
    easy = [i for i in range(len(unit_ids)) if i % 2 == 0]
    u_easy = [unit_ids[i] for i in easy]
    c_easy = [cluster_ids[i] for i in easy]
    preds_easy = make_predictions(
        {
            "unit_id": u_easy + u_easy,
            "cluster_id": c_easy + c_easy,
            "arm": ["cand"] * len(u_easy) + ["base"] * len(u_easy),
            "valid_at": [_VALID] * (2 * len(u_easy)),
            "issued_at": [_ISSUED] * (2 * len(u_easy)),
            "prediction": [cand_vals[i] for i in easy] + [base_vals[i] for i in easy],
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    truth_easy = make_truth(
        {"unit_id": u_easy, "cluster_id": c_easy, "truth": [truth_vals[i] for i in easy]},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    write_predictions(preds_easy, ws_dir / "preds_easy.parquet")
    write_truth(truth_easy, ws_dir / "truth_easy.parquet")
    out_easy = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds_easy.parquet",
        enrolment="enrolment.parquet",
        truth="truth_easy.parquet",
        at=_AT_EVAL_2,
    )
    assert out_easy.claim is not None
    assert out_easy.claim.verdict == Verdict.INVALID_EVALUATION

    # Add one unenrolled unit to both predictions and truth -> INVALID_EVALUATION
    u_add = unit_ids + ["u:0_extra"]
    c_add = cluster_ids + ["fire:c00"]
    preds_add = make_predictions(
        {
            "unit_id": u_add + u_add,
            "cluster_id": c_add + c_add,
            "arm": ["cand"] * len(u_add) + ["base"] * len(u_add),
            "valid_at": [_VALID] * (2 * len(u_add)),
            "issued_at": [_ISSUED] * (2 * len(u_add)),
            "prediction": cand_vals + [10.0] + base_vals + [11.0],
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    truth_add = make_truth(
        {"unit_id": u_add, "cluster_id": c_add, "truth": truth_vals + [10.0]},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    write_predictions(preds_add, ws_dir / "preds_add.parquet")
    write_truth(truth_add, ws_dir / "truth_add.parquet")
    out_add = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds_add.parquet",
        enrolment="enrolment.parquet",
        truth="truth_add.parquet",
        at=_AT_EVAL_2,
    )
    assert out_add.claim is not None
    assert out_add.claim.verdict == Verdict.INVALID_EVALUATION
    pop_add = next(c for c in out_add.checks if c.check == "population.complete")
    assert pop_add.status == CheckStatus.FAIL and "u:0_extra" in pop_add.reason


def test_stage5d_late_arm_or_wrong_valid_time_is_invalid_evaluation(tmp_path: Path) -> None:
    """R3: Arm issued at valid_at past decide_by or answering a day late is INVALID_EVALUATION."""
    from datetime import timedelta

    ws_dir = tmp_path / "ws_time"
    study = _build_study_files(ws_dir, fitted=False)
    unit_ids: list[str] = study["unit_ids"]
    cluster_ids: list[str] = study["cluster_ids"]
    cand_preds: list[float] = study["cand_preds"]
    base_preds: list[float] = study["base_preds"]
    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(session, "contract.json", at=_AT_DECLARE)

    # Case 1: decide_by is _ISSUED (6 hours before _VALID); baseline issued at decide_by,
    # candidate issued at _VALID (6 hours after decide_by) -> INVALID_EVALUATION
    preds_late = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID] * (2 * len(unit_ids)),
            "issued_at": [_VALID] * len(unit_ids) + [_ISSUED] * len(unit_ids),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    write_predictions(preds_late, ws_dir / "preds_late.parquet")
    out_late = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds_late.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    assert out_late.claim is not None
    assert out_late.claim.verdict == Verdict.INVALID_EVALUATION
    assert out_late.claim.effect is None
    chk_late = next(c for c in out_late.checks if c.check == "time.per_unit")
    assert chk_late.status == CheckStatus.FAIL

    # Case 2: candidate arm answers for valid_at one day later than enrolment -> INVALID_EVALUATION
    preds_day_late = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID + timedelta(days=1)] * len(unit_ids) + [_VALID] * len(unit_ids),
            "issued_at": [_ISSUED] * (2 * len(unit_ids)),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=False,
        run_id=study["record"].run_id,
    )
    write_predictions(preds_day_late, ws_dir / "preds_day_late.parquet")
    out_day = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds_day_late.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL_2,
    )
    assert out_day.claim is not None
    assert out_day.claim.verdict == Verdict.INVALID_EVALUATION
    assert out_day.claim.effect is None
    chk_day = next(c for c in out_day.checks if c.check == "time.per_unit")
    assert chk_day.status == CheckStatus.FAIL


def test_stage5e_normal_decides_while_left_skewed_same_files_is_invalid(tmp_path: Path) -> None:
    """R5: same files decide under normal shape and give INVALID_EVALUATION under left-skewed."""
    ws_dir = tmp_path / "ws_design"
    study = _build_study_files(ws_dir, fitted=False, null_shape=Shape.NORMAL)
    session = Session(workspace=open_workspace(ws_dir), policy=example_policy())

    # 1. Under normal null_shape, study passes design.error_rate and decides SUPERIOR
    declare(session, "contract.json", at=_AT_DECLARE)
    run_norm = check_run(
        session, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
    )
    des_norm = next(c for c in run_norm.checks if c.check == "design.error_rate")
    assert des_norm.status == CheckStatus.PASS and des_norm.reason == ""

    eval_norm = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    assert eval_norm.claim is not None
    assert eval_norm.claim.verdict == Verdict.SUPERIOR
    assert eval_norm.claim.null_shape == Shape.NORMAL
    assert eval_norm.claim.effect is not None
    assert "assumed shape of cluster differences: normal" in eval_norm.claim.wording

    # 2. Same files under a contract declaring left_skewed -> INVALID_EVALUATION, no effect
    skew_contract = study["contract"].model_copy(
        update={
            "contract_id": "c_skew",
            "inference": study["contract"].inference.model_copy(
                update={"null_shape": Shape.LEFT_SKEWED}
            ),
        }
    )
    _write_json(ws_dir / "contract_skew.json", skew_contract.model_dump(mode="json"))
    declare(session, "contract_skew.json", at=_AT_DECLARE)

    run_skew = check_run(
        session,
        "contract_skew.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
    )
    des_skew = next(c for c in run_skew.checks if c.check == "design.error_rate")
    assert des_skew.status == CheckStatus.FAIL and "left_skewed" in des_skew.reason

    eval_skew = evaluate(
        session,
        "contract_skew.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL_2,
    )
    assert eval_skew.claim is not None
    assert eval_skew.claim.verdict == Verdict.INVALID_EVALUATION
    assert eval_skew.claim.null_shape == Shape.LEFT_SKEWED
    assert eval_skew.claim.effect is None
    assert eval_skew.claim.interval_low is None
    assert eval_skew.claim.interval_high is None
    assert eval_skew.claim.wins is None
    assert any("design.error_rate" in r for r in eval_skew.claim.reasons)

    # Bundling, replaying, reporting, and checking report all succeed for the refused design claim
    bundle(
        session,
        "contract_skew.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="skew.firebundle",
    )
    rep = replay(session, "skew.firebundle")
    assert rep.receipt is not None and rep.receipt.level == Level.L2_RECOMPUTED
    assert rep.receipt.verdict == Verdict.INVALID_EVALUATION
    report(session, "skew.firebundle", "skew_report.md")
    chk_rep = check_report(session, "skew_report.md", ["skew.firebundle"])
    assert chk_rep.findings == ()
    assert chk_rep.bundle_levels == {"skew.firebundle": "L2_RECOMPUTED"}


def test_steps_enforce_spend_cap_and_protected_outputs(tmp_path: Path) -> None:
    """R11, R12: check_run/evaluate enforce spend cap; canary/report refuse protected logs."""
    from honua_fire.policy import PolicyError
    from honua_fire.run import Cost, load_run_record
    from honua_fire.workspace import LEDGER_NAME

    ws = tmp_path / "ws_limits"
    _build_study_files(ws, fitted=False)
    rec = load_run_record(ws / "record.json")
    costly = rec.model_copy(update={"cost": Cost(estimate_usd=10.0, cap_usd=10.0)})
    _write_json(ws / "record.json", costly.model_dump(mode="json"))
    sess = Session(workspace=open_workspace(ws), policy=example_policy())
    declare(sess, "contract.json", at=_AT_DECLARE)
    before = (ws / LEDGER_NAME).read_bytes()

    with pytest.raises(PolicyError):
        check_run(
            sess, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
        )
    with pytest.raises(PolicyError):
        evaluate(
            sess,
            "contract.json",
            "record.json",
            "preds.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            at=_AT_EVAL,
        )
    assert (ws / LEDGER_NAME).read_bytes() == before

    for name in (LEDGER_NAME, "attempts.jsonl", "candidates.jsonl"):
        target = ws / name
        if not target.exists():
            target.write_text("keep\n", encoding="utf-8")
        with pytest.raises(StepError, match="ledger, attempts, or candidates"):
            canary(sess, "record.json", "truth.parquet", name)
        link = ws / f"alias_{name}.md"
        link.symlink_to(target)
        with pytest.raises(StepError, match="ledger, attempts, or candidates"):
            report(sess, "missing.firebundle", link.name)
