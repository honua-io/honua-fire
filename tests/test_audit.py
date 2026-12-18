"""Tests for audit.py: register of questions and ledger anchor statements (rules R1, R7)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from prior_helper import example_prior_work
from pydantic import ValidationError

from honua_fire.audit import (
    ANCHOR_SCHEMA,
    AnchorCheck,
    Question,
    anchor_statement,
    check_anchor,
    register,
    render_register,
)
from honua_fire.claims import CheckResult, CheckStatus, Exposure, build_claim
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
    sha256_hex,
)
from honua_fire.enrolment import make_enrolment
from honua_fire.ledger import (
    GENESIS,
    Entry,
    LedgerError,
    declare,
    evidence_of,
    read_ledger,
    record_look,
    record_prior,
    record_result,
)
from honua_fire.predictions import PredictionSet, TruthSet, make_predictions, make_truth
from honua_fire.run import Fold, InputUse, RunPlan, RunRecord
from honua_fire.stats import compare
from honua_fire.workspace import open_workspace

_T0 = datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC)
_VALID = datetime(2026, 7, 1, 18, 0, tzinfo=UTC)
_ISSUED = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_DATA_FROM = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
_DATA_TO = datetime(2026, 7, 1, 6, 0, tzinfo=UTC)
_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_MISSING = "f" * 64


def _make_study_artifacts(
    *,
    contract_id: str,
    study_id: str = "study_audit",
    supersedes: str | None = None,
    run_id: str = "run_audit",
    cand_offset: float = 0.1,
) -> tuple[Contract, RunRecord, PredictionSet, TruthSet]:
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
            cand_preds.append(t_val + cand_offset)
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
        study_id=study_id,
        question=f"Does cand beat base on {contract_id}?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
        supersedes=supersedes,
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
        seed=1,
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
        run_id=run_id,
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    return contract, record, preds, truth


def _passing_checks() -> tuple[CheckResult, ...]:
    names = (
        "fit.model",
        "fit.licence",
        "time.asof",
        "time.per_unit",
        "split.clusters_disjoint",
        "split.label_canary",
        "inputs.present",
        "population.complete",
        "design.error_rate",
        "ledger.recorded",
    )
    return tuple(CheckResult(check=n, status=CheckStatus.PASS) for n in names)


def _rechain(entries: list[Entry]) -> tuple[Entry, ...]:
    out: list[Entry] = []
    prev = GENESIS
    for seq, item in enumerate(entries):
        body: dict[str, Any] = {
            "seq": seq,
            "ts": item.ts,
            "kind": item.kind,
            "contract_digest": item.contract_digest,
            "payload": item.payload,
            "prev": prev,
        }
        body["hash"] = sha256_hex(canonical_json(body))
        built = Entry.model_validate(body)
        out.append(built)
        prev = built.hash
    return tuple(out)


def test_register_populates_every_question_field_on_workspace_ledger(tmp_path: Path) -> None:
    """R1: register reports all Question fields across superseded, post-look, and forecast looks."""
    ws = open_workspace(tmp_path)
    c1, rec1, preds1, truth1 = _make_study_artifacts(contract_id="q_first", run_id="r1")
    c2, rec2, preds2, truth2 = _make_study_artifacts(
        contract_id="q_second", supersedes=c1.digest(), run_id="r2"
    )
    c3, rec3, preds3, truth3 = _make_study_artifacts(
        contract_id="q_after_look", supersedes=c2.digest(), run_id="r3"
    )
    c4, _, _, _ = _make_study_artifacts(contract_id="q_orphan", supersedes=_HEX_MISSING)

    record_prior(ws, "fire", ["fire:old0"], "prior study", at=_T0)
    d1 = declare(ws, c1, at=_T0 + timedelta(minutes=1))
    # Look without truth on c1 before c2 is declared -> c2 is NOT changed after a look
    ev1_no_truth = evidence_of(preds1, None, rec1, (), ("apache-2.0",))
    record_look(ws, c1, ev1_no_truth, at=_T0 + timedelta(minutes=2))

    d2 = declare(ws, c2, at=_T0 + timedelta(minutes=3))
    ev2_no_truth = evidence_of(preds2, None, rec2, (), ("apache-2.0",))
    record_look(ws, c2, ev2_no_truth, at=_T0 + timedelta(minutes=4))
    ev2_truth = evidence_of(preds2, truth2, rec2, (), ("apache-2.0",))
    look2 = record_look(ws, c2, ev2_truth, at=_T0 + timedelta(minutes=5))
    comp2 = compare(c2, preds2, truth2)
    claim2 = build_claim(
        c2,
        _passing_checks(),
        comp2,
        Exposure(declared_before_look=True),
        run_id=rec2.run_id,
    )
    record_result(ws, claim2, look2, at=_T0 + timedelta(minutes=6))

    # c3 supersedes c2 AFTER c2 had a look with truth; then c3 gets a truth look and NO result
    d3 = declare(ws, c3, at=_T0 + timedelta(minutes=7))
    ev3_truth = evidence_of(preds3, truth3, rec3, (), ("apache-2.0",))
    record_look(ws, c3, ev3_truth, at=_T0 + timedelta(minutes=8))

    # c4 supersedes a digest not declared in this ledger
    d4 = declare(ws, c4, at=_T0 + timedelta(minutes=9))

    entries = read_ledger(ws.ledger_path)
    qs = register(entries)
    assert [q.contract_id for q in qs] == ["q_first", "q_second", "q_after_look", "q_orphan"]

    q1, q2, q3, q4 = qs
    assert q1 == Question(
        contract_digest=c1.digest(),
        contract_id="q_first",
        study_id="study_audit",
        declared_seq=d1.seq,
        declared_ts=d1.ts,
        supersedes=None,
        superseded_by=(c2.digest(),),
        looks=1,
        looks_with_truth=0,
        changed_after_look=False,
        results=(),
        reported=True,
    )
    assert q2 == Question(
        contract_digest=c2.digest(),
        contract_id="q_second",
        study_id="study_audit",
        declared_seq=d2.seq,
        declared_ts=d2.ts,
        supersedes=c1.digest(),
        superseded_by=(c3.digest(),),
        looks=2,
        looks_with_truth=1,
        changed_after_look=False,
        results=(claim2.verdict.value,),
        reported=True,
    )
    assert q3 == Question(
        contract_digest=c3.digest(),
        contract_id="q_after_look",
        study_id="study_audit",
        declared_seq=d3.seq,
        declared_ts=d3.ts,
        supersedes=c2.digest(),
        superseded_by=(),
        looks=1,
        looks_with_truth=1,
        changed_after_look=True,
        results=(),
        reported=False,
    )
    assert q4 == Question(
        contract_digest=c4.digest(),
        contract_id="q_orphan",
        study_id="study_audit",
        declared_seq=d4.seq,
        declared_ts=d4.ts,
        supersedes=_HEX_MISSING,
        superseded_by=(),
        looks=0,
        looks_with_truth=0,
        changed_after_look=True,
        results=(),
        reported=True,
    )

    with pytest.raises(ValidationError):
        q1.looks = 99  # type: ignore[misc]


def test_render_register_empty_populated_and_deterministic(tmp_path: Path) -> None:
    """R1: render_register formats empty and populated ledgers deterministically."""
    empty_md = render_register(())
    assert empty_md.startswith("# Questions declared in this ledger\n")
    assert "No question is declared." in empty_md
    assert empty_md.endswith("\n") and not empty_md.endswith("\n\n")

    ws = open_workspace(tmp_path)
    c1, rec1, preds1, truth1 = _make_study_artifacts(contract_id="q_base", run_id="r1")
    c2, rec2, preds2, truth2 = _make_study_artifacts(
        contract_id="q_changed", supersedes=c1.digest(), run_id="r2"
    )
    d1 = declare(ws, c1, at=_T0)
    ev1 = evidence_of(preds1, truth1, rec1, (), ("apache-2.0",))
    look1 = record_look(ws, c1, ev1, at=_T0 + timedelta(minutes=1))
    claim1 = build_claim(
        c1,
        _passing_checks(),
        compare(c1, preds1, truth1),
        Exposure(declared_before_look=True),
        run_id="r1",
    )
    record_result(ws, claim1, look1, at=_T0 + timedelta(minutes=2))
    d2 = declare(ws, c2, at=_T0 + timedelta(minutes=3))
    ev2 = evidence_of(preds2, truth2, rec2, (), ("apache-2.0",))
    record_look(ws, c2, ev2, at=_T0 + timedelta(minutes=4))

    entries = read_ledger(ws.ledger_path)
    md = render_register(entries)
    assert md == render_register(entries)
    lines = md.splitlines()
    assert lines[0] == "# Questions declared in this ledger"
    assert md.endswith("\n") and not md.endswith("\n\n")
    # Summary sentences contain the three counts (2 total, 2 with truth, 1 unreported)
    summary = "\n".join(lines[1:6])
    assert "2" in summary and "1" in summary
    row1 = next(line for line in lines if "q_base" in line)
    row2 = next(line for line in lines if "q_changed" in line)
    assert c1.digest()[:12] in row1 and d1.ts in row1 and claim1.verdict.value in row1
    assert "changed after a look" not in row1 and "not reported" not in row1
    assert c2.digest()[:12] in row2 and d2.ts in row2 and "none" in row2
    assert "changed after a look" in row2 and "not reported" in row2


def test_anchor_statement_of_empty_ledger_and_prefix_growth(tmp_path: Path) -> None:
    """R7: anchor_statement of empty ledger uses GENESIS and passes check_anchor as entries grow."""
    stmt = anchor_statement(())
    assert stmt == anchor_statement([])
    assert stmt.endswith(b"\n")
    doc = json.loads(stmt.decode("utf-8"))
    assert doc == {
        "schema": ANCHOR_SCHEMA,
        "entries": 0,
        "head": GENESIS,
        "ledger_sha256": sha256_hex(b""),
    }
    assert stmt == (canonical_json(doc) + "\n").encode("utf-8")

    res_empty = check_anchor((), stmt)
    assert isinstance(res_empty, AnchorCheck)
    assert res_empty.check == "ledger.anchor"
    assert res_empty.status == CheckStatus.PASS
    assert set(res_empty.model_dump(mode="json")) == {"check", "status", "reason"}
    assert "0" in res_empty.reason

    ws = open_workspace(tmp_path)
    c1, _, _, _ = _make_study_artifacts(contract_id="q_one")
    declare(ws, c1, at=_T0)
    entries = read_ledger(ws.ledger_path)
    res_grown = check_anchor(entries, stmt)
    assert isinstance(res_grown, AnchorCheck)
    assert res_grown.check == "ledger.anchor"
    assert res_grown.status == CheckStatus.PASS
    assert set(res_grown.model_dump(mode="json")) == {"check", "status", "reason"}
    assert "1" in res_grown.reason


def test_check_anchor_passes_after_appends_and_detects_tampering(tmp_path: Path) -> None:
    """R7: check_anchor passes after appends and fails on edit, removal, reorder, or extra keys."""
    ws_main = tmp_path / "ws_main"
    ws_main.mkdir()
    ws = open_workspace(ws_main)
    c1, rec1, preds1, truth1 = _make_study_artifacts(contract_id="q_alpha", run_id="r1")
    c2, _, _, _ = _make_study_artifacts(contract_id="q_beta", run_id="r2")

    declare(ws, c1, at=_T0)
    declare(ws, c2, at=_T0 + timedelta(minutes=1))
    entries_2 = read_ledger(ws.ledger_path)
    stmt = anchor_statement(entries_2)

    pass_same = check_anchor(entries_2, stmt)
    assert isinstance(pass_same, AnchorCheck)
    assert pass_same.check == "ledger.anchor"
    assert pass_same.status == CheckStatus.PASS
    assert "0" in pass_same.reason

    # Append two more entries
    ev1 = evidence_of(preds1, truth1, rec1, (), ("apache-2.0",))
    look1 = record_look(ws, c1, ev1, at=_T0 + timedelta(minutes=2))
    claim1 = build_claim(
        c1,
        _passing_checks(),
        compare(c1, preds1, truth1),
        Exposure(declared_before_look=True),
        run_id="r1",
    )
    record_result(ws, claim1, look1, at=_T0 + timedelta(minutes=3))
    entries_4 = read_ledger(ws.ledger_path)
    pass_appended = check_anchor(entries_4, stmt)
    assert isinstance(pass_appended, AnchorCheck)
    assert pass_appended.check == "ledger.anchor"
    assert pass_appended.status == CheckStatus.PASS
    assert "2" in pass_appended.reason

    # 1. Edited line (timestamp changed on entry 0, validly re-chained)
    edited_first = Entry.model_validate(
        {
            **entries_4[0].model_dump(mode="json"),
            "ts": "2026-07-01T10:00:01.000000Z",
            "hash": sha256_hex(
                canonical_json(
                    {
                        k: ("2026-07-01T10:00:01.000000Z" if k == "ts" else v)
                        for k, v in entries_4[0].model_dump(mode="json").items()
                        if k != "hash"
                    }
                )
            ),
        }
    )
    edited_chain = _rechain([edited_first, *entries_4[1:]])
    fail_edited = check_anchor(edited_chain, stmt)
    assert isinstance(fail_edited, AnchorCheck)
    assert fail_edited.check == "ledger.anchor" and fail_edited.status == CheckStatus.FAIL
    assert fail_edited.reason

    # 2. Removed line (shorter than anchor AND re-chained without entry 0)
    fail_short = check_anchor(entries_2[:1], stmt)
    assert isinstance(fail_short, AnchorCheck) and fail_short.status == CheckStatus.FAIL
    removed_chain = _rechain([entries_4[1], entries_4[0], entries_4[2], entries_4[3]])
    fail_reordered = check_anchor(removed_chain, stmt)
    assert isinstance(fail_reordered, AnchorCheck) and fail_reordered.status == CheckStatus.FAIL

    # 3. Removed line while keeping >= 2 entries (drop entry 1, keep 0, 2, 3)
    dropped_chain = _rechain([entries_4[0], entries_4[2], entries_4[3]])
    fail_removed = check_anchor(dropped_chain, stmt)
    assert isinstance(fail_removed, AnchorCheck) and fail_removed.status == CheckStatus.FAIL

    # 4. Statement with a key too many
    doc = json.loads(stmt.decode("utf-8"))
    extra_key_stmt = (canonical_json({**doc, "extra": 1}) + "\n").encode("utf-8")
    fail_extra = check_anchor(entries_4, extra_key_stmt)
    assert isinstance(fail_extra, AnchorCheck) and fail_extra.status == CheckStatus.FAIL

    # 5. Statement of another ledger
    ws_other_dir = tmp_path / "ws_other"
    ws_other_dir.mkdir()
    ws_other = open_workspace(ws_other_dir)
    declare(ws_other, c2, at=_T0 + timedelta(hours=1))
    declare(ws_other, c1, at=_T0 + timedelta(hours=2))
    other_stmt = anchor_statement(read_ledger(ws_other.ledger_path))
    fail_other = check_anchor(entries_4, other_stmt)
    assert isinstance(fail_other, AnchorCheck) and fail_other.status == CheckStatus.FAIL

    # 6. Additional malformed statement shapes
    bad_stmts = [
        stmt[:-1],  # missing newline
        stmt + b"\n",  # extra newline
        b"\xff\xfe\n",  # invalid utf-8
        (json.dumps(doc, indent=2) + "\n").encode("utf-8"),  # non-canonical JSON
        (canonical_json({**doc, "schema": "honua.fire.anchor.v9"}) + "\n").encode("utf-8"),
        (canonical_json({**doc, "entries": True}) + "\n").encode("utf-8"),
        (canonical_json({**doc, "entries": -1}) + "\n").encode("utf-8"),
        (canonical_json({**doc, "head": "not-hex"}) + "\n").encode("utf-8"),
        (canonical_json({**doc, "ledger_sha256": _HEX_MISSING}) + "\n").encode("utf-8"),
    ]
    for bad in bad_stmts:
        res = check_anchor(entries_4, bad)
        assert isinstance(res, AnchorCheck)
        assert res.check == "ledger.anchor" and res.status == CheckStatus.FAIL
        assert set(res.model_dump(mode="json")) == {"check", "status", "reason"}
        assert res.reason


def test_audit_functions_refuse_invalid_argument_types() -> None:
    """R1, R7: audit functions refuse bad entries or non-bytes statements with LedgerError."""
    bad_entries: tuple[object, ...] = ("not-a-list", None, 123, set(), ["not-an-entry"])
    for bad in bad_entries:
        with pytest.raises(LedgerError):
            register(bad)  # type: ignore[arg-type]
        with pytest.raises(LedgerError):
            render_register(bad)  # type: ignore[arg-type]
        with pytest.raises(LedgerError):
            anchor_statement(bad)  # type: ignore[arg-type]
        with pytest.raises(LedgerError):
            check_anchor(bad, anchor_statement(()))  # type: ignore[arg-type]

    for bad_stmt in ("text", bytearray(b"{}\n"), None, 42, {"schema": ANCHOR_SCHEMA}):
        with pytest.raises(LedgerError):
            check_anchor((), bad_stmt)  # type: ignore[arg-type]


def test_anchor_check_model_validation_and_immutability() -> None:
    """R7: AnchorCheck is frozen, strict, has three fields, literal check, and PASS/FAIL only."""
    assert set(AnchorCheck.model_fields) == {"check", "status", "reason"}

    ok = AnchorCheck(check="ledger.anchor", status=CheckStatus.PASS, reason="matched")
    fail = AnchorCheck(check="ledger.anchor", status=CheckStatus.FAIL, reason="mismatch")
    assert AnchorCheck.model_validate_json(canonical_json(ok.model_dump(mode="json"))) == ok
    assert AnchorCheck.model_validate_json(canonical_json(fail.model_dump(mode="json"))) == fail

    with pytest.raises(ValidationError):
        ok.status = CheckStatus.FAIL  # type: ignore[misc]

    for bad_status in (CheckStatus.NOT_RUN, CheckStatus.NOT_APPLICABLE):
        with pytest.raises(ValidationError):
            AnchorCheck(check="ledger.anchor", status=bad_status, reason="not allowed")
        raw = canonical_json(
            {"check": "ledger.anchor", "status": bad_status.value, "reason": "not allowed"}
        )
        with pytest.raises(ValidationError):
            AnchorCheck.model_validate_json(raw)

    # Strict mode rejects raw string for CheckStatus in Python constructor
    with pytest.raises(ValidationError):
        AnchorCheck(check="ledger.anchor", status="PASS", reason="strict")  # type: ignore[arg-type]

    # Literal check name rejects any other check name
    for bad_check in ("ledger.recorded", "other", ""):
        with pytest.raises(ValidationError):
            AnchorCheck.model_validate_json(
                canonical_json({"check": bad_check, "status": "PASS", "reason": "bad name"})
            )

    # Extra fields (including stamp) are forbidden
    with pytest.raises(ValidationError):
        AnchorCheck.model_validate_json(
            canonical_json(
                {"check": "ledger.anchor", "status": "PASS", "reason": "ok", "stamp": None}
            )
        )

    # Non-string reason or missing required field is refused
    with pytest.raises(ValidationError):
        AnchorCheck(check="ledger.anchor", status=CheckStatus.PASS, reason=123)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AnchorCheck.model_validate_json(
            canonical_json({"check": "ledger.anchor", "status": "PASS"})
        )
